"""Generate the frozen OpenMM reference for ``tests/test_openmm_golden_reference.py``.

OpenMM reads the same CHARMM, GROMACS and AMBER files as the native importers and evaluates
each energy term in its own force group. Every context uses the double-precision Reference
platform, and no ``mlx_atomistic`` code runs.

Run it in the external reference environment and pass the output path::

    python3 scripts/run_ref.py scripts/generate_openmm_golden_reference.py \
        tests/fixtures/openmm/golden-reference.json
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from collections.abc import Callable
from pathlib import Path

import openmm
from openmm import app, unit

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = "tests/fixtures"
INPUTS = {
    "charmm": {
        "psf": f"{FIXTURES}/openmm/charmm-wrapped.psf",
        "rtf": f"{FIXTURES}/charmm/pme-mini.rtf",
        "prm": f"{FIXTURES}/openmm/charmm-wrapped.prm",
        "coordinates": f"{FIXTURES}/openmm/charmm-wrapped.pdb",
    },
    "gromacs": {
        "top": f"{FIXTURES}/openmm/gromacs-chain.top",
        "coordinates": f"{FIXTURES}/openmm/gromacs-chain.gro",
    },
    "amber": {
        "prmtop": f"{FIXTURES}/amber/alanine-dipeptide-implicit.prmtop",
        "coordinates": f"{FIXTURES}/amber/alanine-dipeptide-implicit.inpcrd",
    },
}
CUTOFF_ANGSTROM = 6.0
SWITCH_ANGSTROM = 4.0
# OpenMM's ONE_4PI_EPS0 in kJ/mol nm/e^2.
COULOMB_CONSTANT = 138.93545764438198
TERMS = {
    "HarmonicBondForce": "bond",
    "HarmonicAngleForce": "angle",
    "PeriodicTorsionForce": "dihedral",
    "CustomTorsionForce": "improper",
    "CMAPTorsionForce": "charmm_cmap_terms",
    "RBTorsionForce": "rb_dihedral",
    "CustomNonbondedForce": "lj",
    "GBSAOBCForce": "gbsa",
}
ENERGY_DIGITS = 6
FORCE_DIGITS = 5


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _split_nonbonded(force: openmm.NonbondedForce) -> dict[str, openmm.NonbondedForce]:
    """Return one copy without charges and one copy without Lennard-Jones terms."""

    parts = {"lj": copy.deepcopy(force), "coulomb": copy.deepcopy(force)}
    for name, part in parts.items():
        for index in range(part.getNumParticles()):
            charge, sigma, epsilon = part.getParticleParameters(index)
            values = (0.0, sigma, epsilon) if name == "lj" else (charge, sigma, 0.0)
            part.setParticleParameters(index, *values)
        for index in range(part.getNumExceptions()):
            i, j, product, sigma, epsilon = part.getExceptionParameters(index)
            values = (0.0, sigma, epsilon) if name == "lj" else (product, sigma, 0.0)
            part.setExceptionParameters(index, i, j, *values)
    return parts


def _reaction_field_offset(force: openmm.NonbondedForce) -> openmm.CustomNonbondedForce:
    """Return the constant that turns ``1/r - 1/cutoff`` into a truncated ``1/r``."""

    offset = openmm.CustomNonbondedForce(f"{COULOMB_CONSTANT!r}*q1*q2/{CUTOFF_ANGSTROM * 0.1!r}")
    offset.addPerParticleParameter("q")
    offset.setNonbondedMethod(offset.CutoffPeriodic)
    offset.setCutoffDistance(CUTOFF_ANGSTROM * 0.1)
    for index in range(force.getNumParticles()):
        offset.addParticle([force.getParticleParameters(index)[0]])
    for index in range(force.getNumExceptions()):
        offset.addExclusion(*force.getExceptionParameters(index)[:2])
    return offset


def _evaluate(system: openmm.System, positions: unit.Quantity, *, periodic: bool) -> dict:
    """Return the energy and forces of every term.

    Args:
        system: OpenMM system without constraints.
        positions: Particle positions.
        periodic: Whether every term uses minimum-image distances.

    Returns:
        A dict with an ``energy`` and a ``forces`` entry. The forces of the two nonbonded
        energy terms are summed.
    """

    terms: list[tuple[str, openmm.Force]] = []
    for force in system.getForces():
        kind = type(force).__name__
        if kind == "NonbondedForce":
            force.setUseDispersionCorrection(False)
            force.setExceptionsUsePeriodicBoundaryConditions(periodic)
            force.setReactionFieldDielectric(1.0)
            terms.extend(_split_nonbonded(force).items())
            if periodic:
                terms.append(("coulomb", _reaction_field_offset(force)))
            continue
        name = TERMS[kind]
        if periodic and kind != "CustomNonbondedForce":
            force.setUsesPeriodicBoundaryConditions(True)
        if (
            name == "bond"
            and force.getForceGroup() == app.CharmmPsfFile.UREY_BRADLEY_FORCE_GROUP
        ):
            name = "urey_bradley"
        terms.append((name, copy.deepcopy(force)))

    groups = {name: group for group, name in enumerate(dict(terms))}
    while system.getNumForces():
        system.removeForce(0)
    for name, force in terms:
        force.setForceGroup(groups[name])
        system.addForce(force)

    context = openmm.Context(
        system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    if context.getPlatform().getName() != "Reference":
        raise RuntimeError("the context does not use the Reference platform")
    context.setPositions(positions)
    energy: dict[str, float] = {}
    forces: dict[str, list[list[float]]] = {}
    for name, group in groups.items():
        state = context.getState(getEnergy=True, getForces=True, groups={group})
        energy[name] = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        values = state.getForces().value_in_unit(unit.kilojoule_per_mole / unit.angstrom)
        key = "nonbonded" if name in {"lj", "coulomb"} else name
        total = forces.setdefault(key, [[0.0] * 3 for _ in values])
        for row, value in zip(total, values, strict=True):
            for axis in range(3):
                row[axis] += value[axis]
    # Adding zero turns a rounded -0.0 into 0.0.
    return {
        "energy": {name: round(value, ENERGY_DIGITS) + 0.0 for name, value in energy.items()},
        "forces": {
            name: [[round(value, FORCE_DIGITS) + 0.0 for value in row] for row in rows]
            for name, rows in forces.items()
        },
    }


def _check_switch_coverage(psf: app.CharmmPsfFile, system: openmm.System, positions: list) -> None:
    """Require an NBFIX and a normal pair well inside the switch region."""

    nonbonded = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    exceptions = {
        tuple(sorted(nonbonded.getExceptionParameters(index)[:2]))
        for index in range(nonbonded.getNumExceptions())
    }
    lengths = [length.value_in_unit(unit.angstrom) for length in psf.boxLengths]
    found = {"nbfix": 0, "normal": 0}
    for i, first in enumerate(psf.atom_list):
        for j in range(i + 1, len(psf.atom_list)):
            if (i, j) in exceptions:
                continue
            delta = [a - b for a, b in zip(positions[i], positions[j], strict=True)]
            distance = math.hypot(
                *(d - box * round(d / box) for d, box in zip(delta, lengths, strict=True))
            )
            if min(abs(distance - CUTOFF_ANGSTROM), abs(distance - SWITCH_ANGSTROM)) < 0.02:
                raise RuntimeError(f"pair {i}-{j} is too close to the cutoff or switch distance")
            if SWITCH_ANGSTROM + 0.3 < distance < CUTOFF_ANGSTROM - 0.3:
                partner = psf.atom_list[j].type.name
                found["nbfix" if partner in first.type.nbfix else "normal"] += 1
    if not all(found.values()):
        raise RuntimeError(f"the switch region lacks a pair type: {found}")


def _charmm(paths: dict[str, str]) -> dict:
    psf = app.CharmmPsfFile(paths["psf"])
    pdb = app.PDBFile(paths["coordinates"])
    vectors = pdb.topology.getPeriodicBoxVectors()
    psf.setBox(*(vectors[axis][axis] for axis in range(3)))
    system = psf.createSystem(
        app.CharmmParameterSet(paths["rtf"], paths["prm"]),
        nonbondedMethod=app.CutoffPeriodic,
        nonbondedCutoff=CUTOFF_ANGSTROM * unit.angstrom,
        switchDistance=SWITCH_ANGSTROM * unit.angstrom,
        constraints=None,
        rigidWater=False,
        removeCMMotion=False,
    )
    _check_switch_coverage(psf, system, pdb.positions.value_in_unit(unit.angstrom))
    return {
        "conventions": (
            "minimum image in every term, truncated Coulomb without a reaction field, "
            "switched LJ without a dispersion correction"
        ),
        "cutoff_angstrom": CUTOFF_ANGSTROM,
        "switch_distance_angstrom": SWITCH_ANGSTROM,
        **_evaluate(system, pdb.positions, periodic=True),
    }


def _gromacs(paths: dict[str, str]) -> dict:
    top = app.GromacsTopFile(paths["top"])
    system = top.createSystem(
        nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False, removeCMMotion=False
    )
    # OpenMM generates every 1-4 pair when gen-pairs is yes. GROMACS computes only the pairs
    # that [ pairs ] lists, and nrexcl removes the others.
    nonbonded = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    ((name, count),) = top._molecules
    if int(count) != 1:
        raise RuntimeError("the GROMACS fixture must contain one molecule")
    molecule = top._moleculeTypes[name]
    listed = {tuple(sorted(int(atom) - 1 for atom in row[:2])) for row in molecule.pairs}
    for pair in molecule.findExclusionsFromBonds(False):
        if pair not in listed:
            nonbonded.addException(*pair, 0.0, 1.0, 0.0, True)
    return {
        "conventions": "no cutoff, and nrexcl removes the 1-4 pair that [ pairs ] omits",
        **_evaluate(system, app.GromacsGroFile(paths["coordinates"]).positions, periodic=False),
    }


def _amber(paths: dict[str, str]) -> dict:
    system = app.AmberPrmtopFile(paths["prmtop"]).createSystem(
        nonbondedMethod=app.NoCutoff,
        implicitSolvent=app.OBC2,
        constraints=None,
        rigidWater=False,
        removeCMMotion=False,
    )
    return {
        "conventions": "no cutoff, OBC2 with the ACE surface term, dihedral includes impropers",
        **_evaluate(system, app.AmberInpcrdFile(paths["coordinates"]).positions, periodic=False),
    }


BUILDERS: dict[str, Callable[[dict[str, str]], dict]] = {
    "charmm": _charmm,
    "gromacs": _gromacs,
    "amber": _amber,
}


def _format(value: object, indent: int = 0) -> str:
    """Return JSON with one line per scalar entry and one line per atom row."""

    pad = " " * (indent + 1)
    if isinstance(value, dict):
        items = [
            f"{pad}{json.dumps(key)}: {_format(item, indent + 1)}" for key, item in value.items()
        ]
        return "{\n" + ",\n".join(items) + "\n" + pad[1:] + "}"
    if isinstance(value, list) and value and isinstance(value[0], list):
        rows = [pad + json.dumps(row, separators=(",", ":")) for row in value]
        return "[\n" + ",\n".join(rows) + "\n" + pad[1:] + "]"
    return json.dumps(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    systems = {}
    for name, build in BUILDERS.items():
        inputs = INPUTS[name]
        systems[name] = {
            "inputs": {
                role: {"path": path, "sha256": _sha256(ROOT / path)}
                for role, path in inputs.items()
            },
            **build({role: str(ROOT / path) for role, path in inputs.items()}),
        }
    report = {
        "evidence": "project-derived",
        "generator": "scripts/generate_openmm_golden_reference.py",
        "generator_sha256": _sha256(Path(__file__)),
        "openmm_version": openmm.Platform.getOpenMMVersion(),
        "platform": "Reference",
        "precision": "double",
        "units": {"energy": "kJ/mol", "force": "kJ/mol/angstrom"},
        "systems": systems,
    }
    output.write_text(_format(report) + "\n", encoding="utf-8")
    for name, system in systems.items():
        print(name, json.dumps(system["energy"], indent=2))


if __name__ == "__main__":
    main()
