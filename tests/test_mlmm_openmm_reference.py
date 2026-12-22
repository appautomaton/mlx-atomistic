"""Gates 2 to 4 of the explicit-water ML/MM plan, against double-precision OpenMM.

The limits are locked in docs/mlmm-explicit-water.md. Run with ``-s`` to print the
measured values.
"""

import json

import numpy as np
import pytest

from mlx_atomistic.prep.mlmm import strip_solute_internal_terms
from tests.helpers.mlmm_alanine import (
    ALPHA,
    INPCRD,
    MESH,
    PRMTOP,
    REAL_CUTOFF,
    SOLUTE,
    build_from_disk,
    displaced_positions,
    evaluate_mlx,
    load_full_system,
    solute_coulomb_rows,
)

pytestmark = pytest.mark.reference
mm = pytest.importorskip("openmm")
app = pytest.importorskip("openmm.app")
unit = pytest.importorskip("openmm.unit")

BONDED = ("bond", "angle", "torsion")
BONDED_ENERGY_LIMIT = 2.0e-3
NONBONDED_RELATIVE_LIMIT = 5.0e-5
FORCE_RMS_LIMIT = 3.0
FORCE_MAX_LIMIT = 12.0
IDENTITY_LIMITS = {"openmm": (1.0e-3, 1.0e-2), "mlx": (5.0e-2, 0.5)}
# Four FP32 steps at the largest Coulomb part, which is near 638,000 kJ/mol.
RAW_COULOMB_LIMIT = 0.25


@pytest.fixture(scope="module", params=["original", "displaced"])
def results(request, tmp_path_factory):
    """Evaluate both engines on the full and stripped systems at one geometry."""

    full = load_full_system()
    positions = (
        np.asarray(full.positions, dtype=np.float64)
        if request.param == "original"
        else displaced_positions(full)
    )
    # OpenMM must see the same FP32 coordinates that the MLX runtime receives.
    positions = positions.astype(np.float32).astype(np.float64)
    systems = {"full": full, "stripped": strip_solute_internal_terms(full, SOLUTE)}
    values = {"geometry": request.param, "vacuum": solute_vacuum_openmm(positions)}
    for name, prepared in systems.items():
        built = build_from_disk(prepared, tmp_path_factory.mktemp(name))
        energies, forces, bulk_coulomb = evaluate_mlx(built, positions)
        values[name, "mlx"] = energies, forces
        values[name, "bulk_coulomb"] = bulk_coulomb
        values[name, "coulomb_rows"] = solute_coulomb_rows(built, positions)
        values[name, "openmm"] = evaluate_openmm(
            openmm_system(stripped=name == "stripped"), positions
        )
    return values


@pytest.mark.parametrize("system", ["full", "stripped"])
def test_gates_2_and_3_match_openmm(results, system):
    mlx_energy, mlx_forces = results[system, "mlx"]
    reference_energy, reference_forces = results[system, "openmm"]
    error = {name: mlx_energy[name] - reference_energy[name] for name in reference_energy}
    difference = mlx_forces - reference_forces
    nonbonded = reference_energy["lj"] + reference_energy["coulomb"]
    relative = {
        "lj": abs(error["lj"] / reference_energy["lj"]),
        "coulomb": abs(error["coulomb"] / reference_energy["coulomb"]),
        "nonbonded": abs((error["lj"] + error["coulomb"]) / nonbonded),
    }
    rms = float(np.sqrt(np.mean(difference**2)))
    _report(
        gate=2 if system == "full" else 3,
        geometry=results["geometry"],
        openmm_energy=reference_energy,
        mlx_energy=mlx_energy,
        energy_error=error,
        nonbonded_relative_error=relative,
        force_rms_error=rms,
        force_max_error=float(np.abs(difference).max()),
        solute_force_max_error=float(np.abs(difference[SOLUTE]).max()),
    )
    for name in BONDED:
        assert abs(error[name]) <= BONDED_ENERGY_LIMIT, name
    for name, value in relative.items():
        assert value <= NONBONDED_RELATIVE_LIMIT, name
    assert rms <= FORCE_RMS_LIMIT
    assert np.abs(difference).max() <= FORCE_MAX_LIMIT
    if system == "stripped":
        # All angle and torsion terms belong to the solute, so none may remain.
        for energies in (mlx_energy, reference_energy):
            assert energies["angle"] == energies["torsion"] == 0.0


@pytest.mark.parametrize("engine", ["openmm", "mlx"])
def test_gate_4_removed_energy_is_the_solute_vacuum_energy(results, engine):
    full_energy, full_forces = results["full", engine]
    stripped_energy, stripped_forces = results["stripped", engine]
    vacuum_energy, vacuum_forces = results["vacuum"]
    removed = {name: full_energy[name] - stripped_energy[name] for name in full_energy}
    raw_coulomb_error = removed["coulomb"] - vacuum_energy["coulomb"]
    bulk_change = {}
    if engine == "mlx":
        # The limit of 0.05 kJ/mol is finer than one FP32 step of the full
        # Coulomb energy. Require everything outside the solute's own rows to be
        # identical, then measure the change in those rows alone.
        full_bulk = results["full", "bulk_coulomb"]
        stripped_bulk = results["stripped", "bulk_coulomb"]
        bulk_change = {name: full_bulk[name] - stripped_bulk[name] for name in full_bulk}
        full_rows, full_other = results["full", "coulomb_rows"]
        stripped_rows, stripped_other = results["stripped", "coulomb_rows"]
        for before, after in zip(full_other, stripped_other, strict=True):
            np.testing.assert_array_equal(before[0], after[0])
            np.testing.assert_array_equal(before[1], after[1])
        removed["coulomb"] = full_rows - stripped_rows
    error = {name: removed[name] - vacuum_energy[name] for name in removed}
    removed_forces = full_forces - stripped_forces
    solute_error = float(np.abs(removed_forces[SOLUTE] - vacuum_forces).max())
    water = np.setdiff1d(np.arange(removed_forces.shape[0]), SOLUTE)
    water_change = float(np.abs(removed_forces[water]).max())
    total_error = sum(error.values())
    _report(
        gate=4,
        engine=engine,
        geometry=results["geometry"],
        vacuum_energy=vacuum_energy,
        removed_energy=removed,
        energy_error=error,
        total_energy_error=total_error,
        coulomb_bulk_change=bulk_change,
        raw_coulomb_error=raw_coulomb_error,
        solute_force_max_error=solute_error,
        water_force_max_change=water_change,
        vacuum_force_max=float(np.abs(vacuum_forces).max()),
    )
    energy_limit, force_limit = IDENTITY_LIMITS[engine]
    assert all(value == 0.0 for value in bulk_change.values()), bulk_change
    assert abs(raw_coulomb_error) <= RAW_COULOMB_LIMIT
    assert abs(total_error) <= energy_limit
    for name, value in error.items():
        assert abs(value) <= energy_limit, name
    assert solute_error <= force_limit
    assert water_change <= force_limit


def _report(**values):
    print("MLMM_GATE " + json.dumps(values, sort_keys=True))


def openmm_system(*, stripped: bool):
    """Build the matching OpenMM system with every bonded term present."""

    prmtop = app.AmberPrmtopFile(str(PRMTOP))
    box = app.AmberInpcrdFile(str(INPCRD)).boxVectors
    system = prmtop.createSystem(
        nonbondedMethod=app.PME,
        nonbondedCutoff=REAL_CUTOFF * unit.angstrom,
        constraints=None,
        rigidWater=False,
        removeCMMotion=False,
    )
    system.setDefaultPeriodicBoxVectors(*box)
    for force in system.getForces():
        if isinstance(force, mm.NonbondedForce):
            force.setPMEParameters(ALPHA / unit.angstrom, *MESH)
            force.setUseDispersionCorrection(True)
            force.setUseSwitchingFunction(False)
    if stripped:
        _strip_openmm_solute(system)
    return system


def _strip_openmm_solute(system) -> None:
    """Zero the solute's internal terms using only the OpenMM API."""

    solute = set(SOLUTE.tolist())
    for force in system.getForces():
        if isinstance(force, mm.HarmonicBondForce):
            for index in range(force.getNumBonds()):
                i, j, length, k = force.getBondParameters(index)
                if {i, j} <= solute:
                    force.setBondParameters(index, i, j, length, 0.0 * k)
        elif isinstance(force, mm.HarmonicAngleForce):
            for index in range(force.getNumAngles()):
                i, j, k_atom, angle, k = force.getAngleParameters(index)
                if {i, j, k_atom} <= solute:
                    force.setAngleParameters(index, i, j, k_atom, angle, 0.0 * k)
        elif isinstance(force, mm.PeriodicTorsionForce):
            for index in range(force.getNumTorsions()):
                *atoms, periodicity, phase, k = force.getTorsionParameters(index)
                if set(atoms) <= solute:
                    force.setTorsionParameters(index, *atoms, periodicity, phase, 0.0 * k)
        elif isinstance(force, mm.NonbondedForce):
            for i in SOLUTE.tolist():
                for j in range(i + 1, SOLUTE.size):
                    force.addException(i, j, 0.0, 1.0, 0.0, True)


def evaluate_openmm(system, positions):
    """Return double-precision Reference energies in kJ/mol and forces in kJ/mol/nm."""

    names = {"HarmonicBondForce": "bond", "HarmonicAngleForce": "angle"}
    names["PeriodicTorsionForce"] = "torsion"
    energies = dict.fromkeys(("bond", "angle", "torsion", "lj", "coulomb"), 0.0)
    for index, force in enumerate(system.getForces()):
        force.setForceGroup(index)
    context = _context(system, positions)
    for index, force in enumerate(system.getForces()):
        energy = _energy(context, groups={index})
        if isinstance(force, mm.NonbondedForce):
            energies["lj"] = _energy(_context(_lennard_jones_only(force), positions))
            energies["coulomb"] = energy - energies["lj"]
        else:
            energies[names[type(force).__name__]] += energy
    forces = context.getState(getForces=True).getForces(asNumpy=True)
    return energies, forces.value_in_unit(unit.kilojoule_per_mole / unit.nanometer)


def solute_vacuum_openmm(positions):
    """Return the classical solute energy and forces without cutoff or environment."""

    system = openmm_system(stripped=False)
    solute = set(SOLUTE.tolist())
    vacuum = mm.System()
    for index in SOLUTE.tolist():
        vacuum.addParticle(system.getParticleMass(index))
    for force in system.getForces():
        if isinstance(force, mm.HarmonicBondForce):
            copy = mm.HarmonicBondForce()
            for index in range(force.getNumBonds()):
                row = force.getBondParameters(index)
                if set(row[:2]) <= solute:
                    copy.addBond(*row)
        elif isinstance(force, mm.HarmonicAngleForce):
            copy = mm.HarmonicAngleForce()
            for index in range(force.getNumAngles()):
                row = force.getAngleParameters(index)
                if set(row[:3]) <= solute:
                    copy.addAngle(*row)
        elif isinstance(force, mm.PeriodicTorsionForce):
            copy = mm.PeriodicTorsionForce()
            for index in range(force.getNumTorsions()):
                row = force.getTorsionParameters(index)
                if set(row[:4]) <= solute:
                    copy.addTorsion(*row)
        else:
            copy = mm.NonbondedForce()
            copy.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
            for index in SOLUTE.tolist():
                copy.addParticle(*force.getParticleParameters(index))
            for index in range(force.getNumExceptions()):
                row = force.getExceptionParameters(index)
                if set(row[:2]) <= solute:
                    copy.addException(*row)
        vacuum.addForce(copy)
    return evaluate_openmm(vacuum, np.asarray(positions)[SOLUTE])


def _lennard_jones_only(force):
    """Return a one-force system with every charge removed."""

    copy = mm.XmlSerializer.clone(force)
    for index in range(copy.getNumParticles()):
        _, sigma, epsilon = copy.getParticleParameters(index)
        copy.setParticleParameters(index, 0.0, sigma, epsilon)
    for index in range(copy.getNumExceptions()):
        i, j, _, sigma, epsilon = copy.getExceptionParameters(index)
        copy.setExceptionParameters(index, i, j, 0.0, sigma, epsilon)
    system = mm.System()
    for _ in range(copy.getNumParticles()):
        system.addParticle(1.0)
    system.addForce(copy)
    return system


def _context(system, positions):

    system.setDefaultPeriodicBoxVectors(*app.AmberInpcrdFile(str(INPCRD)).boxVectors)
    context = mm.Context(
        system,
        mm.VerletIntegrator(0.001),
        mm.Platform.getPlatformByName("Reference"),
    )
    context.setPositions(np.asarray(positions, dtype=np.float64) * unit.angstrom)
    return context


def _energy(context, groups=-1) -> float:

    state = context.getState(getEnergy=True, groups=groups)
    return state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
