#!/usr/bin/env python3
"""Prepare the mVenus Q0 chromophore from PDB 7PNN and compare RHF energies with PySCF.

Q0 is the chromophore residue CR2 A66 with one link hydrogen at each peptide cut. ``prepare``
writes a deterministic structure record. ``compare`` reads it and checks atom, electron and
basis counts, geometry, basis functions and the nuclear repulsion in both codes. Only
``--solve`` runs the two SCF calculations, in vacuum with density-fitted RHF/def2-SVP. PySCF
runs in the external reference environment through ``scripts/run_ref.py``.

``compare --solve --output`` keeps the energies of both codes, their differences, the structure
and the settings in one evidence file. ``compare --solve --reuse`` takes the PySCF energies from
such a file and runs only this package. ``verify`` refuses a file that was edited or no longer
fits the structure, the settings or the code.

The 29 residue atoms are deposited coordinates, with hydrogens that the refinement placed at
ideal bond lengths. The deposited model has a phenol. This script removes its hydrogen to model
the phenolate and relaxes nothing. The link hydrogens turn the two amide ends into an amine and
an aldehyde. The structure serves to compare codes and does not predict properties of the
protein.

Examples:
    python scripts/prepare_mvenus_q0_reference.py prepare \
        --deposited results/mvenus/inputs/7PNN.pdb \
        --clean results/mvenus/inputs/7PNN_clean_anionic.pdb
    python scripts/prepare_mvenus_q0_reference.py compare
    python scripts/prepare_mvenus_q0_reference.py verify evidence.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECORD = ROOT / "tests" / "fixtures" / "qc" / "mvenus_q0_7pnn.json"
SCHEMA = "mvenus-q0-structure-v1"
SOURCE_SHA256 = {
    "deposited": "af9dade8086004ba671d958612b94963cd27c1749a9e81d185350d00ed486fbf",
    "clean": "d9fd30fd880a170a8cba7fa36efd0e9beed2f943a5149cdf8685b30bbe61062e",
}
CHROMOPHORE = ("A", 66, "")
PHENOL_HYDROGEN = "HOH"
# Names that differ between the deposited file and the cleaned input of the MD preparation.
CLEAN_NAMES = {"N1": "N", "C3": "C", "O3": "O", "HA1": "HA11"}
# PySCF has another Bohr radius built in, so both codes receive positions in Bohr.
BOHR_TO_ANGSTROM = 0.529177210903
EVIDENCE_SCHEMA = "rhf-comparison-evidence-v1"
# Largest accepted differences in Hartree. Water and other small molecules agree within 1e-12 in
# the total energy and 1e-7 in the orbital energies, which depend more on SCF convergence.
TOLERANCES = {"nuclear_repulsion": 1e-9, "total_energy": 1e-8, "occupied_energies": 1e-6}
SOLVER_SETTINGS = {
    "mlx_atomistic": {
        "integrals": {"eri_backend": "cpu"},
        "rhf": {"energy_tol": 1e-11, "density_tol": 1e-9, "grad_tol": 1e-8, "backend": "cpu"},
    },
    "pyscf": {"conv_tol": 1e-11, "conv_tol_grad": 1e-7, "init_guess": "minao"},
}
Q0_COUNTS = {"n_atoms": 31, "n_electrons": 136, "n_ao": 326}
METHOD = {
    "reference": "rhf",
    "coulomb_exchange": "density_fitted",
    "basis": "def2-svp",
    "aux_basis": "def2-svp-jkfit",
    "spherical": True,
    "embedding": "none",
}


def _sha256(content: Any) -> str:
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _record_sha256(record: dict[str, Any]) -> str:
    return _sha256({key: value for key, value in record.items() if key != "record_sha256"})


def seal_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return the record or evidence with the checksum of its content."""

    return {**record, "record_sha256": _record_sha256(record)}


def format_record(record: dict[str, Any]) -> str:
    """Return JSON with one atom or cut per line."""

    parts = []
    for key, value in record.items():
        if isinstance(value, list):
            rows = ",\n".join(f"    {json.dumps(row)}" for row in value)
            parts.append(f"  {json.dumps(key)}: [\n{rows}\n  ]")
        else:
            parts.append(f"  {json.dumps(key)}: {json.dumps(value)}")
    return "{\n" + ",\n".join(parts) + "\n}\n"


def _load_checked(path: Path, role: str, *, check_source: bool) -> tuple[Any, str]:
    from mlx_atomistic.prep.builder import load_structure

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if check_source and digest != SOURCE_SHA256[role]:
        msg = f"{path.name} has SHA-256 {digest}, expected {SOURCE_SHA256[role]}"
        raise ValueError(msg)
    # The pure Python parser keeps float64 coordinates and does not depend on optional packages.
    return load_structure(path, use_gemmi=False), digest


def _atoms_by_name(structure: Any, key: tuple[str, int, str]) -> dict[str, Any]:
    matches = [residue for residue in structure.residues() if residue.key == key]
    if len(matches) != 1:
        msg = f"expected one residue {key}, found {len(matches)}"
        raise ValueError(msg)
    atoms = matches[0].atoms
    named = {atom.name: atom for atom in atoms}
    if len(named) != len(atoms):
        msg = f"residue {key} has duplicate atom names"
        raise ValueError(msg)
    for atom in atoms:
        if atom.altloc or atom.occupancy != 1.0:
            msg = f"atom {atom.name} of residue {key} is not a single fully occupied position"
            raise ValueError(msg)
    return named


def _require_same_model(deposited: dict[str, Any], clean: dict[str, Any]) -> None:
    """Require the cleaned residue to be the deposited one without its phenol hydrogen."""

    expected = {CLEAN_NAMES.get(name, name): atom for name, atom in deposited.items()}
    if set(clean) != set(expected):
        msg = f"cleaned CR2 atoms differ by {sorted(set(clean) ^ set(expected))}"
        raise ValueError(msg)
    for name, atom in expected.items():
        other = clean[name]
        if atom.element != other.element or not np.array_equal(atom.position, other.position):
            msg = f"cleaned CR2 atom {name} does not match the deposited coordinates"
            raise ValueError(msg)


def prepare_record(deposited: Path, clean: Path, *, check_source: bool = True) -> dict[str, Any]:
    """Build the Q0 structure record from the deposited and the cleaned 7PNN files."""

    from mlx_atomistic.prep.paired_variants import (
        NestedQMRegionSpec,
        audit_chromophore_linkages,
        extract_nested_qm_regions,
    )

    structure, deposited_sha = _load_checked(deposited, "deposited", check_source=check_source)
    clean_structure, clean_sha = _load_checked(clean, "clean", check_source=check_source)
    audit = audit_chromophore_linkages(structure)
    if audit.chromophore_key != CHROMOPHORE:
        msg = f"expected the chromophore at {CHROMOPHORE}, found {audit.chromophore_key}"
        raise ValueError(msg)

    chromophore = _atoms_by_name(structure, CHROMOPHORE)
    if PHENOL_HYDROGEN not in chromophore:
        msg = f"the deposited CR2 has no phenol hydrogen {PHENOL_HYDROGEN}"
        raise ValueError(msg)
    phenol_hydrogen = chromophore.pop(PHENOL_HYDROGEN)
    _require_same_model(chromophore, _atoms_by_name(clean_structure, CHROMOPHORE))

    # The bonds are the CONECT records of the deposited file. In the whole structure, Q0 may be
    # bound to other residues only through its two peptide bonds.
    everything = [(res, atom) for _, _, res, atom in structure.iter_atoms_with_context()]
    found_cuts = sorted(
        (everything[q0][1].name, everything[host][0].key, everything[host][1].name)
        for pair in structure.bonds
        for q0, host in (pair, pair[::-1])
        if everything[q0][0].key == CHROMOPHORE != everything[host][0].key
    )
    keys = (audit.upstream_residue_key, CHROMOPHORE, audit.downstream_residue_key)
    expected_cuts = sorted(
        [
            (audit.upstream_link_atoms[1], keys[0], audit.upstream_link_atoms[0]),
            (audit.downstream_link_atoms[0], keys[2], audit.downstream_link_atoms[1]),
        ]
    )
    if found_cuts != expected_cuts:
        msg = f"expected the peptide cuts {expected_cuts}, found {found_cuts}"
        raise ValueError(msg)
    # The frame holds the chromophore and its two neighbors, without the phenol hydrogen.
    frame = [
        (index, res, atom)
        for index, (res, atom) in enumerate(everything)
        if res.key in keys and atom is not phenol_hydrogen
    ]
    row_of = {index: row for row, (index, _, _) in enumerate(frame)}
    bonds = [(row_of[i], row_of[j]) for i, j in structure.bonds if i in row_of and j in row_of]
    q0_rows = tuple(row for row, (_, res, _) in enumerate(frame) if res.key == CHROMOPHORE)
    # Zero charges, because Q0 has no embedding. The MD charges go with minimized coordinates.
    (region,) = extract_nested_qm_regions(
        np.array([atom.position for _, _, atom in frame]),
        [atom.element for _, _, atom in frame],
        [atom.name for _, _, atom in frame],
        [residue.key for _, residue, _ in frame],
        [residue.name for _, residue, _ in frame],
        np.zeros(len(frame)),
        bonds,
        [NestedQMRegionSpec(name="Q0", atom_indices=q0_rows, charge=-1, spin=0)],
        charge_scheme="zero_host",
    )

    def identity(row: int) -> str:
        _, residue, atom = frame[row]
        return f"{residue.name} {residue.chain_id}{residue.resid} {atom.name}"

    atoms = []
    for row in q0_rows:
        atom = frame[row][2]
        atoms.append(
            {
                "element": atom.element,
                "position_angstrom": atom.position.tolist(),
                "origin": "deposited",
                "pdb_name": atom.name,
                "pdb_serial": atom.serial,
                "clean_name": CLEAN_NAMES.get(atom.name, atom.name),
            }
        )
    cuts = []
    for cut in region.cut_bond_details:
        host = frame[cut.mm_host_index][2]
        cuts.append(
            {
                "q0_atom": q0_rows.index(cut.qm_atom_index),
                "link_atom": len(atoms),
                "host": identity(cut.mm_host_index),
                "host_serial": host.serial,
                "host_position_angstrom": host.position.tolist(),
                "link_distance_angstrom": cut.link_distance_angstrom,
            }
        )
        atoms.append(
            {
                "element": cut.link_element,
                # Rounded, so that the last bits of the platform do not change the checksum.
                "position_angstrom": np.round(cut.link_position_angstrom, 9).tolist(),
                "origin": f"link hydrogen replacing {identity(cut.mm_host_index)}",
            }
        )
    record = seal_record(
        {
            "schema": SCHEMA,
            "source": {
                "pdb_id": "7PNN",
                "residue": "CR2 A66",
                "deposited_sha256": deposited_sha,
                "clean_sha256": clean_sha,
            },
            "evidence": {
                "coordinates of deposited atoms": "source",
                "link hydrogens": "project-derived, fixed distance along the cut bond",
                "boundary groups": "CA1-NH2 and CA3-CHO in place of the two peptide bonds",
                "phenolate": "project-derived hypothesis, the deposited model has a phenol",
                "geometry": "not relaxed after the phenol hydrogen was removed",
            },
            "removed_hydrogen": {
                "pdb_name": phenol_hydrogen.name,
                "pdb_serial": phenol_hydrogen.serial,
                "position_angstrom": phenol_hydrogen.position.tolist(),
            },
            "charge": -1,
            "spin": 0,
            "method": METHOD,
            "frozen_core_orbitals": {
                "count": sum(atom["element"] != "H" for atom in atoms),
                "use": "correlated and excited-state comparisons only, not this RHF energy",
            },
            "expected": Q0_COUNTS,
            "bohr_to_angstrom": BOHR_TO_ANGSTROM,
            "atoms": atoms,
            "cuts": cuts,
        }
    )
    validate_record(record)
    return record


def validate_record(record: dict[str, Any]) -> None:
    """Check the checksum, method, units, atom count and link hydrogens of a record.

    The checksum finds accidental edits. It does not prove that the record came from 7PNN, which
    only ``prepare`` can show.
    """

    if record.get("schema") != SCHEMA:
        msg = f"unsupported schema {record.get('schema')!r}"
        raise ValueError(msg)
    if record.get("record_sha256") != _record_sha256(record):
        msg = "record_sha256 does not match the record, prepare it again"
        raise ValueError(msg)
    if record["method"] != METHOD or record["bohr_to_angstrom"] != BOHR_TO_ANGSTROM:
        msg = "the record was made for another method or unit conversion"
        raise ValueError(msg)
    positions = np.array([atom["position_angstrom"] for atom in record["atoms"]])
    if positions.shape != (record["expected"]["n_atoms"], 3) or not np.isfinite(positions).all():
        msg = f"unexpected atom positions of shape {positions.shape}"
        raise ValueError(msg)
    for cut in record["cuts"]:
        start = positions[cut["q0_atom"]]
        bond = np.array(cut["host_position_angstrom"]) - start
        link = start + cut["link_distance_angstrom"] * bond / np.linalg.norm(bond)
        if np.max(np.abs(link - positions[cut["link_atom"]])) > 1e-9:
            msg = f"link hydrogen {cut['link_atom']} is not on its cut bond"
            raise ValueError(msg)


def _geometry(record: dict[str, Any]) -> tuple[list[str], np.ndarray]:
    positions = np.array([atom["position_angstrom"] for atom in record["atoms"]])
    return [atom["element"] for atom in record["atoms"]], positions / BOHR_TO_ANGSTROM


def _setup_sha256(
    elements: list[str], positions_bohr: np.ndarray, **bases: list[tuple[Any, ...]]
) -> dict[str, str]:
    """Return digests of the geometry and basis sets that a code really uses.

    Every row of a basis is ``(atom, angular momentum, exponents, coefficients)``. Atom order is
    part of all digests. Coefficients agree between the codes to 1e-15, so ten digits are kept.
    """

    rows = {
        name: [
            [int(atom), int(momentum), *([f"{x:.10e}" for x in np.ravel(v)] for v in numbers)]
            for atom, momentum, *numbers in basis
        ]
        for name, basis in bases.items()
    }
    # Adding zero turns -0.0 into 0.0, which only one of the codes keeps.
    geometry = [elements, [[(x + 0.0).hex() for x in row] for row in positions_bohr.tolist()]]
    return {"geometry_sha256": _sha256(geometry)} | {
        f"{name}_sha256": _sha256(content) for name, content in rows.items()
    }


def _package_sha256() -> str:
    """Return a digest of the quantum chemistry code and its basis data."""

    import mlx_atomistic.qc

    folder = Path(mlx_atomistic.qc.__file__).parent
    files = [path for path in folder.rglob("*") if path.suffix in {".py", ".gz"}]
    return _sha256(
        {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    )


def _environment() -> dict[str, str]:
    import scipy

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": f"{platform.system()} {platform.machine()}",
    }


def mlx_values(record: dict[str, Any], *, solve: bool) -> dict[str, Any]:
    """Return the setup of this package, and RHF energies with ``solve``."""

    from mlx_atomistic import __version__
    from mlx_atomistic.qc.basis import load_basis
    from mlx_atomistic.qc.integrals import build_ri_integrals
    from mlx_atomistic.qc.molecule import MolecularSystem
    from mlx_atomistic.qc.rhf import RHFConfig, run_rhf

    symbols, positions = _geometry(record)
    system = MolecularSystem.from_positions(
        symbols, positions, charge=record["charge"], spin=record["spin"], unit="bohr"
    )
    basis = load_basis(system, METHOD["basis"])
    aux = load_basis(system, METHOD["aux_basis"])
    shells = {
        name: [(s.atom_index, s.angular_momentum, s.exponents, s.coefficients) for s in b.shells]
        for name, b in (("basis", basis), ("aux_basis", aux))
    }
    values: dict[str, Any] = {
        "version": __version__,
        "environment": _environment(),
        "package_sha256": _package_sha256(),
        "charge": system.charge,
        "spin": system.spin,
        "n_atoms": system.n_atoms,
        "n_electrons": system.n_electrons,
        "n_ao": basis.n_ao,
        "n_aux": aux.n_ao,
        "spherical": bool(basis.spherical and aux.spherical),
        **_setup_sha256(list(system.symbols), system.positions_bohr, **shells),
        "nuclear_repulsion": float(system.nuclear_repulsion_energy),
    }
    if solve:
        settings = SOLVER_SETTINGS["mlx_atomistic"]
        integrals = build_ri_integrals(system, basis, aux_basis=aux, **settings["integrals"])
        result = run_rhf(integrals, config=RHFConfig(**settings["rhf"]))
        values["converged"] = bool(result.converged)
        values["iterations"] = int(result.iterations)
        values["total_energy"] = float(result.total_energy)
        values["occupied_energies"] = result.orbital_energies[: result.n_occ].tolist()
    return values


def pyscf_values(record: dict[str, Any], *, solve: bool) -> dict[str, Any]:
    """Return the same values from PySCF. Runs only in the external reference environment.

    PySCF gets elements, positions, charge, spin and basis names. It gets no integral, orbital or
    energy of this package.
    """

    import pyscf
    from pyscf import df, gto, scf

    symbols, positions = _geometry(record)
    mol = gto.M(
        atom=list(zip(symbols, positions.tolist(), strict=True)),
        unit="Bohr",
        basis=METHOD["basis"],
        charge=record["charge"],
        spin=record["spin"],
        cart=False,
        verbose=0,
    )
    aux = df.addons.make_auxmol(mol, METHOD["aux_basis"])
    shells = {
        name: [
            (m.bas_atom(i), m.bas_angular(i), m.bas_exp(i), m._libcint_ctr_coeff(i))
            for i in range(m.nbas)
        ]
        for name, m in (("basis", mol), ("aux_basis", aux))
    }
    elements = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
    values: dict[str, Any] = {
        "version": pyscf.__version__,
        "environment": _environment(),
        "charge": int(mol.charge),
        "spin": int(mol.spin),
        "n_atoms": mol.natm,
        "n_electrons": int(mol.nelectron),
        "n_ao": int(mol.nao),
        "n_aux": int(aux.nao),
        "spherical": not (mol.cart or aux.cart),
        **_setup_sha256(elements, mol.atom_coords(unit="Bohr"), **shells),
        "nuclear_repulsion": float(mol.energy_nuc()),
    }
    if solve:
        mean_field = scf.RHF(mol).density_fit(auxbasis=METHOD["aux_basis"])
        for name, value in SOLVER_SETTINGS["pyscf"].items():
            setattr(mean_field, name, value)
        mean_field.chkfile = None  # The result goes through the pipe, so write no checkpoint.
        values["total_energy"] = float(mean_field.kernel())
        values["converged"] = bool(mean_field.converged)
        values["iterations"] = int(mean_field.cycles)
        n_occ = mol.nelectron // 2
        values["occupied_energies"] = np.sort(mean_field.mo_energy)[:n_occ].tolist()
    return values


def run_pyscf(record: dict[str, Any], *, solve: bool) -> dict[str, Any]:
    """Call `pyscf_values` through ``scripts/run_ref.py`` and exchange JSON over pipes."""

    command = [sys.executable, str(ROOT / "scripts" / "run_ref.py"), str(Path(__file__).resolve())]
    command += ["pyscf-worker", *(["--solve"] if solve else [])]
    done = subprocess.run(
        command, input=json.dumps(record), capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        msg = f"PySCF reference run failed:\n{done.stderr.strip()}"
        raise RuntimeError(msg)
    return json.loads(done.stdout)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require_values(values: dict[str, Any], name: str, *, solved: bool) -> None:
    """Require finite results of the right size, so that no comparison is skipped or broadcast."""

    if not _is_number(values.get("nuclear_repulsion")):
        msg = f"{name} has no finite nuclear repulsion"
        raise ValueError(msg)
    if not solved:
        return
    if values.get("converged") is not True:
        msg = f"the {name} RHF did not converge"
        raise ValueError(msg)
    if not _is_number(values.get("total_energy")):
        msg = f"{name} has no finite total energy"
        raise ValueError(msg)
    energies, n_occ = values.get("occupied_energies"), values["n_electrons"] // 2
    if (
        not isinstance(energies, list)
        or len(energies) != n_occ
        or not all(_is_number(energy) for energy in energies)
    ):
        msg = f"{name} needs {n_occ} finite occupied orbital energies"
        raise ValueError(msg)


def _require_matching_setup(
    record: dict[str, Any], ours: dict[str, Any], reference: dict[str, Any]
) -> None:
    expected = {**record["expected"], "charge": record["charge"], "spin": record["spin"]}
    for name, value in expected.items():
        here, there = ours.get(name), reference.get(name)
        if here != value or there != value:
            msg = f"{name}: expected {value}, got {here} here and {there} in PySCF"
            raise ValueError(msg)
    for name in ("geometry_sha256", "n_aux", "spherical", "basis_sha256", "aux_basis_sha256"):
        here, there = ours.get(name), reference.get(name)
        if here is None or here != there:
            msg = f"{name} differs: {here} here, {there} in PySCF"
            raise ValueError(msg)
    for name, values in (("mlx_atomistic", ours), ("PySCF", reference)):
        _require_values(values, name, solved=False)
    error = abs(ours["nuclear_repulsion"] - reference["nuclear_repulsion"])
    if not error <= TOLERANCES["nuclear_repulsion"]:
        msg = f"nuclear repulsion differs by {error:.3e} Ha"
        raise ValueError(msg)


def _differences(ours: dict[str, Any], reference: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return signed and absolute differences, of the worst orbital for a list of energies."""

    out = {}
    for name, tolerance in TOLERANCES.items():
        if name in ours:
            delta = np.atleast_1d(np.subtract(ours[name], reference[name]))
            signed = float(delta[np.argmax(np.abs(delta))])
            out[name] = {
                "signed": signed,
                "absolute": abs(signed),
                "tolerance": tolerance,
                "within_tolerance": abs(signed) <= tolerance,
            }
    return out


def _require_reusable_reference(evidence: dict[str, Any]) -> None:
    """Refuse evidence without intact PySCF energies for the current method and settings.

    The caller compares the stored PySCF setup with the current structure. Neither this package
    nor the labels of the structure record matter for PySCF energies.
    """

    if not isinstance(evidence, dict) or evidence.get("schema") != EVIDENCE_SCHEMA:
        msg = f"this is no evidence file with schema {EVIDENCE_SCHEMA}"
        raise ValueError(msg)
    if evidence.get("record_sha256") != _record_sha256(evidence):
        msg = "the checksum does not match the evidence, so it was edited"
        raise ValueError(msg)
    settings = evidence["solver_settings"]["pyscf"]
    if evidence["method"] != METHOD or settings != SOLVER_SETTINGS["pyscf"]:
        msg = "the PySCF energies are stale, the method or the PySCF settings changed"
        raise ValueError(msg)
    if evidence["solved"] is not True:
        msg = "the evidence has no energies, run compare with --solve"
        raise ValueError(msg)
    _require_values(evidence["pyscf"], "PySCF", solved=True)


def compare(
    record: dict[str, Any], *, solve: bool = False, reuse: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Compare both codes and return sealed evidence.

    The SCF runs only with ``solve`` and after the setup checks passed. ``reuse`` is earlier
    evidence whose PySCF values replace a new PySCF run.
    """

    validate_record(record)
    if reuse is not None:
        _require_reusable_reference(reuse)
    ours = mlx_values(record, solve=False)
    reference = run_pyscf(record, solve=False) if reuse is None else reuse["pyscf"]
    _require_matching_setup(record, ours, reference)
    if solve:
        # This package goes first, so that its failure cannot waste a finished PySCF run.
        ours = mlx_values(record, solve=True)
        _require_values(ours, "mlx_atomistic", solved=True)
        if reuse is None:
            reference = run_pyscf(record, solve=True)
            _require_values(reference, "PySCF", solved=True)
        _require_matching_setup(record, ours, reference)
    differences = _differences(ours, reference)
    return seal_record(
        {
            "schema": EVIDENCE_SCHEMA,
            "evidence": "project-derived",
            "structure": record,
            "method": METHOD,
            "solver_settings": SOLVER_SETTINGS,
            "tolerances": TOLERANCES,
            "units": {"energies": "hartree", "differences": "hartree, mlx_atomistic minus pyscf"},
            "solved": solve,
            "within_tolerance": all(d["within_tolerance"] for d in differences.values()),
            "differences": differences,
            # Checksum of the evidence whose comparison ran PySCF, also after repeated reuse.
            "pyscf_reused_from": reuse
            and (reuse["pyscf_reused_from"] or reuse["record_sha256"]),
            "mlx_atomistic": ours,
            "pyscf": reference,
        }
    )


def verify_evidence(evidence: dict[str, Any], record: dict[str, Any]) -> None:
    """Refuse evidence that was edited, belongs to other inputs, or is out of date.

    This runs no SCF. It checks the stored energies against each other, and the setup against
    this package. After a change of the quantum chemistry code only the PySCF energies are still
    valid, and ``compare`` can reuse them.
    """

    validate_record(record)
    _require_reusable_reference(evidence)
    if evidence["structure"] != record:
        msg = f"the evidence belongs to another structure, {evidence['structure']['source']}"
        raise ValueError(msg)
    if evidence["solver_settings"] != SOLVER_SETTINGS or evidence["tolerances"] != TOLERANCES:
        msg = "the evidence is stale, the solver settings or tolerances changed"
        raise ValueError(msg)
    stored = evidence["mlx_atomistic"]
    _require_matching_setup(record, stored, evidence["pyscf"])
    _require_values(stored, "mlx_atomistic", solved=True)
    differences = _differences(stored, evidence["pyscf"])
    within = all(d["within_tolerance"] for d in differences.values())
    if evidence["differences"] != differences or evidence["within_tolerance"] is not within:
        msg = "the stored differences do not follow from the stored energies"
        raise ValueError(msg)
    current = mlx_values(record, solve=False)
    _require_matching_setup(record, current, evidence["pyscf"])
    if stored["package_sha256"] != current["package_sha256"]:
        msg = (
            "the mlx_atomistic energies are stale, because the quantum chemistry code changed. "
            "Run compare --solve --reuse with this file"
        )
        raise ValueError(msg)


def _load_structure_record(path: Path) -> dict[str, Any]:
    """Read a structure record, or the one inside an evidence file."""

    content = json.loads(path.read_text(encoding="utf-8"))
    return content["structure"] if content.get("schema") == EVIDENCE_SCHEMA else content


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="build the structure record from 7PNN")
    prepare.add_argument("--deposited", type=Path, required=True, help="7PNN.pdb as deposited")
    prepare.add_argument("--clean", type=Path, required=True, help="7PNN_clean_anionic.pdb")
    prepare.add_argument("--output", type=Path, help="write the record here, default is stdout")
    check = commands.add_parser("compare", help="check the setup in both codes")
    structure_help = "structure record or evidence file, default is Q0"
    check.add_argument("--structure", type=Path, default=DEFAULT_RECORD, help=structure_help)
    check.add_argument("--solve", action="store_true", help="also run both SCF calculations")
    check.add_argument("--reuse", type=Path, help="take the PySCF values from this evidence")
    check.add_argument("--output", type=Path, help="write new evidence here, default is stdout")
    audit = commands.add_parser("verify", help="check an evidence file without running an SCF")
    audit.add_argument("evidence", type=Path)
    audit.add_argument("--structure", type=Path, default=DEFAULT_RECORD, help=structure_help)
    worker = commands.add_parser("pyscf-worker", help="internal, reads a record from stdin")
    worker.add_argument("--solve", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "prepare":
        text = format_record(prepare_record(args.deposited, args.clean))
        if args.output is None:
            sys.stdout.write(text)
        else:
            args.output.write_text(text, encoding="utf-8")
        return 0
    if args.command == "pyscf-worker":
        record = json.load(sys.stdin)
        validate_record(record)
        print(json.dumps(pyscf_values(record, solve=args.solve)))
        return 0
    if args.command == "compare":
        # Checked first, because a run can take long.
        if args.reuse is not None and not args.solve:
            parser.error("--reuse needs --solve")
        if args.output is not None and args.output.exists():
            parser.error(f"{args.output} exists, and evidence is never overwritten")
        if args.output is not None and not args.output.parent.is_dir():
            parser.error(f"{args.output.parent} is not a directory")
    try:
        record = _load_structure_record(args.structure)
        if args.command == "verify":
            evidence = json.loads(args.evidence.read_text(encoding="utf-8"))
            verify_evidence(evidence, record)
            text = json.dumps(evidence["differences"], indent=2) + "\n"
        else:
            reuse = args.reuse and json.loads(args.reuse.read_text(encoding="utf-8"))
            evidence = compare(record, solve=args.solve, reuse=reuse)
            text = json.dumps(evidence, indent=2) + "\n"
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.command == "verify" or args.output is None:
        sys.stdout.write(text)
    else:
        with args.output.open("x", encoding="utf-8") as file:
            file.write(text)
    # 1 means that the codes disagree, and 2 that the inputs or the evidence were refused.
    return 0 if evidence["within_tolerance"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
