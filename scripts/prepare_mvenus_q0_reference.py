#!/usr/bin/env python3
"""Prepare the mVenus Q0 chromophore from PDB 7PNN and compare RHF energies with PySCF.

Q0 is the chromophore residue CR2 A66 with one link hydrogen at each peptide cut. ``prepare``
writes a deterministic structure record. ``compare`` reads it and checks atom, electron and
basis counts and the nuclear repulsion in both codes. Only ``--solve`` runs the two SCF
calculations, in vacuum with density-fitted RHF/def2-SVP. PySCF runs in the external
reference environment through ``scripts/run_ref.py``.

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
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
# Largest accepted RHF differences in Hartree. Water and other small molecules agree within 1e-12
# in the total energy and 1e-7 in the orbital energies, which depend more on SCF convergence.
TOTAL_ENERGY_TOL = 1e-8
ORBITAL_ENERGY_TOL = 1e-6
Q0_COUNTS = {"n_atoms": 31, "n_electrons": 136, "n_ao": 326}
METHOD = {
    "reference": "rhf",
    "coulomb_exchange": "density_fitted",
    "basis": "def2-svp",
    "aux_basis": "def2-svp-jkfit",
    "spherical": True,
    "embedding": "none",
}


def _record_sha256(record: dict[str, Any]) -> str:
    body = {key: value for key, value in record.items() if key != "record_sha256"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def seal_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return the record with the checksum of its content."""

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


def mlx_values(record: dict[str, Any], *, solve: bool) -> dict[str, Any]:
    """Return counts and nuclear repulsion of this package, and RHF energies with ``solve``."""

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
    values: dict[str, Any] = {
        "n_atoms": system.n_atoms,
        "n_electrons": system.n_electrons,
        "n_ao": basis.n_ao,
        "n_aux": aux.n_ao,
        "spherical": bool(basis.spherical and aux.spherical),
        "nuclear_repulsion": float(system.nuclear_repulsion_energy),
    }
    if solve:
        integrals = build_ri_integrals(system, basis, aux_basis=aux, eri_backend="cpu")
        config = RHFConfig(energy_tol=1e-11, density_tol=1e-9, grad_tol=1e-8, backend="cpu")
        result = run_rhf(integrals, config=config)
        values["converged"] = bool(result.converged)
        values["total_energy"] = float(result.total_energy)
        values["occupied_energies"] = result.orbital_energies[: result.n_occ].tolist()
    return values


def pyscf_values(record: dict[str, Any], *, solve: bool) -> dict[str, Any]:
    """Return the same values from PySCF. Runs only in the external reference environment."""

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
    values: dict[str, Any] = {
        "pyscf_version": pyscf.__version__,
        "n_atoms": mol.natm,
        "n_electrons": int(mol.nelectron),
        "n_ao": int(mol.nao),
        "n_aux": int(aux.nao),
        "spherical": not (mol.cart or aux.cart),
        "nuclear_repulsion": float(mol.energy_nuc()),
    }
    if solve:
        mean_field = scf.RHF(mol).density_fit(auxbasis=METHOD["aux_basis"])
        mean_field.conv_tol = 1e-11
        mean_field.conv_tol_grad = 1e-7
        values["total_energy"] = float(mean_field.kernel())
        values["converged"] = bool(mean_field.converged)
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


def _require_matching_setup(
    record: dict[str, Any], ours: dict[str, Any], reference: dict[str, Any]
) -> None:
    for name, expected in record["expected"].items():
        if ours[name] != expected or reference[name] != expected:
            msg = f"{name}: expected {expected}, got {ours[name]} here and {reference[name]} there"
            raise ValueError(msg)
    for name in ("n_aux", "spherical"):
        if ours[name] != reference[name]:
            msg = f"{name} differs: {ours[name]} here, {reference[name]} in PySCF"
            raise ValueError(msg)
    error = abs(ours["nuclear_repulsion"] - reference["nuclear_repulsion"])
    if not error <= 1e-9:
        msg = f"nuclear repulsion differs by {error:.3e} Ha"
        raise ValueError(msg)


def compare(
    record: dict[str, Any], *, solve: bool = False, tol: float = TOTAL_ENERGY_TOL
) -> dict[str, Any]:
    """Compare both codes. The SCF runs only with ``solve`` and after the setup checks passed.

    ``tol`` is the largest accepted difference of the total energies in Hartree. Occupied orbital
    energies must agree within ``ORBITAL_ENERGY_TOL``.
    """

    validate_record(record)
    ours = mlx_values(record, solve=False)
    reference = run_pyscf(record, solve=False)
    _require_matching_setup(record, ours, reference)
    report: dict[str, Any] = {
        "record_sha256": record["record_sha256"],
        "solved": solve,
        "ri_tensor_bytes": 8 * ours["n_aux"] * ours["n_ao"] ** 2,
    }
    if solve:
        reference = run_pyscf(record, solve=True)
        ours = mlx_values(record, solve=True)
        for name, values in (("mlx_atomistic", ours), ("PySCF", reference)):
            if not values["converged"]:
                msg = f"the {name} RHF did not converge"
                raise RuntimeError(msg)
        occupied = np.subtract(ours["occupied_energies"], reference["occupied_energies"])
        report["total_energy_error"] = abs(ours["total_energy"] - reference["total_energy"])
        report["occupied_energy_error"] = float(np.max(np.abs(occupied)))
        report["within_tolerance"] = (
            report["total_energy_error"] <= tol
            and report["occupied_energy_error"] <= ORBITAL_ENERGY_TOL
        )
        report["tolerances"] = {"total_energy": tol, "occupied_energies": ORBITAL_ENERGY_TOL}
    return {**report, "mlx_atomistic": ours, "pyscf": reference}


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
    check.add_argument("--structure", type=Path, default=DEFAULT_RECORD)
    check.add_argument("--solve", action="store_true", help="also run both SCF calculations")
    check.add_argument("--tol", type=float, default=TOTAL_ENERGY_TOL, help="total energy, Hartree")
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
    record = json.loads(args.structure.read_text(encoding="utf-8"))
    report = compare(record, solve=args.solve, tol=args.tol)
    print(json.dumps(report, indent=2))
    return 0 if report.get("within_tolerance", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
