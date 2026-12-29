"""Pure-CPU tests for the native zero-OpenMM biomolecular builder and importer."""

from __future__ import annotations

import hashlib
import importlib.util
import itertools
import tracemalloc
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

from mlx_atomistic.artifacts import load_prepared_mlx_artifact, validate_mlx_compatibility
from mlx_atomistic.constraints import CompositeConstraints, SettleWaterConstraints
from mlx_atomistic.core import Atoms, use_cpu_device
from mlx_atomistic.prep.builder import (
    BUNDLED_FF_DATA_DIR,
    AtomRecord,
    Chain,
    MoleculeInput,
    Residue,
    Structure,
    XMLForceField,
    add_hydrogens,
    charmm_residue_to_xml,
    clean_structure,
    load_structure,
    prepare_molecule_from_file,
    prepare_molecule_from_smiles,
    prepare_pdb,
    read_molfile_record,
    solvate_and_ionize,
)
from mlx_atomistic.prep.builder._chemistry import dihedral_iupac_deg, nerf_place
from mlx_atomistic.prep.builder._structure import CrossLink
from mlx_atomistic.prep.io import save_prepared_system
from mlx_atomistic.prep.prepare import MissingPrepDependencyError
from mlx_atomistic.prep.runner import (
    build_mlx_simulation_bundle,
    configure_prepared_pme,
    run_mlx,
)
from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM, MolecularSystem
from mlx_atomistic.qc.torsion import rotate_to_dihedral

use_cpu_device()


def _build_ideal_peptide_structure(
    sequence: list[str],
    *,
    chain_id: str = "A",
    start_resid: int = 1,
) -> Structure:
    """Build an extended all-heavy-atom peptide with ideal geometry using NeRF."""

    residues: list[Residue] = []
    # Ideal extended beta-strand backbone angles (phi=-135, psi=135, omega=180).
    prev_n = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    prev_ca = np.array([1.458, 0.0, 0.0], dtype=np.float64)
    prev_c = nerf_place(
        np.array([-1.0, 1.0, 0.0]), prev_n, prev_ca, 1.525, 111.2, 180.0
    )

    for idx, resname in enumerate(sequence):
        if idx == 0:
            n_pos = prev_n
            ca_pos = prev_ca
            c_pos = prev_c
        else:
            n_pos = nerf_place(prev_n, prev_ca, prev_c, 1.335, 116.6, 135.0)
            ca_pos = nerf_place(prev_ca, prev_c, n_pos, 1.458, 121.7, 180.0)
            c_pos = nerf_place(prev_c, n_pos, ca_pos, 1.525, 111.2, -135.0)
        # Keep the carbonyl opposite the next N in the peptide plane.
        # At the free end there is no following N to define that plane.
        o_dihedral = 135.0 - 180.0 if idx + 1 < len(sequence) else 180.0
        o_pos = nerf_place(n_pos, ca_pos, c_pos, 1.231, 120.8, o_dihedral)

        atoms = [
            AtomRecord(name="N", element="N", position=n_pos),
            AtomRecord(name="CA", element="C", position=ca_pos),
            AtomRecord(name="C", element="C", position=c_pos),
            AtomRecord(name="O", element="O", position=o_pos),
        ]
        residues.append(
            Residue(
                name=resname,
                resid=start_resid + idx,
                chain_id=chain_id,
                atoms=atoms,
            )
        )
        prev_n, prev_ca, prev_c = n_pos, ca_pos, c_pos

    st = Structure(chains=[Chain(chain_id=chain_id, residues=residues)])
    # Rebuild all canonical sidechain heavy atoms and C-terminal OXT cleanly.
    cleaned = clean_structure(st, rebuild_missing_atoms=True, detect_disulfides=False)
    return cleaned.structure


def test_ideal_peptide_carbonyls_are_opposite_the_next_nitrogen() -> None:
    residues = _build_ideal_peptide_structure(["ALA"] * 5).residues()
    for current, following in zip(residues[:-1], residues[1:], strict=True):
        c = current.get_atom("C").position
        co = current.get_atom("O").position - c
        cn = following.get_atom("N").position - c
        angle = np.degrees(np.arccos(co @ cn / (np.linalg.norm(co) * np.linalg.norm(cn))))
        assert angle == pytest.approx(122.6)
        assert np.linalg.norm(co - cn) > 2.2


def test_bundled_ff_data_notices_and_hashes() -> None:
    notices_path = BUNDLED_FF_DATA_DIR / "FF_DATA_NOTICES.txt"
    assert notices_path.exists()
    notices = notices_path.read_text(encoding="utf-8")
    assert "\u2014" not in notices
    assert ";" not in notices

    for rel_path in (
        "amber14/protein.ff14SB.xml",
        "amber14/tip3p.xml",
        "tip3p_box_216.json",
    ):
        fp = BUNDLED_FF_DATA_DIR / rel_path
        assert fp.exists(), f"missing bundled file: {rel_path}"
        digest = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert digest in notices, f"digest mismatch in FF_DATA_NOTICES.txt for {rel_path}"


def test_pdb_and_mmcif_pure_python_parsing(tmp_path: Path) -> None:
    link_line = (
        f"{'LINK':6s}{'':6s}{' C  ':4s} {'ALA':3s} {'A':1s}{1:4d} "
        f"{'':15s}{' N  ':4s} {'GLY':3s} {'A':1s}{2:4d}   "
        f"{'1555':>6s} {'1555':>6s} {1.33:5.2f}"
    )
    pdb_text = "\n".join([
        "CRYST1   30.000   32.000   35.000  90.00  90.00  90.00 P 1           1",
        "SSBOND   1 CYS A    1    CYS A    3                          1555   1555  2.04",
        link_line,
        "MODEL        1",
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N",
        "ATOM      2  CA AALA A   1       1.458   0.000   0.000  0.70 10.00           C",
        "ATOM      3  CA BALA A   1       1.500   0.200   0.000  0.30 10.00           C",
        "ENDMDL",
        "MODEL        2",
        "ATOM      1  N   GLY A   1       5.000   0.000   0.000  1.00 10.00           N",
        "ENDMDL",
        "END",
    ]) + "\n"
    pdb_path = tmp_path / "models.pdb"
    pdb_path.write_text(pdb_text, encoding="utf-8")

    st0 = load_structure(pdb_path, model_index=0, use_gemmi=False)
    assert st0.atom_count == 3
    assert st0.box_lengths is not None
    assert np.allclose(st0.box_lengths, [30.0, 32.0, 35.0])
    assert len(st0.cross_links) == 2

    st1 = load_structure(pdb_path, model_index=1, use_gemmi=False)
    assert st1.atom_count == 1
    assert st1.chains[0].residues[0].name == "GLY"
    assert np.allclose(st1.atoms()[0].position, [5.0, 0.0, 0.0])

    with pytest.raises(IndexError):
        load_structure(pdb_path, model_index=5, use_gemmi=False)

    cif_text = "\n".join([
        "data_test",
        "_cell.length_a 25.0",
        "_cell.length_b 26.0",
        "_cell.length_c 27.0",
        "_cell.angle_alpha 90.0",
        "_cell.angle_beta 90.0",
        "_cell.angle_gamma 90.0",
        "loop_",
        "_struct_conn.conn_type_id",
        "_struct_conn.ptnr1_auth_asym_id",
        "_struct_conn.ptnr1_auth_seq_id",
        "_struct_conn.ptnr1_auth_atom_id",
        "_struct_conn.ptnr2_auth_asym_id",
        "_struct_conn.ptnr2_auth_seq_id",
        "_struct_conn.ptnr2_auth_atom_id",
        "disulf A 1 SG A 3 SG",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.auth_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.pdbx_PDB_model_num",
        "ATOM 1 N N . ALA A 1 ? 0.0 0.0 0.0 1.0 12.0 1",
        "ATOM 2 C CA . ALA A 1 ? 1.45 0.0 0.0 1.0 12.0 1",
        "ATOM 3 C CA . ALA A 1 ? 9.0 0.0 0.0 1.0 12.0 2",
    ]) + "\n"
    cif_path = tmp_path / "mini.cif"
    cif_path.write_text(cif_text, encoding="utf-8")

    cif_st = load_structure(cif_path, model_index=0, use_gemmi=False)
    assert cif_st.atom_count == 2
    assert cif_st.box_lengths is not None
    assert np.allclose(cif_st.box_lengths, [25.0, 26.0, 27.0])
    assert len(cif_st.cross_links) == 1
    assert cif_st.cross_links[0].kind == "disulfide"

    cif_m2 = load_structure(cif_path, model_index=1, use_gemmi=False)
    assert cif_m2.atom_count == 1
    assert np.allclose(cif_m2.atoms()[0].position, [9.0, 0.0, 0.0])


def test_clean_structure_altlocs_waters_disulfide_missing_atoms_and_caps() -> None:
    # Start from a 4-residue peptide ALA-GLU-CYS-GLY, remove GLU sidechain and OXT,
    # add altlocs, buried and bulk crystal waters, a crystal buffer GOL, and a second chain B.
    base = _build_ideal_peptide_structure(["ALA", "GLU", "CYS", "GLY"])
    chain_a = base.chains[0]

    # Add altloc B (lower occupancy) on ALA CA.
    ala_ca = chain_a.residues[0].get_atom("CA")
    assert ala_ca is not None
    ala_ca.altloc = "A"
    ala_ca.occupancy = 0.75
    chain_a.residues[0].atoms.append(
        AtomRecord(
            name="CA",
            element="C",
            position=ala_ca.position + np.array([0.2, 0.2, 0.0]),
            altloc="B",
            occupancy=0.25,
        )
    )

    # Strip sidechain atoms from GLU (keep only N, CA, C, O) and strip OXT from GLY.
    glu_res = chain_a.residues[1]
    glu_res.atoms = [a for a in glu_res.atoms if a.name in {"N", "CA", "C", "O"}]
    gly_res = chain_a.residues[3]
    gly_res.atoms = [a for a in gly_res.atoms if a.name != "OXT"]

    # Add buried water (3.0 A from ALA CA) and distant bulk water (15.0 A away).
    buried_w = Residue(
        name="HOH",
        resid=101,
        chain_id="A",
        is_hetatm=True,
        atoms=[
            AtomRecord(
                name="O",
                element="O",
                position=ala_ca.position + np.array([0.0, 3.0, 0.0]),
                is_hetatm=True,
            )
        ],
    )
    bulk_w = Residue(
        name="HOH",
        resid=102,
        chain_id="A",
        is_hetatm=True,
        atoms=[
            AtomRecord(
                name="O",
                element="O",
                position=ala_ca.position + np.array([0.0, 15.0, 0.0]),
                is_hetatm=True,
            )
        ],
    )
    gol = Residue(
        name="GOL",
        resid=201,
        chain_id="A",
        is_hetatm=True,
        atoms=[
            AtomRecord(
                name="C1",
                element="C",
                position=ala_ca.position + np.array([10.0, 0.0, 0.0]),
                is_hetatm=True,
            )
        ],
    )
    chain_a.residues.extend([buried_w, bulk_w, gol])

    # Add a disulfide partner CYS on chain B with SG 2.04 A from chain A CYS SG.
    cys_a_sg = chain_a.residues[2].get_atom("SG")
    assert cys_a_sg is not None
    chain_b_st = _build_ideal_peptide_structure(["CYS", "ALA"], chain_id="B", start_resid=10)
    cys_b = chain_b_st.chains[0].residues[0]
    cys_b_sg = cys_b.get_atom("SG")
    assert cys_b_sg is not None
    shift = (cys_a_sg.position + np.array([0.0, 0.0, 2.04])) - cys_b_sg.position
    for res in chain_b_st.chains[0].residues:
        for atom in res.atoms:
            atom.position = atom.position + shift
    base.chains.append(chain_b_st.chains[0])

    result = clean_structure(
        base,
        keep_water="buried",
        buried_water_cutoff=4.0,
        strip_heterogens={"GOL"},
        rebuild_missing_atoms=True,
        detect_disulfides=True,
        cap_termini=False,
    )
    assert result.removed_altlocs == 1
    assert result.kept_waters == 1
    assert result.removed_waters == 1
    assert "GOL" in result.removed_heterogens
    assert len(result.disulfides) == 1
    # Both CYS residues renamed to CYX.
    res_map = {r.key: r for r in result.structure.residues()}
    assert res_map[("A", 3, "")].name == "CYX"
    assert res_map[("B", 10, "")].name == "CYX"
    # GLU sidechain heavy atoms and GLY OXT audited and rebuilt.
    assert set(result.missing_atoms.missing_by_residue[("A", 2, "")]) == {
        "CB", "CG", "CD", "OE1", "OE2"
    }
    assert set(result.missing_atoms.rebuilt_by_residue[("A", 2, "")]) == {
        "CB", "CG", "CD", "OE1", "OE2"
    }
    assert ("A", 4, "") in result.missing_atoms.missing_oxt
    assert ("A", 4, "") in result.missing_atoms.rebuilt_oxt
    assert res_map[("A", 4, "")].get_atom("OXT") is not None

    # Test missing-loop detection and ACE/NME capping across a chain break.
    broken = _build_ideal_peptide_structure(["ALA", "GLY", "VAL", "LEU"])
    # Shift residues 3 and 4 by 8 A to create an internal chain break.
    for res in broken.chains[0].residues[2:]:
        res.resid += 5
        for atom in res.atoms:
            atom.position = atom.position + np.array([8.0, 0.0, 0.0])

    capped = clean_structure(broken, cap_termini=True, rebuild_missing_atoms=True)
    assert len(capped.missing_loops) == 1
    loop = capped.missing_loops[0]
    assert loop.before_resid == 2
    assert loop.after_resid == 8
    assert loop.c_n_distance > 5.0
    assert loop.missing_residue_count_estimate == 5

    res_names = [r.name for r in capped.structure.residues()]
    # Both segments get ACE at N-terminus and NME at C-terminus.
    assert res_names == ["ACE", "ALA", "GLY", "NME", "ACE", "VAL", "LEU", "NME"]
    # Verify capped structure can be protonated and parameterized by ff14SB!
    prot_capped = add_hydrogens(capped.structure, ph=7.4)
    ff = XMLForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml")
    prepared_capped = ff.create_prepared_system(prot_capped, constraints="hbonds")
    prepared_capped.validate()
    array_fields = (
        "positions",
        "velocities",
        "masses",
        "charges",
        "sigma",
        "epsilon",
        "symbols",
        "atom_names",
        "atom_types",
        "bonds",
        "bond_k",
        "bond_length",
        "angles",
        "angle_k",
        "angle_theta",
        "dihedrals",
        "dihedral_k",
        "dihedral_periodicity",
        "dihedral_phase",
        "impropers",
        "improper_k",
        "improper_periodicity",
        "improper_phase",
        "constraints",
        "constraint_distance",
        "nonbonded_exception_pairs",
        "nonbonded_exception_charge_product",
        "nonbonded_exception_sigma",
        "nonbonded_exception_epsilon",
    )
    validate_mlx_compatibility(
        prepared_capped.metadata.to_json_dict(),
        require_production=True,
        arrays={k: np.asarray(getattr(prepared_capped, k)) for k in array_fields},
    )


# Heavy atoms of three residues in the first model of PDB entry 1GB1, with CD of ILE named CD1.
_OBSERVED_RESIDUES = {
    "ILE": {
        "N": (1.219, -4.142, 1.941),
        "CA": (2.351, -5.066, 2.198),
        "C": (3.620, -4.487, 1.568),
        "O": (3.820, -4.572, 0.372),
        "CB": (2.044, -6.433, 1.589),
        "CG1": (0.893, -7.076, 2.368),
        "CG2": (3.288, -7.319, 1.691),
        "CD1": (0.199, -8.110, 1.481),
    },
    "THR": {
        "N": (-0.429, -3.891, -1.950),
        "CA": (0.953, -4.434, -1.924),
        "C": (1.851, -3.649, -2.875),
        "O": (1.457, -3.322, -3.971),
        "CB": (0.917, -5.899, -2.352),
        "OG1": (0.195, -6.561, -1.318),
        "CG2": (2.309, -6.523, -2.335),
    },
    "VAL": {
        "N": (-11.978, 5.402, 0.852),
        "CA": (-13.357, 5.212, 0.315),
        "C": (-13.311, 4.475, -1.028),
        "O": (-14.244, 3.788, -1.393),
        "CB": (-14.011, 6.579, 0.122),
        "CG1": (-12.975, 7.556, -0.439),
        "CG2": (-15.169, 6.449, -0.869),
    },
}


def _branch_volume(atoms: dict[str, np.ndarray], branches: tuple[str, str]) -> float:
    return float(np.linalg.det([atoms[name] - atoms["CB"] for name in ("CA", *branches)]))


@pytest.mark.parametrize(
    ("name", "branches"),
    [("ILE", ("CG1", "CG2")), ("THR", ("OG1", "CG2")), ("VAL", ("CG1", "CG2"))],
)
def test_rebuilt_branches_match_the_handedness_of_observed_residues(name, branches) -> None:
    observed = {key: np.array(value) for key, value in _OBSERVED_RESIDUES[name].items()}

    def complete(*removed: str) -> dict[str, np.ndarray]:
        atoms = [AtomRecord(k, k[0], v) for k, v in observed.items() if k not in removed]
        source = Structure(chains=[Chain("A", [Residue(name, 1, atoms=atoms)])])
        result = clean_structure(source)
        rebuilt = result.missing_atoms.rebuilt_by_residue.get(("A", 1, ""), [])
        assert set(rebuilt) == set(removed)
        found = {atom.name: atom.position for atom in result.structure.atoms()}
        for key in observed.keys() - set(removed):
            np.testing.assert_array_equal(found[key], observed[key])
        return found

    complete()
    expected_volume = _branch_volume(observed, branches)
    for removed in (branches[:1], branches[1:], tuple(observed.keys() - {"N", "CA", "C", "O"})):
        found = complete(*removed)
        # Each volume lies between 2.5 and 2.8 cubic angstrom, with the sign of the residue.
        assert _branch_volume(found, branches) == pytest.approx(expected_volume, abs=0.3)
        assert np.linalg.norm(found[branches[0]] - found[branches[1]]) > 2.3
        if len(removed) == 1:
            # The observed branch fixes the rotamer, so the other one returns to its site.
            assert np.linalg.norm(found[removed[0]] - observed[removed[0]]) < 0.25


def test_the_charmm_name_of_the_ile_methyl_reaches_the_force_field_as_one_atom(tmp_path) -> None:
    charmm_names = {"CD1": "CD", "HD11": "HD1", "HD12": "HD2", "HD13": "HD3"}
    peptide = _build_ideal_peptide_structure(["GLY", "ILE", "GLY"])
    ff = XMLForceField("amber14/protein.ff14SB.xml")
    for with_hydrogens in (False, True):
        source = add_hydrogens(peptide) if with_hydrogens else peptide
        path = tmp_path / f"charmm_{with_hydrogens}.pdb"
        renamed = source.copy()
        for atom in renamed.chains[0].residues[1].atoms:
            atom.name = charmm_names.get(atom.name, atom.name)
        renamed.write_pdb(path)
        loaded = load_structure(path, use_gemmi=False)
        assert [a.name for a in loaded.atoms()] == [a.name for a in source.atoms()]

        # A structure made in Python follows the same rule, and no atom is added or moved.
        for candidate in (loaded, renamed):
            result = clean_structure(candidate)
            assert result.missing_atoms.missing_by_residue == {}
            assert [a.name for a in result.structure.atoms()] == [a.name for a in source.atoms()]
            np.testing.assert_array_equal(result.structure.positions(), candidate.positions())

    typed = [
        ff.create_prepared_system(add_hydrogens(clean_structure(item).structure))
        for item in (peptide, renamed)
    ]
    np.testing.assert_array_equal(typed[0].charges, typed[1].charges)
    np.testing.assert_array_equal(typed[0].bonds, typed[1].bonds)

    # CHARMM templates call this atom CD. The bond graph still finds it.
    ile = next(r for r in add_hydrogens(renamed).residues() if r.name == "ILE")
    single = Structure(chains=[Chain("A", [ile])])
    bonds = single.infer_bonds()
    external = [int(atom.name in {"N", "C"}) for atom in ile.atoms]
    template, _ = ff.match_residue(ile, bonds, external)
    charmm = replace(
        template,
        atoms=[replace(a, name=charmm_names.get(a.name, a.name)) for a in template.atoms],
    )
    charmm.rebuild_index()
    ff.residues[template.name] = charmm
    ff._template_buckets = None
    matched, mapping = ff.match_residue(ile, bonds, external)
    names = {a.name: matched.atoms[j].name for a, j in zip(ile.atoms, mapping, strict=True)}
    assert names["CD1"] == "CD" and names["CG1"] == "CG1" and names["CG2"] == "CG2"


def test_one_atom_under_two_names_is_refused_unless_alternates_separate_it() -> None:
    def isoleucine(altlocs: tuple[str, str]) -> Structure:
        atoms = [
            AtomRecord(name, name[0], np.array(xyz), altloc=altlocs[0] if name == "CD1" else "")
            for name, xyz in _OBSERVED_RESIDUES["ILE"].items()
        ]
        shifted = np.array(_OBSERVED_RESIDUES["ILE"]["CD1"]) + [0.3, 0.0, 0.0]
        atoms.append(AtomRecord("CD", "C", shifted, altloc=altlocs[1], occupancy=0.4))
        return Structure(chains=[Chain("A", [Residue("ILE", 1, atoms=atoms)])])

    with pytest.raises(ValueError, match="two positions for atom CD1 at one alternate location"):
        clean_structure(isoleucine(("", "")))
    result = clean_structure(isoleucine(("A", "B")))
    kept = result.structure.atoms()
    assert [a.name for a in kept].count("CD1") == 1 and result.removed_altlocs == 1
    np.testing.assert_array_equal(
        next(a.position for a in kept if a.name == "CD1"), _OBSERVED_RESIDUES["ILE"]["CD1"]
    )


def _solvent_file(path: Path, records: list[tuple[str, str, str, float]]) -> Path:
    """Write (residue, atom, altloc, x) records that all carry one overflowed number."""

    if path.suffix == ".cif":
        columns = ["auth_atom_id", "type_symbol", "label_alt_id", "auth_comp_id"]
        columns += ["label_asym_id", "label_seq_id", "Cartn_x", "Cartn_y", "Cartn_z"]
        lines = ["data_solvent", "loop_", *(f"_atom_site.{column}" for column in columns)]
        lines += [
            f"{atom} {atom[:2] if res == 'NA' else atom[0]} {alt or '.'} {res} W . {x} 0.0 0.0"
            for res, atom, alt, x in records
        ]
    else:
        lines = [
            f"HETATM{i:5d}  {atom:<3s}{alt or ' '}{res:>3s} W****    {x:8.3f}{0.0:8.3f}{0.0:8.3f}"
            f"  1.00  0.00          {atom if res == 'NA' else atom[0]:>2s}"
            for i, (res, atom, alt, x) in enumerate(records, start=1)
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


_WATER_AT = {"O": 0.0, "H1": 0.957, "H2": -0.24}


def _waters(*atoms: str) -> list[tuple[str, str, str, float]]:
    """Turn labels such as ``H1:2`` or ``O:1:B`` into atoms of numbered waters 5 angstrom apart."""

    records = []
    for label in atoms:
        name, number, *altloc = label.split(":")
        records.append(("HOH", name, "".join(altloc), 5.0 * int(number) + _WATER_AT[name]))
    return records


@pytest.mark.parametrize("suffix", [".pdb", ".cif"])
@pytest.mark.parametrize(
    ("atoms", "expected"),
    [
        (["O:1", "O:2", "O:3"], [5.0, 10.0, 15.0]),
        (["O:1", "H1:1", "H2:1", "O:2", "H1:2", "H2:2"], [5.0, 10.0]),
        # The hydrogens can come first, and one molecule can lack a hydrogen.
        (["H1:1", "H2:1", "O:1", "H1:2", "O:2"], [5.0, 10.0]),
        # Alternate locations belong to one water, also when the number repeats.
        (["O:1:A", "O:2:B"], [5.0]),
        (["O:1:A", "O:2:B", "O:3:A", "O:4:B"], [5.0, 15.0]),
    ],
)
def test_waters_with_one_number_stay_separate_molecules(tmp_path, suffix, atoms, expected) -> None:
    path = _solvent_file(tmp_path / f"w{suffix}", _waters(*atoms))
    loaded = load_structure(path, use_gemmi=False)
    assert loaded.atom_count == len(atoms)
    result = clean_structure(loaded, keep_water="all")
    kept = result.structure.residues()
    assert [float(res.get_atom("O").position[0]) for res in kept] == expected
    assert result.kept_waters == len(expected)
    assert clean_structure(loaded).removed_waters == len(expected)
    # Every water receives its own two hydrogens, from the cleaned or the loaded structure.
    assert add_hydrogens(result.structure).atom_count == 3 * len(expected)


@pytest.mark.parametrize("suffix", [".pdb", ".cif"])
def test_ions_with_one_number_stay_separate(tmp_path, suffix) -> None:
    ions = [("NA", "NA", "", 5.0 * i) for i in range(3)]
    loaded = load_structure(_solvent_file(tmp_path / f"ions{suffix}", ions), use_gemmi=False)
    kept = clean_structure(loaded).structure
    np.testing.assert_array_equal(kept.positions()[:, 0], [0.0, 5.0, 10.0])
    assert {atom.element for atom in kept.atoms()} == {"Na"}


@pytest.mark.parametrize(
    ("atoms", "message"),
    [
        # Atoms sorted by name do not say which hydrogens belong to which oxygen.
        (["O:1", "O:2", "H1:1", "H1:2", "H2:1", "H2:2"], "belongs to another water"),
        (["O:1", "H1:1", "H2:1", "H1:2", "H2:2"], "exactly one oxygen|another water"),
        (["H1:1", "H2:1"], "exactly one oxygen"),
        (["O:1", "H1:2", "H2:2", "O:2", "H1:1", "H2:1"], "belongs to another water"),
        (["O:1", "O:2:A", "O:3:B"], "exactly one oxygen at each alternate"),
        (["O:1:A", "O:2:A", "O:1:B", "O:2:B"], "other alternate locations"),
    ],
)
def test_waters_that_cannot_be_told_apart_are_refused_only_when_kept(
    tmp_path, atoms, message
) -> None:
    loaded = load_structure(_solvent_file(tmp_path / "w.pdb", _waters(*atoms)), use_gemmi=False)
    with pytest.raises(ValueError, match=message):
        clean_structure(loaded, keep_water="all")
    assert clean_structure(loaded, keep_water="none").structure.atom_count == 0


def test_a_repeated_atom_record_is_still_one_atom() -> None:
    oxygen = AtomRecord("O", "O", np.zeros(3))
    water = Residue("HOH", 1, atoms=[oxygen, AtomRecord("O", "O", np.zeros(3))])
    result = clean_structure(Structure(chains=[Chain("A", [water])]), keep_water="all")
    assert result.structure.atom_count == 1 and result.removed_altlocs == 1


# Residues 38 and 39 in the first model of PDB entry 1GB1, joined by a peptide bond.
_OBSERVED_PEPTIDE = {
    "GLY": {
        "N": (10.778, 5.401, 1.903),
        "CA": (11.677, 5.286, 0.718),
        "C": (11.343, 4.029, -0.088),
        "O": (12.215, 3.240, -0.398),
    },
    "VAL": {
        "N": (10.082, 3.872, -0.408),
        "CA": (9.654, 2.674, -1.200),
        "C": (8.848, 3.117, -2.426),
        "O": (7.652, 3.318, -2.344),
        "CB": (8.785, 1.778, -0.316),
        "CG1": (8.551, 0.443, -1.028),
        "CG2": (9.510, 1.523, 1.007),
    },
}


@pytest.mark.parametrize("case", ["peptide", "link", "observed", "gap", "side-chain link", "end"])
def test_a_missing_carbonyl_oxygen_follows_only_a_bonded_neighbor(case) -> None:
    def residue(name: str, number: int, *without: str) -> Residue:
        coordinates = _OBSERVED_PEPTIDE[name].items()
        atoms = [AtomRecord(k, k[0], np.array(v)) for k, v in coordinates if k not in without]
        return Residue(name, number, atoms=atoms)

    first = residue("GLY", 1, *(() if case == "observed" else ("O",)))
    second = residue("VAL", 2)
    links = []
    if case == "link":
        # A modified residue can accept the bond at an atom with another name.
        second.name = "CR2"
        second.atoms[0].name = "N1"
        links = [CrossLink(("A", 1, "", "C"), ("A", 2, "", "N1"))]
    elif case in ("gap", "side-chain link"):
        for atom in second.atoms:
            atom.position = atom.position + [0.0, 9.0, 0.0]
        if case == "side-chain link":
            links = [CrossLink(("A", 1, "", "CA"), ("A", 2, "", "CB"))]
    residues = [first] if case == "end" else [first, second]
    result = clean_structure(Structure(chains=[Chain("A", residues)], cross_links=links))
    atoms = result.structure.chains[0].residues[0].atom_map()
    placed, expected = atoms["O"].position, np.array(_OBSERVED_PEPTIDE["GLY"]["O"])
    if case == "observed":
        np.testing.assert_array_equal(placed, expected)
        assert result.missing_atoms.missing_by_residue.get(("A", 1, "")) is None
    elif case in ("peptide", "link"):
        assert np.linalg.norm(placed - expected) < 0.1
        assert np.linalg.norm(placed - second.atoms[0].position) > 2.1
    else:
        # Without a bonded neighbor the rotation about CA-C is free, and N sets it.
        backbone = (atoms[name].position for name in ("N", "CA", "C", "O"))
        assert abs(dihedral_iupac_deg(*backbone)) == pytest.approx(180.0, abs=1e-6)
    assert ("OXT" in atoms) == (case in ("gap", "end"))


def test_a_missing_terminal_oxygen_mirrors_the_observed_one() -> None:
    complete = clean_structure(
        Structure(chains=[Chain("A", [_build_ideal_peptide_structure(["GLY"]).residues()[0]])])
    ).structure
    rebuilt = complete.copy()
    residue = rebuilt.chains[0].residues[0]
    residue.atoms = [atom for atom in residue.atoms if atom.name != "O"]
    # Turn the observed oxygen out of the default plane.
    carbon, alpha = residue.get_atom("C").position, residue.get_atom("CA").position
    axis = (carbon - alpha) / np.linalg.norm(carbon - alpha)
    oxygen = residue.get_atom("OXT")
    oxygen.position = carbon + Rotation.from_rotvec(0.9 * axis).apply(oxygen.position - carbon)
    atoms = clean_structure(rebuilt).structure.residues()[0].atom_map()
    np.testing.assert_array_equal(atoms["OXT"].position, oxygen.position)
    center = 0.5 * (atoms["O"].position + atoms["OXT"].position) - carbon
    np.testing.assert_allclose(np.cross(center, axis), 0.0, atol=1e-12)
    assert np.linalg.norm(atoms["O"].position - atoms["OXT"].position) > 2.0


_ALTERNATE_SITE = [
    # name, altloc, residue name, x coordinate
    ("N", "A", "SER", 0.00),
    ("N", "B", "ALA", 0.10),
    ("CA", "A", "SER", 1.40),
    ("CA", "B", "ALA", 1.50),
    ("CB", "A", "SER", 2.80),
    ("CB", "B", "ALA", 2.90),
    ("OG", "A", "SER", 4.20),
]


def _write_alternate_site(path: Path, layout: str, serine_occupancy: float) -> None:
    """Write residue 10 as SER or ALA and residue 10A as an unambiguous GLY."""

    records = [
        (name, alt, res, 10, "", x, serine_occupancy if res == "SER" else 1.0 - serine_occupancy)
        for name, alt, res, x in _ALTERNATE_SITE
    ]
    if layout == "blocks":
        records.sort(key=lambda record: record[1])
    records.append(("CA", "", "GLY", 10, "A", 9.0, 1.0))
    if layout == "mmcif":
        columns = ["id", "type_symbol", "auth_atom_id", "label_alt_id", "auth_comp_id"]
        columns += ["auth_asym_id", "auth_seq_id", "pdbx_PDB_ins_code"]
        columns += ["Cartn_x", "Cartn_y", "Cartn_z", "occupancy"]
        lines = ["data_site", "loop_", *(f"_atom_site.{column}" for column in columns)]
        lines += [
            f"{i} {n[0]} {n} {alt or '.'} {res} A {number} {code or '?'} {x} 0.0 0.0 {occupancy}"
            for i, (n, alt, res, number, code, x, occupancy) in enumerate(records, start=1)
        ]
    else:
        lines = [
            f"ATOM  {i:5d}  {n:<3s}{alt or ' '}{res} A{number:4d}{code or ' '}   "
            f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}{occupancy:6.2f}{0.0:6.2f}          {n[0]:>2s}"
            for i, (n, alt, res, number, code, x, occupancy) in enumerate(records, start=1)
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize("layout", ["blocks", "interleaved", "mmcif"])
@pytest.mark.parametrize(("serine_occupancy", "kept"), [(0.6, "SER"), (0.4, "ALA")])
def test_alternates_with_two_residue_names_leave_one_coherent_residue(
    tmp_path: Path, layout, serine_occupancy, kept
) -> None:
    path = tmp_path / ("site.cif" if layout == "mmcif" else "site.pdb")
    _write_alternate_site(path, layout, serine_occupancy)
    loaded = load_structure(path, use_gemmi=False)
    assert loaded.atom_count == len(_ALTERNATE_SITE) + 1

    result = clean_structure(loaded, rebuild_missing_atoms=False)
    site, inserted = result.structure.residues()
    assert (site.key, site.name) == (("A", 10, ""), kept)
    assert (inserted.key, inserted.name) == (("A", 10, "A"), "GLY")
    assert {atom.name: float(atom.position[0]) for atom in site.atoms} == {
        name: x for name, _, residue, x in _ALTERNATE_SITE if residue == kept
    }
    assert result.removed_altlocs == len(_ALTERNATE_SITE) - len(site.atoms)


def test_only_exclusive_alternates_share_one_site() -> None:
    def residue(name: str, atom: str, altloc: str, occupancy: float, resid: int = 1) -> Residue:
        record = AtomRecord(atom, atom[0], np.zeros(3), altloc=altloc, occupancy=occupancy)
        return Residue(name, resid, atoms=[record])

    # A disulfide of the removed cysteine must not rename the serine that stays.
    partner = residue("CYS", "SG", "", 1.0, resid=9)
    partner.atoms[0].position = np.array([20.0, 0.0, 0.0])
    site = [residue("CYS", "SG", "A", 0.3), residue("SER", "OG", "B", 0.7), partner]
    bond = CrossLink(("A", 1, "", "SG"), ("A", 9, "", "SG"), kind="disulfide")
    result = clean_structure(
        Structure(chains=[Chain("A", site)], cross_links=[bond]), rebuild_missing_atoms=False
    )
    assert [r.name for r in result.structure.residues()] == ["SER", "CYS"]
    assert result.disulfides == [] and result.covalent_links == []

    # Residues with one number but no exclusive alternates are different molecules.
    for altlocs in (("", ""), ("A", ""), ("A", "A")):
        pair = [residue("SER", "OG", altlocs[0], 0.5), residue("ALA", "CB", altlocs[1], 0.5)]
        kept = clean_structure(Structure(chains=[Chain("A", pair)]), rebuild_missing_atoms=False)
        assert [r.name for r in kept.structure.residues()] == ["SER", "ALA"]


def test_protonation_variants_and_his_tautomer_selection() -> None:
    st = _build_ideal_peptide_structure(["ALA", "GLU", "HIS", "LYS", "ASP", "GLY"])

    # Explicit override GLU 2 -> GLH and ASP 5 -> ASH.
    prot_override = add_hydrogens(
        st,
        ph=7.4,
        residue_variants={("A", 2): "GLH", ("A", 5, ""): "ASH"},
    )
    rmap = {r.resid: r for r in prot_override.residues()}
    assert rmap[2].name == "GLH"
    assert rmap[2].get_atom("HE2") is not None
    assert rmap[5].name == "ASH"
    assert rmap[5].get_atom("HD2") is not None
    assert rmap[4].name == "LYS"
    assert {"HZ1", "HZ2", "HZ3"}.issubset(rmap[4].atom_map())
    assert {"H1", "H2", "H3"}.issubset(rmap[1].atom_map())

    # Low pH automatically protonates GLU -> GLH, ASP -> ASH, HIS -> HIP.
    prot_acid = add_hydrogens(st, ph=2.5)
    acid_map = {r.resid: r for r in prot_acid.residues()}
    assert acid_map[2].name == "GLH"
    assert acid_map[3].name == "HIP"
    assert acid_map[3].get_atom("HD1") is not None
    assert acid_map[3].get_atom("HE2") is not None
    assert acid_map[5].name == "ASH"

    # High pH deprotonates LYS -> LYN.
    prot_base = add_hydrogens(st, ph=11.5)
    base_map = {r.resid: r for r in prot_base.residues()}
    assert base_map[4].name == "LYN"
    assert base_map[4].get_atom("HZ1") is None
    assert {"HZ2", "HZ3"}.issubset(base_map[4].atom_map())

    # Local H-bond network HIS tautomer picker: place an acceptor oxygen facing ND1 vs NE2.
    his_only = _build_ideal_peptide_structure(["ALA", "HIS", "GLY"])
    his_res = his_only.chains[0].residues[1]
    amap = his_res.atom_map()
    nd1 = amap["ND1"].position
    ne2 = amap["NE2"].position
    cg = amap["CG"].position
    ce1 = amap["CE1"].position
    cd2 = amap["CD2"].position

    dir_nd1 = -((cg - nd1) / np.linalg.norm(cg - nd1) + (ce1 - nd1) / np.linalg.norm(ce1 - nd1))
    dir_nd1 /= np.linalg.norm(dir_nd1)
    dir_ne2 = -((ce1 - ne2) / np.linalg.norm(ce1 - ne2) + (cd2 - ne2) / np.linalg.norm(cd2 - ne2))
    dir_ne2 /= np.linalg.norm(dir_ne2)

    st_hid = his_only.copy()
    st_hid.chains.append(
        Chain(
            chain_id="W",
            residues=[
                Residue(
                    name="HOH",
                    resid=1,
                    chain_id="W",
                    is_hetatm=True,
                    atoms=[
                        AtomRecord(
                            name="O",
                            element="O",
                            position=nd1 + 2.85 * dir_nd1,
                            is_hetatm=True,
                        )
                    ],
                )
            ],
        )
    )
    out_hid = add_hydrogens(st_hid, ph=7.4)
    assert out_hid.chains[0].residues[1].name == "HID"

    st_hie = his_only.copy()
    st_hie.chains.append(
        Chain(
            chain_id="W",
            residues=[
                Residue(
                    name="HOH",
                    resid=1,
                    chain_id="W",
                    is_hetatm=True,
                    atoms=[
                        AtomRecord(
                            name="O",
                            element="O",
                            position=ne2 + 2.85 * dir_ne2,
                            is_hetatm=True,
                        )
                    ],
                )
            ],
        )
    )
    out_hie = add_hydrogens(st_hie, ph=7.4)
    assert out_hie.chains[0].residues[1].name == "HIE"


def test_ff14sb_amide_impropers_prefer_specific_atom_types(tmp_path: Path) -> None:
    """Reach the CX amide rule past a wildcard and a nonmatching CT rule."""

    path = tmp_path / "amide.pdb"
    _build_ideal_peptide_structure(["ALA", "GLY", "ALA", "GLY"]).write_pdb(path)
    prepared = prepare_pdb(path, solvate=False)
    amides = [
        (tuple(prepared.atom_types[row]), float(k))
        for row, k in zip(prepared.impropers, prepared.improper_k, strict=True)
        if tuple(prepared.atom_names[row]) == ("C", "CA", "N", "H")
    ]
    assert len(amides) == 3
    assert {types[1] for types, _ in amides} == {"protein-CX"}
    for _, k in amides:
        assert k == pytest.approx(4.6024)


def test_native_ff14sb_solvated_pme_and_cpu_md(tmp_path: Path) -> None:
    # Charged peptide ALA-GLU-LYS-ASP-GLY (net charge -1 at pH 7.4 -> 1 NA counterion + NaCl).
    peptide = _build_ideal_peptide_structure(["ALA", "GLU", "LYS", "ASP", "GLY"])
    pdb_path = tmp_path / "peptide.pdb"
    peptide.write_pdb(pdb_path)

    prepared = prepare_pdb(
        pdb_path,
        ph=7.4,
        solvate=True,
        padding=9.0,
        ionic_strength_m=0.15,
        neutralize=True,
        nonbonded_cutoff=8.0,
        pme_order=5,
        constraints="hbonds",
        hmr=False,
        relax_steps=5,
        seed=7,
    )

    assert prepared.atom_count > 500
    solvation = prepared.metadata.source["solvation"]
    assert solvation["seed"] == 7
    assert len(solvation["ion_placements"]) == np.count_nonzero(prepared.ion_mask)
    assert np.any(prepared.water_mask)
    assert np.any(prepared.ion_mask)
    assert abs(float(np.sum(prepared.charges))) < 1e-4
    assert prepared.cell_lengths.shape == (3,)
    assert prepared.pme_mesh_shape.shape == (3,)
    assert int(prepared.pme_assignment_order[0]) == 5

    # Save and reload through strict production compatibility validator.
    art_dir = tmp_path / "prepared_artifact"
    save_prepared_system(prepared, art_dir, write_pdb=True)
    artifact = load_prepared_mlx_artifact(art_dir, require_production=True)
    assert artifact.metadata["compatibility_report"]["production_force_field"] is True

    # Confirm configure_prepared_pme stays compatible on native-built artifacts.
    re_pme = configure_prepared_pme(prepared, cutoff=8.0, interpolation_order=4)
    assert int(re_pme.pme_assignment_order[0]) == 4

    # Confirm SETTLE water constraints activate cleanly.
    bundle = build_mlx_simulation_bundle(prepared, require_production=True)
    assert isinstance(bundle.constraints, (CompositeConstraints, SettleWaterConstraints))

    # Run short CPU MD via run_mlx and confirm finite energies and coordinates.
    md_res = run_mlx(
        prepared,
        steps=4,
        sample_interval=2,
        dt=0.002,
        temperature=300.0,
        restraint_k=0.0,
        require_production=True,
        minimize_steps=0,
        equilibration_steps=0,
    )
    final_pos = np.asarray(md_res.final_state.positions)
    assert final_pos.shape == (prepared.atom_count, 3)
    assert np.all(np.isfinite(final_pos))


def test_native_hmr_and_non_neutral_pme_policy(tmp_path: Path) -> None:
    peptide = _build_ideal_peptide_structure(["ALA", "LYS", "GLY"])
    pdb_path = tmp_path / "basic.pdb"
    peptide.write_pdb(pdb_path)

    # HMR enabled on solvated neutralized system passes strict production validation.
    hmr_sys = prepare_pdb(
        pdb_path,
        ph=7.4,
        solvate=True,
        padding=9.0,
        ionic_strength_m=0.0,
        neutralize=True,
        nonbonded_cutoff=8.0,
        constraints="hbonds",
        hmr=True,
        hmr_hydrogen_mass=3.024,
        seed=11,
    )
    assert np.isclose(
        float(np.sum(hmr_sys.masses, dtype=np.float64)),
        float(np.sum(hmr_sys.hmr_original_masses, dtype=np.float64)),
        atol=1e-5,
    )
    solute_h = (np.char.upper(hmr_sys.symbols) == "H") & (~hmr_sys.water_mask)
    assert np.allclose(hmr_sys.masses[solute_h], 3.024, atol=1e-4)
    art_dir = tmp_path / "hmr_art"
    save_prepared_system(hmr_sys, art_dir)
    load_prepared_mlx_artifact(art_dir, require_production=True)

    # Non-neutral periodic PME fails closed under reject_non_neutral.
    with pytest.raises(ValueError, match="non-neutral"):
        prepare_pdb(
            pdb_path,
            ph=7.4,
            solvate=True,
            padding=9.0,
            ionic_strength_m=0.0,
            neutralize=False,
            nonbonded_cutoff=8.0,
            background_policy="reject_non_neutral",
        )

    # Uniform neutralizing plasma explicitly accepts non-neutral periodic PME.
    plasma_sys = prepare_pdb(
        pdb_path,
        ph=7.4,
        solvate=True,
        padding=9.0,
        ionic_strength_m=0.0,
        neutralize=False,
        nonbonded_cutoff=8.0,
        background_policy="uniform_neutralizing_plasma",
    )
    assert str(plasma_sys.pme_background_policy[0]) == "uniform_neutralizing_plasma"
    plasma_dir = tmp_path / "plasma_art"
    save_prepared_system(plasma_sys, plasma_dir)
    load_prepared_mlx_artifact(plasma_dir, require_production=True)


def test_disulfide_peptide_parameterization_with_ff14sb() -> None:
    st_a = _build_ideal_peptide_structure(["ALA", "CYS", "GLY"], chain_id="A", start_resid=1)
    st_b = _build_ideal_peptide_structure(["ALA", "CYS", "GLY"], chain_id="B", start_resid=1)
    sg_a = st_a.chains[0].residues[1].get_atom("SG")
    sg_b = st_b.chains[0].residues[1].get_atom("SG")
    assert sg_a is not None and sg_b is not None
    shift = (sg_a.position + np.array([0.0, 0.0, 2.04])) - sg_b.position
    for res in st_b.chains[0].residues:
        for atom in res.atoms:
            atom.position = atom.position + shift
    st_a.chains.append(st_b.chains[0])

    cleaned = clean_structure(st_a, detect_disulfides=True)
    assert len(cleaned.disulfides) == 1
    prot = add_hydrogens(cleaned.structure, ph=7.4)
    ff = XMLForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml")
    prepared = ff.create_prepared_system(prot, constraints="hbonds")
    # Disulfide links both chains into a single covalent molecule!
    assert int(np.max(prepared.molecule_ids)) == 0
    bundle = build_mlx_simulation_bundle(prepared, require_production=True)
    total_e = sum(
        float(term.energy_forces(bundle.system.positions, cell=None)[0])
        for term in bundle.force_terms
    )
    assert np.isfinite(total_e)


def test_xml_ff_charmm_terms_ub_harmonic_improper_cmap_nbfix_and_patch(tmp_path: Path) -> None:
    # Build a synthetic XML force field exercising Patches, AmoebaUreyBradleyForce,
    # CustomTorsionForce (harmonic improper), CMAPTorsionForce, and LennardJonesForce (NBFIX).
    grid_vals = " ".join("0.5" for _ in range(16))
    xml_text = f"""<?xml version='1.0' encoding='utf-8'?>
<ForceField>
  <AtomTypes>
    <Type name="T_C" class="CC" element="C" mass="12.011"/>
    <Type name="T_N" class="NN" element="N" mass="14.007"/>
    <Type name="T_O" class="OO" element="O" mass="15.999"/>
    <Type name="T_H" class="HH" element="H" mass="1.008"/>
  </AtomTypes>
  <Residues>
    <Residue name="SYN">
      <Atom name="C1" type="T_C" charge="0.1"/>
      <Atom name="N1" type="T_N" charge="-0.3"/>
      <Atom name="C2" type="T_C" charge="0.2"/>
      <Atom name="O1" type="T_O" charge="-0.2"/>
      <Atom name="C3" type="T_C" charge="0.0"/>
      <Atom name="H1" type="T_H" charge="0.2"/>
      <Bond atomName1="C1" atomName2="N1"/>
      <Bond atomName1="N1" atomName2="C2"/>
      <Bond atomName1="C2" atomName2="O1"/>
      <Bond atomName1="C2" atomName2="C3"/>
      <Bond atomName1="N1" atomName2="H1"/>
      <AllowPatch name="ADD_H2"/>
    </Residue>
  </Residues>
  <Patches>
    <Patch name="ADD_H2" residues="1">
      <AddAtom name="H2" type="T_H" charge="0.0"/>
      <AddBond atomName1="C3" atomName2="H2"/>
    </Patch>
  </Patches>
  <HarmonicBondForce>
    <Bond class1="CC" class2="NN" length="0.145" k="250000.0"/>
    <Bond class1="CC" class2="OO" length="0.123" k="450000.0"/>
    <Bond class1="CC" class2="CC" length="0.152" k="220000.0"/>
    <Bond class1="NN" class2="HH" length="0.101" k="360000.0"/>
    <Bond class1="CC" class2="HH" length="0.109" k="280000.0"/>
  </HarmonicBondForce>
  <HarmonicAngleForce>
    <Angle class1="CC" class2="NN" class3="CC" angle="2.0944" k="400.0"/>
    <Angle class1="CC" class2="NN" class3="HH" angle="2.0944" k="300.0"/>
    <Angle class1="NN" class2="CC" class3="OO" angle="2.0944" k="500.0"/>
    <Angle class1="NN" class2="CC" class3="CC" angle="2.0944" k="450.0"/>
    <Angle class1="OO" class2="CC" class3="CC" angle="2.0944" k="500.0"/>
    <Angle class1="CC" class2="CC" class3="HH" angle="1.9111" k="300.0"/>
  </HarmonicAngleForce>
  <AmoebaUreyBradleyForce>
    <UreyBradley class1="CC" class2="NN" class3="CC" d="0.245" k="20000.0"/>
  </AmoebaUreyBradleyForce>
  <PeriodicTorsionForce>
    <Proper class1="" class2="CC" class3="NN" class4=""
            periodicity1="2" phase1="3.14159265" k1="8.0"/>
    <Proper class1="" class2="CC" class3="CC" class4=""
            periodicity1="3" phase1="0.0" k1="1.5"/>
  </PeriodicTorsionForce>
  <CustomTorsionForce energy="k*(theta-theta0)^2" ordering="charmm">
    <PerTorsionParameter name="k"/>
    <PerTorsionParameter name="theta0"/>
    <Improper class1="CC" class2="NN" class3="CC" class4="OO" k="200.0" theta0="0.0"/>
  </CustomTorsionForce>
  <CMAPTorsionForce>
    <Map>{grid_vals}</Map>
    <Torsion class1="CC" class2="NN" class3="CC" class4="CC" class5="HH" map="0"/>
  </CMAPTorsionForce>
  <NonbondedForce coulomb14scale="1.0" lj14scale="1.0">
    <UseAttributeFromResidue name="charge"/>
    <Atom class="CC" sigma="1.0" epsilon="0.0"/>
    <Atom class="NN" sigma="1.0" epsilon="0.0"/>
    <Atom class="OO" sigma="1.0" epsilon="0.0"/>
    <Atom class="HH" sigma="1.0" epsilon="0.0"/>
  </NonbondedForce>
  <LennardJonesForce lj14scale="1.0">
    <Atom class="CC" sigma="0.34" epsilon="0.35" sigma14="0.32" epsilon14="0.15"/>
    <Atom class="NN" sigma="0.32" epsilon="0.70"/>
    <Atom class="OO" sigma="0.30" epsilon="0.85"/>
    <Atom class="HH" sigma="0.10" epsilon="0.05"/>
    <NBFixPair class1="CC" class2="OO" sigma="0.31" epsilon="0.60"/>
  </LennardJonesForce>
</ForceField>
"""
    ff = XMLForceField.from_xml_strings(xml_text)

    # Create a patched SYN residue containing H2 (matches via AllowPatch ADD_H2).
    res = Residue(
        name="SYN",
        resid=1,
        chain_id="A",
        atoms=[
            AtomRecord("C1", "C", np.array([0.0, 0.0, 0.0])),
            AtomRecord("N1", "N", np.array([1.45, 0.0, 0.0])),
            AtomRecord("C2", "C", np.array([2.20, 1.25, 0.0])),
            AtomRecord("O1", "O", np.array([1.60, 2.32, 0.0])),
            AtomRecord("C3", "C", np.array([3.70, 1.25, 0.0])),
            AtomRecord("H1", "H", np.array([1.95, -0.88, 0.0])),
            AtomRecord("H2", "H", np.array([4.10, 2.25, 0.2])),
        ],
    )
    st = Structure(
        chains=[Chain("A", [res])],
        bonds=[(0, 1), (1, 2), (2, 3), (2, 4), (1, 5), (4, 6)],
    )
    prepared = ff.create_prepared_system(st, constraints="hbonds")

    # Verify exact unit conversions and all advanced term arrays.
    # OpenMM AmoebaUreyBradleyForce stores k for V = k*(r - d)^2, while
    # CHARMMUreyBradleyPotential uses 0.5*k*(r - d)^2, so k_ang = 2 * k_nm / 100.
    assert prepared.urey_bradley_terms.shape == (1, 3)
    assert np.isclose(float(prepared.urey_bradley_distance[0]), 2.45, atol=1e-5)
    assert np.isclose(float(prepared.urey_bradley_k[0]), 400.0, atol=1e-4)

    assert prepared.impropers.shape == (1, 4)
    assert float(prepared.improper_periodicity[0]) == 0.0
    assert np.isclose(float(prepared.improper_k[0]), 200.0, atol=1e-4)

    assert prepared.charmm_cmap_terms.shape == (1, 8)
    assert prepared.charmm_cmap_grids.shape == (1, 4, 4)

    assert prepared.nbfix_type_pairs.shape == (1, 2)
    assert np.isclose(float(prepared.nbfix_type_sigma[0]), 3.1, atol=1e-5)
    assert np.isclose(float(prepared.nbfix_type_epsilon[0]), 0.60, atol=1e-5)

    art_dir = tmp_path / "charmm_features_art"
    save_prepared_system(prepared, art_dir)
    load_prepared_mlx_artifact(art_dir, require_production=True)

    bundle = build_mlx_simulation_bundle(prepared, require_production=True)
    for term in bundle.force_terms:
        e, f = term.energy_forces(bundle.system.positions, cell=None)
        assert np.isfinite(float(e))
        assert np.all(np.isfinite(np.asarray(f)))


def test_charmm_residue_to_xml_roundtrip(tmp_path: Path) -> None:
    str_content = """* Synthetic CHARMM stream file for round-trip XML conversion
*
read rtf card append
36 1
MASS 1 CA1 12.011 C
MASS 2 OA1 15.999 O
MASS 3 HA1 1.008 H

RESI FORM 0.00
ATOM C1 CA1 0.40
ATOM O1 OA1 -0.40
ATOM H1 HA1 0.00
ATOM H2 HA1 0.00
BOND C1 H1 C1 H2
DOUBLE C1 O1
IMPR C1 H1 H2 O1
END

read para card flex append
BONDS
CA1 OA1 600.0 1.22
CA1 HA1 340.0 1.10

ANGLES
OA1 CA1 HA1 50.0 120.0 30.0 2.02
HA1 CA1 HA1 35.0 120.0

DIHEDRALS
HA1 CA1 OA1 HA1 0.5 2 180.0

IMPROPER
CA1 HA1 HA1 OA1 40.0 0 0.0

NONBONDED
CA1 0.0 -0.11 2.00
OA1 0.0 -0.12 1.70
HA1 0.0 -0.02 1.32

NBFIX
CA1 OA1 -0.15 3.40
END
"""
    str_path = tmp_path / "form.str"
    str_path.write_text(str_content, encoding="utf-8")
    out_xml = tmp_path / "form.xml"

    xml_text = charmm_residue_to_xml(str_path, "FORM", output_path=out_xml)
    assert out_xml.exists()
    assert "<Residue name=\"FORM\">" in xml_text
    assert "<AmoebaUreyBradleyForce>" in xml_text
    assert "<CustomTorsionForce" in xml_text
    assert "<NBFixPair" in xml_text

    ff = XMLForceField(out_xml)
    res = Residue(
        name="FORM",
        resid=1,
        chain_id="A",
        is_hetatm=True,
        atoms=[
            AtomRecord("C1", "C", np.array([0.0, 0.0, 0.0]), is_hetatm=True),
            AtomRecord("O1", "O", np.array([1.22, 0.0, 0.0]), is_hetatm=True),
            AtomRecord("H1", "H", np.array([-0.55, 0.95, 0.0]), is_hetatm=True),
            AtomRecord("H2", "H", np.array([-0.55, -0.95, 0.0]), is_hetatm=True),
        ],
    )
    st = Structure(chains=[Chain("A", [res])], bonds=[(0, 1), (0, 2), (0, 3)])
    prepared = ff.create_prepared_system(st, constraints="hbonds")
    prepared.validate()
    assert prepared.urey_bradley_terms.shape[0] == 2
    assert prepared.impropers.shape[0] == 1
    assert float(prepared.improper_periodicity[0]) == 0.0
    assert prepared.nbfix_type_pairs.shape == (1, 2)

    bundle = build_mlx_simulation_bundle(prepared, require_production=True)
    total_e = sum(
        float(term.energy_forces(bundle.system.positions, cell=None)[0])
        for term in bundle.force_terms
    )
    assert np.isfinite(total_e)


def test_solvate_and_ionize_box_shapes_and_clearances() -> None:
    peptide = _build_ideal_peptide_structure(["ALA", "ASP", "ASP", "GLY"])
    prot = add_hydrogens(peptide, ph=7.4)
    ff = XMLForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml")

    solv = solvate_and_ionize(
        prot,
        padding=9.0,
        box_shape="cubic",
        ionic_strength_m=0.15,
        neutralize=True,
        forcefield=ff,
        min_water_solute_distance=2.4,
        seed=42,
    )
    assert solv.box_lengths is not None
    assert np.allclose(solv.box_lengths[0], solv.box_lengths[1])
    assert np.allclose(solv.box_lengths[1], solv.box_lengths[2])

    # Check zero water-oxygen clashes with solute atoms.
    solute_xyz = []
    water_o_xyz = []
    ion_names: list[str] = []
    for res in solv.residues():
        if res.name == "HOH":
            o_atom = res.get_atom("O")
            assert o_atom is not None
            water_o_xyz.append(o_atom.position)
        elif res.name in {"NA", "CL"}:
            ion_names.append(res.name)
        else:
            solute_xyz.extend(a.position for a in res.atoms)

    solute_arr = np.asarray(solute_xyz, dtype=np.float64)
    water_arr = np.asarray(water_o_xyz, dtype=np.float64)
    box = solv.box_lengths
    diff = water_arr[:, None, :] - solute_arr[None, :, :]
    diff -= np.round(diff / box[None, None, :]) * box[None, None, :]
    min_ws = float(np.min(np.linalg.norm(diff, axis=-1)))
    assert min_ws >= 2.39

    # Two ASP residues give net charge -2 -> exactly 2 more NA than CL.
    assert ion_names.count("NA") - ion_names.count("CL") == 2
    trace = solv.metadata["solvation"]
    assert trace["seed"] == 42
    placements = trace["ion_placements"]
    assert [item["ion"] for item in placements] == ion_names
    assert len({item["water_candidate_index"] for item in placements}) == len(ion_names)
    for row in placements:
        delta = solute_arr - np.asarray(row["initial_position_angstrom"])
        delta -= np.round(delta / box) * box
        distances = np.linalg.norm(delta, axis=1)
        actual = float(np.min(distances))
        assert row["nearest_input_atom_angstrom"] == pytest.approx(actual)
        assert distances[row["nearest_input_atom_index"]] == pytest.approx(actual)
        assert actual >= row["input_atom_cutoff_angstrom"]


def test_prepare_molecule_from_file_formats_and_conversions(tmp_path: Path) -> None:
    # 1. XYZ (water)
    xyz_path = tmp_path / "water.xyz"
    xyz_path.write_text(
        "3\nwater molecule\nO 0.000 0.000 0.000\nH 0.757 0.586 0.000\nH -0.757 0.586 0.000\n",
        encoding="utf-8",
    )
    mol_xyz = prepare_molecule_from_file(xyz_path)
    assert isinstance(mol_xyz, MoleculeInput)
    assert mol_xyz.symbols == ("O", "H", "H")
    assert mol_xyz.atomic_numbers.tolist() == [8, 1, 1]
    assert mol_xyz.total_charge == 0

    atoms = mol_xyz.to_atoms()
    assert isinstance(atoms, Atoms)
    assert atoms.count == 3

    qc_sys = mol_xyz.to_molecular_system()
    assert isinstance(qc_sys, MolecularSystem)
    assert np.allclose(qc_sys.positions_bohr * BOHR_TO_ANGSTROM, mol_xyz.positions)

    mlip_in = mol_xyz.to_mlip_inputs()
    assert mlip_in["atomic_numbers"].tolist() == [8, 1, 1]
    assert mlip_in["positions"].shape == (3, 3)

    # 2. SDF V2000 (acetate anion with M  CHG)
    sdf_path = tmp_path / "hydroxide.sdf"
    sdf_path.write_text(
        "\n".join([
            "hydroxide",
            "  native",
            "",
            "  2  1  0  0  0  0  0  0  0  0999 V2000",
            "    0.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0",
            "    0.9600    0.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0",
            "  1  2  1  0  0  0  0",
            "M  CHG  1   1  -1",
            "M  END",
            "$$$$",
        ]) + "\n",
        encoding="utf-8",
    )
    mol_sdf = prepare_molecule_from_file(sdf_path)
    assert mol_sdf.symbols == ("O", "H")
    assert mol_sdf.total_charge == -1
    assert mol_sdf.bonds.tolist() == [[0, 1]]

    # 3. MOL2
    mol2_path = tmp_path / "h2o.mol2"
    mol2_path.write_text(
        "\n".join([
            "@<TRIPOS>MOLECULE",
            "water",
            "3 2 0 0 0",
            "SMALL",
            "USER_CHARGES",
            "@<TRIPOS>ATOM",
            "  1 O1  0.000 0.000 0.000 O.3 1 WAT -0.834",
            "  2 H1  0.757 0.586 0.000 H   1 WAT  0.417",
            "  3 H2 -0.757 0.586 0.000 H   1 WAT  0.417",
            "@<TRIPOS>BOND",
            "  1 1 2 1",
            "  2 1 3 1",
        ]) + "\n",
        encoding="utf-8",
    )
    mol_mol2 = prepare_molecule_from_file(mol2_path)
    assert mol_mol2.symbols == ("O", "H", "H")
    assert mol_mol2.bonds.shape == (2, 2)
    assert mol_mol2.total_charge == 0

    # 4. PDB
    pdb_path = tmp_path / "water.pdb"
    pdb_path.write_text(
        "\n".join([
            "HETATM    1  O   HOH A   1       0.000   0.000   0.000  1.00  0.00           O",
            "HETATM    2  H1  HOH A   1       0.757   0.586   0.000  1.00  0.00           H",
            "HETATM    3  H2  HOH A   1      -0.757   0.586   0.000  1.00  0.00           H",
            "END",
        ]) + "\n",
        encoding="utf-8",
    )
    mol_pdb = prepare_molecule_from_file(pdb_path)
    assert mol_pdb.symbols == ("O", "H", "H")
    assert mol_pdb.bonds.shape == (2, 2)


def test_prepare_molecule_from_smiles_missing_rdkit_error() -> None:
    with (
        patch.object(importlib.util, "find_spec", return_value=None),
        pytest.raises(MissingPrepDependencyError, match="rdkit"),
    ):
        prepare_molecule_from_smiles("CCO")


def test_prepare_molecule_from_smiles_optional_rdkit() -> None:
    pytest.importorskip("rdkit")
    mol = prepare_molecule_from_smiles("CCO", seed=7, optimize=True)
    assert mol.atom_count == 9
    assert mol.total_charge == 0
    assert mol.bonds.shape[0] == 8


def _molecule(symbols, bonds=(), **options) -> MoleculeInput:
    """Return a molecule with arbitrary different positions."""

    numbers = {"H": 1, "C": 6, "N": 7}
    count = len(symbols)
    return MoleculeInput(
        symbols=tuple(symbols),
        atomic_numbers=[numbers[symbol] for symbol in symbols],
        positions=np.random.default_rng(count).normal(size=(count, 3)),
        masses=np.ones(count),
        bonds=bonds,
        **options,
    )


# Dihydrogen in every file format that the importer reads.
_H2_FILES = {
    "h2.xyz": "2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n",
    "h2.sdf": "\n".join(
        [
            "hydrogen", "", "", "  2  1  0  0  0  0  0  0  0  0999 V2000",
            "    0.0000    0.0000    0.0000 H   0  0  0  0  0  0",
            "    0.0000    0.0000    0.7400 H   0  0  0  0  0  0",
            "  1  2  1  0", "M  END", "",
        ]
    ),
    "h2.mol": "\n".join(
        [
            "hydrogen", "", "", "  0  0  0     0  0            999 V3000",
            "M  V30 BEGIN CTAB", "M  V30 COUNTS 2 1 0 0 0", "M  V30 BEGIN ATOM",
            "M  V30 1 H 0 0 0 0", "M  V30 2 H 0 0 0.74 0", "M  V30 END ATOM",
            "M  V30 BEGIN BOND", "M  V30 1 1 1 2", "M  V30 END BOND", "M  V30 END CTAB",
            "M  END", "",
        ]
    ),
    "h2.mol2": "\n".join(
        [
            "@<TRIPOS>MOLECULE", "hydrogen", "2 1", "SMALL", "USER_CHARGES", "@<TRIPOS>ATOM",
            "1 H1 0 0 0 H 1 H2 0.0", "2 H2 0 0 0.74 H 1 H2 0.0", "@<TRIPOS>BOND", "1 1 2 1", "",
        ]
    ),
    "h2.pdb": "\n".join(
        [
            "HETATM    1  H1  HYD A   1       0.000   0.000   0.000  1.00  0.00           H",
            "HETATM    2  H2  HYD A   1       0.000   0.000   0.740  1.00  0.00           H",
            "END", "",
        ]
    ),
}


@pytest.mark.parametrize("name", _H2_FILES)
def test_an_explicit_charge_and_spin_reach_the_calculation_unchanged(tmp_path, name) -> None:
    path = tmp_path / name
    path.write_text(_H2_FILES[name], encoding="utf-8")
    neutral = prepare_molecule_from_file(path)
    assert (neutral.total_charge, neutral.spin) == (0, 0)
    assert neutral.to_molecular_system().n_electrons == 2

    # A cation with one unpaired electron, requested by the importer or by the conversion.
    for one in (1, np.int64(1), np.uint8(1)):
        imported = prepare_molecule_from_file(path, total_charge=one, spin=one)
        assert type(imported.total_charge) is int and type(imported.spin) is int
        for system in (
            imported.to_molecular_system(),
            neutral.to_molecular_system(charge=one, spin=one),
        ):
            assert (system.charge, system.spin, system.n_electrons) == (1, 1, 1)
        restored = imported.to_molecular_system(charge=0, spin=0)
        assert restored == neutral.to_molecular_system()

    # Rounding -0.99 to 0 would select the neutral molecule.
    for wrong in (-0.99, 1.0, np.float64(1.0), True, np.True_, "1", float("nan")):
        with pytest.raises(ValueError, match="total_charge must be an integer"):
            prepare_molecule_from_file(path, total_charge=wrong)
        with pytest.raises(ValueError, match="spin must be an integer"):
            prepare_molecule_from_file(path, total_charge=1, spin=wrong)
        with pytest.raises(ValueError, match="charge must be an integer"):
            neutral.to_molecular_system(charge=wrong)
        with pytest.raises(ValueError, match="spin must be an integer"):
            neutral.to_molecular_system(charge=1, spin=wrong)
        with pytest.raises(ValueError, match="total_charge must be an integer"):
            _molecule("HH", total_charge=wrong)
        with pytest.raises(ValueError, match="spin must be an integer"):
            _molecule("HH", spin=wrong)

    # Whether the numbers fit the electrons is still decided by the QC input.
    with pytest.raises(ValueError, match="parity"):
        neutral.to_molecular_system(charge=1)
    with pytest.raises(ValueError, match="nonnegative"):
        neutral.to_molecular_system(spin=-2)


def test_charges_stated_by_a_file_are_kept_unless_an_integer_replaces_them(tmp_path) -> None:
    sdf = tmp_path / "anion.sdf"
    sdf.write_text(_H2_FILES["h2.sdf"].replace("M  END", "M  CHG  1   2  -1\nM  END"))
    mol2 = tmp_path / "anion.mol2"
    mol2.write_text(_H2_FILES["h2.mol2"].replace("0.0\n", "-0.49\n"))
    for path in (sdf, mol2):
        assert prepare_molecule_from_file(path).total_charge == -1
        assert prepare_molecule_from_file(path, total_charge=0).total_charge == 0


def test_a_wrong_spin_is_refused_before_a_conformer_is_generated() -> None:
    with (
        patch.object(importlib.util, "find_spec", side_effect=AssertionError("too late")),
        pytest.raises(ValueError, match="spin must be an integer"),
    ):
        prepare_molecule_from_smiles("CCO", spin=0.8)


# 1-Chloropropan-2-aminium with a separate chloride. The dihedral runs along Cl1-C1-C2-N1.
_AMMONIUM = (
    "Cl1", "C1", "C2", "N1", "H1a", "H1b", "H2", "C3", "H3a", "H3b", "H3c", "HNa", "HNb", "HNc",
    "Cl2",
)
_AMMONIUM_BONDS = (
    ("C1", "Cl1"), ("C1", "C2"), ("C2", "N1"), ("C1", "H1a"), ("C1", "H1b"), ("C2", "H2"),
    ("C2", "C3"), ("C3", "H3a"), ("C3", "H3b"), ("C3", "H3c"), ("N1", "HNa"), ("N1", "HNb"),
    ("N1", "HNc"),
)  # fmt: skip
_AMMONIUM_SIDE = {"N1", "HNa", "HNb", "HNc", "C3", "H3a", "H3b", "H3c", "H2"}


def _ammonium_positions(angle_deg: float) -> dict[str, np.ndarray]:
    """Place every atom from bond lengths and angles, so no atom is ever rotated."""

    at = {
        "Cl1": np.array([1.2, 1.3, -0.4]),
        "C1": np.array([0.1, -0.1, 0.0]),
        "Cl2": np.array([-4.0, 3.0, 2.0]),
    }
    at["C2"] = nerf_place(np.array([3.0, 0.0, 1.0]), at["Cl1"], at["C1"], 1.53, 110.0, 70.0)
    for name, turn in (("N1", 0.0), ("C3", 122.0), ("H2", -118.0)):
        length = {"N1": 1.50, "C3": 1.52, "H2": 1.09}[name]
        at[name] = nerf_place(at["Cl1"], at["C1"], at["C2"], length, 109.0, angle_deg + turn)
    for index, turn in enumerate((60.0, 180.0, 300.0)):
        at[f"HN{'abc'[index]}"] = nerf_place(at["C1"], at["C2"], at["N1"], 1.02, 109.5, turn)
        at[f"H3{'abc'[index]}"] = nerf_place(at["C1"], at["C2"], at["C3"], 1.09, 110.5, turn)
    for name, turn in (("H1a", 120.0), ("H1b", -120.0)):
        # Fixed relative to the chlorine, whatever the dihedral angle is.
        at[name] = nerf_place(at["Cl1"], at["C2"], at["C1"], 1.09, 109.0, turn)
    return at


def _ammonium_record(order, *, angle_deg=55.0, swapped=False):
    """Write a V2000 record with a wedge from C2 to N1 and read it back."""

    at = _ammonium_positions(angle_deg)
    number = {name: index for index, name in enumerate(order, 1)}
    lines = ["title", "", "", f"{len(order):3}{len(_AMMONIUM_BONDS):3}" + "  0" * 8 + "999 V2000"]
    for name in order:
        symbol = "Cl" if name.startswith("Cl") else name[0]
        x, y, z = at[name]
        lines.append(f"{x:10.4f}{y:10.4f}{z:10.4f} {symbol:3} 0  0  0  0  0  0")
    for first, second in _AMMONIUM_BONDS[:: -1 if swapped else 1]:
        wedge = int((first, second) == ("C2", "N1"))
        ends = (second, first) if swapped and not wedge else (first, second)
        lines.append(f"{number[ends[0]]:3}{number[ends[1]]:3}  1{wedge:3}")
    lines += [f"M  CHG  2{number['N1']:4}   1{number['Cl2']:4}  -1", "M  END", ""]
    return read_molfile_record("\n".join(lines))


@pytest.mark.parametrize("target_deg", [-170.0, 20.0, 55.0])
@pytest.mark.parametrize("is_shuffled", [False, True], ids=["listed", "shuffled"])
def test_a_record_turns_as_whole_bonded_groups(is_shuffled, target_deg) -> None:
    order = list(_AMMONIUM)
    if is_shuffled:
        np.random.default_rng(5).shuffle(order)
        assert order != list(_AMMONIUM)
    record = _ammonium_record(order, swapped=is_shuffled)
    dihedral = [order.index(name) for name in ("Cl1", "C1", "C2", "N1")]
    moving = record.molecule.moving_atoms(dihedral)
    assert {order[index] for index in moving} == _AMMONIUM_SIDE
    assert list(moving) == sorted(moving)

    system = record.molecule.to_molecular_system()
    rotated, _ = rotate_to_dihedral(system, dihedral, moving, np.deg2rad(target_deg))
    after = rotated.positions_bohr * BOHR_TO_ANGSTROM
    # The file keeps four decimals.
    expected = _ammonium_positions(target_deg)
    np.testing.assert_allclose(after, [expected[name] for name in order], rtol=0.0, atol=5e-4)

    # Atoms, charges, spin and the wedge still belong to the same rows.
    assert (rotated.symbols, rotated.charge, rotated.spin) == (record.molecule.symbols, 0, 0)
    assert {order[i]: q for i, q in enumerate(record.formal_charges) if q} == {"N1": 1, "Cl2": -1}
    (wedge,) = [bond for bond in record.bonds if bond.stereo == "up"]
    assert (order[wedge.begin], order[wedge.end]) == ("C2", "N1")

    before = system.positions_bohr * BOHR_TO_ANGSTROM
    fixed = [index for index in range(len(order)) if index not in moving]
    np.testing.assert_array_equal(rotated.positions_bohr[fixed], system.positions_bohr[fixed])
    first, second = record.molecule.bonds.T
    lengths = np.linalg.norm(before[first] - before[second], axis=1)
    np.testing.assert_allclose(
        np.linalg.norm(after[first] - after[second], axis=1), lengths, rtol=0.0, atol=1e-13
    )

    # The other side of the same bond is the smaller group. Both turn the molecule equally.
    other = record.molecule.moving_atoms(dihedral[::-1])
    assert {order[index] for index in other} == {"Cl1", "H1a", "H1b"}
    mirrored, _ = rotate_to_dihedral(system, dihedral[::-1], other, np.deg2rad(target_deg))
    bonded = [index for index, name in enumerate(order) if name != "Cl2"]
    shapes = [
        np.linalg.norm(x[bonded][:, None] - x[bonded][None], axis=-1)
        for x in (rotated.positions_bohr, mirrored.positions_bohr)
    ]
    np.testing.assert_allclose(*shapes, rtol=0.0, atol=1e-12)


def test_turning_only_the_fourth_atom_breaks_its_bonds() -> None:
    molecule = _ammonium_record(_AMMONIUM).molecule
    system = molecule.to_molecular_system()
    dihedral, target = (0, 1, 2, 3), np.deg2rad(-125.0)
    first, second = molecule.bonds.T

    def worst_change(moving):
        after = rotate_to_dihedral(system, dihedral, moving, target)[0].positions_bohr
        lengths = [
            np.linalg.norm(x[first] - x[second], axis=1) for x in (system.positions_bohr, after)
        ]
        return float(np.max(np.abs(np.subtract(*lengths)))) * BOHR_TO_ANGSTROM

    assert worst_change([3]) > 1.0
    assert worst_change(molecule.moving_atoms(dihedral)) < 1e-13

    # The same turn from an independent rotation of an independently listed group.
    group = [index for index, name in enumerate(_AMMONIUM) if name in _AMMONIUM_SIDE]
    start = system.positions_bohr
    axis = (start[2] - start[1]) / np.linalg.norm(start[2] - start[1])
    normals = np.cross(start[1] - start[0], axis), np.cross(axis, start[3] - start[2])
    angle = np.arctan2(np.cross(*normals) @ axis, normals[0] @ normals[1])
    expected = start.copy()
    turn = Rotation.from_rotvec((target - angle) * axis)
    expected[group] = turn.apply(start[group] - start[2]) + start[2]
    rotated, _ = rotate_to_dihedral(system, dihedral, molecule.moving_atoms(dihedral), target)
    np.testing.assert_allclose(rotated.positions_bohr, expected, rtol=0.0, atol=1e-12)


def test_the_moving_group_is_one_side_of_the_cut_bond() -> None:
    """Compare random graphs with components that SciPy labels after the bond is removed."""

    rng = np.random.default_rng(11)
    n_open = n_rings = 0
    for _ in range(60):
        count = int(rng.integers(5, 30))
        # Two random trees leave spectators. A few extra bonds close rings.
        edges = {(int(rng.integers(0, i)), i) for i in range(1, count) if i != count - 3}
        for _ in range(int(rng.integers(0, 4))):
            i, j = sorted(rng.choice(count, 2, replace=False).tolist())
            edges.add((i, j))
        listed = [edge[:: int(rng.choice([-1, 1]))] for edge in rng.permutation(sorted(edges))]
        molecule = _molecule("C" * count, listed)
        for b, c in listed:
            kept = np.array([edge for edge in edges if edge != tuple(sorted((b, c)))])
            graph = coo_array((np.ones(len(kept)), kept.T), shape=(count, count))
            labels = connected_components(graph, directed=False)[1]
            ends = [
                [int(x) for pair in kept for x in pair if axis in pair and x != axis]
                for axis in (b, c)
            ]
            if not all(ends) or ends[0][0] == ends[1][0]:
                continue
            dihedral = [ends[0][0], b, c, ends[1][0]]
            if labels[b] == labels[c]:
                n_rings += 1
                with pytest.raises(ValueError, match="belongs to a ring"):
                    molecule.moving_atoms(dihedral)
                continue
            n_open += 1
            side = [i for i in range(count) if labels[i] == labels[c] and i != c]
            assert molecule.moving_atoms(dihedral) == tuple(side)
    assert n_open > 100 and n_rings > 100


# Butane without hydrogens, with a three-membered ring at its last atom and one free atom.
_CHAIN = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 3))


def test_a_ring_behind_a_single_bridge_turns_as_a_whole() -> None:
    molecule = _molecule("C" * 7, _CHAIN)
    assert molecule.moving_atoms((0, 1, 2, 3)) == (3, 4, 5)
    assert molecule.moving_atoms(np.array([1, 2, 3, 5])) == (4, 5)
    assert molecule.moving_atoms((4, 3, 2, 1)) == (0, 1)


@pytest.mark.parametrize(
    ("bonds", "orders", "dihedral", "message"),
    [
        (_CHAIN, (), (0, 1, 2), "four different atoms"),
        (_CHAIN, (), (0, 1, 2, 3, 4), "four different atoms"),
        (_CHAIN, (), (0, 1, 2, 0), "four different atoms"),
        (_CHAIN, (), (0, 1, 2, 7), "four different atoms"),
        (_CHAIN, (), (-7, 1, 2, 3), "four different atoms"),
        (_CHAIN, (), (0, 1, 2, 3.0), "dihedral must be an integer"),
        (_CHAIN, (), (0, True, 2, 3), "dihedral must be an integer"),
        ((), (), (0, 1, 2, 3), "atoms 0 and 1 .* not bonded"),
        (_CHAIN[1:], (), (0, 1, 2, 3), "atoms 0 and 1 .* not bonded"),
        (_CHAIN[:1] + _CHAIN[2:], (), (0, 1, 2, 3), "atoms 1 and 2 .* not bonded"),
        (_CHAIN, (), (0, 1, 2, 4), "atoms 2 and 4 .* not bonded"),
        (_CHAIN, (), (2, 3, 4, 5), "belongs to a ring"),
        ((*_CHAIN, (5, 0)), (), (0, 1, 2, 3), "belongs to a ring"),
        ((*_CHAIN, (1, 0)), (), (0, 1, 2, 3), "listed more than once"),
        ((*_CHAIN, (4, 5)), (), (0, 1, 2, 3), "listed more than once"),
        ((*_CHAIN, (6, 6)), (), (0, 1, 2, 3), "does not join two"),
        ((*_CHAIN, (6, 7)), (), (0, 1, 2, 3), "does not join two"),
        ((*_CHAIN, (-1, 0)), (), (0, 1, 2, 3), "does not join two"),
        (_CHAIN, (1, 2, 1, 1, 1, 1), (0, 1, 2, 3), "order 2.0, not 1"),
        (_CHAIN, (1, 1.5, 1, 1, 1, 1), (0, 1, 2, 3), "order 1.5, not 1"),
        (_CHAIN, (1, np.nan, 1, 1, 1, 1), (0, 1, 2, 3), "order nan, not 1"),
    ],
)
def test_a_group_without_a_clear_boundary_is_refused(bonds, orders, dihedral, message) -> None:
    molecule = _molecule("C" * 7, bonds, bond_orders=orders)
    with pytest.raises(ValueError, match=message):
        molecule.moving_atoms(dihedral)


def test_only_the_central_bond_has_to_be_single() -> None:
    molecule = _molecule("C" * 7, _CHAIN, bond_orders=(2, 1, 3, 1.5, 1.5, 1.5))
    assert molecule.moving_atoms((0, 1, 2, 3)) == (3, 4, 5)


@pytest.mark.parametrize(
    "bond", [(0, 1.5), (False, True), (False, 1), (np.True_, 2), (0, 2**40), (0, np.nan), (0, "1")]
)
def test_bond_indices_are_not_changed_by_the_conversion(bond) -> None:
    # NumPy alone would read (False, 1) as the bond between atoms 0 and 1.
    for bonds in ([(1, 2), bond], np.array([bond], dtype=object)):
        with pytest.raises(ValueError, match="integer atom indices"):
            _molecule("CCC", bonds)


def test_whole_numbers_are_accepted_as_bond_indices_in_any_numeric_type() -> None:
    pairs = [(0, 1), (1, 2)]
    for bonds in (pairs, *(np.array(pairs, dtype) for dtype in (np.uint8, float, object))):
        molecule = _molecule("CCC", bonds)
        assert molecule.bonds.dtype == np.int32 and molecule.bonds.tolist() == [[0, 1], [1, 2]]
    with pytest.raises(ValueError, match="integer atom indices"):
        _molecule("CCC", np.array(pairs, bool))


def test_an_endless_dihedral_is_refused_after_five_items() -> None:
    indices = itertools.count()
    with pytest.raises(ValueError, match="four different atoms"):
        _molecule("C" * 7, _CHAIN).moving_atoms(indices)
    assert next(indices) == 5


def test_a_long_chain_needs_no_recursion_or_dense_graph() -> None:
    count = 20_000
    index = np.arange(count - 1)
    molecule = _molecule("C" * count, np.stack([index, index + 1], axis=1))
    tracemalloc.start()
    try:
        moving = molecule.moving_atoms((1, 2, 3, 4))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert moving == tuple(range(4, count))
    # One byte per pair of atoms would already take 400 MB.
    assert peak < 40e6


def test_prepare_pdb_vacuum_mode_clears_crystal_box(tmp_path: Path) -> None:
    peptide = _build_ideal_peptide_structure(["ALA", "GLY"])
    peptide.box_lengths = np.array([50.0, 50.0, 50.0], dtype=np.float64)
    pdb_path = tmp_path / "dipeptide.pdb"
    peptide.write_pdb(pdb_path)

    prepared = prepare_pdb(pdb_path, solvate=False, constraints="hbonds", relax_steps=5)
    assert prepared.cell_lengths.size == 0
    assert prepared.pme_mesh_shape.size == 0
    bundle = build_mlx_simulation_bundle(prepared, require_production=True)
    total_e = sum(
        float(term.energy_forces(bundle.system.positions, cell=None)[0])
        for term in bundle.force_terms
    )
    assert np.isfinite(total_e)


def test_xml_ff_rejects_incompatible_14_scales_and_lj_mixing() -> None:
    amber_nb = """<ForceField>
      <AtomTypes><Type name="A" class="A" element="C" mass="12.011"/></AtomTypes>
      <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
        <Atom type="A" charge="0.0" sigma="0.34" epsilon="0.4"/>
      </NonbondedForce>
    </ForceField>"""
    charmm_nb = """<ForceField>
      <AtomTypes><Type name="B" class="B" element="C" mass="12.011"/></AtomTypes>
      <NonbondedForce coulomb14scale="1.0" lj14scale="1.0">
        <Atom type="B" charge="0.0" sigma="0.34" epsilon="0.0"/>
      </NonbondedForce>
    </ForceField>"""
    with pytest.raises(ValueError, match="incompatible <NonbondedForce> 1-4 scaling"):
        XMLForceField.from_xml_strings(amber_nb, charmm_nb)

    same_scale_lj = """<ForceField>
      <AtomTypes><Type name="B" class="B" element="C" mass="12.011"/></AtomTypes>
      <LennardJonesForce lj14scale="1.0">
        <Atom type="B" sigma="0.34" epsilon="0.4"/>
      </LennardJonesForce>
    </ForceField>"""
    with pytest.raises(ValueError, match="cannot mix <LennardJonesForce>"):
        XMLForceField.from_xml_strings(amber_nb, same_scale_lj)


def test_charmm_xml_preserves_periodic_and_harmonic_impropers(tmp_path: Path) -> None:
    str_file = tmp_path / "mixed_imp.str"
    str_file.write_text(
        "\n".join(
            [
                "* mixed periodic and harmonic impropers",
                "read rtf card append",
                "MASS 1 C1 12.011 C",
                "MASS 2 N1 14.007 N",
                "MASS 3 O1 15.999 O",
                "MASS 4 H1 1.008 H",
                "RESI MIX 0.0",
                "ATOM CA C1 0.0",
                "ATOM NA N1 0.0",
                "ATOM OA O1 0.0",
                "ATOM HA H1 0.0",
                "BOND CA NA CA OA CA HA",
                "END",
                "read para card flex append",
                "BONDS",
                "C1 N1 300.0 1.45",
                "C1 O1 500.0 1.23",
                "C1 H1 340.0 1.09",
                "ANGLES",
                "N1 C1 O1 50.0 120.0",
                "N1 C1 H1 40.0 120.0",
                "O1 C1 H1 40.0 120.0",
                "IMPROPER",
                "C1 N1 O1 H1 20.0 0 0.0",
                "C1 O1 H1 N1 5.0 2 180.0",
                "NONBONDED",
                "C1 0.0 -0.10 1.90",
                "N1 0.0 -0.15 1.80",
                "O1 0.0 -0.15 1.70",
                "H1 0.0 -0.02 1.20",
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xml_text = charmm_residue_to_xml(str_file, "MIX")
    ff = XMLForceField.from_xml_strings(xml_text)
    assert len(ff.harmonic_impropers) == 1
    assert len(ff.impropers) == 1
    assert ff.impropers[0].terms[0][0] == 2


def test_pdb_parser_handles_4char_resname_ter_wrapped_resids_and_trailing_conect(
    tmp_path: Path,
) -> None:
    pdb = tmp_path / "edge.pdb"
    pdb.write_text(
        "\n".join(
            [
                "MODEL        1",
                "ATOM      1  O   TIP3    1       0.000   0.000   0.000  1.00  0.00           O",
                "ATOM      2  H1  TIP3    1       0.957   0.000   0.000  1.00  0.00           H",
                "ATOM      3  H2  TIP3    1      -0.240   0.927   0.000  1.00  0.00           H",
                "TER",
                "ATOM      4  O   TIP3    1       5.000   0.000   0.000  1.00  0.00           O",
                "ATOM      5  H1  TIP3    1       5.957   0.000   0.000  1.00  0.00           H",
                "ATOM      6  H2  TIP3    1       4.760   0.927   0.000  1.00  0.00           H",
                "ENDMDL",
                "MODEL        2",
                "ATOM      1  O   TIP3    1       9.000   9.000   9.000  1.00  0.00           O",
                "ENDMDL",
                "CONECT    1    2    3",
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    st = load_structure(pdb, use_gemmi=False)
    assert len(st.chains) == 2
    assert st.chains[0].residues[0].name == "TIP3"
    assert st.chains[1].residues[0].name == "TIP3"
    assert st.atom_count == 6
    assert (0, 1) in st.bonds and (0, 2) in st.bonds


def test_solvate_multivalent_salt_stoichiometry_and_wrap_periodic_edge() -> None:
    from mlx_atomistic.prep.builder._solvate import _wrap_periodic

    box = np.array([30.0, 30.0, 30.0], dtype=np.float64)
    wrapped = _wrap_periodic(np.array([[-1.0e-17, -0.0, 30.0]], dtype=np.float64), box)
    assert np.all(wrapped >= 0.0)
    assert np.all(wrapped < box[None, :])

    water = Residue(
        name="HOH",
        resid=1,
        chain_id="A",
        atoms=[
            AtomRecord("O", "O", np.array([0.0, 0.0, 0.0])),
            AtomRecord("H1", "H", np.array([0.9572, 0.0, 0.0])),
            AtomRecord("H2", "H", np.array([-0.2399, 0.9266, 0.0])),
        ],
    )
    st = Structure(chains=[Chain("A", [water])], bonds=[(0, 1), (0, 2)])
    solv = solvate_and_ionize(
        st,
        box_lengths=(24.0, 24.0, 24.0),
        ionic_strength_m=0.4,
        neutralize=True,
        positive_ion="MG",
        negative_ion="CL",
        solute_charge=0.0,
        seed=5,
    )
    mg_count = sum(1 for c in solv.chains for r in c.residues if r.name == "MG")
    cl_count = sum(1 for c in solv.chains for r in c.residues if r.name == "CL")
    assert mg_count > 0
    assert cl_count == 2 * mg_count


def test_xml_ff_multiresidue_disu_patch_and_charmm2024_script_impropers() -> None:
    xml_text = """<ForceField>
      <AtomTypes>
        <Type name="C" class="C" element="C" mass="12.011"/>
        <Type name="S" class="S" element="S" mass="32.06"/>
        <Type name="S_D" class="SD" element="S" mass="32.06"/>
        <Type name="H" class="H" element="H" mass="1.008"/>
        <Type name="O" class="O" element="O" mass="15.999"/>
      </AtomTypes>
      <Residues>
        <Residue name="CYS">
          <Atom name="CB" type="C" charge="0.0"/>
          <Atom name="SG" type="S" charge="0.0"/>
          <Atom name="HG1" type="H" charge="0.0"/>
          <Atom name="HB1" type="H" charge="0.0"/>
          <Atom name="O1" type="O" charge="0.0"/>
          <Bond atomName1="CB" atomName2="SG"/>
          <Bond atomName1="SG" atomName2="HG1"/>
          <Bond atomName1="CB" atomName2="HB1"/>
          <Bond atomName1="CB" atomName2="O1"/>
        </Residue>
      </Residues>
      <Patches>
        <Patch name="DISU" residues="2">
          <RemoveAtom name="1:HG1"/>
          <RemoveAtom name="2:HG1"/>
          <ChangeAtom name="1:SG" type="S_D" charge="0.0"/>
          <ChangeAtom name="2:SG" type="S_D" charge="0.0"/>
          <AddBond atomName1="1:SG" atomName2="2:SG"/>
          <ApplyToResidue name="1:CYS"/>
          <ApplyToResidue name="2:CYS"/>
        </Patch>
      </Patches>
      <HarmonicBondForce>
        <Bond class1="C" class2="SD" length="0.181" k="200000.0"/>
        <Bond class1="SD" class2="SD" length="0.203" k="200000.0"/>
        <Bond class1="C" class2="H" length="0.109" k="280000.0"/>
        <Bond class1="C" class2="O" length="0.123" k="400000.0"/>
      </HarmonicBondForce>
      <HarmonicAngleForce>
        <Angle class1="C" class2="SD" class3="SD" angle="1.80" k="300.0"/>
        <Angle class1="H" class2="C" class3="SD" angle="1.91" k="300.0"/>
        <Angle class1="O" class2="C" class3="SD" angle="1.91" k="300.0"/>
        <Angle class1="H" class2="C" class3="O" angle="1.91" k="300.0"/>
      </HarmonicAngleForce>
      <NonbondedForce coulomb14scale="1.0" lj14scale="1.0">
        <UseAttributeFromResidue name="charge"/>
        <Atom class="C" sigma="0.34" epsilon="0.1"/>
        <Atom class="SD" sigma="0.35" epsilon="0.2"/>
        <Atom class="H" sigma="0.10" epsilon="0.01"/>
        <Atom class="O" sigma="0.30" epsilon="0.2"/>
      </NonbondedForce>
      <Script>
residue_impropers = {
    'CYS': (((0, 'CB'), (0, 'SG'), (0, 'HB1'), (0, 'O1')),),
}
patch_impropers = {}
delete_impropers = {}
residue_order = {'CYS': 0}
patch_order = {}
periodic_improper_types = {}
harmonic_improper_types = {
    ('C', 'SD', 'H', 'O'): ((125.0, 0.0),),
}
      </Script>
    </ForceField>"""
    ff = XMLForceField.from_xml_strings(xml_text)
    r1 = Residue(
        name="CYS",
        resid=1,
        chain_id="A",
        atoms=[
            AtomRecord("CB", "C", np.array([0.0, 0.0, 0.0])),
            AtomRecord("SG", "S", np.array([1.81, 0.0, 0.0])),
            AtomRecord("HB1", "H", np.array([-0.5, 0.9, 0.0])),
            AtomRecord("O1", "O", np.array([-0.5, -0.9, 0.2])),
        ],
    )
    r2 = Residue(
        name="CYS",
        resid=2,
        chain_id="A",
        atoms=[
            AtomRecord("CB", "C", np.array([5.65, 0.0, 0.0])),
            AtomRecord("SG", "S", np.array([3.84, 0.0, 0.0])),
            AtomRecord("HB1", "H", np.array([6.15, 0.9, 0.0])),
            AtomRecord("O1", "O", np.array([6.15, -0.9, 0.2])),
        ],
    )
    st = Structure(
        chains=[Chain("A", [r1, r2])],
        bonds=[(0, 1), (0, 2), (0, 3), (4, 5), (4, 6), (4, 7), (1, 5)],
    )
    prep = ff.create_prepared_system(st, constraints="hbonds", nonbonded_cutoff=None)
    assert prep.atom_count == 8
    assert prep.impropers.shape == (2, 4)
    assert np.allclose(prep.improper_k, 125.0)
    assert np.all(prep.improper_periodicity == 0.0)


def test_charmm_cterm_ot1_ot2_bonding_rebuild_and_capping() -> None:
    from mlx_atomistic.prep.builder._protonation import _heavy_neighbors_in_residue

    gly_ot = Residue(
        name="GLY",
        resid=1,
        chain_id="A",
        atoms=[
            AtomRecord("N", "N", np.array([0.0, 0.0, 0.0])),
            AtomRecord("CA", "C", np.array([1.458, 0.0, 0.0])),
            AtomRecord("C", "C", np.array([2.009, 1.420, 0.0])),
            AtomRecord("OT1", "O", np.array([1.251, 2.390, 0.0])),
            AtomRecord("OT2", "O", np.array([3.240, 1.560, 0.0])),
        ],
    )
    st = Structure(chains=[Chain("A", [gly_ot])])
    st.infer_bonds()
    assert (2, 3) in st.bonds
    assert (2, 4) in st.bonds
    adj = _heavy_neighbors_in_residue(gly_ot, "GLY")
    assert "OT1" in adj["C"] and "OT2" in adj["C"]

    # Missing OT2 is rebuilt using OT1 as the reference carbonyl oxygen.
    gly_ot1_only = Residue(
        name="GLY",
        resid=1,
        chain_id="A",
        atoms=[
            AtomRecord("N", "N", np.array([0.0, 0.0, 0.0])),
            AtomRecord("CA", "C", np.array([1.458, 0.0, 0.0])),
            AtomRecord("C", "C", np.array([2.009, 1.420, 0.0])),
            AtomRecord("OT1", "O", np.array([1.251, 2.390, 0.0])),
        ],
    )
    cleaned = clean_structure(Structure(chains=[Chain("A", [gly_ot1_only])]))
    res_atoms = cleaned.structure.chains[0].residues[0].atom_map()
    assert "OXT" in res_atoms
    assert (2, 4) in cleaned.structure.bonds

    # Capping C-terminus renames OT1 -> O so peptide carbonyl is preserved.
    capped = clean_structure(Structure(chains=[Chain("A", [gly_ot])]), cap_termini=True)
    gly_capped = next(r for r in capped.structure.chains[0].residues if r.name == "GLY")
    assert "O" in gly_capped.atom_map()
    assert "OT1" not in gly_capped.atom_map()
    assert "OT2" not in gly_capped.atom_map()


def test_gaff_mol2_types_multi_record_and_strict_xyz_sdf_elements(tmp_path: Path) -> None:
    # Lowercase GAFF/GAFF2 types (ca, os, ho, hs, nb, nd, ne, nh, no, cf, cu, cl, br)
    # must resolve to organic elements, never metals (Ca, Os, Ho, Hs, Nb, Cf, Cu).
    mol2 = tmp_path / "gaff_multi.mol2"
    mol2.write_text(
        "\n".join(
            [
                "@<TRIPOS>MOLECULE",
                "gaff_test",
                "15 2 0 0 0",
                "SMALL",
                "NO_CHARGES",
                "@<TRIPOS>ATOM",
                "  1 C1   0.0 0.0 0.0 ca 1 LIG 0.0",
                "  2 O1   1.4 0.0 0.0 os 1 LIG 0.0",
                "  3 H1   2.0 0.8 0.0 ho 1 LIG 0.0",
                "  4 H2   2.0 -0.8 0.0 hs 1 LIG 0.0",
                "  5 N1   3.0 0.0 0.0 nb 1 LIG 0.0",
                "  6 N2   4.0 0.0 0.0 nd 1 LIG 0.0",
                "  7 N3   5.0 0.0 0.0 ne 1 LIG 0.0",
                "  8 N4   6.0 0.0 0.0 nh 1 LIG 0.0",
                "  9 N5   7.0 0.0 0.0 no 1 LIG 0.0",
                " 10 C2   8.0 0.0 0.0 cf 1 LIG 0.0",
                " 11 C3   9.0 0.0 0.0 cu 1 LIG 0.0",
                " 12 CL1 10.0 0.0 0.0 cl 1 LIG 0.0",
                " 13 BR1 11.0 0.0 0.0 br 1 LIG 0.0",
                " 14 CO1 12.0 0.0 0.0 Co.oh 1 LIG 0.0",
                " 15 CA1 13.0 0.0 0.0 Ca 1 LIG 0.0",
                "@<TRIPOS>BOND",
                "  1 1 2 1",
                "  2 2 3 1",
                "@<TRIPOS>MOLECULE",
                "second_record_should_be_ignored",
                "1 0 0 0 0",
                "@<TRIPOS>ATOM",
                "  1 X1   0.0 0.0 0.0 Fe 1 LIG 0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    mol = prepare_molecule_from_file(mol2)
    assert mol.name == "gaff_test"
    assert mol.atom_count == 15
    assert mol.symbols == (
        "C", "O", "H", "H", "N", "N", "N", "N", "N", "C", "C", "Cl", "Br", "Co", "Ca"
    )

    # Dummy/unknown tokens in XYZ and SDF fail closed instead of falling back to C/F.
    for bad_tok in ("Du", "LP", "X", "*", "R1", "Foo"):
        bad_xyz = tmp_path / f"bad_{abs(hash(bad_tok))}.xyz"
        bad_xyz.write_text(f"1\nbad\n{bad_tok} 0.0 0.0 0.0\n", encoding="utf-8")
        with pytest.raises(ValueError, match="element"):
            prepare_molecule_from_file(bad_xyz)

    bad_sdf = tmp_path / "bad_elem.sdf"
    bad_sdf.write_text(
        "\n".join(
            [
                "bad",
                "  test",
                "",
                "  1  0  0  0  0  0  0  0  0  0999 V2000",
                "    0.0000    0.0000    0.0000 R1  0  0  0  0  0  0  0  0  0  0  0  0",
                "M  END",
                "$$$$",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="element"):
        prepare_molecule_from_file(bad_sdf)


def test_v3000_continuation_lines_and_sdf_bounds(tmp_path: Path) -> None:
    v3000 = tmp_path / "wrapped_v3000.sdf"
    v3000.write_text(
        "\n".join(
            [
                "wrapped_anion",
                "  mlx-atomistic",
                "",
                "  0  0  0     0  0            999 V3000",
                "M  V30 BEGIN CTAB",
                "M  V30 COUNTS 2 1 0 0 0",
                "M  V30 BEGIN ATOM",
                "M  V30 1 O 0.0000 0.0000 0.0000 0 -",
                "M  V30 CHG=-1",
                "M  V30 2 H 0.9600 0.0000 0.0000 0",
                "M  V30 END ATOM",
                "M  V30 BEGIN BOND",
                "M  V30 1 8 1 2",
                "M  V30 END BOND",
                "M  V30 END CTAB",
                "M  END",
                "$$$$",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    mol = prepare_molecule_from_file(v3000)
    assert mol.symbols == ("O", "H")
    assert mol.total_charge == -1
    assert mol.bonds.shape == (1, 2)

    bad_bond_sdf = tmp_path / "bad_bond.sdf"
    bad_bond_sdf.write_text(
        "\n".join(
            [
                "bad_bond",
                "  test",
                "",
                "  1  1  0  0  0  0  0  0  0  0999 V2000",
                "    0.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0",
                "  1  5  1  0  0  0  0",
                "M  END",
                "$$$$",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="out of range"):
        prepare_molecule_from_file(bad_bond_sdf)


def test_charmm_xml_composes_with_lj_force_and_4char_pdb_roundtrip(tmp_path: Path) -> None:
    str_file = tmp_path / "plain_lig.str"
    str_file.write_text(
        "\n".join(
            [
                "* plain CHARMM residue with no special 1-4 or NBFIX",
                "read rtf card append",
                "MASS 1 C1 12.011 C",
                "MASS 2 H1 1.008 H",
                "RESI PLG 0.0",
                "ATOM C1 C1 0.0",
                "ATOM H1 H1 0.0",
                "BOND C1 H1",
                "END",
                "read para card flex append",
                "BONDS",
                "C1 H1 340.0 1.09",
                "NONBONDED",
                "C1 0.0 -0.10 1.90",
                "H1 0.0 -0.02 1.20",
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    lig_xml = charmm_residue_to_xml(str_file, "PLG", class_to_type_map={"H1": "PARENT_H"})
    parent_xml = """<ForceField>
      <AtomTypes><Type name="PARENT_H" class="PARENT_H" element="H" mass="1.008"/></AtomTypes>
      <NonbondedForce coulomb14scale="1.0" lj14scale="1.0">
        <UseAttributeFromResidue name="charge"/>
        <Atom type="PARENT_H" sigma="1.0" epsilon="0.0"/>
      </NonbondedForce>
      <LennardJonesForce lj14scale="1.0">
        <Atom type="PARENT_H" sigma="0.22" epsilon="0.08"/>
      </LennardJonesForce>
    </ForceField>"""
    ff = XMLForceField.from_xml_strings(parent_xml, lig_xml)
    assert ff.has_lj_force is True
    assert "C1" in ff.lj_atoms
    assert "H1" not in ff.lj_atoms

    # 4-character residue names round-trip through Structure.to_pdb_string() cleanly.
    res_tip3 = Residue(
        name="TIP3",
        resid=1,
        chain_id="W",
        is_hetatm=True,
        atoms=[AtomRecord("O", "O", np.array([1.0, 2.0, 3.0]))],
    )
    pdb_str = Structure(chains=[Chain("W", [res_tip3])]).to_pdb_string()
    pdb_file = tmp_path / "tip3_rt.pdb"
    pdb_file.write_text(pdb_str, encoding="utf-8")
    loaded = load_structure(pdb_file, use_gemmi=False)
    assert loaded.chains[0].chain_id == "W"
    assert loaded.chains[0].residues[0].name == "TIP3"


def test_wrapped_water_resid_collision_and_charmm_formal_charges() -> None:
    from mlx_atomistic.prep.builder._xml_ff import infer_residue_net_charges

    # Protein chain A resid 1 + wrapped water in chain A also with resid 1 must not collide.
    ala = Residue(
        name="ALA",
        resid=1,
        chain_id="A",
        atoms=[
            AtomRecord("N", "N", np.array([0.0, 0.0, 0.0])),
            AtomRecord("CA", "C", np.array([1.458, 0.0, 0.0])),
            AtomRecord("C", "C", np.array([2.009, 1.420, 0.0])),
            AtomRecord("O", "O", np.array([1.251, 2.390, 0.0])),
            AtomRecord("OXT", "O", np.array([3.240, 1.560, 0.0])),
            AtomRecord("CB", "C", np.array([1.986, -0.773, -1.209])),
        ],
    )
    wat = Residue(
        name="HOH",
        resid=1,
        chain_id="A",
        is_hetatm=True,
        atoms=[AtomRecord("O", "O", np.array([10.0, 10.0, 10.0]))],
    )
    st = add_hydrogens(Structure(chains=[Chain("A", [ala, wat])]))
    assert len(st.chains[0].residues) == 2
    assert len([a for a in st.chains[0].residues[1].atoms if a.element == "H"]) == 2
    assert len([a for a in st.chains[0].residues[0].atoms if a.element == "H"]) == 7

    # CHARMM N-term HT1/HT2/HT3, PRO HN1/HN2, and HSP/ASPP/GLUP/CYT formal charges.
    charmm_res = [
        Residue(
            name="HSP",
            resid=1,
            chain_id="A",
            atoms=[
                AtomRecord("N", "N", np.zeros(3)),
                AtomRecord("HT1", "H", np.zeros(3)),
                AtomRecord("HT2", "H", np.zeros(3)),
                AtomRecord("HT3", "H", np.zeros(3)),
            ],
        ),
        Residue(name="ASPP", resid=2, chain_id="A", atoms=[AtomRecord("CA", "C", np.zeros(3))]),
        Residue(name="GLUP", resid=3, chain_id="A", atoms=[AtomRecord("CA", "C", np.zeros(3))]),
        Residue(name="CYT", resid=4, chain_id="A", atoms=[AtomRecord("CA", "C", np.zeros(3))]),
        Residue(
            name="PRO",
            resid=5,
            chain_id="A",
            atoms=[
                AtomRecord("N", "N", np.zeros(3)),
                AtomRecord("HN1", "H", np.zeros(3)),
                AtomRecord("HN2", "H", np.zeros(3)),
                AtomRecord("OT2", "O", np.zeros(3)),
            ],
        ),
    ]
    # Charges: HSP (+1 sidechain +1 HT1/2/3) + ASPP (0) + GLUP (0) + CYT (-1)
    #          + PRO (+1 HN1/2 -1 OT2) = +1.0
    assert infer_residue_net_charges(Structure(chains=[Chain("A", charmm_res)])) == pytest.approx(
        1.0
    )


def test_charmm_xml_rejects_invalid_multiplicities_and_wraps_harmonic_impropers(
    tmp_path: Path,
) -> None:
    def _write_str(name: str, dihedral_line: str, improper_line: str) -> Path:
        path = tmp_path / name
        path.write_text(
            "\n".join(
                [
                    "* multiplicity and branch-cut test",
                    "read rtf card append",
                    "MASS 1 C1 12.011 C",
                    "MASS 2 N1 14.007 N",
                    "MASS 3 O1 15.999 O",
                    "MASS 4 H1 1.008 H",
                    "RESI WRP 0.0",
                    "ATOM CA C1 0.0",
                    "ATOM NA N1 0.0",
                    "ATOM OA O1 0.0",
                    "ATOM HA H1 0.0",
                    "BOND CA NA NA OA OA HA",
                    "END",
                    "read para card flex append",
                    "BONDS",
                    "C1 N1 300.0 1.45",
                    "N1 O1 300.0 1.40",
                    "O1 H1 300.0 1.00",
                    "ANGLES",
                    "C1 N1 O1 50.0 120.0",
                    "N1 O1 H1 50.0 110.0",
                    "DIHEDRALS",
                    dihedral_line,
                    "IMPROPER",
                    improper_line,
                    "NONBONDED",
                    "C1 0.0 -0.10 1.90",
                    "N1 0.0 -0.15 1.80",
                    "O1 0.0 -0.15 1.70",
                    "H1 0.0 -0.02 1.20",
                    "END",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        return path

    neg_imp = _write_str("neg_imp.str", "C1 N1 O1 H1 1.0 2 0.0", "C1 N1 O1 H1 10.0 -2 0.0")
    with pytest.raises(ValueError, match="non-negative periodicity"):
        charmm_residue_to_xml(neg_imp, "WRP")

    zero_dih = _write_str("zero_dih.str", "C1 N1 O1 H1 1.0 0 0.0", "C1 N1 O1 H1 10.0 0 180.0")
    with pytest.raises(ValueError, match="positive periodicity"):
        charmm_residue_to_xml(zero_dih, "WRP")

    neg_dih = _write_str("neg_dih.str", "C1 N1 O1 H1 1.0 -1 0.0", "C1 N1 O1 H1 10.0 0 180.0")
    with pytest.raises(ValueError, match="positive periodicity"):
        charmm_residue_to_xml(neg_dih, "WRP")

    wrapped = tmp_path / "wrapped.str"
    wrapped.write_text(
        "\n".join(
            [
                "* wrapped harmonic improper across branch cut",
                "read rtf card append",
                "MASS 1 C1 12.011 C",
                "MASS 2 N1 14.007 N",
                "MASS 3 O1 15.999 O",
                "MASS 4 H1 1.008 H",
                "RESI WRP 0.0",
                "ATOM CA C1 0.0",
                "ATOM NA N1 0.0",
                "ATOM OA O1 0.0",
                "ATOM HA H1 0.0",
                "BOND CA NA CA OA CA HA",
                "END",
                "read para card flex append",
                "BONDS",
                "C1 N1 300.0 1.45",
                "C1 O1 500.0 1.23",
                "C1 H1 340.0 1.09",
                "ANGLES",
                "N1 C1 O1 50.0 120.0",
                "N1 C1 H1 40.0 120.0",
                "O1 C1 H1 40.0 120.0",
                "IMPROPER",
                "C1 N1 O1 H1 10.0 0 180.0",
                "NONBONDED",
                "C1 0.0 -0.10 1.90",
                "N1 0.0 -0.15 1.80",
                "O1 0.0 -0.15 1.70",
                "H1 0.0 -0.02 1.20",
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xml_text = charmm_residue_to_xml(wrapped, "WRP")
    assert 'energy="k*atan2(sin(theta-theta0),cos(theta-theta0))^2"' in xml_text

    ff = XMLForceField.from_xml_strings(xml_text)
    assert len(ff.harmonic_impropers) == 1
    assert np.isclose(ff.harmonic_impropers[0].theta0_rad, np.pi, atol=1e-6)

    for angle_deg in (170.0, -170.0):
        angle = np.deg2rad(angle_deg)
        coords = np.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, np.cos(angle), -np.sin(angle)],
            ],
            dtype=np.float64,
        )
        res = Residue(
            name="WRP",
            resid=1,
            chain_id="A",
            atoms=[
                AtomRecord("CA", "C", coords[0]),
                AtomRecord("NA", "N", coords[1]),
                AtomRecord("OA", "O", coords[2]),
                AtomRecord("HA", "H", coords[3]),
            ],
        )
        st = Structure(chains=[Chain("A", [res])], bonds=[(0, 1), (0, 2), (0, 3)])
        prepared = ff.create_prepared_system(st, constraints="none")
        bundle = build_mlx_simulation_bundle(prepared, require_production=True)
        imp_term = next(term for term in bundle.force_terms if term.name == "improper")
        energy, forces = imp_term.energy_forces(bundle.system.positions, cell=None)
        expected_e = (10.0 * 4.184) * (np.deg2rad(10.0) ** 2)
        assert float(np.array(energy)) == pytest.approx(expected_e, rel=1e-4, abs=1e-4)

        eps = 1e-3
        pos_np = np.array(bundle.system.positions, dtype=np.float32)
        fd = np.zeros_like(pos_np)
        for atom in range(pos_np.shape[0]):
            for axis in range(3):
                plus = pos_np.copy()
                minus = pos_np.copy()
                plus[atom, axis] += eps
                minus[atom, axis] -= eps
                e_plus = float(np.array(imp_term.energy_forces(plus, cell=None)[0]))
                e_minus = float(np.array(imp_term.energy_forces(minus, cell=None)[0]))
                fd[atom, axis] = -(e_plus - e_minus) / (2.0 * eps)
        np.testing.assert_allclose(np.array(forces), fd, rtol=5e-3, atol=5e-3)
