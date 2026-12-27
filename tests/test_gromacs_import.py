from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


def test_import_gromacs_top_gro_fixture_maps_supported_terms(tmp_path: Path):
    from mlx_atomistic.artifacts import load_prepared_mlx_artifact
    from mlx_atomistic.prep import import_gromacs_top_gro
    from mlx_atomistic.prep.io import load_prepared_system, save_prepared_system

    fixture_root = Path("tests/fixtures/gromacs")
    prepared = import_gromacs_top_gro(
        top_path=fixture_root / "native-mini.top",
        gro_path=fixture_root / "native-mini.gro",
    )
    report = prepared.metadata.compatibility_report

    assert prepared.metadata.source["parser"] == "native_gromacs_top_gro"
    assert prepared.metadata.parameter_source == "gromacs_top_gro_native"
    assert prepared.atom_count == 8
    np.testing.assert_allclose(prepared.positions[1], [1.09, 0.0, 0.0])
    np.testing.assert_allclose(prepared.cell_lengths, [25.0, 26.0, 27.0])
    np.testing.assert_allclose(prepared.sigma[:4], [3.4, 2.5, 3.0, 2.5])
    np.testing.assert_allclose(prepared.bond_length[:3], [1.09, 1.43, 0.96])
    # GROMACS uses k / 2 (x - x0)^2 too, so only nm and degrees need a conversion.
    np.testing.assert_allclose(prepared.bond_k[:3], [2845.12, 3200.0, 3000.0], rtol=1e-6)
    np.testing.assert_allclose(prepared.angle_k[:2], [460.0, 450.0], rtol=1e-6)
    np.testing.assert_allclose(prepared.angle_theta[:2], [1.9111355, 1.8238691], rtol=1e-6)
    np.testing.assert_allclose(prepared.dihedral_k, [1.5, 1.5], rtol=1e-6)
    np.testing.assert_allclose(prepared.dihedral_periodicity, [3.0, 3.0])
    np.testing.assert_allclose(prepared.dihedral_phase, [0.0, 0.0], atol=1e-7)
    assert prepared.bonds.shape == (6, 2)
    assert prepared.angles.shape == (4, 3)
    assert prepared.dihedrals.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert prepared.rb_dihedrals.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]
    np.testing.assert_allclose(prepared.rb_c0, [0.1, 0.1])
    np.testing.assert_allclose(prepared.rb_c1, [-0.2, -0.2])
    assert [0, 3] in prepared.nonbonded_exception_pairs.tolist()
    pair_index = prepared.nonbonded_exception_pairs.tolist().index([0, 3])
    np.testing.assert_allclose(
        prepared.nonbonded_exception_charge_product[pair_index],
        0.10 * 0.05 * 0.8333333333,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        prepared.nonbonded_exception_sigma[pair_index],
        0.5 * (3.4 + 2.5),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        prepared.nonbonded_exception_epsilon[pair_index],
        (0.276144 * 0.125520) ** 0.5 * 0.5,
        rtol=1e-6,
    )
    assert "rb_dihedral" in report["supported_terms"]
    assert "nonbonded_exception" in report["supported_terms"]
    assert report["term_counts"]["rb_dihedrals"] == 2
    assert report["term_counts"]["gromacs_molecule_instances"] == 2
    assert report["molecule_count"] == 2
    assert prepared.metadata.selections["molecule_count"] == 2
    assert prepared.molecule_ids.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert report["unsupported_terms"] == []

    save_prepared_system(prepared, tmp_path)
    reloaded = load_prepared_system(tmp_path)
    assert reloaded.metadata.source["parser"] == "native_gromacs_top_gro"
    np.testing.assert_array_equal(reloaded.rb_dihedrals, prepared.rb_dihedrals)
    np.testing.assert_array_equal(reloaded.molecule_ids, prepared.molecule_ids)

    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    assert "rb_dihedral" in artifact.metadata["compatibility_report"]["required_terms"]
    np.testing.assert_array_equal(artifact.arrays["rb_dihedrals"], prepared.rb_dihedrals)


def test_import_gromacs_top_gro_blocks_preprocessor_directive(tmp_path: Path):
    from mlx_atomistic.prep import TopologyImportError, import_gromacs_top_gro

    fixture_root = Path("tests/fixtures/gromacs")
    top = tmp_path / "preprocessed.top"
    top.write_text('#include "forcefield.itp"\n' + (fixture_root / "native-mini.top").read_text())

    with pytest.raises(
        TopologyImportError,
        match="unsupported_terms:gromacs_preprocessor_directive:include",
    ):
        import_gromacs_top_gro(top_path=top, gro_path=fixture_root / "native-mini.gro")


def test_import_gromacs_top_gro_blocks_unsupported_directive(tmp_path: Path):
    from mlx_atomistic.prep import TopologyImportError, import_gromacs_top_gro

    fixture_root = Path("tests/fixtures/gromacs")
    top = tmp_path / "virtual-site.top"
    top.write_text(
        (fixture_root / "native-mini.top").read_text()
        + "\n[ virtual_sites2 ]\n1 2 3 1 0.5\n"
    )

    with pytest.raises(
        TopologyImportError,
        match="unsupported_terms:gromacs_directive_virtual_sites2",
    ):
        import_gromacs_top_gro(top_path=top, gro_path=fixture_root / "native-mini.gro")


def test_import_gromacs_top_gro_blocks_unsupported_combination_rule(tmp_path: Path):
    from mlx_atomistic.prep import TopologyImportError, import_gromacs_top_gro

    fixture_root = Path("tests/fixtures/gromacs")
    top = tmp_path / "combination-rule-1.top"
    top.write_text(
        (fixture_root / "native-mini.top").read_text().replace(
            "1 2 yes 0.5 0.8333333333",
            "1 1 yes 0.5 0.8333333333",
        )
    )

    with pytest.raises(
        TopologyImportError,
        match="unsupported_terms:gromacs_combination_rule_1",
    ):
        import_gromacs_top_gro(top_path=top, gro_path=fixture_root / "native-mini.gro")


def test_import_gromacs_top_gro_blocks_pairs_when_gen_pairs_is_no(tmp_path: Path):
    from mlx_atomistic.prep import TopologyImportError, import_gromacs_top_gro

    fixture_root = Path("tests/fixtures/gromacs")
    top = tmp_path / "pairs-without-generated-parameters.top"
    top.write_text(
        (fixture_root / "native-mini.top").read_text().replace(
            "1 2 yes 0.5 0.8333333333",
            "1 2 no 0.5 0.8333333333",
        )
    )

    with pytest.raises(
        TopologyImportError,
        match="unsupported_terms:gromacs_pairs_without_generated_parameters",
    ):
        import_gromacs_top_gro(top_path=top, gro_path=fixture_root / "native-mini.gro")


def test_import_gromacs_top_gro_blocks_generated_pairs_without_pair_records(
    tmp_path: Path,
):
    from mlx_atomistic.prep import TopologyImportError, import_gromacs_top_gro

    fixture_root = Path("tests/fixtures/gromacs")
    text = (fixture_root / "native-mini.top").read_text()
    pairless = text.replace("\n[ pairs ]\n1 4 1\n", "\n")
    top = tmp_path / "generated-pairs.top"
    top.write_text(pairless)

    with pytest.raises(TopologyImportError, match="unsupported_terms:gromacs_generated_pairs"):
        import_gromacs_top_gro(top_path=top, gro_path=fixture_root / "native-mini.gro")


def test_import_gromacs_periodic_dihedral_matches_asymmetric_phase_convention(tmp_path: Path):
    import mlx.core as mx

    from mlx_atomistic.forcefields import PeriodicDihedralPotential
    from mlx_atomistic.prep import import_gromacs_top_gro

    top = tmp_path / "asymmetric-dihedral.top"
    gro = tmp_path / "asymmetric-dihedral.gro"
    phase_deg = 60.0
    force_k = 2.5
    periodicity = 1
    top.write_text(
        "[ defaults ]\n"
        "1 2 no 0.5 0.8333333333\n\n"
        "[ atomtypes ]\n"
        "C 12.011 0.0 A 0.3400 0.276144\n"
        "H  1.008 0.0 A 0.2500 0.125520\n\n"
        "[ moleculetype ]\n"
        "MOL 3\n\n"
        "[ atoms ]\n"
        "1 C 1 LIG C1 1 0.0 12.011\n"
        "2 C 1 LIG C2 1 0.0 12.011\n"
        "3 C 1 LIG C3 1 0.0 12.011\n"
        "4 H 1 LIG H1 1 0.0  1.008\n\n"
        "[ bonds ]\n"
        "1 2 1 0.100 100000.0\n"
        "2 3 1 0.100 100000.0\n"
        "3 4 1 0.100 100000.0\n\n"
        "[ dihedrals ]\n"
        f"1 2 3 4 1 {phase_deg} {force_k} {periodicity}\n\n"
        "[ system ]\n"
        "Asymmetric dihedral test\n\n"
        "[ molecules ]\n"
        "MOL 1\n"
    )
    # IUPAC dihedral for (0,1,0)-(0,0,0)-(1,0,0)-(1,0,1) in Angstrom is +90 degrees.
    gro.write_text(
        "Asymmetric dihedral test\n"
        "4\n"
        "    1LIG     C1    1   0.000   0.100   0.000\n"
        "    1LIG     C2    2   0.000   0.000   0.000\n"
        "    1LIG     C3    3   0.100   0.000   0.000\n"
        "    1LIG     H1    4   0.100   0.000   0.100\n"
        "   2.00000   2.00000   2.00000\n"
    )

    prepared = import_gromacs_top_gro(top_path=top, gro_path=gro)
    np.testing.assert_allclose(prepared.dihedral_phase, [np.deg2rad(phase_deg)], rtol=1e-6)

    potential = PeriodicDihedralPotential(
        prepared.dihedrals,
        k=prepared.dihedral_k,
        periodicity=prepared.dihedral_periodicity,
        phase=prepared.dihedral_phase,
    )
    energy = float(np.asarray(potential.potential_energy(mx.array(prepared.positions))))

    phi_iupac = np.deg2rad(90.0)
    expected_energy = force_k * (1.0 + np.cos(periodicity * phi_iupac - np.deg2rad(phase_deg)))
    wrong_sign_energy = force_k * (1.0 + np.cos(periodicity * phi_iupac + np.deg2rad(phase_deg)))

    assert abs(expected_energy - wrong_sign_energy) > 1.0
    np.testing.assert_allclose(energy, expected_energy, rtol=1e-5, atol=1e-5)


def test_expand_gromacs_topology_caches_exceptions_per_molecule_type(monkeypatch):
    from mlx_atomistic.prep import gromacs as gromacs_mod

    fixture_root = Path("tests/fixtures/gromacs")
    calls = 0
    original = gromacs_mod._gromacs_exceptions

    def counting_exceptions(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(gromacs_mod, "_gromacs_exceptions", counting_exceptions)
    prepared = gromacs_mod.import_gromacs_top_gro(
        top_path=fixture_root / "native-mini.top",
        gro_path=fixture_root / "native-mini.gro",
    )

    assert prepared.metadata.compatibility_report["term_counts"]["gromacs_molecule_instances"] == 2
    assert calls == 1


def test_import_gromacs_molecule_ids_preserve_internal_bonds_under_npt_scaling():
    from mlx_atomistic.core import Cell
    from mlx_atomistic.nonbonded import molecularly_strained_positions
    from mlx_atomistic.prep import import_gromacs_top_gro

    fixture_root = Path("tests/fixtures/gromacs")
    prepared = import_gromacs_top_gro(
        top_path=fixture_root / "native-mini.top",
        gro_path=fixture_root / "native-mini.gro",
    )
    assert prepared.molecule_ids.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]

    source_cell = Cell.orthorhombic(prepared.cell_lengths.tolist())
    target_cell = Cell.orthorhombic((prepared.cell_lengths * 1.05).tolist())
    strained = np.asarray(
        molecularly_strained_positions(
            prepared.positions,
            source_cell=source_cell,
            target_cell=target_cell,
            masses=prepared.masses,
            molecule_ids=prepared.molecule_ids,
        )
    )
    for left, right in prepared.bonds.tolist():
        before = np.linalg.norm(prepared.positions[left] - prepared.positions[right])
        after = np.linalg.norm(strained[left] - strained[right])
        np.testing.assert_allclose(after, before, atol=1.0e-5)


def test_import_gromacs_top_gro_refuses_atoms_in_another_order(tmp_path: Path):
    from mlx_atomistic.prep import TopologyImportError, import_gromacs_top_gro

    fixture_root = Path("tests/fixtures/gromacs")
    lines = (fixture_root / "native-mini.gro").read_text().splitlines()
    gro = tmp_path / "order.gro"

    def imported(records: list[str]):
        gro.write_text("\n".join(records) + "\n")
        return import_gromacs_top_gro(top_path=fixture_root / "native-mini.top", gro_path=gro)

    source = imported(lines)
    assert not any("differently" in warning for warning in source.metadata.warnings)

    # Records 7 and 9 are the two hydrogens of the second molecule, on C1 and on O1.
    for first, second, atom in ((2, 4, 1), (7, 9, 6)):
        swapped = list(lines)
        swapped[first], swapped[second] = swapped[second], swapped[first]
        with pytest.raises(TopologyImportError, match=f"atom {atom} is ") as caught:
            imported(swapped)
        assert caught.value.code == "gromacs_coordinate_atom_order_mismatch"
        assert caught.value.path == gro

    renamed = imported([line.replace(" C1 ", " CA ").replace(" H2 ", " H3 ") for line in lines])
    np.testing.assert_array_equal(renamed.positions, source.positions)
    assert renamed.atom_names.tolist() == source.atom_names.tolist()
    assert any("names 4 atoms differently" in warning for warning in renamed.metadata.warnings)


def test_import_gromacs_accepts_inactive_types_of_distributed_force_fields(tmp_path: Path):
    from mlx_atomistic.prep import TopologyImportError, import_gromacs_top_gro

    fixture_root = Path("tests/fixtures/gromacs")
    source = (fixture_root / "native-mini.top").read_text()
    hydrogen = "H       1.008   0.0     A      0.2500  0.125520\n"
    top = tmp_path / "types.top"

    def imported(*replacements: tuple[str, str]):
        text = source
        for old, new in replacements:
            assert old in text
            text = text.replace(old, new)
        top.write_text(text)
        return import_gromacs_top_gro(
            top_path=top, gro_path=fixture_root / "native-mini.gro"
        )

    # AMBER polar hydrogens have no LJ term. The same files list massless types.
    inactive = (
        "H       1       0.0     0.0     A      0.0     0.0\n"
        "MW      0       0.0     0.0     D      0.0     0.0\n"
        "MCH3    0       0.0     0.0     A      0.0     0.0\n"
    )
    prepared = imported((hydrogen, inactive))
    assert prepared.symbols.tolist() == ["C", "H", "O", "H"] * 2
    np.testing.assert_allclose(prepared.masses[:4], [12.011, 1.008, 15.999, 1.008])
    np.testing.assert_allclose(prepared.sigma[:4], [3.4, 1.0, 3.0, 1.0])
    np.testing.assert_allclose(prepared.epsilon[:4], [0.276144, 0.0, 0.21, 0.0], rtol=1e-6)
    pairs = prepared.nonbonded_exception_pairs.tolist()
    assert prepared.nonbonded_exception_epsilon[pairs.index([0, 3])] == 0.0

    for replacement, code in (
        (("2 H 1 LIG H1 1  0.05  1.008", "2 MW 1 LIG H1 1  0.05  1.008"), "particle_type_d"),
        (("2 H 1 LIG H1 1  0.05  1.008", "2 MCH3 1 LIG H1 1  0.05"), "virtual_sites"),
    ):
        with pytest.raises(TopologyImportError, match=f"unsupported_terms:gromacs_{code}"):
            imported((hydrogen, inactive), replacement)


@pytest.mark.parametrize(
    "atomtype",
    [
        "H 1.008 0.0 A 0.0 0.125520",
        "H 1.008 0.0 A -0.25 0.0",
        "H -1.008 0.0 A 0.25 0.125520",
        "H 1.008 0.0 X 0.25 0.125520",
    ],
)
def test_import_gromacs_refuses_invalid_atomtypes(tmp_path: Path, atomtype: str):
    from mlx_atomistic.prep import TopologyImportError, import_gromacs_top_gro

    fixture_root = Path("tests/fixtures/gromacs")
    top = tmp_path / "invalid.top"
    top.write_text(
        (fixture_root / "native-mini.top")
        .read_text()
        .replace("H       1.008   0.0     A      0.2500  0.125520", atomtype)
    )
    with pytest.raises(TopologyImportError, match="gromacs_malformed_atomtypes"):
        import_gromacs_top_gro(top_path=top, gro_path=fixture_root / "native-mini.gro")


def test_import_restrains_the_solute_but_not_solvent_under_other_names(tmp_path: Path):
    from mlx_atomistic.prep import import_gromacs_top_gro

    source = Path("tests/fixtures/gromacs/native-mini.top").read_text().replace(" LIG ", " MET ")
    types, molecules = source.split("[ system ]")
    solvent = (
        "NA 22.990 0.0 A 0.24 0.36\nCL 35.450 0.0 A 0.44 0.41\n\n[ moleculetype ]\nMOL 3"
    )
    types = types.replace("[ moleculetype ]\n; name  nrexcl\nMOL 3", solvent)
    types += (
        "[ moleculetype ]\nwater 2\n[ atoms ]\n"
        "1 O 1 H2O O 1 -0.8\n2 H 1 H2O H1 1 0.4\n3 H 1 H2O H2 1 0.4\n"
        "[ bonds ]\n1 2 1 0.0957 502416.0\n1 3 1 0.0957 502416.0\n\n"
        "[ moleculetype ]\nsodium 1\n[ atoms ]\n1 NA 1 Na+ Na+ 1 1.0\n\n"
        "[ moleculetype ]\nchloride 1\n[ atoms ]\n1 CL 1 CHL CHL 1 -1.0\n\n"
    )
    top = tmp_path / "solvated.top"
    top.write_text(
        types + "[ system ]" + molecules.replace("MOL 2", "MOL 1\nwater 2\nsodium 1\nchloride 1")
    )
    names = ["C1", "H1", "O1", "H2", *["O", "H1", "H2"] * 2, "Na+", "CHL"]
    records = [
        f"{1:5d}{'RES':<5s}{name:>5s}{index:5d}{0.1 * index:8.3f}{0.0:8.3f}{0.0:8.3f}"
        for index, name in enumerate(names, start=1)
    ]
    gro = tmp_path / "solvated.gro"
    gro.write_text("\n".join(["solvated", str(len(names)), *records, "3.0 3.0 3.0"]) + "\n")

    prepared = import_gromacs_top_gro(top_path=top, gro_path=gro)

    assert np.flatnonzero(prepared.restraint_mask).tolist() == [0, 1, 2, 3]
    assert np.flatnonzero(prepared.receptor_mask).tolist() == [0, 1, 2, 3]
    assert np.flatnonzero(prepared.water_mask).tolist() == [4, 5, 6, 7, 8, 9]
    assert np.flatnonzero(prepared.ion_mask).tolist() == [10, 11]
    assert not prepared.lipid_mask.any()


def _component_of(residue: str, atoms: str, bonds=(), *, sites=(), atomic_numbers=None) -> str:
    """Classify one molecule written as ``Element:mass:charge`` next to a protein atom."""

    from mlx_atomistic.prep.topology_import import _component_masks

    symbols, masses, charges = zip(
        ("C", 12.011, 0.0),
        *((name, float(m), float(q)) for name, m, q in (a.split(":") for a in atoms.split())),
        strict=True,
    )
    masks = _component_masks(
        np.asarray(["ALA", *[residue] * (len(symbols) - 1)]),
        molecule_ids=np.minimum(np.arange(len(symbols)), 1),
        symbols=np.asarray(symbols),
        atomic_numbers=None if atomic_numbers is None else [6, *atomic_numbers],
        masses=np.asarray(masses, dtype=np.float32),
        charges=np.asarray(charges, dtype=np.float32),
        bonds=np.asarray(bonds, dtype=np.int32).reshape(-1, 2),
        virtual_sites=sites,
    )
    np.testing.assert_array_equal(np.sum(masks, axis=0), np.ones(len(symbols)))
    names = ("ligand", "water", "ion", "lipid", "receptor")
    assigned = [names[index] for index in np.argmax(masks, axis=0)]
    assert assigned[0] == "receptor"
    assert len(set(assigned[1:])) == 1
    return assigned[1]


@pytest.mark.parametrize(
    ("atoms", "options", "component"),
    [
        ("O:15.999:-0.834 H:1.008:0.417 H:1.008:0.417", {}, "water"),
        ("O:15.999:-0.834 H:2.014:0.417 H:2.014:0.417", {}, "water"),
        ("O:9.967:-0.834 H:4.024:0.417 H:4.024:0.417", {"atomic_numbers": [8, 1, 1]}, "water"),
        ("O:9.967:-0.834 H:4.024:0.417 H:4.024:0.417", {}, "receptor"),
        ("O:15.999:0 H:1.008:0.5 H:1.008:0.5 E:0:-1", {"sites": [4]}, "water"),
        ("O:15.999:0 H:1.008:0.5 H:1.008:0.5 E:0:-1", {}, "receptor"),
        ("O:15.999:-0.834 H:1.008:0.417 H:1.008:0.317", {}, "receptor"),
        ("O:15.999:-0.834 H:1.008:0.417 H:1.008:0.417", {"bonds": [(1, 2), (2, 3)]}, "receptor"),
        ("O:15.999:-0.6 C:12.011:0.6 O:15.999:0", {}, "receptor"),
    ],
)
def test_unlisted_water_needs_composition_bonds_and_neutrality(atoms, options, component):
    options = {"bonds": [(1, 2), (1, 3)], **options}
    assert _component_of("H2O", atoms, **options) == component
    assert _component_of("SOL", atoms, **options) == "water"
    assert _component_of("LIG", atoms, **options) == "ligand"


@pytest.mark.parametrize(
    ("residue", "atom", "component"),
    [
        ("Na+", "Na:22.99:1", "ion"),
        ("Cl-", "Cl:35.45:-1", "ion"),
        ("CAL", "Ca:40.08:2", "ion"),
        ("CHL", "Cl:35.45:-1", "ion"),
        ("Na+", "Na:22.99:0.2", "receptor"),
        ("Na+", "Na:22.99:-1", "receptor"),
        ("BD", "Na:72.0:1", "receptor"),
        ("XE", "Xe:131.293:0", "receptor"),
        ("X", "C:12.011:1", "receptor"),
        ("NA", "Na:22.99:0.75", "ion"),
        ("LIG", "Cl:35.45:-1", "ligand"),
    ],
)
def test_unlisted_ions_need_an_ionic_element_and_charge(residue: str, atom: str, component: str):
    assert _component_of(residue, atom) == component


def test_cholesterol_name_is_checked_against_its_composition():
    cholesterol = " ".join(["C:12.011:0"] * 27 + ["O:15.999:0"] + ["H:1.008:0"] * 46)
    assert _component_of("CHL1", cholesterol) == "lipid"
    assert _component_of("CHL1", cholesterol.replace("O:15.999", "N:14.007")) == "receptor"
    assert _component_of("CHL", "C:12.011:0.1 C:12.011:-0.1") == "lipid"


def test_component_masks_change_no_constraint_and_keep_a_chosen_restraint(tmp_path: Path):
    from dataclasses import replace

    import mlx.core as mx

    from mlx_atomistic.artifacts import (
        _runtime_constraints_from_artifact,
        load_prepared_mlx_artifact,
    )
    from mlx_atomistic.prep import import_gromacs_top_gro
    from mlx_atomistic.prep.io import save_prepared_system

    fixture = Path("tests/fixtures/gromacs/native-mini.top").read_text()
    head = fixture.split("[ moleculetype ]")[0]
    water = (
        "[ moleculetype ]\nwater 2\n[ atoms ]\n1 O 1 NAME O 1 -0.8\n"
        "2 H 1 NAME H1 1 0.4\n3 H 1 NAME H2 1 0.4\n[ bonds ]\n"
        "1 2 1 0.0957 502416.0\n1 3 1 0.0957 502416.0\n"
    )
    records = [
        f"{1:5d}{'SOL':<5s}{name:>5s}{index:5d}{0.1 * index:8.3f}{0.0:8.3f}{0.0:8.3f}"
        for index, name in enumerate(["O", "H1", "H2"] * 2, start=1)
    ]
    gro = tmp_path / "water.gro"
    gro.write_text("\n".join(["water", "6", *records, "3.0 3.0 3.0"]) + "\n")

    def imported(name: str):
        top = tmp_path / f"{name}.top"
        top.write_text(
            head + water.replace("NAME", name) + "[ system ]\nwater\n[ molecules ]\nwater 2\n"
        )
        return import_gromacs_top_gro(top_path=top, gro_path=gro)

    listed, unlisted = imported("SOL"), imported("H2O")
    assert not unlisted.restraint_mask.any()
    # The O-H bonds are constrained as before. No H-H constraint is added.
    assert unlisted.constraints.tolist() == [[0, 1], [0, 2], [3, 4], [3, 5]]
    np.testing.assert_array_equal(unlisted.constraints, listed.constraints)
    np.testing.assert_array_equal(unlisted.constraint_distance, listed.constraint_distance)
    np.testing.assert_array_equal(unlisted.masses, listed.masses)

    # The water mask selects another solver for the same O-H pairs. One step must agree.
    pairs, distances = unlisted.constraints, unlisted.constraint_distance
    masses = mx.array(unlisted.masses)
    start = np.asarray([[0, 0, 0], [0.957, 0, 0], [-0.24, 0.92642, 0]] * 2, dtype=np.float32)
    start[3:] += 5.0
    velocities = np.random.default_rng(3).normal(size=(6, 3)).astype(np.float32) * 15.0
    steps = {}
    for label, mask in (("before", np.zeros(6, dtype=bool)), ("after", unlisted.water_mask)):
        solver = _runtime_constraints_from_artifact(
            {
                "symbols": unlisted.symbols,
                "masses": unlisted.masses,
                "molecule_ids": unlisted.molecule_ids,
                "water_mask": mask,
            },
            pairs,
            distances,
            system_atom_count=6,
            max_iterations=20,
        )
        assert sorted(sorted(pair) for pair in np.asarray(solver.pairs).tolist()) == pairs.tolist()
        moved, _ = solver.apply_position_step(start, start + 0.002 * velocities, masses)
        lengths = np.linalg.norm(np.diff(np.asarray(moved)[pairs], axis=1)[:, 0], axis=1)
        np.testing.assert_allclose(lengths, distances, rtol=0.0, atol=2e-6)
        steps[label] = (
            type(solver).__name__,
            np.asarray(moved),
            np.asarray(solver.apply_velocities(moved, velocities, masses)),
        )
    assert steps["before"][0] != steps["after"][0]
    np.testing.assert_allclose(steps["after"][1], steps["before"][1], rtol=0.0, atol=2e-6)
    np.testing.assert_allclose(steps["after"][2], steps["before"][2], rtol=0.0, atol=2e-5)

    chosen = np.asarray([True, False, False, False, False, False])
    root = tmp_path / "chosen"
    save_prepared_system(replace(unlisted, restraint_mask=chosen), root)
    stored = load_prepared_mlx_artifact(root)
    np.testing.assert_array_equal(stored.arrays["restraint_mask"], chosen)
    np.testing.assert_array_equal(stored.arrays["water_mask"], np.ones(6, dtype=bool))
