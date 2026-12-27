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
