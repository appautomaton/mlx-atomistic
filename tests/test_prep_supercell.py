from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.benchmarks.charged_pme import prepare_payload
from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import HarmonicBondPotential, PositionalRestraintPotential
from mlx_atomistic.prep.io import (
    load_prepared_system,
    save_prepared_system,
    synthetic_prepared_system,
)
from mlx_atomistic.prep.schema import ARTIFACT_VERSION, PreparedSystem
from mlx_atomistic.prep.supercell import (
    PreparedSupercellError,
    prepared_supercell_summary,
    replicate_prepared_system,
)


def _complete_prepared_fixture() -> PreparedSystem:
    base = synthetic_prepared_system()
    metadata = replace(
        base.metadata,
        artifact_version=ARTIFACT_VERSION,
        source={"kind": "fixture", "path": "source"},
        selections={
            "atom_count": 4,
            "hydrogen_count": 2,
            "water_atom_count": 2,
            "system_charge": 0.0,
        },
        compatibility_report={
            "production_force_field": True,
            "supported_terms": [
                "harmonic_bond",
                "harmonic_angle",
                "periodic_dihedral",
                "periodic_improper",
                "distance_constraint",
                "nonbonded_exception",
                "charmm_cmap",
                "urey_bradley",
                "nbfix_pair_overrides",
                "virtual_site",
                "pme",
            ],
            "required_terms": ["pme"],
            "unsupported_terms": [],
            "hydrogen_count": 2,
            "array_term_counts": {
                "harmonic_bond": 1,
                "harmonic_angle": 1,
                "periodic_dihedral": 1,
                "periodic_improper": 1,
                "distance_constraint": 1,
                "nonbonded_exception": 1,
                "pme": 1,
            },
            "term_counts": {"bonds": 1, "virtual_site": 1},
            "term_counts_normalized": {"harmonic_bond": 1, "virtual_site": 1},
        },
        pme_config={
            "mesh_shape": [8, 10, 12],
            "alpha": 0.35,
            "real_cutoff": 5.0,
            "assignment_order": 4,
            "charge_tolerance": 1e-5,
            "deconvolve_assignment": True,
            "background_policy": "uniform_neutralizing_plasma",
        },
        protocol_metadata={"nonbonded": {"cutoff": 5.0}},
    )
    positions = np.asarray(
        [[0.5, 0.5, 0.5], [1.5, 0.5, 0.5], [0.5, 1.5, 0.5], [1.0, 1.0, 0.5]],
        dtype=np.float32,
    )
    return replace(
        base,
        metadata=metadata,
        symbols=np.asarray(["H", "O", "H", "X"], dtype=str),
        atom_names=np.asarray(["H1", "O1", "H2", "VS"], dtype=str),
        atom_types=np.asarray(["A", "B", "C", "V"], dtype=str),
        residue_names=np.asarray(["WAT", "WAT", "LIG", "LIG"], dtype=str),
        residue_ids=np.asarray([1, 1, 2, 2], dtype=np.int32),
        chain_ids=np.asarray(["A", "A", "B", "B"], dtype=str),
        positions=positions,
        velocities=np.arange(12, dtype=np.float32).reshape(4, 3) * 0.01,
        masses=np.asarray([1.0, 16.0, 1.0, 0.1], dtype=np.float32),
        charges=np.asarray([0.4, -0.6, 0.3, 0.1], dtype=np.float32),
        sigma=np.asarray([1.0, 1.1, 1.2, 1.3], dtype=np.float32),
        epsilon=np.asarray([0.1, 0.2, 0.3, 0.0], dtype=np.float32),
        bonds=np.asarray([[0, 1]], dtype=np.int32),
        bond_k=np.asarray([100.0], dtype=np.float32),
        bond_length=np.asarray([1.0], dtype=np.float32),
        angles=np.asarray([[0, 1, 2]], dtype=np.int32),
        angle_k=np.asarray([20.0], dtype=np.float32),
        angle_theta=np.asarray([1.5], dtype=np.float32),
        dihedrals=np.asarray([[0, 1, 2, 3]], dtype=np.int32),
        dihedral_k=np.asarray([2.0], dtype=np.float32),
        dihedral_periodicity=np.asarray([3.0], dtype=np.float32),
        dihedral_phase=np.asarray([0.2], dtype=np.float32),
        nonbonded_pairs=np.asarray([[0, 2]], dtype=np.int32),
        ligand_mask=np.asarray([False, False, True, True]),
        receptor_mask=np.asarray([True, True, False, False]),
        restraint_mask=np.asarray([True, False, False, False]),
        reference_positions=positions.copy(),
        cell_lengths=np.asarray([10.0, 12.0, 14.0], dtype=np.float32),
        cell_matrix=np.diag([10.0, 12.0, 14.0]).astype(np.float32),
        rb_dihedrals=np.asarray([[0, 1, 2, 3]], dtype=np.int32),
        rb_c0=np.asarray([0.1], dtype=np.float32),
        rb_c1=np.asarray([0.2], dtype=np.float32),
        rb_c2=np.asarray([0.3], dtype=np.float32),
        rb_c3=np.asarray([0.4], dtype=np.float32),
        rb_c4=np.asarray([0.5], dtype=np.float32),
        rb_c5=np.asarray([0.6], dtype=np.float32),
        constraints=np.asarray([[0, 1]], dtype=np.int32),
        constraint_distance=np.asarray([1.0], dtype=np.float32),
        impropers=np.asarray([[0, 1, 2, 3]], dtype=np.int32),
        improper_k=np.asarray([1.0], dtype=np.float32),
        improper_periodicity=np.asarray([2.0], dtype=np.float32),
        improper_phase=np.asarray([0.0], dtype=np.float32),
        nonbonded_exception_pairs=np.asarray([[0, 3]], dtype=np.int32),
        nonbonded_exception_charge_product=np.asarray([0.04], dtype=np.float32),
        nonbonded_exception_sigma=np.asarray([1.1], dtype=np.float32),
        nonbonded_exception_epsilon=np.asarray([0.05], dtype=np.float32),
        water_mask=np.asarray([True, True, False, False]),
        ion_mask=np.asarray([False, False, True, False]),
        lipid_mask=np.asarray([False, False, False, True]),
        gbsa_radius=np.asarray([1.0, 1.1, 1.2, 1.3], dtype=np.float32),
        gbsa_scale=np.asarray([0.8, 0.8, 0.7, 0.7], dtype=np.float32),
        pme_mesh_shape=np.asarray([8, 10, 12], dtype=np.int32),
        pme_alpha=np.asarray([0.35], dtype=np.float32),
        pme_real_cutoff=np.asarray([5.0], dtype=np.float32),
        pme_assignment_order=np.asarray([4], dtype=np.int32),
        pme_charge_tolerance=np.asarray([1e-5], dtype=np.float32),
        pme_deconvolve_assignment=np.asarray([True], dtype=bool),
        pme_background_policy=np.asarray(["uniform_neutralizing_plasma"], dtype=str),
        charmm_cmap_terms=np.asarray([[0, 1, 2, 3, 0, 1, 2, 3]], dtype=np.int32),
        charmm_cmap_grid_indices=np.asarray([0], dtype=np.int32),
        charmm_cmap_grids=np.arange(16, dtype=np.float32).reshape(1, 4, 4),
        urey_bradley_terms=np.asarray([[0, 1, 2]], dtype=np.int32),
        urey_bradley_k=np.asarray([3.0], dtype=np.float32),
        urey_bradley_distance=np.asarray([1.4], dtype=np.float32),
        nbfix_pairs=np.asarray([[1, 2]], dtype=np.int32),
        nbfix_sigma=np.asarray([1.5], dtype=np.float32),
        nbfix_epsilon=np.asarray([0.4], dtype=np.float32),
        nbfix_type_pairs=np.asarray([["A", "B"]], dtype=str),
        nbfix_type_sigma=np.asarray([1.6], dtype=np.float32),
        nbfix_type_epsilon=np.asarray([0.5], dtype=np.float32),
        virtual_site_parent_atoms=np.asarray([[0, 1, 2, 3]], dtype=np.int32),
        virtual_site_weights=np.asarray([[0.2, 0.3, 0.5, 0.0]], dtype=np.float32),
        virtual_site_types=np.asarray(["three_particle_average"], dtype=str),
        molecule_ids=np.asarray([0, 0, 1, 1], dtype=np.int32),
    )


def test_replicate_prepared_system_offsets_every_supported_index_and_parameter():
    source = _complete_prepared_fixture()
    replicated = replicate_prepared_system(
        source,
        (2, 2, 1),
        assignment_order=5,
        background_policy="uniform_neutralizing_plasma",
    )

    assert replicated.atom_count == 16
    np.testing.assert_allclose(replicated.cell_lengths, [20.0, 24.0, 14.0])
    np.testing.assert_allclose(replicated.positions[:4], source.positions)
    np.testing.assert_allclose(
        replicated.positions[4:8],
        source.positions + np.asarray([0.0, 12.0, 0.0], dtype=np.float32),
    )
    np.testing.assert_allclose(
        replicated.positions[8:12],
        source.positions + np.asarray([10.0, 0.0, 0.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(replicated.bonds, [[0, 1], [4, 5], [8, 9], [12, 13]])
    np.testing.assert_array_equal(
        replicated.virtual_site_parent_atoms,
        [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]],
    )
    for index_name in (
        "bonds",
        "angles",
        "dihedrals",
        "nonbonded_pairs",
        "rb_dihedrals",
        "constraints",
        "impropers",
        "nonbonded_exception_pairs",
        "charmm_cmap_terms",
        "urey_bradley_terms",
        "nbfix_pairs",
        "virtual_site_parent_atoms",
    ):
        assert np.asarray(getattr(replicated, index_name)).shape[0] == 4
    np.testing.assert_array_equal(replicated.bond_k, np.repeat(source.bond_k, 4))
    np.testing.assert_array_equal(replicated.charmm_cmap_grids, source.charmm_cmap_grids)
    np.testing.assert_array_equal(replicated.nbfix_type_pairs, source.nbfix_type_pairs)
    np.testing.assert_array_equal(replicated.pme_mesh_shape, [16, 20, 12])
    np.testing.assert_array_equal(replicated.pme_assignment_order, [5])
    assert replicated.pme_background_policy.tolist() == ["uniform_neutralizing_plasma"]
    assert len(set(replicated.chain_ids.tolist())) == 8
    assert replicated.metadata.artifact_version == ARTIFACT_VERSION
    assert replicated.metadata.selections["atom_count"] == 16
    assert replicated.metadata.compatibility_report["array_term_counts"]["harmonic_bond"] == 4
    assert replicated.metadata.compatibility_report["array_term_counts"]["pme"] == 1
    assert replicated.metadata.protocol_metadata["nonbonded"]["cutoff"] == 5.0
    np.testing.assert_array_equal(
        replicated.molecule_ids,
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7],
    )


def test_replicate_prepared_system_is_deterministic_and_does_not_mutate_source():
    source = _complete_prepared_fixture()
    source_arrays = {
        field.name: np.asarray(getattr(source, field.name)).copy()
        for field in fields(source)
        if field.name != "metadata"
    }
    source_metadata = source.metadata.to_json_dict()

    first = replicate_prepared_system(source, (2, 1, 1))
    second = replicate_prepared_system(source, (2, 1, 1))

    for field in fields(source):
        if field.name == "metadata":
            continue
        np.testing.assert_array_equal(getattr(first, field.name), getattr(second, field.name))
        np.testing.assert_array_equal(getattr(source, field.name), source_arrays[field.name])
    assert first.metadata.to_json_dict() == second.metadata.to_json_dict()
    assert source.metadata.to_json_dict() == source_metadata


def test_replicated_prepared_system_round_trips_with_global_arrays_retained(tmp_path):
    replicated = replicate_prepared_system(_complete_prepared_fixture(), (2, 1, 1))
    save_prepared_system(replicated, tmp_path)

    loaded = load_prepared_system(tmp_path)
    summary = prepared_supercell_summary(
        loaded,
        source_atom_count=4,
        replicas=(2, 1, 1),
    )

    assert loaded.atom_count == 8
    np.testing.assert_array_equal(loaded.charmm_cmap_grids, replicated.charmm_cmap_grids)
    np.testing.assert_array_equal(loaded.nbfix_type_pairs, replicated.nbfix_type_pairs)
    np.testing.assert_array_equal(loaded.molecule_ids, replicated.molecule_ids)
    assert summary["atom_count"] == 8
    assert summary["indexed_term_counts"]["bonds"] == 2


@pytest.mark.parametrize(
    "molecule_ids",
    [
        np.asarray([1, 1, 2, 2], dtype=np.int32),
        np.asarray([0, 0, 2, 2], dtype=np.int32),
        np.asarray([0.0, 0.0, 1.5, 1.5], dtype=np.float32),
        np.asarray([0, 1, 1], dtype=np.int32),
    ],
)
def test_prepared_system_rejects_invalid_molecule_membership(molecule_ids):
    with pytest.raises(ValueError, match="molecule_ids"):
        replace(_complete_prepared_fixture(), molecule_ids=molecule_ids).validate()


def test_replicate_prepared_system_rejects_triclinic_source():
    source = _complete_prepared_fixture()
    matrix = np.asarray([[10.0, 0.0, 0.0], [1.0, 12.0, 0.0], [0.0, 0.0, 14.0]])
    triclinic = replace(
        source,
        cell_matrix=matrix.astype(np.float32),
        cell_lengths=np.linalg.norm(matrix, axis=1).astype(np.float32),
    )
    triclinic.validate()

    with pytest.raises(PreparedSupercellError, match="orthorhombic"):
        replicate_prepared_system(triclinic, (2, 1, 1))


def test_charged_pme_prepare_blocks_missing_source_without_partial_output(tmp_path):
    out = tmp_path / "out"
    payload = prepare_payload(
        source=tmp_path / "missing",
        replicas=(2, 2, 1),
        assignment_order=5,
        background_policy="uniform_neutralizing_plasma",
        out=out,
    )

    assert payload["status"] == "blocked"
    assert payload["written"] is False
    assert payload["blockers"]
    assert not out.exists()


def test_charged_pme_prepare_writes_only_below_output_and_validates_counts(tmp_path):
    source_dir = tmp_path / "source"
    out = tmp_path / "result" / "prepared"
    save_prepared_system(_complete_prepared_fixture(), source_dir)

    payload = prepare_payload(
        source=source_dir,
        replicas=(2, 1, 1),
        assignment_order=5,
        background_policy="uniform_neutralizing_plasma",
        out=out,
    )

    assert payload["status"] == "ok"
    assert payload["summary"]["passed"] is True
    assert payload["summary"]["atom_count"] == 8
    assert Path(payload["summary_path"]).is_relative_to(out)
    assert load_prepared_system(out).atom_count == 8


def test_replicate_prepared_system_preserves_hmr_provenance_for_artifact_loader(tmp_path):
    from mlx_atomistic.artifacts import hmr_mass_array_sha256, load_prepared_mlx_artifact
    from mlx_atomistic.prep import apply_hydrogen_mass_repartitioning

    base = synthetic_prepared_system()
    metadata = replace(
        base.metadata,
        artifact_version=ARTIFACT_VERSION,
        units={
            "coordinates": "angstrom",
            "mass": "dalton",
            "charge": "elementary_charge",
            "energy": "kilojoule_per_mole",
            "time": "picosecond",
            "temperature": "kelvin",
        },
        parameter_source="hmr_supercell_fixture",
        protocol_metadata={"nonbonded": {"cutoff": 4.0}},
        compatibility_report={
            "production_force_field": True,
            "physical_units": True,
            "hydrogens_present": True,
            "hydrogen_count": 2,
            "supported_terms": ["harmonic_bond", "distance_constraint"],
            "required_terms": ["harmonic_bond", "distance_constraint"],
            "unsupported_terms": [],
        },
    )
    source = replace(
        base,
        metadata=metadata,
        symbols=np.asarray(["C", "H", "H"], dtype=str),
        atom_names=np.asarray(["C1", "H1", "H2"], dtype=str),
        atom_types=np.asarray(["C", "H", "H"], dtype=str),
        residue_names=np.asarray(["LIG", "LIG", "LIG"], dtype=str),
        residue_ids=np.asarray([1, 1, 1], dtype=np.int32),
        chain_ids=np.asarray(["A", "A", "A"], dtype=str),
        positions=np.asarray(
            [[0.5, 0.5, 0.5], [1.59, 0.5, 0.5], [0.5, 1.59, 0.5]],
            dtype=np.float32,
        ),
        velocities=np.zeros((3, 3), dtype=np.float32),
        masses=np.asarray([12.011, 1.008, 1.008], dtype=np.float32),
        charges=np.asarray([-0.2, 0.1, 0.1], dtype=np.float32),
        sigma=np.asarray([3.4, 2.5, 2.5], dtype=np.float32),
        epsilon=np.asarray([0.1, 0.0, 0.0], dtype=np.float32),
        bonds=np.asarray([[0, 1], [0, 2]], dtype=np.int32),
        bond_k=np.asarray([300.0, 300.0], dtype=np.float32),
        bond_length=np.asarray([1.09, 1.09], dtype=np.float32),
        constraints=np.asarray([[0, 1], [0, 2]], dtype=np.int32),
        constraint_distance=np.asarray([1.09, 1.09], dtype=np.float32),
        ligand_mask=np.asarray([True, True, True]),
        receptor_mask=np.asarray([False, False, False]),
        restraint_mask=np.asarray([False, False, False]),
        reference_positions=np.asarray(
            [[0.5, 0.5, 0.5], [1.59, 0.5, 0.5], [0.5, 1.59, 0.5]],
            dtype=np.float32,
        ),
        cell_lengths=np.asarray([10.0, 10.0, 10.0], dtype=np.float32),
        cell_matrix=np.diag([10.0, 10.0, 10.0]).astype(np.float32),
    )

    hmr_source = apply_hydrogen_mass_repartitioning(source, hydrogen_indices=[1, 2])
    replicated = replicate_prepared_system(hmr_source, (2, 1, 1))
    save_prepared_system(replicated, tmp_path)

    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    hmr_state = artifact.hmr_state
    assert artifact.hmr_original_masses.shape == (6,)
    assert hmr_state["selected_hydrogen_count"] == 4
    assert hmr_state["heavy_atom_count"] == 2
    assert hmr_state["original_masses_sha256"] == hmr_mass_array_sha256(
        np.tile(source.masses, 2)
    )
    assert hmr_state["transformed_masses_sha256"] == hmr_mass_array_sha256(replicated.masses)
    assert "original_masses" not in hmr_state
    assert "transformed_masses" not in hmr_state
    np.testing.assert_allclose(artifact.hmr_original_masses, np.tile(source.masses, 2))

    subset_source = apply_hydrogen_mass_repartitioning(source, hydrogen_indices=[2])
    subset_replicated = replicate_prepared_system(subset_source, (2, 1, 1))
    save_prepared_system(subset_replicated, tmp_path / "subset")
    subset_artifact = load_prepared_mlx_artifact(tmp_path / "subset", require_production=True)
    assert subset_artifact.hmr_state["policy"]["hydrogen_indices"] == [2, 5]
    assert subset_artifact.hmr_state["selected_hydrogen_count"] == 2

    legacy_source = replace(
        hmr_source,
        hmr_original_masses=np.asarray([], dtype=np.float64),
        metadata=replace(
            hmr_source.metadata,
            protocol_metadata={
                "nonbonded": {"cutoff": 4.0},
                "hydrogen_mass_repartitioning": {
                    "status": "represented_by_masses",
                    "policy": {
                        "kind": "hydrogen_mass_repartitioning",
                        "selection": "all_bonded_hydrogens",
                        "target_hydrogen_mass": 3.024,
                        "require_constraints": True,
                        "virtual_sites_supported": False,
                        "hydrogen_indices": [1, 2],
                    },
                    "original_masses": [float(v) for v in source.masses.tolist()],
                    "transformed_masses": [float(v) for v in hmr_source.masses.tolist()],
                    "selected_hydrogens": [
                        {"hydrogen_index": 1, "heavy_atom_index": 0},
                        {"hydrogen_index": 2, "heavy_atom_index": 0},
                    ],
                    "total_mass_before": float(np.sum(source.masses, dtype=np.float64)),
                    "total_mass_after": float(np.sum(hmr_source.masses, dtype=np.float64)),
                }
            },
        ),
    )
    legacy_replicated = replicate_prepared_system(legacy_source, (2, 1, 1))
    save_prepared_system(legacy_replicated, tmp_path / "legacy")
    legacy_artifact = load_prepared_mlx_artifact(tmp_path / "legacy", require_production=True)
    assert len(legacy_artifact.hmr_state["original_masses"]) == 6
    assert [r["hydrogen_index"] for r in legacy_artifact.hmr_state["selected_hydrogens"]] == [
        1,
        2,
        4,
        5,
    ]
    assert legacy_artifact.hmr_state["policy"]["hydrogen_indices"] == [1, 2, 4, 5]


def test_replicate_prepared_system_keeps_global_nbfix_type_override_count(tmp_path):
    from mlx_atomistic.artifacts import load_prepared_mlx_artifact

    base = synthetic_prepared_system()
    metadata = replace(
        base.metadata,
        artifact_version=ARTIFACT_VERSION,
        units={
            "coordinates": "angstrom",
            "mass": "dalton",
            "charge": "elementary_charge",
            "energy": "kilojoule_per_mole",
            "time": "picosecond",
            "temperature": "kelvin",
        },
        parameter_source="nbfix_supercell_fixture",
        protocol_metadata={"nonbonded": {"cutoff": 4.0}},
        compatibility_report={
            "production_force_field": True,
            "physical_units": True,
            "hydrogens_present": True,
            "hydrogen_count": 1,
            "supported_terms": ["harmonic_bond", "nbfix_pair_overrides"],
            "required_terms": ["harmonic_bond", "nbfix_pair_overrides"],
            "unsupported_terms": [],
            "term_counts": {"bonds": 1, "nbfix_pair_overrides": 1, "nbfix_type_pairs": 1},
            "array_term_counts": {"harmonic_bond": 1, "nbfix_pair_overrides": 1},
        },
    )
    source = replace(
        base,
        metadata=metadata,
        symbols=np.asarray(["O", "H"], dtype=str),
        atom_names=np.asarray(["O1", "H1"], dtype=str),
        atom_types=np.asarray(["O", "H"], dtype=str),
        residue_names=np.asarray(["LIG", "LIG"], dtype=str),
        residue_ids=np.asarray([1, 1], dtype=np.int32),
        chain_ids=np.asarray(["A", "A"], dtype=str),
        positions=np.asarray([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]], dtype=np.float32),
        velocities=np.zeros((2, 3), dtype=np.float32),
        masses=np.asarray([15.999, 1.008], dtype=np.float32),
        charges=np.asarray([-0.2, 0.2], dtype=np.float32),
        sigma=np.asarray([3.0, 2.5], dtype=np.float32),
        epsilon=np.asarray([0.2, 0.1], dtype=np.float32),
        bonds=np.asarray([[0, 1]], dtype=np.int32),
        bond_k=np.asarray([300.0], dtype=np.float32),
        bond_length=np.asarray([1.0], dtype=np.float32),
        ligand_mask=np.asarray([True, True]),
        receptor_mask=np.asarray([False, False]),
        restraint_mask=np.asarray([False, False]),
        reference_positions=np.asarray([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]], dtype=np.float32),
        cell_lengths=np.asarray([10.0, 10.0, 10.0], dtype=np.float32),
        cell_matrix=np.diag([10.0, 10.0, 10.0]).astype(np.float32),
        nbfix_type_pairs=np.asarray([["O", "H"]], dtype=str),
        nbfix_type_sigma=np.asarray([2.7], dtype=np.float32),
        nbfix_type_epsilon=np.asarray([0.15], dtype=np.float32),
    )

    replicated = replicate_prepared_system(source, (2, 2, 1))
    save_prepared_system(replicated, tmp_path)

    report = replicated.metadata.compatibility_report
    assert report["term_counts"]["nbfix_pair_overrides"] == 1
    assert report["term_counts"]["nbfix_type_pairs"] == 1
    assert report["array_term_counts"]["nbfix_pair_overrides"] == 1
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    assert artifact.arrays["nbfix_type_pairs"].tolist() == [["O", "H"]]


def test_replication_rejoins_wrapped_molecules_and_their_references():
    whole = _complete_prepared_fixture()
    # Two of the four atoms cross the x face of the 10-unit cell.
    shift = np.asarray([-0.7, 0.0, 0.0], dtype=np.float32)
    positions = whole.positions + shift
    wrapped = positions - np.asarray([10.0, 0.0, 0.0]) * np.floor(positions[:, :1] / 10.0)
    offset = np.asarray([[0.05, 0.0, 0.1]], dtype=np.float32)
    source = replace(
        whole,
        positions=wrapped.astype(np.float32),
        reference_positions=(positions + offset).astype(np.float32),
    )
    result = replicate_prepared_system(source, (2, 1, 1))

    # The virtual site joins all four atoms, so each replica is a rigid copy.
    copies = np.asarray(result.positions).reshape((2, 4, 3))
    expected = whole.positions - whole.positions[0]
    np.testing.assert_allclose(copies - copies[:, :1], np.stack([expected] * 2), atol=2e-6)
    np.testing.assert_allclose(copies[1] - copies[0], [[10.0, 0.0, 0.0]] * 4, atol=2e-6)
    # Every atom keeps its displacement from the restraint reference.
    held = np.asarray(result.reference_positions) - result.positions
    np.testing.assert_allclose(held, np.tile(offset, (8, 1)), atol=2e-6)
    np.testing.assert_array_equal(source.positions, wrapped.astype(np.float32))

    # Bonds, constraints and restraints cost the same in the larger cell.
    cells = [Cell(np.asarray(value.cell_lengths)) for value in (source, result)]
    for term in (
        lambda value: HarmonicBondPotential(value.bonds, value.bond_k, value.bond_length),
        lambda value: HarmonicBondPotential(
            value.constraints, np.full(len(value.constraints), 9.0), value.constraint_distance
        ),
        lambda value: PositionalRestraintPotential(
            value.reference_positions, np.ones(len(value.symbols), dtype=bool), k=3.0
        ),
    ):
        energies = [
            float(term(value).potential_energy(mx.array(value.positions), cell))
            for value, cell in zip((source, result), cells, strict=True)
        ]
        assert energies[1] == pytest.approx(2.0 * energies[0], rel=1e-4, abs=1e-6)
        # Continuous coordinates give the same energy without the cell.
        direct = float(term(result).potential_energy(mx.array(result.positions)))
        assert direct == pytest.approx(energies[1], rel=1e-4, abs=1e-6)

    # One replica keeps the source images exactly.
    single = replicate_prepared_system(source, (1, 1, 1))
    np.testing.assert_array_equal(single.positions, source.positions)
    np.testing.assert_array_equal(single.reference_positions, source.reference_positions)


def test_replication_refuses_a_molecule_bonded_to_its_own_image():
    source = _complete_prepared_fixture()
    positions = np.asarray(
        [[0.5, 0.5, 0.5], [3.9, 0.5, 0.5], [7.2, 0.5, 0.5], [1.0, 1.0, 0.5]], dtype=np.float32
    )
    periodic = replace(
        source,
        positions=positions,
        reference_positions=positions.copy(),
        bonds=np.asarray([[0, 1], [1, 2], [2, 0]], dtype=np.int32),
        bond_k=np.full(3, 100.0, dtype=np.float32),
        bond_length=np.full(3, 3.3, dtype=np.float32),
    )
    with pytest.raises(PreparedSupercellError, match="bonded to its own periodic image"):
        replicate_prepared_system(periodic, (2, 1, 1))
