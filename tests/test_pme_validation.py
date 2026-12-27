from __future__ import annotations

import numpy as np
import pytest

from mlx_atomistic.benchmarks.pme_validation import (
    PMEManifestMismatchError,
    array_hash,
    force_error_metrics,
    manifest_hash,
    manifest_mismatches,
    require_matching_manifest,
)


def test_charged_pme_force_metrics_include_absolute_and_normalized_errors():
    reference = np.asarray([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    candidate = reference + np.asarray([[0.2, 0.0, 0.0], [0.0, -0.1, 0.0]])

    metrics = force_error_metrics(
        candidate,
        reference,
        candidate_energy=-9.0,
        reference_energy=-10.0,
    )

    assert metrics.rms_absolute_kj_mol_nm == pytest.approx(
        np.sqrt((0.2**2 + 0.1**2) / 6.0)
    )
    assert metrics.maximum_absolute_kj_mol_nm == pytest.approx(0.2)
    assert metrics.normalized_rms == pytest.approx(0.1)
    assert metrics.normalized_maximum == pytest.approx(0.1)
    assert metrics.energy_error_per_atom_kj_mol == pytest.approx(0.5)
    assert metrics.relative_energy_error == pytest.approx(0.1)


def test_charged_pme_force_metrics_fail_closed_for_zero_references():
    zeros = np.zeros((2, 3))

    with pytest.raises(ValueError, match="non-zero reference force"):
        force_error_metrics(
            zeros,
            zeros,
            candidate_energy=1.0,
            reference_energy=1.0,
        )
    with pytest.raises(ValueError, match="non-zero reference energy"):
        force_error_metrics(
            np.ones((2, 3)),
            np.ones((2, 3)),
            candidate_energy=0.0,
            reference_energy=0.0,
        )


def test_charged_pme_array_hash_tracks_dtype_shape_and_values():
    values = np.asarray([[1.0, 2.0]], dtype=np.float32)

    assert array_hash(values) == array_hash(values.copy())
    assert array_hash(values) != array_hash(values.astype(np.float64))
    assert array_hash(values) != array_hash(values.reshape(2, 1))


def test_charged_pme_manifest_matching_is_fail_closed():
    candidate = {
        "workload": {"atom_count": 4},
        "pme": {"mesh_shape": [16, 16, 16], "background_policy": "plasma"},
    }
    reference = {
        "workload": {"atom_count": 4},
        "pme": {"mesh_shape": [16, 16, 16], "background_policy": "plasma"},
    }
    fields = (
        "workload.atom_count",
        "pme.mesh_shape",
        "pme.background_policy",
    )

    require_matching_manifest(candidate, reference, fields=fields)
    mismatches = manifest_mismatches(
        candidate,
        {**reference, "pme": {**reference["pme"], "mesh_shape": [32, 16, 16]}},
        fields=fields,
    )

    assert list(mismatches) == ["pme.mesh_shape"]
    with pytest.raises(PMEManifestMismatchError, match="pme.mesh_shape") as exc_info:
        require_matching_manifest(
            candidate,
            {**reference, "pme": {"background_policy": "plasma"}},
            fields=fields,
        )
    assert exc_info.value.mismatches["pme.mesh_shape"]["reference_present"] is False


def test_charged_pme_manifest_hash_is_order_independent():
    first = {"pme": {"mesh": [8, 8, 8], "alpha": 0.35}, "atoms": 4}
    second = {"atoms": 4, "pme": {"alpha": 0.35, "mesh": [8, 8, 8]}}

    assert manifest_hash(first) == manifest_hash(second)


def _fp64_pme_fixture():
    from mlx_atomistic.pme import PMEConfig

    positions = np.asarray(
        [
            [1.0, 1.0, 1.0],
            [2.4, 1.3, 1.0],
            [1.5, 2.5, 1.2],
        ],
        dtype=np.float64,
    )
    charges = np.asarray([0.6, -0.4, -0.2], dtype=np.float64)
    cell = np.diag([10.0, 10.0, 10.0]).astype(np.float64)
    config = PMEConfig(mesh_shape=(8, 8, 8), alpha=0.4, real_cutoff=3.0)
    return positions, charges, cell, config


@pytest.mark.parametrize(
    ("bad_pairs", "match"),
    [
        (np.asarray([[-1, 0]], dtype=np.int32), r"outside \[0, n_atoms\)"),
        (np.asarray([[0, -2]], dtype=np.int32), r"outside \[0, n_atoms\)"),
        (np.asarray([[0, 3]], dtype=np.int32), r"outside \[0, n_atoms\)"),
        (np.asarray([[4, 1]], dtype=np.int32), r"outside \[0, n_atoms\)"),
        (np.asarray([0, 1], dtype=np.int32), r"shape \(n_pairs, 2\)"),
        (np.asarray([[0, 1, 2]], dtype=np.int32), r"shape \(n_pairs, 2\)"),
        (np.asarray([], dtype=np.int32), r"shape \(n_pairs, 2\)"),
        (np.asarray([[True, False]], dtype=bool), "integer atom indices"),
        (np.asarray([[0.5, 1.0]], dtype=np.float64), "integer atom indices"),
        (np.asarray([[np.nan, 0.0]], dtype=np.float64), "integer atom indices"),
    ],
)
def test_pme_fp64_direct_space_pairs_rejects_invalid_indices_and_shapes(bad_pairs, match):
    from mlx_atomistic.pme import pme_coulomb_energy_forces_virial

    positions, charges, cell, config = _fp64_pme_fixture()
    with pytest.raises(ValueError, match=match):
        pme_coulomb_energy_forces_virial(
            positions,
            charges,
            cell,
            config=config,
            direct_space_pairs=bad_pairs,
            precision="float64",
        )


@pytest.mark.parametrize("bad_index", [-1, 3])
def test_pme_fp64_direct_space_neighbor_blocks_rejects_out_of_bounds_indices(bad_index):
    import mlx.core as mx

    from mlx_atomistic.neighbors import NeighborBlocks
    from mlx_atomistic.pme import pme_coulomb_energy_forces_virial

    positions, charges, cell, config = _fp64_pme_fixture()
    blocks = NeighborBlocks(
        left=mx.array([[bad_index, 0]], dtype=mx.int32),
        right=mx.array([[1, 2]], dtype=mx.int32),
        valid_mask=mx.array([[True, False]], dtype=mx.bool_),
        block_size=2,
        candidate_count=2,
        compact_pair_count=1,
    )
    with pytest.raises(ValueError, match=r"outside \[0, n_atoms\)"):
        pme_coulomb_energy_forces_virial(
            positions,
            charges,
            cell,
            config=config,
            direct_space_pairs=blocks,
            precision="float64",
        )


def test_pme_fp64_direct_space_pairs_valid_and_empty_controls():
    import mlx.core as mx

    from mlx_atomistic.neighbors import NeighborBlocks
    from mlx_atomistic.pme import pme_coulomb_energy_forces_virial

    positions, charges, cell, config = _fp64_pme_fixture()
    dense_energy, dense_forces, dense_virial, dense_components = pme_coulomb_energy_forces_virial(
        positions,
        charges,
        cell,
        config=config,
        direct_space_pairs=None,
        precision="float64",
    )
    valid_pairs = np.asarray([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
    pair_energy, pair_forces, pair_virial, pair_components = pme_coulomb_energy_forces_virial(
        positions,
        charges,
        cell,
        config=config,
        direct_space_pairs=valid_pairs,
        precision="float64",
    )
    assert pair_energy == pytest.approx(dense_energy, rel=0.0, abs=1e-12)
    np.testing.assert_allclose(pair_forces, dense_forces, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(pair_virial, dense_virial, rtol=0.0, atol=1e-12)
    assert pair_components["coulomb_real"] == pytest.approx(
        dense_components["coulomb_real"], rel=0.0, abs=1e-12
    )

    # Padded invalid slots in NeighborBlocks are ignored while valid slots match dense FP64.
    valid_blocks = NeighborBlocks(
        left=mx.array([[0, 0], [1, -1]], dtype=mx.int32),
        right=mx.array([[1, 2], [2, 99]], dtype=mx.int32),
        valid_mask=mx.array([[True, True], [True, False]], dtype=mx.bool_),
        block_size=2,
        candidate_count=4,
        compact_pair_count=3,
    )
    block_energy, block_forces, block_virial, _ = pme_coulomb_energy_forces_virial(
        positions,
        charges,
        cell,
        config=config,
        direct_space_pairs=valid_blocks,
        precision="float64",
    )
    assert block_energy == pytest.approx(dense_energy, rel=0.0, abs=1e-12)
    np.testing.assert_allclose(block_forces, dense_forces, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(block_virial, dense_virial, rtol=0.0, atol=1e-12)

    empty_pairs = np.empty((0, 2), dtype=np.int32)
    empty_energy, empty_forces, empty_virial, empty_components = pme_coulomb_energy_forces_virial(
        positions,
        charges,
        cell,
        config=config,
        direct_space_pairs=empty_pairs,
        precision="float64",
    )
    assert empty_components["coulomb_real"] == 0.0
    assert empty_energy == pytest.approx(
        dense_energy - dense_components["coulomb_real"], rel=0.0, abs=1e-12
    )
    assert empty_forces.shape == (3, 3)
    assert empty_virial.shape == (3, 3)
    assert np.all(np.isfinite(empty_forces))
    assert np.all(np.isfinite(empty_virial))
