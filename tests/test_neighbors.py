import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import cell_list as cell_list_module
from mlx_atomistic.cell_list import build_periodic_cell_list, build_periodic_pair_list
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.forcefields import NonbondedPotential
from mlx_atomistic.initialize import fcc_lattice, thermal_velocities
from mlx_atomistic.interaction_engine import _cell_atom_order
from mlx_atomistic.md import LennardJonesPotential, simulate
from mlx_atomistic.neighbors import (
    _MLX_CELL_TILE_REBUILD_PROFILE_STAGES,
    NeighborListManager,
    NeighborTiles,
    _MLXCellTileRebuildProfiler,
    _profile_mlx_cell_tile_rebuilds,
    _spatial_cell_pair_tasks,
    _spatial_cell_pair_template,
    build_neighbor_list,
)
from mlx_atomistic.nonbonded import estimate_dense_nonbonded_bytes


def _block_pair_set(neighbors):
    blocks = neighbors.blocks
    assert blocks is not None
    valid = np.asarray(blocks.valid_mask).reshape(-1)
    left = np.asarray(blocks.left).reshape(-1)[valid]
    right = np.asarray(blocks.right).reshape(-1)[valid]
    return {tuple(pair) for pair in np.stack((left, right), axis=1).tolist()}


def _neighbor_pair_set(neighbors):
    if neighbors.tiles is not None:
        return {tuple(pair) for pair in np.asarray(neighbors.tiles.materialize_pairs()).tolist()}
    if neighbors.blocks is not None:
        return _block_pair_set(neighbors)
    return {tuple(pair) for pair in np.asarray(neighbors.pairs).tolist()}


def test_mlx_cell_tile_rebuild_profiler_reports_stages_and_inventories():
    profiler = _MLXCellTileRebuildProfiler()
    for name in _MLX_CELL_TILE_REBUILD_PROFILE_STAGES:
        profiler.record_stage(name, 0.1)
    profiler.record_build(
        0.9,
        inventory={
            "atom_count": 100,
            "cell_count": 27,
            "coarse_candidate_tile_count": 200,
            "exact_tile_count": 150,
            "exact_pair_count": 900,
            "force_column_count": 400,
            "force_group_count": 20,
        },
    )

    report = profiler.report()

    assert report["schema"] == "mlx_atomistic.mlx_cell_tile_rebuild_profile.v1"
    assert report["stage_order"] == list(_MLX_CELL_TILE_REBUILD_PROFILE_STAGES)
    assert report["rebuild_count"] == 1
    assert report["reconciled"] is True
    assert report["stages"]["candidate_membership"]["median_seconds"] == pytest.approx(0.1)
    assert report["inventories"]["exact_tile_count"] == {
        "minimum": 150,
        "median": 150.0,
        "maximum": 150,
    }


def test_mlx_cell_tile_rebuild_profiling_context_rejects_nesting():
    with _profile_mlx_cell_tile_rebuilds() as profiler:
        assert isinstance(profiler, _MLXCellTileRebuildProfiler)
        with pytest.raises(
            RuntimeError, match="cannot be nested"
        ), _profile_mlx_cell_tile_rebuilds():
            pass

    with _profile_mlx_cell_tile_rebuilds() as next_profiler:
        assert next_profiler is not profiler


def test_spatial_cell_pair_template_reuses_fixed_geometry_without_stale_counts():
    _spatial_cell_pair_template.cache_clear()
    n_cells = (3, 2, 2)
    widths = np.asarray([1.0, 1.5, 2.0], dtype=np.float64)
    first_counts = np.ones((12,), dtype=np.int32)
    first_left, first_right, first_candidates = _spatial_cell_pair_tasks(
        first_counts,
        n_cells,
        widths,
        search_radius=1.2,
    )
    second_counts = first_counts.copy()
    second_counts[0] = 3
    second_left, second_right, second_candidates = _spatial_cell_pair_tasks(
        second_counts,
        n_cells,
        widths,
        search_radius=1.2,
    )
    dense_counts = np.full((12,), 2, dtype=np.int32)
    dense_left, dense_right, dense_candidates = _spatial_cell_pair_tasks(
        dense_counts,
        n_cells,
        widths,
        search_radius=1.2,
    )

    cached_left, cached_right, cached_same = _spatial_cell_pair_template(
        n_cells,
        tuple(float(value) for value in widths),
        1.2,
    )
    cache = _spatial_cell_pair_template.cache_info()
    assert cache.misses == 1
    assert cache.hits == 3
    assert not cached_left.flags.writeable
    assert not cached_right.flags.writeable
    assert not cached_same.flags.writeable
    assert dense_left is cached_left
    assert dense_right is cached_right
    np.testing.assert_array_equal(
        dense_candidates,
        np.where(cached_same, 1, 4),
    )
    np.testing.assert_array_equal(cached_same, cached_left == cached_right)
    first_pairs = set(zip(first_left.tolist(), first_right.tolist(), strict=True))
    second_pairs = set(zip(second_left.tolist(), second_right.tolist(), strict=True))
    assert first_pairs < second_pairs
    assert (0, 0) not in first_pairs
    assert (0, 0) in second_pairs
    assert int(np.sum(first_candidates)) != int(np.sum(second_candidates))


def test_neighbor_tiles_materialize_exact_cutoff_plus_skin_membership():
    rng = np.random.default_rng(21)
    positions = rng.uniform(0.0, 6.0, size=(24, 3)).astype(np.float32)
    cell = Cell.cubic(6.0)
    oracle = build_neighbor_list(
        positions,
        cell,
        cutoff=1.0,
        skin=0.4,
        backend="periodic_cell_list",
    )
    neighbors = build_neighbor_list(
        positions,
        cell,
        cutoff=1.0,
        skin=0.4,
        backend="mlx_cell_tiles",
    )

    tiles = neighbors.tiles
    assert isinstance(tiles, NeighborTiles)
    assert not neighbors.diagnostic_pairs_materialized
    assert neighbors.materialized_diagnostic_pairs is None
    assert neighbors.estimated_pair_bytes == tiles.estimated_bytes
    assert neighbors.estimated_compact_pair_bytes == 0
    np.testing.assert_array_equal(
        np.asarray(tiles.materialize_pairs()),
        np.asarray(oracle.pairs),
    )
    materialized = np.asarray(tiles.materialize_pairs())
    assert np.all(materialized[:, 0] < materialized[:, 1])
    assert np.unique(materialized, axis=0).shape[0] == materialized.shape[0]
    np.testing.assert_array_equal(
        np.asarray(neighbors.diagnostic_pairs),
        np.asarray(oracle.pairs),
    )
    assert neighbors.diagnostic_pairs_materialized
    assert neighbors.diagnostic_pairs is neighbors.materialized_diagnostic_pairs
    assert neighbors.interactions is neighbors.diagnostic_pairs
    assert neighbors.force_candidates(prefer_tiles=False) is neighbors.diagnostic_pairs
    assert neighbors.force_candidates(prefer_tiles=True) is tiles
    assert neighbors.backend == "mlx_cell_tiles"
    assert neighbors.representation_kind == "tiles"
    assert neighbors.pair_count == oracle.pair_count
    assert neighbors.compact_pair_count == oracle.pair_count
    assert neighbors.candidate_count == tiles.raw_candidate_count
    assert neighbors.candidate_count >= neighbors.compact_pair_count
    assert neighbors.estimated_pair_bytes == tiles.estimated_bytes + oracle.pair_count * 8
    assert neighbors.compaction_backend == "cpu_vectorized_tile_membership_mask"
    assert tiles.block_size == 4
    assert tiles.exact_pair_count == oracle.pair_count
    assert tiles.padded_lane_count == tiles.tile_count * 16
    assert tiles.padding_waste_count == tiles.padded_lane_count - oracle.pair_count
    assert 0.0 <= tiles.padding_waste_fraction < 1.0
    assert tiles.generation == 0
    assert np.all(np.any(np.asarray(tiles.member_mask) != 0, axis=1))


def test_neighbor_tiles_same_cell_blocks_use_exact_unique_upper_triangle():
    positions = np.stack(
        (
            np.linspace(0.10, 0.46, 10, dtype=np.float32),
            np.full((10,), 0.1, dtype=np.float32),
            np.full((10,), 0.1, dtype=np.float32),
        ),
        axis=1,
    )
    neighbors = build_neighbor_list(
        positions,
        Cell.cubic(16.0),
        cutoff=2.0,
        skin=0.0,
        backend="mlx_cell_tiles",
    )

    tiles = neighbors.tiles
    assert tiles is not None
    expected = np.asarray(
        [(left, right) for left in range(10) for right in range(left + 1, 10)],
        dtype=np.int32,
    )
    np.testing.assert_array_equal(np.asarray(tiles.materialize_pairs()), expected)
    np.testing.assert_array_equal(
        np.asarray(tiles.tile_blocks),
        np.asarray(
            [[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]],
            dtype=np.int32,
        ),
    )
    assert tiles.atom_blocks.shape == (3, 4)
    assert tiles.tile_count == 6
    assert tiles.exact_pair_count == 45
    assert tiles.raw_candidate_count == 45
    assert tiles.padded_lane_count == 96


def test_neighbor_tiles_membership_uses_cutoff_plus_skin_not_force_cutoff():
    positions = np.asarray(
        [
            [0.1, 0.1, 0.1],
            [1.3, 0.1, 0.1],
            [1.8, 0.1, 0.1],
        ],
        dtype=np.float32,
    )
    cell = Cell.cubic(8.0)
    neighbors = build_neighbor_list(
        positions,
        cell,
        cutoff=1.0,
        skin=0.3,
        backend="mlx_cell_tiles",
    )
    force_cutoff = build_neighbor_list(
        positions,
        cell,
        cutoff=1.0,
        skin=0.0,
        backend="periodic_cell_list",
    )

    assert _neighbor_pair_set(neighbors) == {(0, 1), (1, 2)}
    assert _neighbor_pair_set(force_cutoff) == {(1, 2)}


@pytest.mark.parametrize(
    "positions",
    [
        np.empty((0, 3), dtype=np.float32),
        np.asarray([[0.1, 0.1, 0.1]], dtype=np.float32),
        np.asarray(
            [[0.05, 0.1, 0.1], [7.95, 0.1, 0.1], [4.0, 4.0, 4.0]],
            dtype=np.float32,
        ),
        np.asarray(
            [[0.1, 0.1, 0.1], [0.7, 0.1, 0.1], [6.5, 6.5, 6.5]],
            dtype=np.float32,
        ),
    ],
    ids=["empty", "partial", "periodic-boundary", "sparse"],
)
def test_neighbor_tiles_dual_representation_matches_compact_oracle(positions):
    cell = Cell.cubic(8.0)
    oracle = build_neighbor_list(
        positions,
        cell,
        cutoff=1.0,
        skin=0.2,
        backend="mlx_cell_pairs",
    )
    neighbors = build_neighbor_list(
        positions,
        cell,
        cutoff=1.0,
        skin=0.2,
        backend="mlx_cell_tiles",
    )

    assert neighbors.tiles is not None
    assert neighbors.diagnostic_pairs.dtype == mx.int32
    np.testing.assert_array_equal(
        np.asarray(neighbors.diagnostic_pairs),
        np.asarray(oracle.diagnostic_pairs),
    )
    np.testing.assert_array_equal(
        np.asarray(neighbors.tiles.materialize_pairs()),
        np.asarray(oracle.diagnostic_pairs),
    )
    assert neighbors.tiles.exact_pair_count == oracle.compact_pair_count


def test_neighbor_tile_manager_assigns_monotonic_rebuild_generations():
    positions = np.asarray(
        [[0.2, 0.2, 0.2], [0.9, 0.2, 0.2], [3.0, 0.2, 0.2]],
        dtype=np.float32,
    )
    manager = NeighborListManager(
        Cell.cubic(6.0),
        cutoff=1.0,
        skin=0.4,
        backend="mlx_cell_tiles",
    )

    first = manager.update(positions)
    small_move = positions.copy()
    small_move[0, 0] += 0.1
    current = manager.update(small_move)
    large_move = positions.copy()
    large_move[0, 0] += 0.25
    second = manager.update(large_move)

    assert first.tiles is not None
    assert second.tiles is not None
    assert current is first
    assert first.tiles.generation == 1
    assert second.tiles.generation == 2
    assert second is not first
    assert manager.rebuild_count == 2


def test_neighbor_list_has_unique_expected_pairs():
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    neighbors = build_neighbor_list(positions, Cell.cubic(8.0), cutoff=1.5, skin=0.0)
    pairs = np.array(neighbors.pairs)

    assert pairs.tolist() == [[0, 1]]
    assert neighbors.backend == "periodic_cell_list"
    assert neighbors.representation_kind == "pairs"
    assert neighbors.candidate_count is not None
    assert neighbors.candidate_count >= neighbors.compact_pair_count
    assert neighbors.compact_pair_count == neighbors.pair_count
    assert neighbors.candidate_waste_count is not None
    assert neighbors.candidate_waste_fraction is not None
    assert neighbors.compaction_backend == "cpu_distance_filter"
    assert neighbors.fallback_reason is None
    assert neighbors.estimated_pair_bytes == 8
    assert neighbors.estimated_compact_pair_bytes == 8
    assert neighbors.estimated_candidate_bytes >= 0
    assert neighbors.estimated_cell_list_bytes > 0


def test_cell_candidate_is_isolated_until_explicit_commit():
    positions = np.asarray(
        [[0.2, 0.2, 0.2], [1.0, 0.2, 0.2], [3.5, 0.2, 0.2]],
        dtype=np.float32,
    )
    cell = Cell.cubic(6.0)
    manager = NeighborListManager(cell, cutoff=1.5, skin=0.2)
    original_neighbors = manager.update(positions)
    original_reference = manager.reference_positions
    original_rebuild_count = manager.rebuild_count
    candidate_cell = Cell.orthorhombic([6.1, 6.0, 6.0])

    candidate = manager.build_cell_candidate(positions, candidate_cell)

    assert manager.cell is cell
    assert manager.neighbor_list is original_neighbors
    assert manager.reference_positions is original_reference
    assert manager.rebuild_count == original_rebuild_count
    assert candidate.cell is candidate_cell
    assert candidate.neighbor_list is not original_neighbors
    assert candidate.rebuild_count == original_rebuild_count + 1

    manager.commit_cell_candidate(candidate)

    assert manager.cell is candidate_cell
    assert manager.neighbor_list is candidate.neighbor_list
    assert manager.reference_positions is candidate.reference_positions
    assert manager.rebuild_count == candidate.rebuild_count


def test_neighbor_backend_validation_rejects_unknown_backend():
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    cell = Cell.cubic(4.0)

    with pytest.raises(ValueError, match="unknown neighbor backend"):
        build_neighbor_list(positions, cell, cutoff=1.5, backend="bad")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="unknown neighbor backend"):
        NeighborListManager(cell, cutoff=1.5, backend="bad")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="unknown neighbor check backend"):
        NeighborListManager(  # type: ignore[arg-type]
            cell,
            cutoff=1.5,
            displacement_check_backend="bad",
        )


def test_mlx_dense_pairs_matches_periodic_cell_list_pairs_ignoring_order():
    positions = np.array(
        [
            [0.05, 0.05, 0.05],
            [0.35, 0.05, 0.05],
            [1.85, 0.05, 0.05],
            [1.85, 1.85, 1.85],
            [1.1, 1.1, 0.05],
        ],
        dtype=np.float32,
    )
    cell = Cell.cubic(2.0)

    oracle = build_neighbor_list(positions, cell, cutoff=0.45, skin=0.0)
    candidate = build_neighbor_list(
        positions,
        cell,
        cutoff=0.45,
        skin=0.0,
        backend="mlx_dense_pairs",
    )

    assert {tuple(pair) for pair in np.asarray(candidate.pairs).tolist()} == {
        tuple(pair) for pair in np.asarray(oracle.pairs).tolist()
    }
    assert candidate.backend == "mlx_dense_pairs"
    assert candidate.representation_kind == "pairs"
    assert candidate.candidate_count == positions.shape[0] * (positions.shape[0] - 1) // 2
    assert candidate.compact_pair_count == candidate.pair_count
    assert candidate.candidate_waste_count == candidate.candidate_count - candidate.pair_count
    assert candidate.candidate_waste_fraction is not None
    assert candidate.candidate_waste_fraction > 0.0
    assert candidate.estimated_pair_bytes == candidate.pair_count * 8
    assert candidate.estimated_compact_pair_bytes == candidate.compact_pair_count * 8
    assert candidate.estimated_candidate_bytes > 0
    assert candidate.estimated_cell_list_bytes == 0
    assert candidate.compaction_backend == "cpu_argwhere"
    assert candidate.fallback_reason == "mlx_argwhere_or_nonzero_unavailable"


def test_mlx_cell_pairs_matches_periodic_cell_list_pairs_ignoring_order():
    rng = np.random.default_rng(7)
    positions = rng.uniform(0.0, 8.0, size=(96, 3)).astype(np.float32)
    cell = Cell.cubic(8.0)

    oracle = build_neighbor_list(positions, cell, cutoff=1.4, skin=0.2)
    candidate = build_neighbor_list(
        positions,
        cell,
        cutoff=1.4,
        skin=0.2,
        backend="mlx_cell_pairs",
    )

    assert {tuple(pair) for pair in np.asarray(candidate.pairs).tolist()} == {
        tuple(pair) for pair in np.asarray(oracle.pairs).tolist()
    }
    assert candidate.backend == "mlx_cell_pairs"
    assert candidate.representation_kind == "pairs"
    assert candidate.candidate_count is not None
    assert candidate.candidate_count < positions.shape[0] * (positions.shape[0] - 1) // 2
    assert candidate.compact_pair_count == candidate.pair_count
    assert candidate.candidate_waste_count == candidate.candidate_count - candidate.pair_count
    assert candidate.candidate_waste_fraction is not None
    assert candidate.estimated_pair_bytes == candidate.pair_count * 8
    assert candidate.estimated_candidate_bytes > 0
    assert candidate.estimated_cell_list_bytes > 0
    assert candidate.compaction_backend == "cpu_argwhere"
    assert candidate.fallback_reason is None


def test_mlx_cell_blocks_cover_periodic_cell_list_pairs_without_compaction():
    rng = np.random.default_rng(17)
    positions = rng.uniform(0.0, 8.0, size=(96, 3)).astype(np.float32)
    cell = Cell.cubic(8.0)

    oracle = build_neighbor_list(positions, cell, cutoff=1.4, skin=0.2)
    candidate = build_neighbor_list(
        positions,
        cell,
        cutoff=1.4,
        skin=0.2,
        backend="mlx_cell_blocks",
        block_size=32,
    )

    assert {tuple(pair) for pair in np.asarray(oracle.pairs).tolist()} <= _block_pair_set(candidate)
    assert candidate.backend == "mlx_cell_blocks"
    assert candidate.representation_kind == "blocks"
    assert candidate.blocks is not None
    assert candidate.interactions is candidate.blocks
    np.testing.assert_array_equal(
        np.asarray(candidate.diagnostic_pairs),
        np.asarray(oracle.pairs),
    )
    assert candidate.pair_count >= oracle.pair_count
    assert candidate.compact_pair_count == oracle.pair_count
    assert candidate.candidate_count == candidate.pair_count
    assert candidate.candidate_waste_count == candidate.candidate_count - oracle.pair_count
    assert candidate.candidate_waste_fraction is not None
    assert candidate.estimated_pair_bytes == (
        candidate.blocks.estimated_bytes + oracle.pair_count * 8
    )
    assert candidate.stats is not None
    assert candidate.stats.estimated_pair_bytes == candidate.estimated_pair_bytes
    assert candidate.estimated_compact_pair_bytes == oracle.pair_count * 8
    assert candidate.estimated_candidate_bytes == candidate.blocks.estimated_bytes
    assert candidate.compaction_backend is None
    assert candidate.fallback_reason is None


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("skew", [False, True])
def test_periodic_candidates_counted_in_one_bin_pass(monkeypatch, workers, skew):
    from mlx_atomistic import neighbors as neighbors_module

    # Two occupied bins, with aliased periodic offsets. The first has 3
    # atoms, the second 2, so the three visits emit 3, 6 and 1 candidates.
    cell = Cell.triclinic([[4, 0, 0], [0.5, 4, 0], [0, 0, 4]]) if skew else Cell.cubic(4)
    positions = np.array([[x, 0.1, 0.1] for x in (0.2, 0.5, 1.1, 2.4, 3.3)], dtype=np.float32)
    calls = 0

    def counted_build(*args, **kwargs):
        nonlocal calls
        calls += 1
        return build_periodic_cell_list(*args, **kwargs)

    monkeypatch.setattr(cell_list_module, "build_periodic_cell_list", counted_build)
    monkeypatch.setattr(neighbors_module, "build_periodic_cell_list", counted_build)
    neighbors = build_neighbor_list(
        positions, cell, cutoff=1.75, skin=0.0, backend="periodic_cell_list", max_workers=workers,
    )
    assert calls == 1
    assert neighbors.candidate_count == 10
    assert neighbors.estimated_candidate_bytes == 6 * (3 * 4 + 1)
    assert neighbors.compaction_backend == "cpu_distance_filter"
    np.testing.assert_array_equal(
        neighbors.pairs, [[0, 1], [0, 2], [0, 4], [1, 2], [1, 4], [2, 3], [3, 4]],
    )


def test_staged_neighbor_metadata_reports_candidate_waste_for_all_cell_backends():
    positions = np.array(
        [
            [0.1, 0.1, 0.1],
            [0.6, 0.1, 0.1],
            [2.5, 0.1, 0.1],
        ],
        dtype=np.float32,
    )
    cell = Cell.cubic(4.0)

    cpu = build_neighbor_list(
        positions,
        cell,
        cutoff=1.1,
        skin=0.0,
        backend="periodic_cell_list",
    )
    mlx_pairs = build_neighbor_list(
        positions,
        cell,
        cutoff=1.1,
        skin=0.0,
        backend="mlx_cell_pairs",
    )
    mlx_blocks = build_neighbor_list(
        positions,
        cell,
        cutoff=1.1,
        skin=0.0,
        backend="mlx_cell_blocks",
        block_size=2,
    )

    expected_pairs = {(0, 1)}
    assert _neighbor_pair_set(cpu) == expected_pairs
    assert _neighbor_pair_set(mlx_pairs) == expected_pairs
    assert expected_pairs <= _block_pair_set(mlx_blocks)

    for neighbors in (cpu, mlx_pairs, mlx_blocks):
        assert neighbors.candidate_count == 3
        assert neighbors.compact_pair_count == 1
        assert neighbors.candidate_waste_count == 2
        assert neighbors.candidate_waste_fraction == pytest.approx(2.0 / 3.0)
        assert neighbors.estimated_candidate_bytes > 0
        assert neighbors.estimated_compact_pair_bytes == 8
        assert neighbors.fallback_reason is None

    assert cpu.backend == "periodic_cell_list"
    assert cpu.compaction_backend == "cpu_distance_filter"
    assert mlx_pairs.backend == "mlx_cell_pairs"
    assert mlx_pairs.compaction_backend == "cpu_argwhere"
    assert mlx_blocks.backend == "mlx_cell_blocks"
    assert mlx_blocks.compaction_backend is None
    assert mlx_blocks.pair_count == 3


def test_mlx_dense_pairs_fails_closed_for_large_candidate_sets():
    positions = np.zeros((5, 3), dtype=np.float32)
    cell = Cell.cubic(4.0)

    with pytest.raises(ValueError, match="fallback_backend=periodic_cell_list"):
        build_neighbor_list(
            positions,
            cell,
            cutoff=1.5,
            backend="mlx_dense_pairs",
            max_mlx_dense_atoms=4,
        )


def test_triclinic_dense_neighbor_pairs_use_minimum_image():
    matrix = np.array(
        [
            [4.0, 0.0, 0.0],
            [1.0, 3.0, 0.0],
            [0.5, 0.25, 2.0],
        ],
        dtype=np.float32,
    )
    cell = Cell.triclinic(matrix)
    positions = (
        np.array(
            [
                [0.95, 0.5, 0.5],
                [0.05, 0.5, 0.5],
                [0.5, 0.5, 0.5],
            ],
            dtype=np.float32,
        )
        @ matrix
    )

    neighbors = build_neighbor_list(
        positions,
        cell,
        cutoff=0.6,
        skin=0.0,
        backend="mlx_dense_pairs",
    )

    assert _neighbor_pair_set(neighbors) == {(0, 1)}


@pytest.mark.parametrize(
    "backend",
    [
        "mlx_cell_pairs",
        "mlx_cell_blocks",
        "mlx_cell_tiles",
    ],
)
def test_triclinic_compact_neighbor_backends_fail_closed(backend):
    cell = Cell.triclinic(
        [
            [4.0, 0.0, 0.0],
            [1.0, 3.0, 0.0],
            [0.5, 0.25, 2.0],
        ]
    )
    positions = np.zeros((2, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="triclinic"):
        build_neighbor_list(
            positions,
            cell,
            cutoff=0.6,
            skin=0.0,
            backend=backend,  # type: ignore[arg-type]
        )


def test_triclinic_periodic_cell_list_matches_dense_pairs():
    matrix = np.array(
        [
            [8.0, 0.0, 0.0],
            [2.4, 7.2, 0.0],
            [1.2, -1.6, 6.8],
        ],
        dtype=np.float32,
    )
    cell = Cell.triclinic(matrix)
    rng = np.random.default_rng(17)
    positions = (rng.uniform(-0.2, 1.3, size=(48, 3)) @ matrix).astype(np.float32)

    cell_pairs = build_neighbor_list(
        positions,
        cell,
        cutoff=2.4,
        skin=0.3,
        backend="periodic_cell_list",
    )
    dense_pairs = build_neighbor_list(
        positions,
        cell,
        cutoff=2.4,
        skin=0.3,
        backend="mlx_dense_pairs",
    )

    assert _neighbor_pair_set(cell_pairs) == _neighbor_pair_set(dense_pairs)


def test_sheared_cube_periodic_cell_list_recovers_pair_energy_and_forces():
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 3.25, 0.0]], dtype=np.float32)
    cutoff = 3.5
    sigma, epsilon = 2.8, 1.0
    potential = NonbondedPotential(
        sigma=np.array([sigma, sigma], dtype=np.float32),
        epsilon=np.array([epsilon, epsilon], dtype=np.float32),
        charges=np.array([0.0, 0.0], dtype=np.float32),
        cutoff=cutoff,
        lj_shift=False,
    )

    disp = np.array([0.25, 3.25, 0.0], dtype=np.float64)
    r2 = float(np.dot(disp, disp))
    sr2 = (sigma * sigma) / r2
    sr6 = sr2**3
    expected_energy = 4.0 * epsilon * (sr6 * sr6 - sr6)
    dudr_over_r = 24.0 * epsilon * (sr6 - 2.0 * sr6 * sr6) / r2
    expected_force_1 = -dudr_over_r * disp
    expected_forces = np.stack((-expected_force_1, expected_force_1), axis=0)

    cells = (
        Cell.cubic(8.0),
        Cell.triclinic([[8.0, 0.0, 0.0], [32.0, 8.0, 0.0], [0.0, 0.0, 8.0]]),
        Cell.triclinic([[8.0, 0.0, 0.0], [-32.0, 8.0, 0.0], [0.0, 0.0, 8.0]]),
    )
    for cell in cells:
        matrix = np.asarray(cell.matrix, dtype=np.float32)
        shifted = positions.copy()
        shifted[1] = shifted[1] + 2.0 * matrix[0] - matrix[1] + matrix[2]
        for coords in (positions, shifted):
            nl = build_neighbor_list(
                coords,
                cell,
                cutoff=cutoff,
                skin=0.0,
                backend="periodic_cell_list",
            )
            dense = build_neighbor_list(
                coords,
                cell,
                cutoff=cutoff,
                skin=0.0,
                backend="mlx_dense_pairs",
            )
            np.testing.assert_array_equal(np.asarray(nl.pairs), np.array([[0, 1]], dtype=np.int32))
            assert _neighbor_pair_set(nl) == _neighbor_pair_set(dense)

            energy, forces = potential.energy_forces(as_mx_array(coords), cell, pairs=nl.pairs)
            assert float(np.asarray(energy)) == pytest.approx(expected_energy, abs=1.0e-5)
            np.testing.assert_allclose(np.asarray(forces), expected_forces, atol=2.0e-5, rtol=0.0)


def test_sheared_cell_preserves_small_displacement_without_float32_rewrap():
    cell = Cell.triclinic([[8.0, 0.0, 0.0], [3200.0, 8.0, 0.0], [0.0, 0.0, 8.0]])
    positions = np.array([[0.0, 3.25, 0.0], [1.0e-5, 3.25, 0.0]], dtype=np.float32)

    outside, stats_out = build_periodic_pair_list(positions, cell, search_radius=5.0e-6)
    inside, stats_in = build_periodic_pair_list(positions, cell, search_radius=1.5e-5)

    assert outside.shape == (0, 2)
    assert stats_out.pair_count == 0
    np.testing.assert_array_equal(inside, np.array([[0, 1]], dtype=np.int32))
    assert stats_in.pair_count == 1


def test_oblique_multibin_sheared_pair_list_matches_finite_image_oracle(monkeypatch):
    base = np.array(
        [[16.0, 0.0, 0.0], [4.0, 15.2, 0.0], [2.4, -3.2, 14.4]],
        dtype=np.float64,
    )
    unimodular = np.array([[1.0, 0.0, 0.0], [8.0, 1.0, 0.0], [-1.0, 1.0, 1.0]], dtype=np.float64)
    sheared = unimodular @ base
    base_cell = Cell.triclinic(base.astype(np.float32))
    sheared_cell = Cell.triclinic(sheared.astype(np.float32))

    rng = np.random.default_rng(42)
    frac = rng.uniform(0.0, 1.0, size=(24, 3))
    coords = frac @ base
    # Add boundary pairs strictly inside and strictly outside cutoff + skin,
    # plus a lattice-shifted duplicate-distance pair.
    cutoff, skin = 3.0, 0.25
    search_radius = cutoff + skin
    anchor = np.array([1.2, 2.3, 3.4], dtype=np.float64)
    direction = np.array([0.1, 1.0, 0.05], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    extras = np.array(
        [
            anchor,
            anchor + (search_radius - 1.0e-4) * direction + sheared[1] - 2.0 * sheared[0],
            anchor + (search_radius + 1.0e-4) * direction,
            anchor + 2.0 * sheared[2] - sheared[1],
        ],
        dtype=np.float64,
    )
    positions = np.vstack((coords, extras)).astype(np.float32)

    # Independent finite-image oracle on the compact base lattice over [-2, 2]^3.
    base_inv = np.linalg.inv(base)
    shifts = (
        np.array(
            [
                (i, j, k)
                for i in range(-2, 3)
                for j in range(-2, 3)
                for k in range(-2, 3)
            ],
            dtype=np.float64,
        )
        @ base
    )
    pos64 = positions.astype(np.float64)
    expected: set[tuple[int, int]] = set()
    for i in range(len(pos64)):
        for j in range(i + 1, len(pos64)):
            delta = pos64[i] - pos64[j]
            delta = delta - np.round(delta @ base_inv) @ base
            min_r2 = float(np.min(np.sum((delta[None, :] + shifts) ** 2, axis=-1)))
            if min_r2 < search_radius * search_radius:
                expected.add((i, j))

    # Spy on cell preparation and chunked image calls to verify bounded work.
    prep_calls = 0
    imaged_pairs = 0
    orig_prepare = cell_list_module.prepare_cell
    orig_shortest = cell_list_module.shortest_images

    def counted_prepare(matrix):
        nonlocal prep_calls
        prep_calls += 1
        return orig_prepare(matrix)

    def counted_shortest(displacements, basis, inverse):
        nonlocal imaged_pairs
        imaged_pairs += int(displacements.shape[0])
        return orig_shortest(displacements, basis, inverse)

    monkeypatch.setattr(cell_list_module, "prepare_cell", counted_prepare)
    monkeypatch.setattr(cell_list_module, "shortest_images", counted_shortest)

    nl_sheared = build_neighbor_list(
        positions,
        sheared_cell,
        cutoff=cutoff,
        skin=skin,
        backend="periodic_cell_list",
    )
    assert prep_calls == 1
    assert nl_sheared.stats is not None
    assert nl_sheared.stats.cell_count > 1
    assert max(nl_sheared.stats.n_cells) >= 4
    total_possible = len(pos64) * (len(pos64) - 1) // 2
    assert imaged_pairs < total_possible
    assert nl_sheared.pair_count == len(expected)
    assert _neighbor_pair_set(nl_sheared) == expected

    # Confirm strict boundary atoms and coincident lattice-shifted image.
    assert (24, 25) in expected
    assert (24, 26) not in expected
    assert (24, 27) in expected

    # Confirm lexicographic ordering, sort_pairs=False, threaded workers, and base-cell parity.
    pairs_sorted = np.asarray(nl_sheared.pairs)
    assert np.all(pairs_sorted[:, 0] < pairs_sorted[:, 1])
    assert np.unique(pairs_sorted, axis=0).shape[0] == pairs_sorted.shape[0]
    order = np.lexsort((pairs_sorted[:, 1], pairs_sorted[:, 0]))
    np.testing.assert_array_equal(pairs_sorted, pairs_sorted[order])

    pairs_unsorted, stats_unsorted = build_periodic_pair_list(
        positions,
        sheared_cell,
        search_radius=search_radius,
        sort_pairs=False,
        max_workers=2,
    )
    assert stats_unsorted.pair_count == len(expected)
    assert {tuple(row) for row in pairs_unsorted.tolist()} == expected

    nl_base = build_neighbor_list(
        positions,
        base_cell,
        cutoff=cutoff,
        skin=skin,
        backend="periodic_cell_list",
    )
    np.testing.assert_array_equal(np.asarray(nl_sheared.pairs), np.asarray(nl_base.pairs))


def test_sheared_triclinic_empty_duplicate_exact_cutoff_and_skew_refusal():
    cell = Cell.triclinic([[8.0, 0.0, 0.0], [32.0, 8.0, 0.0], [0.0, 0.0, 8.0]])

    for empty_pos in (
        np.empty((0, 3), dtype=np.float32),
        np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
        np.array([[0.0, 0.0, 0.0], [4.0, 4.0, 4.0]], dtype=np.float32),
    ):
        pairs, stats = build_periodic_pair_list(empty_pos, cell, search_radius=3.5)
        assert pairs.shape == (0, 2)
        assert stats.pair_count == 0

    # Coincident positions (including a lattice shift) appear once as (0, 1).
    coincident = np.array([[1.0, 2.0, 3.0], [33.0, 10.0, 3.0]], dtype=np.float32)
    dup_pairs, dup_stats = build_periodic_pair_list(coincident, cell, search_radius=1.0)
    np.testing.assert_array_equal(dup_pairs, np.array([[0, 1]], dtype=np.int32))
    assert dup_stats.pair_count == 1

    # Strict cutoff excludes exact equality and accepts strictly smaller distances.
    exact = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
    at_cut, _ = build_periodic_pair_list(exact, cell, search_radius=2.0)
    above_cut, _ = build_periodic_pair_list(exact, cell, search_radius=2.0 + 1.0e-5)
    assert at_cut.shape == (0, 2)
    np.testing.assert_array_equal(above_cut, np.array([[0, 1]], dtype=np.int32))

    # Pathologically skewed cell fails explicitly rather than silently dropping pairs.
    extreme = Cell.triclinic([[8.0, 0.0, 0.0], [8.0e8, 8.0, 0.0], [0.0, 0.0, 8.0]])
    with pytest.raises(ValueError, match="skewed"):
        build_periodic_pair_list(
            np.array([[0.0, 0.0, 0.0], [0.25, 3.25, 0.0]], dtype=np.float32),
            extreme,
            search_radius=3.5,
        )


def test_triclinic_numpy_rebuild_check_uses_minimum_image():
    matrix = np.array(
        [
            [4.0, 0.0, 0.0],
            [1.0, 3.0, 0.0],
            [0.5, 0.25, 2.0],
        ],
        dtype=np.float32,
    )
    cell = Cell.triclinic(matrix)
    start = np.array([[0.95, 0.5, 0.5], [0.5, 0.5, 0.5]], dtype=np.float32) @ matrix
    wrapped_small_move = (
        np.array(
            [[0.05, 0.5, 0.5], [0.5, 0.5, 0.5]],
            dtype=np.float32,
        )
        @ matrix
    )
    manager = NeighborListManager(
        cell,
        cutoff=0.6,
        skin=1.0,
        backend="mlx_dense_pairs",
        displacement_check_backend="numpy",
    )

    initial = manager.update(start)
    still_current = manager.update(wrapped_small_move)

    assert still_current is initial
    assert manager.rebuild_count == 1
    assert manager.last_max_displacement < manager.rebuild_threshold


def test_neighbor_list_manager_selects_mlx_dense_pairs_backend():
    positions = np.array(
        [
            [0.05, 0.05, 0.05],
            [0.35, 0.05, 0.05],
            [1.85, 0.05, 0.05],
        ],
        dtype=np.float32,
    )
    manager = NeighborListManager(
        Cell.cubic(2.0),
        cutoff=0.45,
        skin=0.0,
        backend="mlx_dense_pairs",
    )

    neighbors = manager.update(positions)

    assert neighbors.backend == "mlx_dense_pairs"
    assert neighbors.representation_kind == "pairs"
    assert manager.rebuild_count == 1


def test_neighbor_list_manager_auto_selects_mlx_cell_pairs_above_dense_limit():
    rng = np.random.default_rng(9)
    positions = rng.uniform(0.0, 8.0, size=(16, 3)).astype(np.float32)
    cell = Cell.cubic(8.0)
    manager = NeighborListManager(
        cell,
        cutoff=1.5,
        skin=0.2,
        max_mlx_dense_atoms=8,
    )

    neighbors = manager.update(positions)
    oracle = build_neighbor_list(
        positions,
        cell,
        cutoff=1.5,
        skin=0.2,
        backend="periodic_cell_list",
    )

    assert neighbors.backend == "mlx_cell_pairs"
    assert neighbors.representation_kind == "pairs"
    assert neighbors.compaction_backend == "cpu_argwhere"
    assert {tuple(pair) for pair in np.asarray(oracle.pairs).tolist()} <= {
        tuple(pair) for pair in np.asarray(neighbors.pairs).tolist()
    }
    assert manager.rebuild_count == 1


def test_default_backend_switch_preserves_lj_physics():
    """Regression lock for the production neighbor default.

    Above the dense limit the default moved from ``mlx_cell_blocks`` (padded
    candidate blocks) to ``mlx_cell_pairs`` (host-compacted real pairs) for
    throughput. The two representations are the SAME physics -- masked
    candidates contribute zero -- so the Lennard-Jones energy and forces must
    agree. This locks "switching the neighbor backend is an optimization, not a
    physics change". N=2048 (a full FCC box above the 1536 dense threshold)
    exercises the production regime where the switch takes effect.
    """
    positions, cell = fcc_lattice(2048, density=0.8)
    pos_np = np.asarray(positions, dtype=np.float32)
    pos = mx.array(pos_np)
    lj = LennardJonesPotential(cutoff=2.5)

    nl_pairs = build_neighbor_list(pos_np, cell, cutoff=2.5, skin=0.4, backend="mlx_cell_pairs")
    nl_blocks = build_neighbor_list(pos_np, cell, cutoff=2.5, skin=0.4, backend="mlx_cell_blocks")
    assert nl_pairs.backend == "mlx_cell_pairs"
    assert nl_blocks.backend == "mlx_cell_blocks"

    e_pairs, f_pairs = lj.energy_forces(pos, cell, pairs=nl_pairs.interactions)
    e_blocks, f_blocks = lj.energy_forces(pos, cell, pairs=nl_blocks.interactions)
    mx.eval(e_pairs, f_pairs, e_blocks, f_blocks)

    # Identical pairs across backends => identical physics; the residual is float32
    # summation-order ULPs from MLX's non-deterministic scatter-add. Use a relative
    # band: at this energy magnitude (~1e4) an absolute tolerance is backend-fragile
    # (mlx-cpu reorders more than the Metal build), the same fix as the sibling below.
    assert abs(float(e_pairs) - float(e_blocks)) < 1e-5 * abs(float(e_pairs))
    assert float(mx.max(mx.abs(f_pairs - f_blocks))) < 1e-3


def test_unsorted_pairs_are_physics_neutral_and_default_in_md_loop():
    """Lock: dropping the per-rebuild pair sort is an optimization, not a physics change.

    The MD-loop neighbor manager defaults to ``sort_pairs=False`` because the
    per-rebuild ``np.lexsort`` of the compacted pair list dominates large-system
    rebuilds (~77% of a 50k rebuild on M5 Max) while buying nothing: MLX
    scatter-add is insensitive to pair order. Sorted and unsorted lists must
    therefore hold the SAME pairs and yield identical Lennard-Jones energy and
    forces (differences are summation-order ULPs). The unsorted list is still
    deterministic (same positions -> same array), so reproducibility is preserved.
    """
    positions, cell = fcc_lattice(2048, density=0.8)
    pos_np = np.asarray(positions, dtype=np.float32)
    pos = mx.array(pos_np)
    lj = LennardJonesPotential(cutoff=2.5)

    # The MD loop must not pay for canonical pair ordering by default.
    assert NeighborListManager(cell, cutoff=2.5).sort_pairs is False

    sorted_nl = build_neighbor_list(
        pos_np, cell, cutoff=2.5, skin=0.4, backend="mlx_cell_pairs", sort_pairs=True
    )
    unsorted_nl = build_neighbor_list(
        pos_np, cell, cutoff=2.5, skin=0.4, backend="mlx_cell_pairs", sort_pairs=False
    )
    assert _neighbor_pair_set(sorted_nl) == _neighbor_pair_set(unsorted_nl)

    e_sorted, f_sorted = lj.energy_forces(pos, cell, pairs=sorted_nl.interactions)
    e_unsorted, f_unsorted = lj.energy_forces(pos, cell, pairs=unsorted_nl.interactions)
    mx.eval(e_sorted, f_sorted, e_unsorted, f_unsorted)

    # Identical pair sets => identical physics; residuals are float32 summation
    # order from MLX's (atomically non-deterministic) scatter-add. The band is
    # relative: at this energy magnitude (~1e4) an absolute tolerance is
    # backend-fragile, where a few-ULP reorder is ~5e-2 absolute but ~5e-6
    # relative (mlx-cpu reorders more than the Metal build).
    assert abs(float(e_sorted) - float(e_unsorted)) < 1e-5 * abs(float(e_sorted))
    assert float(mx.max(mx.abs(f_sorted - f_unsorted))) < 1e-3


def test_neighbor_list_is_deterministic_when_periodic_offsets_alias():
    positions = np.array(
        [
            [0.05, 0.05, 0.05],
            [0.35, 0.05, 0.05],
            [1.85, 0.05, 0.05],
            [1.85, 1.85, 1.85],
        ],
        dtype=np.float32,
    )
    cell = Cell.cubic(2.0)

    first = build_neighbor_list(positions, cell, cutoff=0.45, skin=0.0)
    second = build_neighbor_list(positions, cell, cutoff=0.45, skin=0.0)

    expected = [[0, 1], [0, 2], [0, 3], [2, 3]]
    assert np.array(first.pairs).tolist() == expected
    assert np.array(second.pairs).tolist() == expected
    assert first.pair_count == 4


def test_neighbor_list_lj_matches_all_pairs():
    positions = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.2, 1.0, 1.0],
            [1.0, 2.2, 1.0],
            [2.2, 2.2, 1.0],
        ],
        dtype=np.float32,
    )
    cell = Cell.cubic(6.0)
    potential = LennardJonesPotential(cutoff=2.5)
    neighbors = build_neighbor_list(positions, cell, cutoff=2.5, skin=0.0)

    dense_energy, dense_forces = potential.energy_forces(positions, cell)
    pair_energy, pair_forces = potential.energy_forces(positions, cell, pairs=neighbors.pairs)

    np.testing.assert_allclose(np.array(pair_energy), np.array(dense_energy), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.array(pair_forces), np.array(dense_forces), rtol=1e-5, atol=1e-5)


def test_neighbor_block_lj_matches_all_pairs():
    positions = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.2, 1.0, 1.0],
            [1.0, 2.2, 1.0],
            [2.2, 2.2, 1.0],
        ],
        dtype=np.float32,
    )
    cell = Cell.cubic(6.0)
    potential = LennardJonesPotential(cutoff=2.5, backend="mlx_pairs")
    neighbors = build_neighbor_list(
        positions,
        cell,
        cutoff=2.5,
        skin=0.0,
        backend="mlx_cell_blocks",
        block_size=3,
    )

    dense_energy, dense_forces = potential.energy_forces(positions, cell)
    block_energy, block_forces = potential.energy_forces(
        positions,
        cell,
        pairs=neighbors.interactions,
    )

    np.testing.assert_allclose(np.array(block_energy), np.array(dense_energy), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.array(block_forces), np.array(dense_forces), rtol=1e-5, atol=1e-5)


def test_neighbor_list_large_periodic_fixture_uses_compact_pair_storage():
    grid = np.indices((10, 10, 10), dtype=np.float32).reshape(3, -1).T
    positions = 1.2 * grid
    cell = Cell.cubic(12.0)

    neighbors = build_neighbor_list(positions, cell, cutoff=1.25, skin=0.0)

    assert neighbors.pair_count == 3000
    assert tuple(neighbors.stats.n_cells) == (9, 9, 9)
    assert neighbors.backend == "periodic_cell_list"
    assert neighbors.estimated_pair_bytes == neighbors.pair_count * 8
    assert neighbors.estimated_pair_bytes < estimate_dense_nonbonded_bytes(
        positions.shape[0],
        components="lj",
    )


@pytest.mark.parametrize("path", ["numpy", "mlx_scalar", "speculative"])
def test_first_update_admits_an_entering_pair_and_its_force(path):
    cell = Cell.cubic(6.0)
    initial = np.array([[0, 0, 0], [2.1, 0, 0]], dtype=np.float32)
    moved = np.array([[0, 0, 0], [1.4, 0, 0]], dtype=np.float32)
    if path != "numpy":
        initial, moved = as_mx_array(initial), as_mx_array(moved)

    potential = LennardJonesPotential(cutoff=1.5)
    expected_energy, expected_forces = potential.energy_forces(moved, cell)
    assert expected_forces[0, 0].item() > 0
    for interval in (1, 2):
        manager = NeighborListManager(
            cell,
            cutoff=1.5,
            skin=0.4,
            check_interval=interval,
            backend="periodic_cell_list",
            displacement_check_backend="numpy" if path == "numpy" else "mlx_scalar",
        )
        assert manager.update(initial).pair_count == 0
        if path == "speculative":
            probe = manager._begin_speculative_update(moved)
            assert probe is not None
            neighbors = manager._finish_speculative_update(probe)
        else:
            neighbors = manager.update(moved)
        assert _neighbor_pair_set(neighbors) == {(0, 1)}
        assert manager.rebuild_count == 2
        energy, forces = potential.energy_forces(moved, cell, pairs=neighbors.pairs)
        np.testing.assert_allclose(energy, expected_energy, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(forces, expected_forces, rtol=1e-6, atol=1e-6)


def test_rebuild_keeps_reference_when_caller_edits_mlx_positions_in_place():
    positions = mx.array([[0.0, 0.0, 0.0], [2.1, 0.0, 0.0]])
    manager = NeighborListManager(
        Cell.cubic(6.0), cutoff=1.5, skin=0.4, displacement_check_backend="mlx_scalar"
    )
    assert manager.update(positions).pair_count == 0
    positions[1, 0] = 1.4
    assert manager.reference_positions[1, 0].item() == pytest.approx(2.1)
    assert _neighbor_pair_set(manager.update(positions)) == {(0, 1)}


def test_neighbor_list_manager_rebuild_policy_is_deterministic():
    positions = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.2, 1.0, 1.0],
            [1.0, 2.2, 1.0],
        ],
        dtype=np.float32,
    )
    manager = NeighborListManager(Cell.cubic(6.0), cutoff=1.5, skin=0.4, check_interval=2)

    initial = manager.update(positions)
    small_move = positions + np.array([[0.05, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    still_current = manager.update(small_move)
    checked_current = manager.update(small_move)
    large_move = positions + np.array([[0.25, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    rebuilt = manager.update(large_move)
    reused = manager.update(large_move)

    assert initial is still_current
    assert initial is checked_current
    assert rebuilt is not initial
    assert reused is rebuilt
    assert manager.rebuild_count == 2
    assert manager.last_max_displacement == 0.0
    np.testing.assert_allclose(np.asarray(manager.reference_positions), large_move)


def test_neighbor_list_manager_mlx_scalar_rebuild_policy_matches_numpy():
    positions = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.2, 1.0, 1.0],
            [1.0, 2.2, 1.0],
        ],
        dtype=np.float32,
    )

    def exercise(displacement_check_backend: str) -> tuple[int, int, float]:
        manager = NeighborListManager(
            Cell.cubic(6.0),
            cutoff=1.5,
            skin=0.4,
            check_interval=2,
            displacement_check_backend=displacement_check_backend,  # type: ignore[arg-type]
        )

        def payload(array):
            return as_mx_array(array) if displacement_check_backend == "mlx_scalar" else array

        initial = manager.update(payload(positions))
        small_move = positions + np.array(
            [[0.05, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            dtype=np.float32,
        )
        still_current = manager.update(payload(small_move))
        checked_current = manager.update(payload(small_move))
        large_move = positions + np.array(
            [[0.25, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            dtype=np.float32,
        )
        rebuilt = manager.update(payload(large_move))
        reused = manager.update(payload(large_move))

        assert initial is still_current
        assert initial is checked_current
        assert rebuilt is not initial
        assert reused is rebuilt
        return manager.rebuild_count, rebuilt.pair_count, manager.last_max_displacement

    assert exercise("mlx_scalar") == exercise("numpy")


def test_neighbor_list_manager_speculative_probe_preserves_update_semantics(monkeypatch):
    positions = as_mx_array(
        [
            [1.0, 1.0, 1.0],
            [2.2, 1.0, 1.0],
            [1.0, 2.2, 1.0],
        ]
    )
    manager = NeighborListManager(
        Cell.cubic(6.0),
        cutoff=1.5,
        skin=0.4,
        displacement_check_backend="mlx_scalar",
    )
    initial = manager.update(positions)
    submitted = []
    original_async_eval = mx.async_eval

    def record_async_eval(*values):
        submitted.append(values)
        return original_async_eval(*values)

    monkeypatch.setattr(mx, "async_eval", record_async_eval)
    small_probe = manager._begin_speculative_update(
        positions + mx.array([[0.05, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    )
    assert small_probe is not None
    assert manager._finish_speculative_update(small_probe) is initial

    large_probe = manager._begin_speculative_update(
        positions + mx.array([[0.25, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    )
    assert large_probe is not None
    rebuilt = manager._finish_speculative_update(large_probe)

    assert len(submitted) == 2
    assert rebuilt is not initial
    assert manager.rebuild_count == 2
    assert manager.last_max_displacement == 0.0


def test_neighbor_list_manager_speculative_probe_rejects_non_finite_positions():
    positions = as_mx_array(
        [
            [1.0, 1.0, 1.0],
            [2.2, 1.0, 1.0],
            [1.0, 2.2, 1.0],
        ]
    )
    manager = NeighborListManager(
        Cell.cubic(6.0),
        cutoff=1.5,
        skin=0.4,
        check_interval=3,
        displacement_check_backend="mlx_scalar",
    )
    initial = manager.update(positions)
    invalid = positions.at[0, 0].add(mx.array(float("nan"), dtype=mx.float32))
    probe = manager._begin_speculative_update(invalid)

    assert probe is not None
    with pytest.raises(ValueError, match="positions must be finite"):
        manager._finish_speculative_update(probe)
    assert manager.neighbor_list is initial
    assert manager.rebuild_count == 1


def test_neighbor_list_manager_rejects_non_finite_positions_after_valid_build():
    positions = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.2, 1.0, 1.0],
            [1.0, 2.2, 1.0],
        ],
        dtype=np.float32,
    )
    manager = NeighborListManager(Cell.cubic(6.0), cutoff=1.5, skin=0.4, check_interval=2)
    initial = manager.update(positions)
    invalid = positions.copy()
    invalid[0, 0] = np.nan

    with pytest.raises(ValueError, match="positions must be finite"):
        manager.update(invalid)

    assert manager.neighbor_list is initial
    assert manager.rebuild_count == 1


def test_neighbor_list_manager_mlx_scalar_rejects_non_finite_positions_on_first_update():
    positions = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.2, 1.0, 1.0],
            [1.0, 2.2, 1.0],
        ],
        dtype=np.float32,
    )
    manager = NeighborListManager(
        Cell.cubic(6.0),
        cutoff=1.5,
        skin=0.4,
        check_interval=3,
        displacement_check_backend="mlx_scalar",
    )
    initial = manager.update(as_mx_array(positions))
    invalid = positions.copy()
    invalid[0, 0] = np.nan

    with pytest.raises(ValueError, match="positions must be finite"):
        manager.update(as_mx_array(invalid))

    assert manager.neighbor_list is initial
    assert manager.rebuild_count == 1


def test_neighbor_list_manager_mlx_scalar_rejects_reference_shape_mismatch():
    positions = as_mx_array(
        [
            [1.0, 1.0, 1.0],
            [2.2, 1.0, 1.0],
            [1.0, 2.2, 1.0],
        ]
    )
    manager = NeighborListManager(
        Cell.cubic(6.0),
        cutoff=1.5,
        skin=0.4,
        displacement_check_backend="mlx_scalar",
    )
    manager.update(positions)

    with pytest.raises(ValueError, match="positions must match"):
        manager.update(positions[:2])


def test_tuned_mlx_scalar_neighbor_policy_covers_cutoff_pairs_during_motion():
    positions, cell = fcc_lattice(512, density=0.8)
    velocities = thermal_velocities(512, temperature=1.0, seed=13)
    manager = NeighborListManager(
        cell,
        cutoff=2.5,
        skin=1.0,
        check_interval=30,
        backend="mlx_dense_pairs",
        displacement_check_backend="mlx_scalar",
    )

    for step in range(201):
        neighbors = manager.update(positions)
        if step % 20 == 0 or step == 200:
            oracle = build_neighbor_list(
                positions,
                cell,
                cutoff=2.5,
                skin=0.0,
                backend="mlx_dense_pairs",
            )
            assert _neighbor_pair_set(oracle) <= _neighbor_pair_set(neighbors)
        positions = cell.wrap(positions + 0.002 * velocities)
        mx.eval(positions)


def test_neighbor_list_simulation_runs():
    positions = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.2, 1.0, 1.0],
            [1.0, 2.2, 1.0],
            [2.2, 2.2, 1.0],
        ],
        dtype=np.float32,
    )
    velocities = np.zeros_like(positions)
    cell = Cell.cubic(6.0)
    potential = LennardJonesPotential(cutoff=2.5)
    neighbors = build_neighbor_list(positions, cell, cutoff=2.5)

    result = simulate(
        positions,
        velocities,
        cell=cell,
        potential=potential,
        pairs=neighbors.pairs,
        steps=3,
    )

    assert np.isfinite(np.array(result.total_energy)).all()


def test_spatial_binners_clamp_unwrapped_negative_boundary_coordinates():
    pos = np.float32(-192.0 - 5 * 2**-16)
    length = np.float32(64.0 + 3 * 2**-17)
    wrapped = np.float32(pos - np.floor(pos / length) * length)
    assert float(wrapped) < 0.0
    assert int(np.floor(wrapped / length * np.int32(16))) == -1

    positions = np.asarray(
        [
            [pos, pos, pos],
            [np.float32(1.0), np.float32(0.0), np.float32(0.0)],
            [np.float32(length / 2.0), np.float32(length / 2.0), np.float32(length / 2.0)],
        ],
        dtype=np.float32,
    )
    cell = Cell.orthorhombic([float(length), float(length), float(length)])
    cutoff = 3.0
    skin = 1.0
    search_radius = cutoff + skin

    cell_list = build_periodic_cell_list(positions, cell, search_radius=search_radius)
    for key in cell_list.bins:
        assert all(0 <= axis < count for axis, count in zip(key, cell_list.n_cells, strict=True))

    pair_list, _ = build_periodic_pair_list(positions, cell, search_radius=search_radius)
    assert {tuple(pair) for pair in pair_list.tolist()} == {(0, 1)}

    for backend in ("periodic_cell_list", "mlx_cell_pairs", "mlx_cell_blocks", "mlx_cell_tiles"):
        neighbors = build_neighbor_list(
            positions,
            cell,
            cutoff=cutoff,
            skin=skin,
            backend=backend,
        )
        assert _neighbor_pair_set(neighbors) == {(0, 1)}

    order = _cell_atom_order(
        positions,
        np.asarray([length, length, length], dtype=np.float32),
        search_radius=search_radius,
    )
    assert sorted(order.tolist()) == [0, 1, 2]


@pytest.mark.parametrize(
    ("working_set", "expected_cache"),
    [
        (16_000_000_000, 2_000_000_000),
        (24_000_000_000, 3_000_000_000),
        (115_448_725_504, 4_000_000_000),
        (512_000_000, 256_000_000),
    ],
)
def test_bounded_metal_md_cache_scales_to_working_set(
    monkeypatch,
    working_set: int,
    expected_cache: int,
):
    from mlx_atomistic import neighbors as neighbors_mod

    state = {"cache": 8_000_000_000}
    monkeypatch.setattr(neighbors_mod, "_uses_metal_device", lambda: True)
    monkeypatch.setattr(
        neighbors_mod.mx,
        "device_info",
        lambda: {"max_recommended_working_set_size": working_set},
        raising=False,
    )

    def set_cache_limit(value: int) -> int:
        previous = state["cache"]
        state["cache"] = value
        return previous

    monkeypatch.setattr(neighbors_mod.mx, "set_cache_limit", set_cache_limit)

    with neighbors_mod._bounded_metal_md_cache():
        assert state["cache"] == expected_cache
        if working_set >= 2_000_000_000:
            assert state["cache"] < working_set

    assert state["cache"] == 8_000_000_000


def test_neighbor_list_manager_auto_displacement_check_backend_resolves_by_device(monkeypatch):
    from mlx_atomistic import neighbors as neighbors_mod

    cell = Cell.cubic(6.0)
    positions = as_mx_array(
        [[1.0, 1.0, 1.0], [2.2, 1.0, 1.0], [1.0, 2.2, 1.0]],
    )
    manager = NeighborListManager(cell, cutoff=1.5, skin=0.4)
    assert manager.displacement_check_backend == "auto"

    monkeypatch.setattr(neighbors_mod, "_uses_metal_device", lambda: False)
    assert manager.resolved_displacement_check_backend == "numpy"
    initial = manager.update(positions)
    assert manager._begin_speculative_update(positions) is None

    monkeypatch.setattr(neighbors_mod, "_uses_metal_device", lambda: True)
    assert manager.resolved_displacement_check_backend == "mlx_scalar"
    probe = manager._begin_speculative_update(positions)
    assert probe is not None
    assert manager._finish_speculative_update(probe) is initial


def test_neighbor_list_manager_for_system_selects_dual_shell_by_atom_count():
    from mlx_atomistic.core import Atoms

    cell = Cell.cubic(30.0)
    small_atoms = Atoms.from_sequences(
        ["Ar"] * 16,
        np.zeros((16, 3), dtype=np.float32).tolist(),
    )
    small_manager = NeighborListManager.for_system(small_atoms, cell=cell, cutoff=9.0)
    assert small_manager.cutoff == 9.0
    assert small_manager.skin == 1.5
    assert small_manager.inner_skin is None
    assert small_manager.check_interval == 1
    assert small_manager.displacement_check_backend == "auto"

    large_atoms = Atoms.from_sequences(
        ["Ar"] * 1200,
        np.zeros((1200, 3), dtype=np.float32).tolist(),
    )
    large_manager = NeighborListManager.for_system(large_atoms, cell=cell, cutoff=9.0)
    assert large_manager.skin == 1.5
    assert large_manager.inner_skin == 0.6
    assert large_manager.displacement_check_backend == "auto"

    disabled_manager = NeighborListManager.for_system(
        large_atoms,
        cell=cell,
        cutoff=9.0,
        inner_skin=None,
    )
    assert disabled_manager.inner_skin is None

    with pytest.raises(ValueError, match="requires a periodic cell"):
        NeighborListManager.for_system(small_atoms, cutoff=9.0)


def test_interaction32_inner_skin_enabled_for_check_interval_gt_one():
    cell = Cell.cubic(40.0)
    explicit = NeighborListManager(
        cell,
        cutoff=9.0,
        skin=1.5,
        inner_skin=0.6,
        check_interval=4,
        backend="mlx_interaction32",
    )
    assert explicit._interaction32_inner_skin(2000) == pytest.approx(0.6)

    large_default = NeighborListManager(
        cell,
        cutoff=9.0,
        skin=5.5,
        check_interval=4,
        backend="mlx_interaction32",
    )
    assert large_default._interaction32_inner_skin(85_000) == pytest.approx(3.0)


def test_speculative_update_checks_every_proposal_and_waits_only_on_finish(monkeypatch):
    positions = as_mx_array(
        [
            [1.0, 1.0, 1.0],
            [2.2, 1.0, 1.0],
            [1.0, 2.2, 1.0],
        ]
    )
    manager = NeighborListManager(
        Cell.cubic(6.0),
        cutoff=1.5,
        skin=0.8,
        check_interval=3,
        displacement_check_backend="mlx_scalar",
    )
    initial = manager.update(positions)
    assert manager.check_interval == 3
    assert manager.effective_check_interval == 1
    assert not manager.can_reuse_current_neighbors()

    eval_calls = 0
    async_eval_calls = 0
    orig_eval = mx.eval
    orig_async_eval = mx.async_eval

    def spy_eval(*args, **kwargs):
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval(*args, **kwargs)

    def spy_async_eval(*args, **kwargs):
        nonlocal async_eval_calls
        async_eval_calls += 1
        return orig_async_eval(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", spy_eval)
    monkeypatch.setattr(mx, "async_eval", spy_async_eval)

    for step, dx in enumerate((0.05, 0.10, 0.25), start=1):
        moved = positions.at[0, 0].add(dx)
        probe = manager._begin_speculative_update(moved)
        assert probe is not None
        assert async_eval_calls == step
        assert eval_calls == step - 1
        assert manager._finish_speculative_update(probe) is initial
        assert eval_calls == step
        assert manager.last_max_displacement == pytest.approx(dx)
        assert manager.updates_since_check == 0

    # The first step after a whole requested interval still checks the skin.
    beyond = positions + mx.array([[0.45, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    probe4 = manager._begin_speculative_update(beyond)
    assert probe4 is not None
    assert async_eval_calls == 4
    assert eval_calls == 3
    rebuilt = manager._finish_speculative_update(probe4)
    assert rebuilt is not initial
    assert manager.rebuild_count == 2
    assert manager.last_max_displacement == 0.0
    assert manager.effective_check_interval == 1
    assert not manager.can_reuse_current_neighbors()


def test_first_update_can_promote_to_outer_schedule_without_rebuilding():
    cell = Cell.cubic(10.0)
    positions = as_mx_array([[1.0, 1.0, 1.0], [2.2, 1.0, 1.0], [1.0, 2.2, 1.0]])
    manager = NeighborListManager(
        cell,
        cutoff=1.5,
        skin=1.6,
        inner_skin=0.6,
        check_interval=4,
        displacement_check_backend="mlx_scalar",
    )
    outer = manager.update(positions)
    inner = build_neighbor_list(positions, cell, cutoff=1.5, skin=0.6)
    manager._interaction32.outer_neighbor_list = outer
    manager._interaction32.inner_neighbor_list = inner
    manager._interaction32.inner_threshold = 0.3
    manager.neighbor_list = inner

    assert manager.active_rebuild_threshold == pytest.approx(0.3)
    assert manager.effective_check_interval == 1

    # The first move can cross the inner threshold while staying inside the outer skin.
    promoted_pos = positions + mx.array([[0.32, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    probe = manager._begin_speculative_update(promoted_pos)
    assert probe is not None
    selected = manager._finish_speculative_update(probe)
    assert selected is outer
    assert manager.rebuild_count == 1
    assert manager.active_rebuild_threshold == pytest.approx(0.8)
    assert manager.effective_check_interval == 1
