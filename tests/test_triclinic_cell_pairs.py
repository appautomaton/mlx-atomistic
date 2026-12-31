"""Fractional bin coverage, device compaction and the first force after a rebuild."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission, _triclinic_pairs, neighbors
from mlx_atomistic.core import Cell
from mlx_atomistic.md import LennardJonesPotential
from mlx_atomistic.neighbors import NeighborListManager, build_neighbor_list


@pytest.mark.parametrize("matrix", [
    [[10, 0, 0], [42, 9, 0], [-5, -3, 11]],
    [[0, 12, 12], [12, 0, 12], [12, 12, 0]],
    [[16, 0, 0], [2, 3.5, 0], [1, -1, 1.5]],
    [[512, 2, 0], [0, 9, 0], [1, 0, 8]],
])
def test_fractional_bins_cover_every_short_image_and_bound_empty_cells(matrix):
    cell = Cell.triclinic(matrix)
    rng = np.random.default_rng(610)
    n = 159
    xyz = mx.array(rng.uniform(-2, 2, (n, 3)) @ np.asarray(matrix), dtype=mx.float32)
    radius = 1.7
    counts = _triclinic_pairs._fractional_grid(cell, radius, n, mx.max(mx.abs(xyz)).item())
    assert 1 < np.prod(counts) <= n
    bins = np.asarray(_triclinic_pairs._fractional_bins(xyz, cell, mx.array(counts)))
    delta = cell.minimum_image(xyz[:, None] - xyz[None, :])
    i, j = np.nonzero(np.triu(np.asarray(mx.sum(delta * delta, axis=-1)) < radius**2, 1))
    gap = np.abs(bins[i] - bins[j])
    assert np.all(np.minimum(gap, counts - gap) <= 1)
    result = build_neighbor_list(xyz, cell, cutoff=radius, skin=0, backend="auto",
                                 max_mlx_dense_atoms=n - 1)
    assert result.backend == "periodic_cell_list"


@pytest.fixture
def metal(monkeypatch):
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")
    monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
    with mx.stream(mx.gpu), neighbors._bounded_metal_md_cache(max_cache_bytes=128 << 20):
        assert mx.default_device() == mx.gpu
        yield


@pytest.mark.gpu
def test_large_skew_auto_uses_device_indices_and_matches_cpu(metal, monkeypatch):
    n = 4097
    cell = Cell.triclinic([[22, 0, 0], [8, 21, 0], [-7, 6, 20]])
    xyz = mx.array(np.random.default_rng(7).uniform(-1, 2, (n, 3)) @ np.asarray(cell.matrix),
                   dtype=mx.float32)
    args = dict(cutoff=1.3, skin=0.2)
    expected = build_neighbor_list(xyz, cell, **args, backend="periodic_cell_list")
    original = np.asarray
    panels = []
    image = Cell.minimum_image

    def read(data, *a, **kw):
        if isinstance(data, mx.array) and data.size > 9:
            # Host task planning consumes only one count per bin.
            assert data.ndim == 1 and data.dtype == mx.int32 and data.size < n
        return original(data, *a, **kw)

    def observe(self, d):
        assert mx.default_stream(mx.default_device()).device.type == mx.gpu
        panels.append(d.shape[0])
        return image(self, d)

    with monkeypatch.context() as patch:
        patch.setattr(np, "asarray", read)
        patch.setattr(Cell, "minimum_image", observe)
        result = build_neighbor_list(xyz, cell, **args)
    assert result.backend == "mlx_cell_pairs"
    assert result.compaction_backend == "metal_fractional_prefix_scan"
    assert result.fallback_reason is None
    assert len(panels) > 1 and max(panels) * 27 <= neighbors.DEFAULT_MLX_CELL_PAIR_CANDIDATE_CHUNK
    assert sum(panels) == result.stats.candidate_count < n * (n - 1) // 8
    np.testing.assert_array_equal(result.pairs, expected.pairs)


@pytest.mark.gpu
@pytest.mark.parametrize("sort", [True, False])
def test_skew_multibatch_and_wrapped_cutoff_edges(metal, monkeypatch, sort):
    cell = Cell.triclinic([[8, 0, 0], [32, 8, 0], [0.25, 0.5, 8]])
    xyz = np.random.default_rng(83).uniform(-8, 16, (145, 3)).astype(np.float32)
    xyz[:6] = [[0, 0, 0], [2, 0, 0], [1.9999999, 0, 0], [8, 0, 0], [32, 7, 0], [0, 0, 0]]
    xyz = mx.array(xyz)
    dense = build_neighbor_list(xyz, cell, cutoff=2, skin=0, backend="mlx_dense_pairs")
    monkeypatch.setattr(neighbors, "DEFAULT_MLX_CELL_PAIR_CANDIDATE_CHUNK", 127 * 27)
    actual = neighbors._build_mlx_spatial_cell_pair_list(
        xyz, cell, cutoff=1.8, skin=0.2, search_radius=2, sort_pairs=sort, candidate_batch=512,
    )
    assert actual.stats.candidate_count > 512
    pairs = np.asarray(actual.pairs)
    assert np.all(pairs[:, 0] < pairs[:, 1])
    if not sort:
        pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    np.testing.assert_array_equal(pairs, dense.pairs)


@pytest.mark.gpu
def test_skew_manager_rebuilds_before_force_and_refuses_unbudgeted_outputs(metal, monkeypatch):
    cell = Cell.triclinic([[6, 0, 0], [7, 6, 0], [0.25, 0.5, 6]])
    manager = NeighborListManager(cell, cutoff=1.5, skin=0.4, max_mlx_dense_atoms=1)
    initial = mx.array([[0.0, 0, 0], [7, 3.9, 0]])
    moved = mx.array([[0.0, 0, 0], [7, 4.6, 0]])
    assert manager.update(initial).pair_count == 0
    result = manager.update(moved)
    assert manager.rebuild_count == 2 and result.pair_count == 1
    potential = LennardJonesPotential(cutoff=1.5)
    expected = potential.energy_forces(moved, cell)
    actual = potential.energy_forces(moved, cell, pairs=result.pairs)
    assert np.max(np.abs(np.asarray(expected[1]))) > 1
    for value, oracle in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value, oracle, rtol=1e-6, atol=1e-6)

    requests = []

    def deny(*, additional_bytes):
        requests.append(additional_bytes)
        if len(requests) == 3:
            raise MemoryError("candidate budget")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(neighbors, "_neighbor_cell_pair_candidates",
                        lambda *a, **kw: pytest.fail("emitted unadmitted candidates"))
    with pytest.raises(MemoryError, match="candidate budget"):
        build_neighbor_list(moved, cell, cutoff=1.5, backend="mlx_cell_pairs")
    assert requests[2] > requests[1] > requests[0]


@pytest.mark.gpu
def test_skew_empty_unsupported_and_crowded_inputs(metal):
    shape = Cell.triclinic([[8, 0, 0], [32, 8, 0], [0, 0, 8]])
    for n in (0, 1):
        empty = build_neighbor_list(mx.zeros((n, 3)), shape, cutoff=2, backend="mlx_cell_pairs")
        assert empty.pairs.shape == (0, 2)
        assert empty.stats.candidate_count == 0
    with pytest.raises(ValueError, match="too skewed"):
        invalid = Cell.triclinic([[8, 0, 0], [8e8, 8, 0], [0, 0, 8]])
        build_neighbor_list(mx.zeros((2, 3)), invalid, cutoff=2, backend="mlx_cell_pairs")
    with pytest.raises(ValueError, match="candidate_count=105"):
        neighbors._build_mlx_spatial_cell_pair_list(
            mx.zeros((15, 3)), shape, cutoff=2, skin=0, search_radius=2,
            sort_pairs=True, candidate_batch=99,
        )
