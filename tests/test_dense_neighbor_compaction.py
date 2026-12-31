"""Strict dense-pair membership, memory admission and Metal compaction."""

from __future__ import annotations

from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import Simulation, _admission, md, metal_kernels, neighbors
from mlx_atomistic.cell_list import build_periodic_pair_list
from mlx_atomistic.core import Cell
from mlx_atomistic.md import LennardJonesPotential, SimulationConfig, simulate_nve
from mlx_atomistic.neighbors import NeighborListManager, build_neighbor_list
from mlx_atomistic.prep import runner, synthetic_prepared_system
from mlx_atomistic.replica_exchange import _clone_neighbor_manager


def test_dense_size_and_budget_refusals_precede_distance_tables(monkeypatch):
    cell = Cell.cubic(8.0)
    positions = mx.zeros((17, 3))
    requests = []

    def deny(**kwargs):
        requests.append(kwargs["additional_bytes"])
        raise MemoryError("denied dense build")

    monkeypatch.setattr(neighbors, "_uses_metal_device", lambda: True)
    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(
        Cell, "minimum_image", lambda *a: pytest.fail("allocated a displacement table")
    )
    with pytest.raises(ValueError, match="atom_limit_exceeded"):
        build_neighbor_list(
            positions, cell, cutoff=2, backend="mlx_dense_pairs", max_mlx_dense_atoms=16,
        )
    with pytest.raises(ValueError, match="int32"):
        neighbors._dense_pair_panel_plan(65_537, cell)
    with pytest.raises(ValueError, match="finite"):
        build_neighbor_list(positions.at[0, 0].add(float("nan")), cell, cutoff=2)
    assert not requests
    with pytest.raises(MemoryError, match="denied dense build"):
        build_neighbor_list(positions, cell, cutoff=2, backend="auto")
    manager = NeighborListManager(cell, cutoff=2)
    assert requests == [manager._schedule_growth_bytes(17, advancing=False)]
    assert requests[0] > 17 * 17 * 3 * 4
    assert manager._schedule_growth_bytes(17, advancing=True) == requests[0] + 8 * 136


@pytest.fixture
def metal(monkeypatch):
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")
    monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
    with mx.stream(mx.gpu), neighbors._bounded_metal_md_cache(max_cache_bytes=128 << 20):
        assert mx.default_device() == mx.gpu
        yield


@pytest.mark.gpu
@pytest.mark.parametrize("sort_pairs", [True, False])
def test_dense_metal_keeps_positions_and_mask_on_device(metal, monkeypatch, sort_pairs):
    asarray = np.asarray
    kernel = metal_kernels._dense_pair_scatter_kernel()
    dispatches = []

    def observe(**kwargs):
        mask, ends, _ = kwargs["inputs"]
        assert mx.default_stream(mx.default_device()).device.type == mx.gpu
        assert mask.dtype == mx.bool_ and ends.dtype == mx.int32
        assert ends.shape == (mask.shape[0],)
        dispatches.append(mask.shape)
        return kernel(**kwargs)

    def refuse_host_arrays(data, *args, **kwargs):
        if isinstance(data, mx.array) and data.size > 3:
            pytest.fail(f"host read of {data.shape}")
        return asarray(data, *args, **kwargs)

    monkeypatch.setattr(metal_kernels, "_dense_pair_scatter_kernel", lambda: observe)
    cell = Cell.cubic(8.0)
    skew = Cell.triclinic([[8, 0, 0], [32, 8, 0], [0.25, 0.5, 8]])
    rng = np.random.default_rng(420)
    # Include the exact cutoff, adjacent FP32 values and a periodic seam.
    below = np.nextafter(1, 0, dtype=np.float32)
    above = np.nextafter(1, 2, dtype=np.float32)
    x = np.array([0, 1, below, above, 7.5], dtype=np.float32)
    edge = np.zeros((len(x), 3), np.float32)
    edge[:, 0] = x
    for box, positions in (
        (cell, np.empty((0, 3), np.float32)),
        (cell, np.zeros((1, 3), np.float32)),
        (cell, np.array([[0, 0, 0], [3, 0, 0]], np.float32)),
        (cell, edge),
        (cell, np.zeros((65, 3), np.float32)),
        (skew, rng.uniform(-6, 14, (67, 3)).astype(np.float32)),
    ):
        expected, _ = build_periodic_pair_list(positions, box, search_radius=1.0)
        coords = mx.array(positions)
        before = len(dispatches)
        with monkeypatch.context() as check:
            check.setattr(np, "argwhere", lambda *a: pytest.fail("host compaction"))
            check.setattr(np, "asarray", refuse_host_arrays)
            result = build_neighbor_list(
                coords, box, cutoff=0.75, skin=0.25, backend="auto", sort_pairs=sort_pairs,
            )
            mx.eval(result.pairs)
        assert result.backend == "mlx_dense_pairs"
        assert result.compaction_backend == "metal_row_prefix_scan"
        assert result.fallback_reason is None
        assert result.candidate_count == len(positions) * (len(positions) - 1) // 2
        assert result.estimated_pair_bytes == expected.nbytes
        assert result.pairs.dtype == mx.int32
        assert len(dispatches) - before == int(len(expected) > 0)
        np.testing.assert_array_equal(result.pairs, expected)
        if positions is edge:
            np.testing.assert_array_equal(expected[expected[:, 0] == 0], [[0, 2], [0, 4]])


@pytest.mark.gpu
def test_skew_dense_panels_match_full_mask_with_short_last_panel(metal, monkeypatch):
    cell = Cell.triclinic([[10, 0, 0], [6, 9, 0], [-5, -3, 10]])
    positions = mx.array(np.random.default_rng(71).uniform(-10, 20, (41, 3)), dtype=mx.float32)
    # Small independent full-mask oracle uses the original FP32 MLX arithmetic.
    delta = cell.minimum_image(positions[:, None, :] - positions[None, :, :])
    expected = np.argwhere(np.triu(np.asarray(mx.sum(delta * delta, axis=-1)) < 4, k=1))
    monkeypatch.setattr(neighbors, "DEFAULT_MLX_CELL_PAIR_CANDIDATE_CHUNK", 13 * 41 * 27)
    panels = []
    image = Cell.minimum_image

    def record(self, displacement):
        panels.append(displacement.shape[0])
        return image(self, displacement)

    monkeypatch.setattr(Cell, "minimum_image", record)
    result = build_neighbor_list(positions, cell, cutoff=2, skin=0, backend="mlx_dense_pairs")
    assert panels == [13, 13, 13, 2]
    np.testing.assert_array_equal(result.pairs, expected)

    # A lower limit exercises the existing large-skew fallback on the same input.
    fallback = build_neighbor_list(
        positions, cell, cutoff=2, skin=0, backend="auto", max_mlx_dense_atoms=40,
    )
    assert fallback.backend == "periodic_cell_list"
    assert fallback.compaction_backend == "cpu_distance_filter"
    np.testing.assert_array_equal(fallback.pairs, result.pairs)


@pytest.mark.gpu
def test_retained_standalone_results_and_replica_owners_cannot_share_a_grant(metal, monkeypatch):
    cell = Cell.cubic(8.0)
    positions = mx.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
    manager = NeighborListManager(cell, cutoff=1.5)
    first, second = _clone_neighbor_manager(manager), _clone_neighbor_manager(manager)
    paid = _admission.admit
    requested = []

    def deny(**kwargs):
        requested.append(kwargs["additional_bytes"])
        raise MemoryError("unpaid list")

    with _admission.workspace_scope():
        standalone = build_neighbor_list(positions, cell, cutoff=1.5)
        paid(additional_bytes=manager._schedule_growth_bytes(2, advancing=True))
        manager._cover_dense_pairs(2, advancing=True)
        retained = first.rebuild(positions)
        monkeypatch.setattr(_admission, "admit", deny)
        # Only the explicitly prepaid manager can build two generations here.
        for _ in range(2):
            assert manager.rebuild(positions).pair_count == 1
        with pytest.raises(MemoryError, match="unpaid list"):
            build_neighbor_list(positions, cell, cutoff=1.5)
        with pytest.raises(MemoryError, match="unpaid list"):
            second.rebuild(positions)
        assert second.neighbor_list is None
        assert requested == [manager._schedule_growth_bytes(2, advancing=False)] * 2
        np.testing.assert_array_equal(standalone.pairs, [[0, 1]])
        np.testing.assert_array_equal(retained.pairs, [[0, 1]])
    with _admission.workspace_scope(), pytest.raises(MemoryError, match="unpaid list"):
        manager.rebuild(positions)


@pytest.mark.gpu
def test_prepared_dense_rebuilds_share_preflight_but_strain_lists_do_not(metal, monkeypatch):
    prepared = replace(synthetic_prepared_system(), cell_lengths=np.full(3, 24.0, np.float32))
    manager = NeighborListManager(Cell.cubic(24.0), cutoff=10.0, skin=0.0)
    # Select the generic dense route on the synthetic fixture without PME.
    monkeypatch.setattr(runner, "_production_neighbor_manager", lambda *a, **kw: manager)
    paid = _admission.admit
    requests = []
    strains = []

    def record(**kwargs):
        if kwargs.get("additional_bytes"):
            requests.append(kwargs["additional_bytes"])
        return paid(**kwargs)

    def strained_list(*args, **kwargs):
        before = len(requests)
        result = build_neighbor_list(*args, **kwargs)
        assert len(requests) == before + 1
        strains.append(requests[-1])
        return result

    monkeypatch.setattr(_admission, "admit", record)
    monkeypatch.setattr(md, "build_neighbor_list", strained_list)
    result = runner.run_mlx(
        prepared, steps=2, diagnostic_interval=1, temperature=1, restraint_k=0,
        minimize_steps=0, equilibration_steps=0,
    )
    assert result.final_state.step == 2
    assert manager.rebuild_count == 3
    assert manager.neighbor_list.compaction_backend == "metal_row_prefix_scan"
    # Three pressure diagnostics, plus/minus strain along each of three axes.
    assert strains == [manager._schedule_growth_bytes(2, advancing=False)] * 18
    assert requests == [manager._schedule_growth_bytes(2, advancing=True), *strains]


@pytest.mark.gpu
def test_metal_dense_md_prepays_rebuilds_and_refuses_before_advancing(metal, monkeypatch):
    cell = Cell.cubic(8.0)
    manager = NeighborListManager(cell, cutoff=1.5, skin=0.0)
    potential = LennardJonesPotential(cutoff=1.5)
    x = mx.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
    v = mx.array([[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]])
    session = Simulation(x, v, cell=cell, neighbor_manager=manager, force_terms=potential)
    estimate = manager._schedule_growth_bytes(2, advancing=True)
    with pytest.raises(MemoryError, match="max_working_set_bytes"):
        session.run(2, max_working_set_bytes=estimate - 1)
    assert not session.advance_incomplete and session.step == 0 and not manager.rebuild_count
    # After preflight, any unplanned build would need a fresh grant.
    paid = _admission.admit
    calls = []

    def grant(*args, **kwargs):
        if kwargs.get("additional_bytes"):
            calls.append(kwargs)
        return paid(*args, **kwargs)

    monkeypatch.setattr(_admission, "admit", grant)
    session.run(2)
    assert manager.rebuild_count >= 2
    assert not calls  # The session preflight uses its own imported admission function.
    direct = NeighborListManager(cell, cutoff=1.5, skin=0.0)
    simulate_nve(
        x, v, cell=cell, neighbor_manager=direct, force_terms=potential,
        config=SimulationConfig(dt=0.001, steps=2, pressure_diagnostics=False),
    )
    assert direct.rebuild_count >= 2
    assert len(calls) == 1
    assert calls[0]["additional_bytes"] >= direct._schedule_growth_bytes(2, advancing=True)
