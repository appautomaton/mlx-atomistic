"""Exercise packed schedule preflight without running a production trajectory."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import Simulation, _admission, md, simulation
from mlx_atomistic.core import Cell
from mlx_atomistic.interaction_engine import _Interaction32ScheduleCapacity
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.prep import runner, synthetic_prepared_system


def _manager(length=40.0, **kwargs):
    return NeighborListManager(
        Cell.cubic(length), cutoff=5.0, skin=2.0, backend="mlx_interaction32", **kwargs,
    )


def test_forecast_counts_two_generations_and_shares_special_arrays():
    # Three atom blocks, one additional special pair and at most seven
    # ordinary tiles. The builder rounds each nonempty column to 64 entries.
    single = _manager(interaction32_exclusion_pairs=[(1, 87)])
    double = _manager(inner_skin=1.0, interaction32_one_four_pairs=[(1, 87)])
    common = 96 * 4 + 2 * 64 * 396
    ordinary = 64 * 136 + 64 * 8
    assert single._schedule_growth_bytes(90, advancing=False) == common + ordinary
    assert double._schedule_growth_bytes(90, advancing=True) == 2 * (common + 2 * ordinary)
    assert single.neighbor_list is None and double.neighbor_list is None
    other = NeighborListManager(single.cell, cutoff=5.0)
    assert other._schedule_growth_bytes(90, advancing=True) == 0


def test_capacity_forecast_uses_one_growth_increment_and_no_pair_read(monkeypatch):
    # Nothing in the warm estimate needs a host readback or pair enumeration.
    class Rows:
        def __len__(self):
            return 200

        def __iter__(self):
            pytest.fail("iterated topology")

    manager = _manager(interaction32_exclusion_pairs=Rows())
    lifecycle = manager._interaction32
    lifecycle.capacity = _Interaction32ScheduleCapacity(256, 128, 128)
    lifecycle.outer_neighbor_list = SimpleNamespace(
        interaction32=SimpleNamespace(padded_atom_count=1024)
    )
    old = 4096 + 256 * 136 + 128 * 8 + 256 * 396
    # ceil(1.25 * (capacity + 1)) rounded up to a multiple of 64.
    new = 4096 + 384 * 136 + 192 * 8 + 384 * 396
    monkeypatch.setattr(mx, "eval", lambda *_: pytest.fail("new evaluation"))
    monkeypatch.setattr(np, "asarray", lambda *_a, **_k: pytest.fail("host readback"))
    assert manager._schedule_growth_bytes(1024, advancing=True) == 2 * new - old


def test_cold_estimate_tracks_box_density_and_only_counts_topology_rows():
    dense = _manager(10)
    sparse = _manager(200)
    n = 32000
    special = _manager(200, interaction32_exclusion_pairs=range(10_000))
    small = sparse._schedule_growth_bytes(n, advancing=True)
    assert 0 < small < dense._schedule_growth_bytes(n, advancing=True) // 10
    assert special._schedule_growth_bytes(n, advancing=True) > small


@pytest.mark.parametrize(
    ("atoms", "box", "rows", "tiles", "groups", "special", "two_level"),
    [
        (23558, [62.23] * 3, 34709, 36288, 13056, 4416, False),
        (94232, [123.28944, 123.28944, 61.64472], 138836, 162240, 57856, 19392, True),
        (92001, [87.17032, 87.15242, 118.58050], 237483, 157120, 56064, 22272, True),
    ],
)
def test_cold_estimate_covers_recorded_molecular_schedules_without_pair_expansion(
    atoms, box, rows, tiles, groups, special, two_level,
):
    # Historical 5DFR, JAC and GPCRmd builder profiles, 2026-08-23.
    # Compare packed capacities, not allocator peaks or force scratch.
    manager = NeighborListManager(
        Cell.orthorhombic(box), cutoff=9.0, skin=5.5, backend="mlx_interaction32",
        interaction32_exclusion_pairs=range(rows),
    )
    packed = (
        4 * ((atoms + 31) // 32) * 32
        + (1 + int(two_level)) * (136 * tiles + 8 * groups)
        + 792 * special
    )
    forecast = manager._schedule_growth_bytes(atoms, advancing=True)
    assert 2 * packed <= forecast <= 4 * packed


def test_dense_custom_topology_can_exceed_the_molecular_allowance():
    normal = _manager(interaction32_exclusion_pairs=range(32000))
    dense = _manager(interaction32_exclusion_pairs=range(320000))
    assert dense._schedule_growth_bytes(32000, advancing=True) > normal._schedule_growth_bytes(
        32000, advancing=True,
    )


def test_simulation_schedule_refusal_precedes_first_advance(monkeypatch):
    manager = _manager()
    pos = np.zeros((3, 3), dtype=np.float32)
    sim = Simulation(pos, pos, cell=manager.cell, neighbor_manager=manager)
    estimate = manager._schedule_growth_bytes(3, advancing=True)
    calls = []

    def deny(planned, *, additional_bytes, refresh, mlx_sample):
        calls.append(additional_bytes)
        assert planned >= sum(mlx_sample) + estimate and refresh
        raise MemoryError("schedule denied")

    monkeypatch.setattr(simulation, "admit", deny)
    with pytest.raises(MemoryError, match="max_working_set_bytes"):
        sim.run(1, max_working_set_bytes=estimate - 1)
    assert calls == []
    with pytest.raises(MemoryError, match="schedule denied"):
        sim.run(1)
    assert calls == [estimate]
    assert manager.rebuild_count == sim.step == 0 and not sim.advance_incomplete


def test_direct_and_prepared_reserve_before_build_or_output(monkeypatch):
    manager = _manager()
    pos = np.zeros((3, 3), dtype=np.float32)
    requests = []

    def deny(*, additional_bytes):
        requests.append(additional_bytes)
        raise MemoryError("schedule denied")

    monkeypatch.setattr(_admission, "admit", deny)
    with pytest.raises(MemoryError, match="schedule denied"):
        md.simulate_nvt(
            pos, pos, cell=manager.cell, neighbor_manager=manager,
            config=md.SimulationConfig(steps=1),
        )
    assert requests.pop() >= manager._schedule_growth_bytes(3, advancing=True)
    prepared = synthetic_prepared_system()
    monkeypatch.setattr(runner, "_production_neighbor_manager", lambda *a, **kw: manager)
    monkeypatch.setattr(runner, "_preflight_trajectory_outputs", lambda **kw: pytest.fail("output"))
    with pytest.raises(MemoryError, match="schedule denied"):
        runner.run_mlx(prepared, steps=1, out="never.npz")
    assert requests == [manager._schedule_growth_bytes(prepared.atom_count, advancing=True)]
    assert manager.rebuild_count == 0


@pytest.mark.gpu
def test_real_two_level_replacement_fits_forecast(monkeypatch):
    if not mx.metal.is_available():
        pytest.skip("requires Metal")
    monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
    with mx.stream(mx.gpu):
        assert mx.default_device() == mx.gpu
        manager = _manager(inner_skin=1.0)
        grid = np.indices((4, 4, 6)).reshape(3, -1).T.astype(np.float32) * 2 + 4
        cold = manager._schedule_growth_bytes(len(grid), advancing=True)
        first = manager.update(grid)
        assert first.compaction_backend == "metal_interaction32_outer_inner_compactor"
        old = manager._interaction32.capacity.packed_bytes(len(grid), inner=True)
        warm = manager._schedule_growth_bytes(len(grid), advancing=True)
        moved = grid.copy()
        moved[0, 0] += 1.5
        second = manager.update(moved)
        assert first is not second and manager.rebuild_count == 2
        assert first._pairs is None and second._pairs is None
        new = manager._interaction32.capacity.packed_bytes(len(grid), inner=True)
        assert old + new <= cold and new <= warm
