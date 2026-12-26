"""Check memory admission, allocator policy and safe continuation at bounded intervals."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import RetentionPolicy, Simulation
from mlx_atomistic import neighbors as nb
from mlx_atomistic._session import retention
from mlx_atomistic._session.retention import BoundedFrameStore, frame_record_bytes
from mlx_atomistic.core import Cell
from mlx_atomistic.lj import LennardJonesPotential
from mlx_atomistic.md import LangevinThermostat, MonteCarloBarostat


def _session(mode="nvt", policy=None):
    coords = np.array([[0, 0, 0], [1.1, 0, 0], [3, 1, 1]], dtype=np.float32)
    kwargs = dict(
        cell=Cell.cubic(10.0),
        force_terms=(LennardJonesPotential(cutoff=4.0),),
        thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=11),
        sample_interval=5,
        diagnostic_interval=2,
        evaluation_interval=3,
        retention=policy,
    )
    if mode == "npt":
        kwargs["barostat"] = MonteCarloBarostat(pressure=0.05, temperature=0.5, interval=4, seed=42)
    elif mode == "steered":
        return Simulation.steered(
            coords,
            np.zeros_like(coords),
            ligand_indices=[0, 1],
            direction=[1, 0, 0],
            target_start=0.55,
            target_velocity=0.8,
            bias_k=2.5,
            **kwargs,
        )
    return Simulation(coords, np.zeros_like(coords), **kwargs)


@pytest.mark.parametrize("mode", ["nvt", "npt", "steered"])
def test_budget_windows_preserve_exact_state_and_reporter_steps(mode):
    policy = RetentionPolicy.strict(max_bytes=4096, retain_velocities=True)
    full = _session(mode, policy)
    guarded = _session(mode, policy)
    full.run(13, record_final_frame=True)
    guarded.run(13, max_working_set_bytes=2**40, record_final_frame=True)
    np.testing.assert_array_equal(guarded.frames.steps(), [0, 5, 10, 13])
    np.testing.assert_array_equal(guarded.frames.positions(), full.frames.positions())
    np.testing.assert_array_equal(guarded.frames.velocities(), full.frames.velocities())
    np.testing.assert_array_equal(guarded.checkpoint().prng_key, full.checkpoint().prng_key)
    assert guarded.diagnostics.summary() == full.diagnostics.summary()
    if mode == "npt":
        assert guarded.summary()["barostat_attempts"] == full.summary()["barostat_attempts"]
    if mode == "steered":
        assert guarded.summary()["steering"] == full.summary()["steering"]


def test_projected_capacity_accounts_for_chunk_slack_and_oversized_frames(monkeypatch):
    size = frame_record_bytes(2)
    monkeypatch.setattr(retention, "_DEFAULT_STRICT_CHUNK_TARGET_BYTES", 4 * size)
    store = BoundedFrameStore(n_atoms=2, policy=RetentionPolicy.strict(max_bytes=11 * size))
    for index in range(11):
        projected = store.projected_bytes(1)
        store.append(step=index, time=index, positions=np.zeros((2, 3)))
        assert projected == store.allocated_bytes
    with pytest.raises(MemoryError):
        store.projected_bytes(1)
    monkeypatch.setattr(retention, "_DEFAULT_STRICT_CHUNK_TARGET_BYTES", size - 1)
    store = BoundedFrameStore(n_atoms=2, policy=RetentionPolicy.strict(max_bytes=100 * size))
    assert store.projected_bytes(1) == size


def test_budget_rejects_before_allocating_or_advancing_and_counts_simultaneous_memory(monkeypatch):
    size = frame_record_bytes(3, store_cells=True)
    sim = _session(policy=RetentionPolicy.decimate(max_bytes=4 * size))
    monkeypatch.setattr(mx, "get_active_memory", lambda: 120)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 70)
    with pytest.raises(MemoryError, match="step 0"):
        sim.run(5, max_working_set_bytes=190 + 4 * size - 1)
    assert sim.step == sim.frames.allocated_bytes == sim.diagnostics.total_records == 0
    monkeypatch.setattr(mx, "get_active_memory", lambda: 80)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 90)
    assert sim.memory_usage()["sampled_peak_bytes"] == 190
    sim.run(5, max_working_set_bytes=170 + 4 * size)
    usage = sim.memory_usage()
    # Admission reserves a possible box change. The unchanged box is still one view.
    assert usage["total_bytes"] == 170 + 4 * (size - 36)
    assert usage["frame_bytes"] == 4 * (size - 36)


def test_budget_stops_only_at_committed_boundary_and_can_resume(monkeypatch):
    sim = _session()
    other = _session()
    monkeypatch.setattr(mx, "get_active_memory", lambda: 10 if sim.step == 0 else 70)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 20)
    with pytest.raises(MemoryError, match="step 3"):
        sim.run(7, max_working_set_bytes=80)
    assert not sim.advance_incomplete
    assert sim.step == sim.summary()["step"] == sim.checkpoint().step == 3
    sim.run(4)
    other.run(7)
    np.testing.assert_array_equal(
        np.asarray(sim.state.positions), np.asarray(other.state.positions)
    )
    assert sim.diagnostics.summary() == other.diagnostics.summary()


@pytest.mark.parametrize(("previous", "limit"), [(50, 50), (500, 75)])
def test_inner_md_cache_never_relaxes_outer_limit_and_restores_after_exception(
    monkeypatch, previous, limit
):
    cache = previous

    def set_limit(value):
        nonlocal cache
        old, cache = cache, value
        return old

    monkeypatch.setattr(nb, "_uses_metal_device", lambda: True)
    monkeypatch.setattr(nb, "_effective_metal_md_cache_limit_bytes", lambda: 200)
    monkeypatch.setattr(mx, "set_cache_limit", set_limit)
    with pytest.raises(RuntimeError, match="stop"), nb._bounded_metal_md_cache(max_cache_bytes=75):
        assert cache == limit
        with nb._bounded_metal_md_cache():
            assert cache == limit
            raise RuntimeError("stop")
    assert cache == previous


@pytest.mark.gpu
def test_metal_budget_uses_real_counters_and_restores_the_enclosing_cache(monkeypatch):
    if not mx.metal.is_available():
        pytest.skip("requires Metal")

    monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
    sentinel = 16 * 1024 * 1024
    previous = mx.set_cache_limit(sentinel)
    try:
        with mx.stream(mx.gpu):
            sim = _session(policy=RetentionPolicy.ring(max_bytes=1024))
            start = sim.memory_usage()
            assert start["mlx_active_bytes"] > 0
            with pytest.raises(MemoryError, match="step 0"):
                sim.run(6, max_working_set_bytes=1)
            assert sim.frames.allocated_bytes == sim.step == 0
            devices = []

            def observe(event):
                devices.append(mx.default_device())

            sim.run(
                6, max_working_set_bytes=start["total_bytes"] + 2 * sentinel, reporters=[observe]
            )
            mx.synchronize(mx.gpu)
            assert devices and all(device == mx.gpu for device in devices)
            assert sim.step == 6
            usage = sim.memory_usage()
            assert usage["sampled_peak_bytes"] >= usage["total_bytes"]
            assert usage["total_bytes"] == (
                usage["mlx_active_bytes"] + usage["mlx_cache_bytes"] + sim.frames.allocated_bytes
            )
            assert mx.set_cache_limit(sentinel) == sentinel
    finally:
        mx.set_cache_limit(previous)


@pytest.mark.parametrize(
    "policy", [RetentionPolicy.ring, RetentionPolicy.strict, RetentionPolicy.decimate]
)
def test_fixed_boxes_stay_broadcast_until_the_user_changes_the_cell(policy):
    import io

    from mlx_atomistic.io import load_npz_trajectory

    sim = _session(policy=policy(max_bytes=4 * frame_record_bytes(3, store_cells=True)))
    sim.run(6)
    assert sim.frames.cells().strides[0] == 0
    stream = io.BytesIO()
    sim.export(stream, fmt="npz")
    stream.seek(0)
    assert load_npz_trajectory(stream).cell_history.strides[0] == 0
    sim.set_cell(Cell.cubic(11.0))
    sim.run(5)
    np.testing.assert_array_equal(sim.frames.cells()[:, 0, 0], [10, 10, 11])
    assert sim.frames.allocated_bytes <= sim.frames.policy.max_bytes
    stream = io.BytesIO()
    sim.export(stream, fmt="npz")
    stream.seek(0)
    np.testing.assert_array_equal(load_npz_trajectory(stream).cell_history, sim.frames.cells())
    with pytest.raises(ValueError, match="changing periodicity"):
        sim.set_cell(None)
    assert sim.cell is not None
