"""Verify in-place trajectory thinning, sampling independence, and export provenance."""

import io

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import RetentionPolicy
from mlx_atomistic._session import sinks
from mlx_atomistic._session.observation import BoundedDiagnosticSummary
from mlx_atomistic._session.retention import BoundedFrameStore, frame_record_bytes
from mlx_atomistic.core import Cell
from mlx_atomistic.io import load_npz_trajectory, read_dcd_frames
from mlx_atomistic.prep import simulation_from_prepared, synthetic_prepared_system


@pytest.mark.parametrize("capacity", [2, 3, 4, 5, 17])
def test_decimation_reuses_storage_and_keeps_all_fields_aligned(capacity):
    size = frame_record_bytes(2, retain_velocities=True, store_cells=True)
    budget = capacity * size + 3
    store = BoundedFrameStore(
        n_atoms=2,
        policy=RetentionPolicy.decimate(max_bytes=budget, retain_velocities=True),
        store_cells=True,
    )
    store.preflight_segment(100)
    coords = np.arange(6, dtype=np.float32).reshape(2, 3)
    storage = None
    for index in range(100):
        store.append(
            step=3 * index + 2,
            time=0.25 * index,
            positions=coords + index,
            velocities=coords - index,
            cell=Cell.cubic(index + 1.0),
        )
        data = next(store.iter_chunk_views())
        if storage is None:
            storage = data
        assert all(np.shares_memory(a, b) for a, b in zip(storage, data, strict=True))
        assert store.allocated_bytes == capacity * size <= budget
        stride = 1
        while (index // stride) + 1 > capacity:
            stride *= 2
        indices = np.arange(0, index + 1, stride)
        assert store.metadata()["sample_event_stride"] == stride
        assert store.retained_count == len(indices)
        assert store.dropped_frames == index + 1 - len(indices)
        np.testing.assert_array_equal(data[0][:, 0, 0], indices)
        np.testing.assert_array_equal(data[1][:, 0, 0], -indices)
        np.testing.assert_array_equal(data[2][:, 1, 1], indices + 1)
        np.testing.assert_array_equal(data[3], 3 * indices + 2)
        np.testing.assert_array_equal(data[4], indices * 0.25)
    store.clear()
    assert store.metadata()["sample_event_stride"] == 1
    assert store.retained_count == store.dropped_frames == 0


def test_decimation_skips_host_conversion_for_dropped_events():
    size = frame_record_bytes(1)
    with pytest.raises(MemoryError, match="two frames"):
        BoundedFrameStore(n_atoms=1, policy=RetentionPolicy.decimate(max_bytes=size))
    store = BoundedFrameStore(n_atoms=1, policy=RetentionPolicy.decimate(max_bytes=2 * size))
    for index in range(3):
        store.append(step=index, time=index, positions=np.ones((1, 3)))
    # Event 3 is outside the retained sampling grid and must never touch the array.
    store.append(step=3, time=3, positions=object())
    np.testing.assert_array_equal(store.steps(), [0, 2])


def test_decimation_does_not_change_integration_reporters_or_segment_boundaries():
    def make(policy):
        return simulation_from_prepared(
            synthetic_prepared_system(),
            seed=29,
            temperature=1.0,
            sample_interval=2,
            diagnostic_interval=1,
            retention=policy,
        )

    size = frame_record_bytes(2)
    split = make(RetentionPolicy.decimate(max_bytes=4 * size))
    whole = make(RetentionPolicy.strict(max_bytes=32 * size))
    seen = []

    def observe(event):
        if event.event_type == "sample":
            seen.append(event.step)

    split.attach_sink(observe)
    split.run(7)
    split.run(18)
    whole.run(25)
    np.testing.assert_array_equal(seen, whole.frames.steps())
    np.testing.assert_array_equal(split.frames.steps(), [0, 8, 16, 24])
    np.testing.assert_array_equal(split.frames.positions(), whole.frames.positions()[::4])
    np.testing.assert_array_equal(
        np.asarray(split.state.positions), np.asarray(whole.state.positions)
    )
    assert split.diagnostics.summary() == whole.diagnostics.summary()

    for fmt in ("npz", "dcd"):
        stream = io.BytesIO()
        info = split.export(stream, fmt=fmt)
        assert info["sample_event_stride"] == 4 and info["retained_step_stride"] == 8
        assert info["dropped_frames"] == 9
        stream.seek(0)
        if fmt == "npz":
            record = load_npz_trajectory(stream)
            assert record.metadata["retention"]["retained_step_stride"] == 8
            np.testing.assert_array_equal(record.sampled_steps, split.frames.steps())
        else:
            dcd = read_dcd_frames(stream)
            assert (dcd.istart, dcd.nsavc, dcd.nstep) == (0, 8, 24)


def test_irregular_spacing_rejected_before_dcd_header_but_preserved_in_npz():
    sim = simulation_from_prepared(
        synthetic_prepared_system(),
        sample_interval=3,
        retention=RetentionPolicy.decimate(max_bytes=4096),
    )
    sim.run(7, record_final_frame=True)
    out = io.BytesIO()
    with pytest.raises(ValueError, match="uniform step spacing"):
        sim.export(out, fmt="dcd")
    assert out.tell() == 0
    assert sim.export(out, fmt="npz")["retained_step_stride"] is None
    out.seek(0)
    np.testing.assert_array_equal(load_npz_trajectory(out).sampled_steps, [0, 3, 6, 7])


@pytest.mark.parametrize("capacity", [2, 3])
def test_decimation_validates_shapes_and_velocities_before_mutating_history(capacity):
    size = frame_record_bytes(2, retain_velocities=True, store_cells=True)
    fixed = Cell.cubic(10.0)
    store = BoundedFrameStore(
        n_atoms=2,
        policy=RetentionPolicy.decimate(max_bytes=capacity * size, retain_velocities=True),
        fixed_cell=fixed,
    )
    base_pos = np.arange(6, dtype=np.float32).reshape(2, 3)
    for index in range(capacity):
        store.append(
            step=index,
            time=0.5 * index,
            positions=base_pos + index,
            velocities=-(base_pos + index),
            cell=fixed,
        )

    expected_steps = store.steps().copy()
    expected_pos = store.positions().copy()
    expected_vel = store.velocities().copy()
    assert store.retained_count == capacity
    assert store.metadata()["sample_event_stride"] == 1

    # Invalid positions (NumPy, MLX, and Python list) at the decimation boundary must not decimate.
    for bad_positions in (
        np.zeros((1, 3), dtype=np.float32),
        mx.zeros((3, 3), dtype=mx.float32),
        [[0.0, 0.0, 0.0]],
    ):
        with pytest.raises(ValueError, match="expected positions shape"):
            store.append(
                step=capacity,
                time=0.5 * capacity,
                positions=bad_positions,
                velocities=np.zeros((2, 3), dtype=np.float32),
                cell=None,
            )
        assert store.retained_count == capacity
        assert store.total_seen == capacity
        assert store.metadata()["sample_event_stride"] == 1
        assert store.fixed_cell is fixed
        np.testing.assert_array_equal(store.steps(), expected_steps)
        np.testing.assert_array_equal(store.positions(), expected_pos)
        np.testing.assert_array_equal(store.velocities(), expected_vel)

    # Missing velocities at the decimation boundary must not decimate.
    with pytest.raises(ValueError, match="retain_velocities=True requires frame velocities"):
        store.append(
            step=capacity,
            time=0.5 * capacity,
            positions=np.zeros((2, 3), dtype=np.float32),
            velocities=None,
            cell=fixed,
        )
    assert store.retained_count == capacity
    assert store.total_seen == capacity
    assert store.metadata()["sample_event_stride"] == 1
    np.testing.assert_array_equal(store.steps(), expected_steps)

    # Wrong velocities shape (NumPy and MLX) at the decimation boundary must not decimate.
    for bad_velocities in (
        np.zeros((2, 2), dtype=np.float32),
        mx.zeros((1, 3), dtype=mx.float32),
        [[1.0, 2.0, 3.0]],
    ):
        with pytest.raises(ValueError, match="expected velocities shape"):
            store.append(
                step=capacity,
                time=0.5 * capacity,
                positions=np.zeros((2, 3), dtype=np.float32),
                velocities=bad_velocities,
                cell=fixed,
            )
        assert store.retained_count == capacity
        assert store.total_seen == capacity
        assert store.metadata()["sample_event_stride"] == 1
        np.testing.assert_array_equal(store.steps(), expected_steps)

    # A subsequent valid frame decimates cleanly without losing earlier integrity.
    store.append(
        step=capacity,
        time=0.5 * capacity,
        positions=base_pos + capacity,
        velocities=-(base_pos + capacity),
        cell=fixed,
    )
    assert store.metadata()["sample_event_stride"] == 2
    assert store.total_seen == capacity + 1
    np.testing.assert_array_equal(store.steps(), [0, 2])
    np.testing.assert_array_equal(store.positions()[:, 0, 0], [0.0, 2.0])
    np.testing.assert_array_equal(store.velocities()[:, 0, 0], [0.0, -2.0])


def test_decimation_skipped_frames_never_trigger_host_sync():
    class _NoHostSyncArray:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape

        def __array__(self, dtype=None):
            del dtype
            raise AssertionError("skipped frame must not trigger host conversion")

    size = frame_record_bytes(2, retain_velocities=True)
    store = BoundedFrameStore(
        n_atoms=2,
        policy=RetentionPolicy.decimate(max_bytes=3 * size, retain_velocities=True),
    )
    for index in range(3):
        store.append(
            step=index,
            time=float(index),
            positions=np.full((2, 3), float(index), dtype=np.float32),
            velocities=np.full((2, 3), -float(index), dtype=np.float32),
        )

    # Bad shape at odd decimation boundary fails via lightweight .shape without __array__.
    with pytest.raises(ValueError, match="expected positions shape"):
        store.append(
            step=3,
            time=3.0,
            positions=_NoHostSyncArray((1, 3)),
            velocities=_NoHostSyncArray((2, 3)),
        )
    assert store.retained_count == 3
    assert store.metadata()["sample_event_stride"] == 1

    # Valid shape at odd decimation boundary decimates and skips without __array__.
    store.append(
        step=3,
        time=3.0,
        positions=_NoHostSyncArray((2, 3)),
        velocities=_NoHostSyncArray((2, 3)),
    )
    assert store.metadata()["sample_event_stride"] == 2
    np.testing.assert_array_equal(store.steps(), [0, 2])

    # Event 4 is stored, then event 5 is off-grid and never touches __array__.
    store.append(
        step=4,
        time=4.0,
        positions=np.full((2, 3), 4.0, dtype=np.float32),
        velocities=np.full((2, 3), -4.0, dtype=np.float32),
    )
    store.append(
        step=5,
        time=5.0,
        positions=_NoHostSyncArray((2, 3)),
        velocities=_NoHostSyncArray((2, 3)),
    )
    np.testing.assert_array_equal(store.steps(), [0, 2, 4])


@pytest.mark.parametrize(
    "policy_fn",
    [RetentionPolicy.strict, RetentionPolicy.ring, RetentionPolicy.decimate],
)
def test_fixed_cell_store_materializes_cells_when_cell_none_arrives(policy_fn):
    size = frame_record_bytes(2, store_cells=True)
    fixed = Cell.cubic(10.0)
    store = BoundedFrameStore(
        n_atoms=2,
        policy=policy_fn(max_bytes=5 * size),
        fixed_cell=fixed,
    )
    coords = np.zeros((2, 3), dtype=np.float32)
    store.append(step=0, time=0.0, positions=coords, cell=fixed)
    store.append(step=1, time=1.0, positions=coords + 1.0, cell=fixed)
    assert store.fixed_cell is fixed
    assert store.cells().strides[0] == 0

    # Transition to cell=None must materialize prior fixed boxes and write zeros.
    store.append(step=2, time=2.0, positions=coords + 2.0, cell=None)
    assert store.fixed_cell is None
    cells = store.cells()
    assert cells is not None
    assert cells.shape == (3, 3, 3)
    assert cells.strides[0] != 0
    np.testing.assert_array_equal(cells[0], np.asarray(fixed.matrix, dtype=np.float32))
    np.testing.assert_array_equal(cells[1], np.asarray(fixed.matrix, dtype=np.float32))
    np.testing.assert_array_equal(cells[2], np.zeros((3, 3), dtype=np.float32))

    # Subsequent frames preserve the non-fixed cell history (zeros and later boxes).
    later = Cell.cubic(12.0)
    store.append(step=3, time=3.0, positions=coords + 3.0, cell=None)
    store.append(step=4, time=4.0, positions=coords + 4.0, cell=later)
    full_cells = store.cells()
    assert full_cells is not None
    np.testing.assert_array_equal(full_cells[0], np.asarray(fixed.matrix, dtype=np.float32))
    np.testing.assert_array_equal(full_cells[1], np.asarray(fixed.matrix, dtype=np.float32))
    np.testing.assert_array_equal(full_cells[2], np.zeros((3, 3), dtype=np.float32))
    np.testing.assert_array_equal(full_cells[3], np.zeros((3, 3), dtype=np.float32))
    np.testing.assert_array_equal(full_cells[4], np.asarray(later.matrix, dtype=np.float32))

    stream = io.BytesIO()
    sinks.export_npz(stream, store, BoundedDiagnosticSummary(), cell=None)
    stream.seek(0)
    record = load_npz_trajectory(stream)
    np.testing.assert_array_equal(record.cell_history, full_cells)
