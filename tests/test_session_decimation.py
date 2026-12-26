"""Verify in-place trajectory thinning, sampling independence, and export provenance."""

import io

import numpy as np
import pytest

from mlx_atomistic import RetentionPolicy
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
