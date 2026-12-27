"""Check retained and live DCD output without opening any files."""

from __future__ import annotations

import io
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from mlx_atomistic._session import sinks
from mlx_atomistic._session.retention import BoundedFrameStore, RetentionPolicy
from mlx_atomistic.io import StreamingDCDReporter, read_dcd_frames
from mlx_atomistic.prep.runner import _preflight_trajectory_outputs


def test_retained_dcd_only_publishes_complete_trajectory(monkeypatch):
    frames = BoundedFrameStore(n_atoms=2, policy=RetentionPolicy.strict(max_bytes=1024))
    for i in range(3):
        frames.append(positions=np.full((2, 3), i, dtype=np.float32), step=i, time=i)
    path = Path("never-opened.dcd")
    published = {path: b"old"}

    @contextmanager
    def atomic(target):
        stream = io.BytesIO()
        yield stream
        published[target] = stream.getvalue()

    real_open = Path.open

    def guard_destination(target, *args, **kwargs):
        if target == path:
            pytest.fail("retained DCD export opened the final path directly")
        return real_open(target, *args, **kwargs)

    monkeypatch.setattr(sinks, "_atomic_binary_writer", atomic)
    monkeypatch.setattr(Path, "open", guard_destination)
    positions = next(frames.iter_chunk_views())[0]
    positions[-1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        sinks.export_dcd(path, frames, dt=1.0)
    assert published[path] == b"old"

    positions[-1, 0, 0] = 2.0
    info = sinks.export_dcd(path, frames, dt=1.0)
    assert len(published[path]) == info["estimated_bytes"]
    np.testing.assert_array_equal(read_dcd_frames(io.BytesIO(published[path])).positions, positions)


@pytest.mark.parametrize("stride", [None, 2])
def test_live_dcd_rejects_off_grid_frame_and_preserves_valid_prefix(stride):
    stream = io.BytesIO()
    coords = np.zeros((2, 3), dtype=np.float32)
    with StreamingDCDReporter(stream, istart=3, nsavc=stride) as writer:
        with pytest.raises(ValueError, match="uniform step spacing"):
            writer.write_frame(coords, step=4)
        assert stream.tell() == 0
        writer.write_frame(coords, step=3)
        with pytest.raises(ValueError, match="uniform step spacing"):
            writer.write_frame(coords, step=3)
        writer.write_frame(coords, step=5)
        writer.write_frame(coords)
        with pytest.raises(ValueError, match="uniform step spacing"):
            writer.write_frame(coords, step=8)
    stream.seek(0)
    result = read_dcd_frames(stream)
    assert (result.istart, result.nsavc, result.nstep, result.n_frames) == (3, 2, 7, 3)


def test_dcd_preflight_matches_absolute_schedule_including_resumed_boundaries():
    for interval in range(1, 6):
        for start in range(interval):
            for steps in range(13):
                end = start + steps
                scheduled = sorted({start, end, *range(interval, end, interval)})
                strides = set(np.diff(scheduled))
                options = dict(
                    n_atoms=2,
                    start_step=start,
                    steps=steps,
                    sample_interval=interval,
                    diagnostic_interval=1,
                    has_cell=False,
                    dcd_requested=True,
                    npz_requested=False,
                    max_trajectory_bytes=None,
                )
                if len(strides) > 1:
                    with pytest.raises(ValueError, match="uniform step spacing"):
                        _preflight_trajectory_outputs(**options)
                else:
                    _, stride = _preflight_trajectory_outputs(**options)
                    assert stride == next(iter(strides), interval)
