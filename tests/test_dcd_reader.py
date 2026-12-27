"""CPU-only checks of single-pass DCD ingestion with in-memory streams."""

import gzip
import io
import struct
import weakref
from pathlib import Path

import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.analysis import compute_dihedrals
from mlx_atomistic.core import Cell
from mlx_atomistic.io import StreamingDCDReporter, iter_dcd_chunks, read_dcd_frames
from mlx_atomistic.prep._inspect import inspect_dcd

_HEADER = 92 + 92 + 12  # Main record, one title line and atom count.
_COORDINATES = 3 * (8 + 4 * 4)


class _Pipe(io.BytesIO):
    def seekable(self):
        return False

    def seek(self, *args):
        pytest.fail("a pipe cannot rewind")

    def read(self, size=-1):
        assert 0 < size <= 65_536
        return super().read(min(3, size))


def _recording(count=5, *, periodic=False, unknown=False):
    positions = np.tile(
        np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=np.float32),
        (count, 1, 1),
    )
    positions[:, 3, 2] = np.arange(count) - 2
    stream = io.BytesIO()
    with StreamingDCDReporter(
        stream, istart=7, nsavc=5, dt=0.125, title="four atoms"
    ) as writer:
        for i, frame in enumerate(positions):
            cell = Cell([[10 + i, 0, 0], [3, 4, 0], [0, 0, 8]]) if periodic else None
            writer.write_frame(frame, cell=cell)
    data = bytearray(stream.getvalue())
    # Some external writers store the run endpoint one stride after the last sample.
    struct.pack_into("<i", data, 20, 7 + count * 5)
    if unknown:
        struct.pack_into("<i", data, 8, 0)
    return data, positions


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("unknown", [False, True])
def test_short_reads_match_source_and_preserve_chunk_timing(periodic, unknown):
    data, expected = _recording(periodic=periodic, unknown=unknown)
    for stream in (io.BytesIO(data), _Pipe(data)):
        full = read_dcd_frames(stream)
        assert not stream.closed and stream.tell() == len(data)
        assert (full.istart, full.nsavc, full.nstep, full.dt) == (7, 5, 32, 0.125)
        assert full.titles == ("four atoms",)
        np.testing.assert_array_equal(full.positions, expected, strict=True)
    stream = _Pipe(data)
    reader = iter_dcd_chunks(stream, chunk_size=2)
    first = next(reader)
    assert stream.tell() == _HEADER + 2 * (_COORDINATES + 56 * periodic)
    blocks = [first, *reader]
    assert not stream.closed and stream.tell() == len(data)
    timing = [(b.n_frames, b.istart, b.nstep) for b in blocks]
    assert timing == [(2, 7, 12), (2, 17, 22), (1, 27, 27)]
    assert all((b.nsavc, b.dt, b.titles) == (5, 0.125, full.titles) for b in blocks)
    np.testing.assert_array_equal(np.concatenate([b.positions for b in blocks]), expected)
    if periodic:
        np.testing.assert_allclose(full.unit_cell_lengths[:, 0], np.arange(10, 15))
        np.testing.assert_allclose(full.unit_cell_angles[0], [90, 90, np.degrees(np.arccos(0.6))])
        for field in ("unit_cell_lengths", "unit_cell_angles"):
            values = np.concatenate([getattr(b, field) for b in blocks])
            np.testing.assert_array_equal(values, getattr(full, field), strict=True)
    else:
        assert all(b.unit_cell_lengths is b.unit_cell_angles is None for b in [full, *blocks])
    quads = [[0, 1, 2, 3]]
    observed = np.concatenate([compute_dihedrals(b.positions, quads) for b in blocks])
    np.testing.assert_allclose(observed, compute_dihedrals(expected, quads))


def test_cosine_cell_and_unknown_length_on_a_partially_seekable_stream():
    class NoEndSeek(io.BytesIO):
        def seek(self, offset, whence=io.SEEK_SET):
            if whence == io.SEEK_END:
                raise io.UnsupportedOperation("cannot seek from end")
            return super().seek(offset, whence)

    data, _ = _recording(1, periodic=True)
    struct.pack_into("<6d", data, _HEADER + 4, 10, 0.6, 5, 0, 0, 8)
    for result in (
        read_dcd_frames(NoEndSeek(data)),
        next(iter_dcd_chunks(_Pipe(data), chunk_size=3)),
    ):
        np.testing.assert_allclose(result.unit_cell_lengths, [[10, 5, 8]])
        np.testing.assert_allclose(result.unit_cell_angles, [[90, 90, np.degrees(np.arccos(0.6))]])


@pytest.mark.parametrize("buffered", [False, True])
def test_seekable_decompressor_never_replays_payload_or_scans_before_admission(
    monkeypatch, buffered
):
    class CountedSource(io.BytesIO):
        bytes_read = 0

        def read(self, size=-1):
            # Keep gzip read-ahead smaller than this in-memory recording.
            chunk = super().read(min(size, 512))
            self.bytes_read += len(chunk)
            return chunk

    data, expected = _recording(180)
    compressed = gzip.compress(data, compresslevel=0, mtime=0)

    def open_recording(source):
        stream = gzip.GzipFile(fileobj=source, mode="rb")
        return io.BufferedReader(stream, buffer_size=1024) if buffered else stream

    source = CountedSource(compressed)
    with open_recording(source) as stream:
        np.testing.assert_array_equal(read_dcd_frames(stream).positions, expected)
    assert source.bytes_read == len(compressed)

    def deny(**kwargs):
        raise MemoryError("no room")

    monkeypatch.setattr(_admission, "admit", deny)
    source = CountedSource(compressed)
    with open_recording(source) as stream, pytest.raises(MemoryError, match="no room"):
        read_dcd_frames(stream)
    assert 0 < source.bytes_read < len(compressed)


@pytest.mark.parametrize(
    ("offset", "error"),
    [(40, "fixed atoms"), (52, "four-dimensional"), (96, "title block")],
)
def test_unsupported_layouts_rejected_by_both_readers_and_inspector(offset, error):
    data, _ = _recording()
    struct.pack_into("<i", data, offset, 2)
    for read in (read_dcd_frames, inspect_dcd, lambda s: next(iter_dcd_chunks(s, chunk_size=2))):
        with pytest.raises(ValueError, match=error):
            read(_Pipe(data))


def test_admission_covers_output_once_and_growth_is_geometric(monkeypatch):
    data, expected = _recording(143, periodic=True, unknown=True)
    requests = []
    monkeypatch.setattr(
        _admission, "admit", lambda *, additional_bytes: requests.append(additional_bytes)
    )
    allocations = []
    empty = np.empty

    def track(shape, *args, **kwargs):
        allocations.append(shape)
        return empty(shape, *args, **kwargs)

    monkeypatch.setattr(np, "empty", track)
    full = read_dcd_frames(io.BytesIO(data))
    assert allocations == [(143, 4, 3), (143, 3), (143, 3)]
    assert len(requests) == 1 and requests[0] >= expected.nbytes + 143 * 48
    requests.clear()
    reader = iter_dcd_chunks(_Pipe(data), chunk_size=1)
    first = weakref.ref(next(reader).positions)
    next(reader)
    assert first() is None
    assert sum(block.n_frames for block in reader) == 141
    assert len(requests) == 1 and requests[0] < expected.nbytes
    requests.clear()
    streamed = read_dcd_frames(_Pipe(data))
    assert 1 < len(requests) < 8
    np.testing.assert_array_equal(streamed.positions, full.positions)
    np.testing.assert_array_equal(streamed.unit_cell_lengths, full.unit_cell_lengths)
    np.testing.assert_array_equal(streamed.unit_cell_angles, full.unit_cell_angles)


@pytest.mark.parametrize("source", [io.BytesIO, _Pipe])
def test_denial_precedes_frame_payload_and_arrays(monkeypatch, source):
    data, _ = _recording(periodic=True)

    def deny(**kwargs):
        raise MemoryError("no room")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(np, "empty", lambda *a, **kw: pytest.fail("allocated before admission"))
    for read in (read_dcd_frames, lambda s: next(iter_dcd_chunks(s, chunk_size=2))):
        stream = source(data)
        with pytest.raises(MemoryError, match="no room"):
            read(stream)
        assert not stream.closed and stream.tell() == _HEADER


@pytest.mark.parametrize("offset", [0, 92, _HEADER - 8, _HEADER])
def test_invalid_record_sizes_are_rejected_before_payload(offset):
    data, _ = _recording()
    struct.pack_into("<i", data, offset, 2**31 - 1)
    stream = _Pipe(data)
    with pytest.raises(ValueError, match="record"):
        read_dcd_frames(stream)
    assert stream.tell() == offset + 4 + (4 if offset == _HEADER - 8 else 0)


def test_unverified_header_cannot_size_a_trajectory(monkeypatch):
    data, _ = _recording()
    struct.pack_into("<i", data, 8, 2**31 - 1)
    requests = []
    monkeypatch.setattr(
        _admission, "admit", lambda *, additional_bytes: requests.append(additional_bytes)
    )
    with pytest.raises(ValueError, match="declares"):
        read_dcd_frames(io.BytesIO(data))
    assert not requests
    with pytest.raises(ValueError, match="declares"):
        read_dcd_frames(_Pipe(data))
    assert len(requests) == 1 and requests[0] < 65_536
    # A legal but implausible first axis length followed by EOF cannot allocate a frame.
    struct.pack_into("<i", data, _HEADER - 8, 100_000_000)
    struct.pack_into("<i", data, _HEADER, 400_000_000)
    monkeypatch.setattr(np, "empty", lambda *a, **kw: pytest.fail("trusted the atom count"))
    with pytest.raises(ValueError, match="truncated"):
        read_dcd_frames(_Pipe(data[: _HEADER + 4]))


@pytest.mark.parametrize("declared", [4, 6])
def test_frame_count_checked_on_exhaustion(declared):
    data, _ = _recording()
    struct.pack_into("<i", data, 8, declared)
    stream = _Pipe(data)
    reader = iter_dcd_chunks(stream, chunk_size=2)
    assert next(reader).n_frames == next(reader).n_frames == 2
    with pytest.raises(ValueError, match=f"declares {declared} frames"):
        next(reader)
    assert not stream.closed


def test_malformed_tail_and_handle_lifetime(monkeypatch):
    data, _ = _recording()
    borrowed = _Pipe(data)
    reader = iter_dcd_chunks(borrowed, chunk_size=1)
    next(reader)
    reader.close()
    assert not borrowed.closed and borrowed.tell() == _HEADER + _COORDINATES

    path = Path("memory.dcd")
    real_open = Path.open

    def open_recording(target, *args, **kwargs):
        if target == path:
            return stream
        return real_open(target, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_recording)
    for mode in ("complete", "close", "bad_marker"):
        if mode == "bad_marker":
            data[-1] ^= 1
        stream = io.BytesIO(data)
        reader = iter_dcd_chunks(path, chunk_size=2)
        assert next(reader).n_frames == 2 and not stream.closed
        if mode == "close":
            reader.close()
        elif mode == "bad_marker":
            with pytest.raises(ValueError, match="mismatched Fortran"):
                list(reader)
            with pytest.raises(ValueError, match="mismatched Fortran"):
                read_dcd_frames(io.BytesIO(data))
        else:
            assert sum(block.n_frames for block in reader) == 3
        assert stream.closed


@pytest.mark.parametrize("periodic", [True, False])
def test_empty_and_partial_frames_on_pipes(periodic):
    data, _ = _recording(periodic=periodic, unknown=True)
    empty = data[:_HEADER]
    assert inspect_dcd(_Pipe(empty))["n_frames"] == 0
    assert read_dcd_frames(_Pipe(empty)).positions.shape == (0, 4, 3)
    assert list(iter_dcd_chunks(_Pipe(empty), chunk_size=4)) == []
    for truncated in (data[:-1], data[:-24], data[: _HEADER + 1]):
        with pytest.raises(ValueError, match="truncated"):
            read_dcd_frames(_Pipe(truncated))
        with pytest.raises(ValueError, match="truncated"):
            inspect_dcd(_Pipe(truncated))


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_chunk_size_rejected_before_reading(size):
    stream = _Pipe(b"invalid")
    with pytest.raises(ValueError, match="chunk_size"):
        next(iter_dcd_chunks(stream, chunk_size=size))
    assert stream.tell() == 0 and not stream.closed
