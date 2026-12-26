"""In-memory tests of the local worker's prepared input stream."""

import json
from dataclasses import fields, replace
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from mlx_atomistic.prep import _worker_input as codec
from mlx_atomistic.prep.io import synthetic_prepared_system
from mlx_atomistic.prep.schema import PreparedSystem


class _FragmentedPipe(BytesIO):
    def write(self, data):
        assert 0 < len(data) <= codec._BLOCK_BYTES
        return super().write(data[:7])

    def readinto(self, data):
        assert 0 < len(data) <= codec._BLOCK_BYTES
        return super().readinto(data[:11])


def _encode(prepared):
    stream = BytesIO()
    codec.write_prepared(stream, prepared)
    return stream.getvalue()


def _parts():
    data = _encode(synthetic_prepared_system())
    end = 4 + int.from_bytes(data[:4])
    return json.loads(data[4:end]), data[end:]


def _frame(header):
    data = json.dumps(header).encode()
    return len(data).to_bytes(4) + data


def test_fragmented_stream_preserves_all_arrays_and_metadata(monkeypatch):
    monkeypatch.setattr(codec, "_BLOCK_BYTES", 64)
    base = synthetic_prepared_system()
    prepared = replace(
        base,
        metadata=replace(base.metadata, warnings=["α\nβ"], protocol_metadata={"seed": np.int32(7)}),
        positions=base.positions.astype(">f8")[:, ::-1],
        atom_names=np.asarray(["碳", "O1"], dtype=">U3"),
        hmr_original_masses=base.masses.astype(np.float64),
        charmm_cmap_grids=np.broadcast_to(np.eye(4, dtype=np.float32), (8, 4, 4)),
        nonbonded_pairs=np.tile(np.array([[0, 1]], dtype=np.int32), (50, 1)),
    )
    stream = _FragmentedPipe()
    codec.write_prepared(stream, prepared)
    stream.write(b"next")
    stream.seek(0)
    restored = codec.read_prepared(stream)
    assert stream.read() == b"next"
    assert isinstance(restored, PreparedSystem)
    assert restored.metadata == prepared.metadata
    for field in fields(prepared):
        if field.name != "metadata":
            original = getattr(prepared, field.name)
            actual = getattr(restored, field.name)
            assert actual.shape == original.shape
            assert actual.dtype == original.dtype
            assert actual.tobytes() == original.tobytes()


@pytest.mark.parametrize("path", ["prepared/系统\n1", Path("existing input")])
def test_path_is_passed_through_without_opening_it(path):
    stream = BytesIO(_encode(path) + b"next")
    assert codec.read_prepared(stream, max_bytes=0) == Path(path)
    assert stream.read() == b"next"


def test_missing_optional_array_uses_schema_default():
    header, body = _parts()
    del header["arrays"]["charmm_cmap_grids"]
    restored = codec.read_prepared(BytesIO(_frame(header) + body))
    assert restored.charmm_cmap_grids.shape == (0, 0, 0)
    assert restored.charmm_cmap_grids.dtype == np.float32


def test_array_budget_is_enforced_before_reading_any_array():
    header, body = _parts()
    prefix = _frame(header)
    stream = BytesIO(prefix + body)
    with pytest.raises(MemoryError, match="max_bytes"):
        codec.read_prepared(stream, max_bytes=len(body) - 1)
    assert stream.tell() == len(prefix)
    stream.seek(0)
    assert codec.read_prepared(stream, max_bytes=len(body)).atom_count == 2


@pytest.mark.parametrize("limit", [-1, True, 1.5])
def test_invalid_budget(limit):
    with pytest.raises(ValueError, match="max_bytes"):
        codec.read_prepared(BytesIO(), max_bytes=limit)


@pytest.mark.parametrize("end", [0, 2, 4, 5, -1])
def test_truncated_stream(end):
    with pytest.raises(EOFError, match="truncated"):
        codec.read_prepared(BytesIO(_encode(synthetic_prepared_system())[:end]))


@pytest.mark.parametrize("header", [None, "", [], {"unexpected": 1}])
def test_malformed_header(header):
    with pytest.raises(ValueError, match="header"):
        codec.read_prepared(BytesIO(_frame(header)))


def test_header_limit_applies_in_both_directions(monkeypatch):
    monkeypatch.setattr(codec, "_MAX_HEADER_BYTES", 8)
    stream = BytesIO()
    with pytest.raises(ValueError, match="header"):
        codec.write_prepared(stream, "very long path")
    assert stream.tell() == 0
    for size in (0, 9):
        with pytest.raises(ValueError, match="header"):
            codec.read_prepared(BytesIO(size.to_bytes(4)))


def test_object_array_rejected_before_writing():
    base = synthetic_prepared_system()
    stream = BytesIO()
    with pytest.raises(ValueError, match="dtype"):
        codec.write_prepared(stream, replace(base, symbols=base.symbols.astype(object)))
    assert stream.tell() == 0


@pytest.mark.parametrize("name", ["missing", "unknown"])
def test_array_names_checked_before_reading_body(name):
    header, _ = _parts()
    arrays = header["arrays"]
    if name == "missing":
        del arrays["angles"]
    else:
        arrays["unknown"] = arrays["angles"]
    with pytest.raises(ValueError, match="array names"):
        codec.read_prepared(BytesIO(_frame(header)))


@pytest.mark.parametrize(
    "spec",
    [
        ["|O", [0], 0],
        ["invalid", [0], 0],
        ["<f8", [False], 0],
        ["<f8", [-1], -8],
        ["<f8", [1], 4],
        ["<f8", [2**63], 2**66],
        ["<f8", [0]],
    ],
)
def test_invalid_descriptor_rejected_before_reading_body(spec):
    header, _ = _parts()
    header["arrays"]["hmr_original_masses"] = spec
    with pytest.raises(ValueError, match="prepared"):
        codec.read_prepared(BytesIO(_frame(header)))


def test_stalled_writer_raises():
    class Stalled(BytesIO):
        def write(self, data):
            return 0

    with pytest.raises(OSError, match="write"):
        codec.write_prepared(Stalled(), "prepared")


def test_truncated_first_block_does_not_allocate_declared_array(monkeypatch):
    header, _ = _parts()
    size = 2 * codec._BLOCK_BYTES
    header["arrays"]["symbols"] = ["|S1", [size], size]
    stream = BytesIO(_frame(header) + b"x")
    allocations = []

    def allocate(length):
        allocations.append(length)
        return bytearray(length)

    monkeypatch.setattr(codec, "bytearray", allocate, raising=False)
    with pytest.raises(EOFError, match="truncated"):
        codec.read_prepared(stream)
    assert max(allocations) == codec._BLOCK_BYTES


def test_missing_metadata_version_rejected_before_body():
    header, _ = _parts()
    del header["metadata"]["artifact_version"]
    with pytest.raises(ValueError, match="metadata"):
        codec.read_prepared(BytesIO(_frame(header)))
