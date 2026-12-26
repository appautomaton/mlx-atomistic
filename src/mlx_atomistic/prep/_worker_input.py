"""Transfer one prepared input over the private pipe to a local MD worker.

A four-byte big-endian length prefixes a JSON path or a metadata and array
manifest. Raw array bytes follow in C order, in the order of the manifest.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import numpy as np

from mlx_atomistic.prep.io import NPZ_ARRAY_NAMES, OPTIONAL_NPZ_ARRAY_DEFAULTS, _as_jsonable
from mlx_atomistic.prep.schema import PreparedSystem, PreparedSystemMetadata

_ARRAY_NAMES = (*NPZ_ARRAY_NAMES, *OPTIONAL_NPZ_ARRAY_DEFAULTS)
_MAX_HEADER_BYTES = 16 * 1024 * 1024
_BLOCK_BYTES = 256 * 1024


def _write_all(stream: BinaryIO, data: memoryview) -> None:
    while data:
        block = data[:_BLOCK_BYTES]
        written = stream.write(block)
        if written is None or not 0 < written <= len(block):
            raise OSError("failed to write prepared input")
        data = data[written:]


def _read_into(stream: BinaryIO, data: memoryview) -> None:
    while data:
        block = data[:_BLOCK_BYTES]
        count = stream.readinto(block)
        if count is None or not 0 < count <= len(block):
            raise EOFError("truncated prepared input")
        data = data[count:]


def _read_exact(stream: BinaryIO, size: int) -> bytearray:
    # Require the first block before allocating a large buffer on a broken pipe.
    first = bytearray(min(size, _BLOCK_BYTES))
    _read_into(stream, memoryview(first))
    if len(first) == size:
        return first
    data = bytearray(size)
    data[: len(first)] = first
    _read_into(stream, memoryview(data)[len(first) :])
    return data


def _layout(specs: dict) -> dict[str, tuple[np.dtype, tuple[int, ...], int]]:
    if not isinstance(specs, dict) or not set(NPZ_ARRAY_NAMES) <= specs.keys() <= set(_ARRAY_NAMES):
        raise ValueError("missing or unknown prepared array names")
    layout = {}
    for name, spec in specs.items():
        if not isinstance(spec, list) or len(spec) != 3 or not isinstance(spec[0], str):
            raise ValueError(f"invalid prepared array descriptor for {name}")
        descr, shape, size = spec
        try:
            dtype = np.dtype(descr)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid prepared dtype for {name}") from exc
        if dtype.kind not in "biufSU" or not 0 < dtype.itemsize <= _BLOCK_BYTES:
            raise ValueError(f"unsupported prepared dtype for {name}: {descr}")
        if (
            not isinstance(shape, list)
            or not 1 <= len(shape) <= 3
            or any(type(dim) is not int or not 0 <= dim <= sys.maxsize for dim in shape)
            or type(size) is not int
            or size != math.prod(shape) * dtype.itemsize
            or size > sys.maxsize
        ):
            raise ValueError(f"invalid prepared shape or byte count for {name}")
        layout[name] = (dtype, tuple(shape), size)
    return layout


def write_prepared(stream: BinaryIO, prepared: PreparedSystem | str | Path) -> None:
    """Send a path or stream the arrays of an in-memory system without an archive."""
    arrays = {}
    if isinstance(prepared, PreparedSystem):
        arrays = {name: np.asarray(getattr(prepared, name)) for name in _ARRAY_NAMES}
        specs = {k: [v.dtype.str, list(v.shape), v.nbytes] for k, v in arrays.items()}
        _layout(specs)
        header = {"metadata": _as_jsonable(prepared.metadata.to_json_dict()), "arrays": specs}
    else:
        header = str(Path(prepared))
    encoded = json.dumps(header, separators=(",", ":")).encode()
    if len(encoded) > _MAX_HEADER_BYTES:
        raise ValueError("prepared input header too large")
    _write_all(stream, memoryview(len(encoded).to_bytes(4)))
    _write_all(stream, memoryview(encoded))
    for array in arrays.values():
        if not array.size:
            continue
        if array.flags.c_contiguous:
            _write_all(stream, memoryview(array).cast("B"))
        else:
            # A strided or broadcast view may be much larger than its backing store.
            step = _BLOCK_BYTES // array.itemsize
            for start in range(0, array.size, step):
                _write_all(stream, memoryview(array.flat[start : start + step]).cast("B"))


def read_prepared(
    stream: BinaryIO,
    *,
    max_bytes: int | None = None,
    before_arrays: Callable[[int], None] | None = None,
) -> PreparedSystem | Path:
    """Receive one input, optionally limiting the total bytes of transferred arrays."""
    if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0):
        raise ValueError("max_bytes must be a non-negative integer")
    size = int.from_bytes(_read_exact(stream, 4))
    if not 0 < size <= _MAX_HEADER_BYTES:
        raise ValueError("invalid prepared input header length")
    header = json.loads(_read_exact(stream, size))
    if isinstance(header, str) and header:
        return Path(header)
    if not isinstance(header, dict) or header.keys() != {"metadata", "arrays"}:
        raise ValueError("invalid prepared input header")
    layout = _layout(header["arrays"])
    total = sum(size for _, _, size in layout.values())
    if max_bytes is not None and total > max_bytes:
        raise MemoryError(f"prepared arrays require {total} bytes, exceeding max_bytes={max_bytes}")
    try:
        metadata = PreparedSystemMetadata.from_json_dict(header["metadata"])
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid prepared input metadata") from exc
    if before_arrays is not None:
        before_arrays(total)
    arrays = {
        name: np.frombuffer(_read_exact(stream, size), dtype=dtype).reshape(shape)
        for name, (dtype, shape, size) in layout.items()
    }
    prepared = PreparedSystem(metadata=metadata, **arrays)
    prepared.validate()
    return prepared
