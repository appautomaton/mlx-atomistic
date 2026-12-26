"""Bounded binary reads and NPY header validation for in-memory and archive inputs."""

from __future__ import annotations

import ast
import math
import struct
from dataclasses import dataclass
from typing import Any, BinaryIO

import numpy as np

_NPY_MAGIC = b"\x93NUMPY"
_NPY_HEADER_KEYS = frozenset({"descr", "fortran_order", "shape"})
_MAX_NPY_HEADER_BYTES = 10_000


@dataclass(frozen=True, slots=True)
class _NpyHeader:
    shape: tuple[int, ...]
    fortran_order: bool
    dtype: np.dtype[Any]
    header_total_bytes: int
    element_count: int
    payload_bytes: int


def _read_exact(handle: BinaryIO, size: int) -> bytes:
    if size == 0:
        return b""
    chunks = bytearray()
    while len(chunks) < size:
        chunk = handle.read(size - len(chunks))
        if not chunk:
            break
        chunks.extend(chunk)
    return bytes(chunks)


def _read_npy_header(handle: BinaryIO, *, member: str, file_size: int) -> _NpyHeader:
    prefix = _read_exact(handle, 8)
    if len(prefix) != 8 or prefix[:6] != _NPY_MAGIC:
        raise ValueError(f"invalid .npy magic in {member}")
    version = (prefix[6], prefix[7])
    if version == (1, 0):
        len_fmt, len_size, encoding = "<H", 2, "latin1"
    elif version == (2, 0):
        len_fmt, len_size, encoding = "<I", 4, "latin1"
    elif version == (3, 0):
        len_fmt, len_size, encoding = "<I", 4, "utf-8"
    else:
        raise ValueError(f"unsupported .npy format version {version!r} in {member}")

    len_bytes = _read_exact(handle, len_size)
    if len(len_bytes) != len_size:
        raise ValueError(f"truncated .npy header length in {member}")
    (header_len,) = struct.unpack(len_fmt, len_bytes)
    if header_len == 0 or header_len > _MAX_NPY_HEADER_BYTES:
        raise ValueError(f"oversized or empty .npy header ({header_len} bytes) in {member}")

    header_bytes = _read_exact(handle, header_len)
    if len(header_bytes) != header_len:
        raise ValueError(f"truncated .npy header in {member}")
    try:
        header_text = header_bytes.decode(encoding)
        header = ast.literal_eval(header_text)
    except (UnicodeDecodeError, SyntaxError, ValueError) as exc:
        raise ValueError(f"invalid .npy header in {member}") from exc

    if not isinstance(header, dict) or set(header.keys()) != _NPY_HEADER_KEYS:
        raise ValueError(f"invalid .npy header keys in {member}")
    fortran_order = header["fortran_order"]
    if type(fortran_order) is not bool:
        raise ValueError(f"invalid .npy fortran_order in {member}")
    shape = header["shape"]
    if not isinstance(shape, tuple) or any(type(dim) is not int or dim < 0 for dim in shape):
        raise ValueError(f"invalid .npy shape {shape!r} in {member}")
    descr = header["descr"]
    if not isinstance(descr, (str, list)):
        raise ValueError(f"invalid .npy dtype descriptor in {member}")
    try:
        dtype = np.lib.format.descr_to_dtype(descr)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid .npy dtype {descr!r} in {member}") from exc
    if dtype.hasobject:
        raise ValueError(f"object dtype is not allowed in {member}")

    header_total_bytes = 8 + len_size + header_len
    element_count = math.prod(shape)
    payload_bytes = element_count * dtype.itemsize
    expected_size = header_total_bytes + payload_bytes
    if file_size != expected_size:
        raise ValueError(
            f"member {member} declares {expected_size} bytes from header, "
            f"but archive entry has {file_size} bytes"
        )
    return _NpyHeader(
        shape=shape,
        fortran_order=fortran_order,
        dtype=dtype,
        header_total_bytes=header_total_bytes,
        element_count=element_count,
        payload_bytes=payload_bytes,
    )
