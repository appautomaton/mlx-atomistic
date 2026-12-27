"""Bounded DCD and NPY reads without the simulation runtime."""

from __future__ import annotations

import ast
import io
import math
import os
import struct
from dataclasses import dataclass
from typing import Any, BinaryIO

import numpy as np

_READ_CHUNK_BYTES = 65_536
_DCD_MAGIC = b"CORD"
_DCD_HEADER_BYTES = 84
_DCD_UNIT_CELL_BYTES = 48
_DCD_TITLE_LINE_BYTES = 80
_DCD_INT_MAX = 2**31 - 1
_MAX_TITLE_BYTES = 1_048_576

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
    # An unverified stream can end far short of a declared record length.
    chunk = handle.read(min(size, _READ_CHUNK_BYTES))
    if not chunk or len(chunk) == size:
        return chunk
    chunks = bytearray(chunk)
    while len(chunks) < size:
        chunk = handle.read(min(size - len(chunks), _READ_CHUNK_BYTES))
        if not chunk:
            break
        chunks.extend(chunk)
    return bytes(chunks)


@dataclass(frozen=True, slots=True)
class _DCDHeader:
    nset: int
    istart: int
    nsavc: int
    nstep: int
    dt: float
    has_unit_cell: bool
    n_atoms: int
    titles: tuple[str, ...]

    def check_count(self, count: int) -> None:
        if self.nset and self.nset != count:
            raise ValueError(f"DCD header declares {self.nset} frames, but file contains {count}")


def _read_fortran_record(
    handle: BinaryIO,
    *,
    expected_bytes: int | None = None,
    max_bytes: int | None = None,
    skip: bool = False,
) -> bytes | None:
    """Return None only for clean EOF before the leading marker."""
    lead = _read_exact(handle, 4)
    if not lead:
        return None
    if len(lead) != 4:
        raise ValueError("truncated Fortran record length header in DCD file")
    (size,) = struct.unpack("<i", lead)
    if size < 0:
        raise ValueError("negative Fortran record length in DCD file")
    if expected_bytes is not None and size != expected_bytes:
        raise ValueError(f"unexpected DCD Fortran record size {size}, expected {expected_bytes}")
    if max_bytes is not None and size > max_bytes:
        raise ValueError(f"oversized DCD Fortran record ({size} bytes)")
    if skip:
        remaining = size
        while remaining:
            part = handle.read(min(remaining, _READ_CHUNK_BYTES))
            if not part:
                raise ValueError("truncated Fortran record payload in DCD file")
            remaining -= len(part)
        payload = b""
    else:
        payload = _read_exact(handle, size)
        if len(payload) != size:
            raise ValueError("truncated Fortran record payload in DCD file")
    trail = _read_exact(handle, 4)
    if len(trail) != 4:
        raise ValueError("truncated Fortran record trailing marker in DCD file")
    if trail != lead:
        raise ValueError("mismatched Fortran record markers in DCD file")
    return payload


def _read_dcd_header(handle: BinaryIO) -> _DCDHeader:
    header = _read_fortran_record(handle, expected_bytes=_DCD_HEADER_BYTES)
    if header is None:
        raise ValueError("invalid or truncated DCD main header record")
    if header[:4] != _DCD_MAGIC:
        raise ValueError(f"unsupported DCD magic {header[:4]!r}, expected b'CORD'")
    nset, istart, nsavc, nstep = struct.unpack_from("<4i", header, 4)
    namnf, dt, cell_flag, fourth_axis = struct.unpack_from("<ifii", header, 36)
    if namnf != 0:
        raise ValueError(f"DCD fixed atoms (NAMNF={namnf}) are not supported")
    if fourth_axis:
        raise ValueError("four-dimensional DCD trajectories are not supported")
    if nset < 0:
        raise ValueError(f"DCD header frame count must be non-negative, got {nset}")

    title = _read_fortran_record(handle, max_bytes=_MAX_TITLE_BYTES)
    if title is None or len(title) < 4:
        raise ValueError("invalid or truncated DCD title block")
    (n_lines,) = struct.unpack_from("<i", title)
    if n_lines < 0 or len(title) != 4 + _DCD_TITLE_LINE_BYTES * n_lines:
        raise ValueError("DCD title block length does not match declared line count")
    titles = tuple(
        title[i : i + _DCD_TITLE_LINE_BYTES].decode("ascii", errors="replace").rstrip()
        for i in range(4, len(title), _DCD_TITLE_LINE_BYTES)
    )
    atoms = _read_fortran_record(handle, expected_bytes=4)
    if atoms is None:
        raise ValueError("invalid or truncated DCD atom-count block")
    (n_atoms,) = struct.unpack("<i", atoms)
    if n_atoms <= 0 or n_atoms > _DCD_INT_MAX // 4:
        raise ValueError("DCD atom count must be positive and fit a 32-bit coordinate record")
    return _DCDHeader(nset, istart, nsavc, nstep, dt, bool(cell_flag), n_atoms, titles)


def _dcd_frame_count(
    handle: BinaryIO, header: _DCDHeader, *, allow_wrapped_seek: bool = False
) -> int | None:
    """Verify the number of complete fixed-size frames when the length is available."""
    # A seekable decoder can implement SEEK_END by consuming the entire input.
    # Probe only standard storage with a direct byte offset before a full read.
    if not allow_wrapped_seek:
        raw = handle.raw if type(handle) in (io.BufferedReader, io.BufferedRandom) else handle
        if type(raw) not in (io.BytesIO, io.FileIO):
            return None
    if not hasattr(handle, "seekable") or not handle.seekable():
        return None
    try:
        start = handle.tell()
        handle.seek(0, os.SEEK_END)
    except io.UnsupportedOperation:
        # Some streams permit absolute seeks but cannot report their length.
        return None
    try:
        remaining = handle.tell() - start
    finally:
        handle.seek(start, os.SEEK_SET)
    frame_bytes = 3 * (8 + header.n_atoms * 4)
    if header.has_unit_cell:
        frame_bytes += 8 + _DCD_UNIT_CELL_BYTES
    count, remainder = divmod(remaining, frame_bytes)
    if count < 0 or remainder:
        raise ValueError("truncated or mismatched DCD coordinate frame")
    header.check_count(count)
    return count


def _read_dcd_frame(
    handle: BinaryIO, header: _DCDHeader, *, skip_coordinates: bool = False
) -> tuple[bytes | None, list[bytes]] | None:
    """Validate all records in a frame without interpreting their numeric values."""
    cell = None
    if header.has_unit_cell:
        cell = _read_fortran_record(handle, expected_bytes=_DCD_UNIT_CELL_BYTES)
        if cell is None:
            return None
    axes = []
    for _ in range(3):
        payload = _read_fortran_record(
            handle, expected_bytes=header.n_atoms * 4, skip=skip_coordinates
        )
        if payload is None:
            if cell is None and not axes:
                return None
            raise ValueError("truncated or mismatched DCD coordinate frame")
        axes.append(payload)
    return cell, axes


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
