"""Header-only inspection helpers for DCD and NPZ simulation artifacts."""

from __future__ import annotations

import ast
import math
import os
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

_DCD_MAGIC = b"CORD"
_DCD_HEADER_BYTES = 84
_DCD_UNIT_CELL_BYTES = 48
_DCD_TITLE_LINE_BYTES = 80
_MAX_TITLE_BYTES = 1_048_576

_NPY_MAGIC = b"\x93NUMPY"
_NPY_HEADER_KEYS = frozenset({"descr", "fortran_order", "shape"})
_MAX_NPY_HEADER_BYTES = 10_000
_SKIP_CHUNK_BYTES = 65_536
_MAX_INLINE_STEPS = 128
_STEP_PREVIEW_EDGE = 8
_MAX_FORCE_TERMS = 1024
_MAX_FORCE_TERMS_BYTES = 1_048_576

_TRAJECTORY_REQUIRED = frozenset(
    {"sampled_positions.npy", "sampled_steps.npy", "potential_energy.npy"}
)
_CHECKPOINT_REQUIRED = frozenset({"positions.npy", "step.npy", "time.npy", "force_terms.npy"})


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


def _skip_exact(handle: BinaryIO, total_bytes: int, *, member: str) -> None:
    remaining = total_bytes
    while remaining > 0:
        chunk = handle.read(min(remaining, _SKIP_CHUNK_BYTES))
        if not chunk:
            raise ValueError(f"truncated .npy payload in {member}")
        remaining -= len(chunk)


def _read_fortran_record(
    handle: BinaryIO,
    *,
    expected_bytes: int | None = None,
    max_bytes: int | None = None,
) -> bytes | None:
    lead = _read_exact(handle, 4)
    if not lead:
        return None
    if len(lead) != 4:
        raise ValueError("truncated Fortran record length header in DCD file")
    (byte_count,) = struct.unpack("<i", lead)
    if byte_count < 0:
        raise ValueError("negative Fortran record length in DCD file")
    if expected_bytes is not None and byte_count != expected_bytes:
        raise ValueError(
            f"unexpected DCD Fortran record size {byte_count}, expected {expected_bytes}"
        )
    if max_bytes is not None and byte_count > max_bytes:
        raise ValueError(f"oversized DCD Fortran record ({byte_count} bytes)")
    payload = _read_exact(handle, byte_count)
    if len(payload) != byte_count:
        raise ValueError("truncated Fortran record payload in DCD file")
    trail = _read_exact(handle, 4)
    if len(trail) != 4:
        raise ValueError("truncated Fortran record trailing marker in DCD file")
    (trailing_count,) = struct.unpack("<i", trail)
    if trailing_count != byte_count:
        raise ValueError(
            f"mismatched Fortran record markers in DCD file: "
            f"leading={byte_count}, trailing={trailing_count}"
        )
    return payload


def _skip_fortran_record(handle: BinaryIO, *, expected_bytes: int) -> bool:
    lead = _read_exact(handle, 4)
    if not lead:
        return False
    if len(lead) != 4:
        raise ValueError("truncated Fortran record length header in DCD file")
    (byte_count,) = struct.unpack("<i", lead)
    if byte_count != expected_bytes:
        raise ValueError("truncated or mismatched DCD coordinate frame")
    remaining = byte_count
    while remaining > 0:
        chunk = handle.read(min(remaining, _SKIP_CHUNK_BYTES))
        if not chunk:
            raise ValueError("truncated Fortran record payload in DCD file")
        remaining -= len(chunk)
    trail = _read_exact(handle, 4)
    if len(trail) != 4:
        raise ValueError("truncated Fortran record trailing marker in DCD file")
    (trailing_count,) = struct.unpack("<i", trail)
    if trailing_count != byte_count:
        raise ValueError(
            f"mismatched Fortran record markers in DCD file: "
            f"leading={byte_count}, trailing={trailing_count}"
        )
    return True


def _decode_first_cell(cell_payload: bytes) -> list[float]:
    if len(cell_payload) != _DCD_UNIT_CELL_BYTES:
        raise ValueError("invalid DCD unit-cell record size")
    len_a, _, len_b, _, _, len_c = struct.unpack("<6d", cell_payload)
    return [float(len_a), float(len_b), float(len_c)]


def _inspect_dcd_handle(handle: BinaryIO, *, path: str) -> dict[str, Any]:
    header_payload = _read_fortran_record(handle, expected_bytes=_DCD_HEADER_BYTES)
    if header_payload is None:
        raise ValueError("invalid or truncated DCD main header record")
    magic = header_payload[:4]
    if magic != _DCD_MAGIC:
        raise ValueError(f"unsupported DCD magic {magic!r}, expected b'CORD'")
    icntrl_head = struct.unpack("<9i", header_payload[4:40])
    (dt_value,) = struct.unpack("<f", header_payload[40:44])
    icntrl_tail = struct.unpack("<10i", header_payload[44:84])
    nset, istart, nsavc = icntrl_head[0], icntrl_head[1], icntrl_head[2]
    namnf = icntrl_head[8]
    if namnf != 0:
        raise ValueError(f"DCD fixed atoms (NAMNF={namnf}) are not supported")
    if nset < 0:
        raise ValueError(f"DCD header frame count must be non-negative, got {nset}")
    has_unit_cell = icntrl_tail[0] != 0

    title_payload = _read_fortran_record(handle, max_bytes=_MAX_TITLE_BYTES)
    if title_payload is None or len(title_payload) < 4:
        raise ValueError("invalid or truncated DCD title block")
    (ntitle,) = struct.unpack("<i", title_payload[:4])
    expected_title_bytes = 4 + _DCD_TITLE_LINE_BYTES * ntitle
    if ntitle < 0 or len(title_payload) != expected_title_bytes:
        raise ValueError("DCD title block length does not match declared line count")

    natom_payload = _read_fortran_record(handle, expected_bytes=4)
    if natom_payload is None:
        raise ValueError("invalid or truncated DCD atom-count block")
    (n_atoms,) = struct.unpack("<i", natom_payload)
    if n_atoms <= 0:
        raise ValueError("DCD atom count must be positive")

    coord_bytes = n_atoms * 4
    cell_record_bytes = (8 + _DCD_UNIT_CELL_BYTES) if has_unit_cell else 0
    frame_bytes = cell_record_bytes + 3 * (8 + coord_bytes)

    first_cell: list[float] | None = None
    is_seekable = hasattr(handle, "seekable") and handle.seekable()
    if is_seekable:
        frames_start = handle.tell()
        handle.seek(0, os.SEEK_END)
        total_bytes = handle.tell()
        remaining = total_bytes - frames_start
        if remaining < 0 or remaining % frame_bytes != 0:
            raise ValueError("truncated or mismatched DCD coordinate frame")
        actual_frames = remaining // frame_bytes
        if nset > 0 and actual_frames != nset:
            raise ValueError(
                f"DCD header declares {nset} frames, but file contains {actual_frames}"
            )
        n_frames = actual_frames
        if has_unit_cell and n_frames > 0:
            handle.seek(frames_start, os.SEEK_SET)
            cell_payload = _read_fortran_record(handle, expected_bytes=_DCD_UNIT_CELL_BYTES)
            if cell_payload is None:
                raise ValueError("truncated DCD unit-cell record")
            first_cell = _decode_first_cell(cell_payload)
    else:
        if has_unit_cell:
            cell_payload = _read_fortran_record(handle, expected_bytes=_DCD_UNIT_CELL_BYTES)
            if cell_payload is None:
                if nset > 0:
                    raise ValueError(f"DCD header declares {nset} frames, but file contains 0")
                n_frames = 0
            else:
                first_cell = _decode_first_cell(cell_payload)
                if nset > 0:
                    n_frames = nset
                else:
                    for _ in range(3):
                        if not _skip_fortran_record(handle, expected_bytes=coord_bytes):
                            raise ValueError("truncated or mismatched DCD coordinate frame")
                    n_frames = 1
                    while _skip_fortran_record(handle, expected_bytes=_DCD_UNIT_CELL_BYTES):
                        for _ in range(3):
                            if not _skip_fortran_record(handle, expected_bytes=coord_bytes):
                                raise ValueError("truncated or mismatched DCD coordinate frame")
                        n_frames += 1
        elif nset > 0:
            n_frames = nset
        else:
            n_frames = 0
            while _skip_fortran_record(handle, expected_bytes=coord_bytes):
                for _ in range(2):
                    if not _skip_fortran_record(handle, expected_bytes=coord_bytes):
                        raise ValueError("truncated or mismatched DCD coordinate frame")
                n_frames += 1

    return {
        "kind": "dcd_trajectory",
        "path": path,
        "n_frames": int(n_frames),
        "n_atoms": int(n_atoms),
        "dt": float(dt_value),
        "istart": int(istart),
        "nsavc": int(nsavc),
        "has_unit_cell": bool(has_unit_cell),
        "first_cell": first_cell,
    }


def inspect_dcd(
    source: str | Path | BinaryIO,
    *,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect a DCD header and optional first unit cell without loading coordinate frames.

    Args:
        source: Path to a ``.dcd`` file or a readable binary stream.
        path: Optional display path recorded in the returned summary.

    Returns:
        Summary dictionary matching ``mlx-atomistic inspect`` output for DCD files.
    """
    if hasattr(source, "read"):
        label = "<stream>" if path is None else str(path)
        return _inspect_dcd_handle(source, path=label)
    target = Path(source)
    label = str(target if path is None else path)
    with target.open("rb") as handle:
        return _inspect_dcd_handle(handle, path=label)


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
    if not isinstance(descr, str):
        raise ValueError(f"invalid .npy dtype descriptor in {member}")
    try:
        dtype = np.dtype(descr)
    except (TypeError, ValueError) as exc:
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


def _coordinate_header(
    archive: zipfile.ZipFile,
    member: str,
    *,
    ndim: int,
) -> _NpyHeader:
    info = archive.getinfo(member)
    with archive.open(info, "r") as handle:
        header = _read_npy_header(handle, member=member, file_size=info.file_size)
    if len(header.shape) != ndim or header.shape[-1] != 3 or header.shape[-2] < 1:
        raise ValueError(f"invalid {member} shape {header.shape!r}")
    if header.dtype.kind != "f":
        raise ValueError(f"unexpected dtype {header.dtype!r} in {member}")
    return header


def _read_sampled_steps(
    archive: zipfile.ZipFile,
    member: str,
) -> tuple[list[int], int, list[int] | None]:
    info = archive.getinfo(member)
    with archive.open(info, "r") as handle:
        header = _read_npy_header(handle, member=member, file_size=info.file_size)
        if len(header.shape) != 1:
            raise ValueError(f"invalid {member} shape {header.shape!r}")
        if header.dtype.kind not in {"i", "u"}:
            raise ValueError(f"unexpected dtype {header.dtype!r} in {member}")
        n_steps = header.element_count
        if n_steps == 0:
            return [], 0, None
        if n_steps <= _MAX_INLINE_STEPS:
            raw = _read_exact(handle, header.payload_bytes)
            if len(raw) != header.payload_bytes:
                raise ValueError(f"truncated .npy payload in {member}")
            arr = np.frombuffer(raw, dtype=header.dtype, count=n_steps)
            return [int(val) for val in arr], n_steps, None

        edge_bytes = _STEP_PREVIEW_EDGE * header.dtype.itemsize
        head_raw = _read_exact(handle, edge_bytes)
        if len(head_raw) != edge_bytes:
            raise ValueError(f"truncated .npy payload in {member}")
        _skip_exact(handle, header.payload_bytes - 2 * edge_bytes, member=member)
        tail_raw = _read_exact(handle, edge_bytes)
        if len(tail_raw) != edge_bytes:
            raise ValueError(f"truncated .npy payload in {member}")
        head = [int(val) for val in np.frombuffer(head_raw, dtype=header.dtype)]
        tail = [int(val) for val in np.frombuffer(tail_raw, dtype=header.dtype)]
        return [*head, *tail], n_steps, [head[0], tail[-1]]


def _read_final_float(archive: zipfile.ZipFile, member: str) -> float | None:
    info = archive.getinfo(member)
    with archive.open(info, "r") as handle:
        header = _read_npy_header(handle, member=member, file_size=info.file_size)
        if len(header.shape) != 1:
            raise ValueError(f"invalid {member} shape {header.shape!r}")
        if header.dtype.kind != "f":
            raise ValueError(f"unexpected dtype {header.dtype!r} in {member}")
        if header.element_count == 0:
            return None
        itemsize = header.dtype.itemsize
        _skip_exact(handle, header.payload_bytes - itemsize, member=member)
        last_raw = _read_exact(handle, itemsize)
        if len(last_raw) != itemsize:
            raise ValueError(f"truncated .npy payload in {member}")
        return float(np.frombuffer(last_raw, dtype=header.dtype, count=1)[0])


def _read_scalar_number(
    archive: zipfile.ZipFile,
    member: str,
    *,
    allowed_kinds: frozenset[str],
) -> int | float:
    info = archive.getinfo(member)
    with archive.open(info, "r") as handle:
        header = _read_npy_header(handle, member=member, file_size=info.file_size)
        if len(header.shape) > 1 or header.element_count != 1:
            raise ValueError(f"expected single-element array in {member}, got {header.shape!r}")
        if header.dtype.kind not in allowed_kinds:
            raise ValueError(f"unexpected dtype {header.dtype!r} in {member}")
        raw = _read_exact(handle, header.payload_bytes)
        if len(raw) != header.payload_bytes:
            raise ValueError(f"truncated .npy payload in {member}")
        value = np.frombuffer(raw, dtype=header.dtype, count=1)[0]
        if header.dtype.kind in {"i", "u"}:
            return int(value)
        return float(value)


def _read_force_terms(archive: zipfile.ZipFile, member: str) -> list[str]:
    info = archive.getinfo(member)
    if info.file_size > _MAX_FORCE_TERMS_BYTES:
        raise ValueError(
            f"oversized {member} ({info.file_size} bytes, limit {_MAX_FORCE_TERMS_BYTES})"
        )
    with archive.open(info, "r") as handle:
        header = _read_npy_header(handle, member=member, file_size=info.file_size)
        if len(header.shape) != 1:
            raise ValueError(f"invalid {member} shape {header.shape!r}")
        if header.dtype.kind not in {"U", "S"}:
            raise ValueError(f"unexpected dtype {header.dtype!r} in {member}")
        if header.element_count > _MAX_FORCE_TERMS:
            raise ValueError(
                f"too many force terms in {member} ({header.element_count}, "
                f"limit {_MAX_FORCE_TERMS})"
            )
        if header.element_count == 0:
            return []
        if header.dtype.itemsize == 0:
            return [""] * header.element_count
        raw = _read_exact(handle, header.payload_bytes)
        if len(raw) != header.payload_bytes:
            raise ValueError(f"truncated .npy payload in {member}")
        arr = np.frombuffer(raw, dtype=header.dtype, count=header.element_count)
        if header.dtype.kind == "S":
            return [item.decode("utf-8", errors="replace") for item in arr.tolist()]
        return [str(item) for item in arr.tolist()]


def _inspect_npz_archive(archive: zipfile.ZipFile, *, path: str) -> dict[str, Any]:
    members = set(archive.namelist())
    if members >= _TRAJECTORY_REQUIRED:
        pos_header = _coordinate_header(archive, "sampled_positions.npy", ndim=3)
        steps, step_count, step_range = _read_sampled_steps(archive, "sampled_steps.npy")
        if step_count != pos_header.shape[0]:
            raise ValueError("sampled_steps length does not match the number of coordinate frames")
        final_pe = _read_final_float(archive, "potential_energy.npy")
        payload: dict[str, Any] = {
            "kind": "npz_trajectory",
            "path": path,
            "n_frames": int(pos_header.shape[0]),
            "n_atoms": int(pos_header.shape[1]),
            "steps": steps,
            "final_potential_energy": final_pe,
        }
        if step_range is not None:
            payload["steps_truncated"] = True
            payload["step_count"] = step_count
            payload["step_range"] = step_range
        return payload

    if members >= _CHECKPOINT_REQUIRED:
        pos_header = _coordinate_header(archive, "positions.npy", ndim=2)
        step_val = _read_scalar_number(archive, "step.npy", allowed_kinds=frozenset({"i", "u"}))
        time_val = _read_scalar_number(archive, "time.npy", allowed_kinds=frozenset({"f"}))
        force_terms = _read_force_terms(archive, "force_terms.npy")
        return {
            "kind": "simulation_checkpoint",
            "path": path,
            "n_atoms": int(pos_header.shape[0]),
            "step": int(step_val),
            "time_ps": float(time_val),
            "force_terms": force_terms,
        }

    raise ValueError(
        f"unsupported .npz archive {path}: expected trajectory or simulation checkpoint"
    )


def inspect_npz(
    source: str | Path | BinaryIO | zipfile.ZipFile,
    *,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect an NPZ trajectory or checkpoint without decompressing bulk coordinates.

    Args:
        source: Path to a ``.npz`` file, a readable binary stream, or an open
            `zipfile.ZipFile`.
        path: Optional display path recorded in the returned summary.

    Returns:
        Summary dictionary matching ``mlx-atomistic inspect`` output for NPZ files.
    """
    if isinstance(source, zipfile.ZipFile):
        label = (source.filename or "<archive>") if path is None else str(path)
        return _inspect_npz_archive(source, path=label)
    if hasattr(source, "read"):
        label = "<stream>" if path is None else str(path)
        with zipfile.ZipFile(source, "r") as archive:
            return _inspect_npz_archive(archive, path=label)
    target = Path(source)
    label = str(target if path is None else path)
    with target.open("rb") as handle, zipfile.ZipFile(handle, "r") as archive:
        return _inspect_npz_archive(archive, path=label)
