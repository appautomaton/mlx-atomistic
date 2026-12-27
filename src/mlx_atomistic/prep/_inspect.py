"""Header-only inspection helpers for DCD and NPZ simulation artifacts."""

from __future__ import annotations

import struct
import zipfile
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from mlx_atomistic._array_io import (
    _DCD_UNIT_CELL_BYTES,
    _READ_CHUNK_BYTES,
    _dcd_frame_count,
    _NpyHeader,
    _read_dcd_frame,
    _read_dcd_header,
    _read_exact,
    _read_fortran_record,
    _read_npy_header,
)

_SKIP_CHUNK_BYTES = _READ_CHUNK_BYTES
_MAX_INLINE_STEPS = 128
_STEP_PREVIEW_EDGE = 8
_MAX_FORCE_TERMS = 1024
_MAX_FORCE_TERMS_BYTES = 1_048_576

_TRAJECTORY_REQUIRED = frozenset(
    {"sampled_positions.npy", "sampled_steps.npy", "potential_energy.npy"}
)
_CHECKPOINT_REQUIRED = frozenset({"positions.npy", "step.npy", "time.npy", "force_terms.npy"})


def _skip_exact(handle: BinaryIO, total_bytes: int, *, member: str) -> None:
    remaining = total_bytes
    while remaining > 0:
        chunk = handle.read(min(remaining, _SKIP_CHUNK_BYTES))
        if not chunk:
            raise ValueError(f"truncated .npy payload in {member}")
        remaining -= len(chunk)


def _inspect_dcd_handle(handle: BinaryIO, *, path: str) -> dict[str, Any]:
    header = _read_dcd_header(handle)
    # Inspection can skip the coordinate records without a subsequent decode.
    n_frames = _dcd_frame_count(handle, header, allow_wrapped_seek=True)
    first_cell = None
    if n_frames is None and not header.nset:
        # A pipe with an unfinalized header must be drained to count its frames.
        n_frames = 0
        while (frame := _read_dcd_frame(handle, header, skip_coordinates=True)) is not None:
            if not n_frames:
                first_cell = frame[0]
            n_frames += 1
    else:
        if n_frames is None:
            n_frames = header.nset
        if n_frames and header.has_unit_cell:
            first_cell = _read_fortran_record(handle, expected_bytes=_DCD_UNIT_CELL_BYTES)
            if first_cell is None:
                raise ValueError("truncated DCD unit-cell record")
    lengths = None
    if first_cell is not None:
        a, _, b, _, _, c = struct.unpack("<6d", first_cell)
        lengths = [a, b, c]
    return {
        "kind": "dcd_trajectory",
        "path": path,
        "n_frames": n_frames,
        "n_atoms": header.n_atoms,
        "dt": header.dt,
        "istart": header.istart,
        "nsavc": header.nsavc,
        "has_unit_cell": header.has_unit_cell,
        "first_cell": lengths,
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
