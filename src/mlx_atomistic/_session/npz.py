"""Write a standard compressed NumPy archive directly from retained frame views."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import nullcontext
from io import RawIOBase
from itertools import chain
from pathlib import Path
from typing import BinaryIO
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from mlx_atomistic._session.retention import BoundedFrameStore, _validate_nonnegative_int
from mlx_atomistic.core import Cell
from mlx_atomistic.io import _atomic_binary_writer

# A ring view may span the entire trajectory. Bound each call into zlib even then.
_BLOCK_BYTES = 256 * 1024


def plan_cell_export(frames: BoundedFrameStore, cell: Cell | None) -> tuple[np.ndarray, bool]:
    """Return a lossless cell payload and whether frames need an additional history."""
    if cell is None:
        cell = frames.fixed_cell
    if cell is None:
        return np.empty(0, dtype=np.float32), frames.has_nonzero_cells()
    matrix = np.asarray(cell.matrix, dtype=np.float32)
    # An imported 90-degree box can have tiny nonzero off-diagonal entries.
    diagonal = np.diag(matrix)
    payload = diagonal.copy() if np.array_equal(matrix, np.diag(diagonal)) else matrix
    if not frames.store_cells or cell is frames.fixed_cell:
        return payload, False
    # Bound the comparison mask even for an unbroken, very large ring view.
    rows = max(1, _BLOCK_BYTES // matrix.nbytes)
    for _, _, cells, _, _ in frames.iter_chunk_views():
        if cells is not None:
            for start in range(0, len(cells), rows):
                if np.any(cells[start : start + rows] != matrix):
                    return payload, True
    return payload, False


class _ForwardWriter(RawIOBase):
    """Give ZIP the same append-only layout for counting, files, and pipes."""

    def __init__(self, target: BinaryIO | None, limit: int | None) -> None:
        self.target = target
        self.limit = limit
        self.size = 0

    def write(self, data: bytes) -> int:
        size = len(data)
        if self.limit is not None and self.size + size > self.limit:
            raise MemoryError(f"NPZ export exceeds max_bytes budget of {self.limit:,} bytes")
        if self.target is not None and size:
            remaining = memoryview(data)
            try:
                while remaining:
                    written = self.target.write(remaining)
                    if not written or written < 0 or written > len(remaining):
                        raise OSError("NPZ stream failed to accept the requested data")
                    remaining = remaining[written:]
            except BaseException:
                # ZIP emits a footer during exception unwinding. Do not retry a failed sink.
                self.target = None
                raise
        self.size += size
        return size

    def writable(self) -> bool:
        return True


def _write_member(
    archive: ZipFile,
    name: str,
    shape: tuple[int, ...],
    dtype: np.dtype,
    chunks: Iterable[np.ndarray],
) -> None:
    """Emit one NPY header followed by contiguous row-major slices."""
    header = {"descr": np.lib.format.dtype_to_descr(dtype), "fortran_order": False, "shape": shape}
    rows = 0
    with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
        np.lib.format.write_array_header_1_0(member, header)
        for chunk in chunks:
            if chunk.dtype != dtype or chunk.shape[1:] != shape[1:] or dtype.hasobject:
                raise ValueError(f"Unexpected dtype or shape in {name}")
            rows += len(chunk)
            if not chunk.size:
                continue
            if chunk.flags.c_contiguous:
                data = memoryview(chunk).cast("B")
                for start in range(0, len(data), _BLOCK_BYTES):
                    member.write(data[start : start + _BLOCK_BYTES])
            else:
                # Slice the C-order iterator to bound staging even for a broadcast box.
                block = max(1, _BLOCK_BYTES // dtype.itemsize)
                for start in range(0, chunk.size, block):
                    member.write(memoryview(chunk.flat[start : start + block]).cast("B"))
        if rows != shape[0]:
            raise ValueError(f"Expected {shape[0]} rows for {name}, got {rows}")


def _encode(
    writer: _ForwardWriter,
    frames: BoundedFrameStore,
    arrays: dict[str, np.ndarray],
    *,
    include_cells: bool,
) -> None:
    # Match the tuple order of BoundedFrameStore.iter_chunk_views(). Each column
    # gets a fresh iterator, including the two slices of a wrapped ring.
    columns = (
        "sampled_positions",
        "sampled_velocities" if frames.policy.retain_velocities else None,
        "cell_history" if include_cells else None,
        "sampled_steps",
        "sampled_time",
    )
    with ZipFile(writer, "w", compression=ZIP_DEFLATED) as archive:
        for index, name in enumerate(columns):
            if name is None:
                continue
            views = (chunk[index] for chunk in frames.iter_chunk_views())
            first = next(views, None)
            if first is None:
                raise ValueError(f"Missing frame data for {name}")
            shape = (frames.retained_count, *first.shape[1:])
            _write_member(archive, name, shape, first.dtype, chain((first,), views))
        for name, array in arrays.items():
            _write_member(archive, name, array.shape, array.dtype, (array,))


def write_npz(
    target: str | Path | BinaryIO,
    frames: BoundedFrameStore,
    arrays: dict[str, np.ndarray],
    *,
    include_cells: bool,
    max_bytes: int | None,
) -> int:
    """Stream a trajectory from retained frame views and scalar arrays."""
    return write_archive(
        target,
        lambda writer: _encode(writer, frames, arrays, include_cells=include_cells),
        max_bytes=max_bytes,
    )


def write_archive(
    target: str | Path | BinaryIO,
    encode: Callable[[_ForwardWriter], None],
    *,
    max_bytes: int | None,
) -> int:
    """Stream once to the destination, measuring compressed size first for a hard cap."""
    limit = None if max_bytes is None else _validate_nonnegative_int(max_bytes, "max_bytes")
    if limit is not None:
        # An uncompressed estimate can overstate or understate the final ZIP size.
        # A counting pass keeps the destination untouched without staging the archive.
        encode(_ForwardWriter(None, limit))

    output = (
        nullcontext(target) if hasattr(target, "write") else _atomic_binary_writer(Path(target))
    )
    with output as stream:
        writer = _ForwardWriter(stream, limit)
        encode(writer)
        return writer.size
