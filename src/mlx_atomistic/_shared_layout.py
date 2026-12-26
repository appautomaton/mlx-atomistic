"""Versioned POSIX shared-memory layout for trajectory samples."""

from __future__ import annotations

import json
import mmap
import struct
import sys
from dataclasses import asdict, dataclass
from multiprocessing.shared_memory import SharedMemory

import mlx.core as mx
import numpy as np

_PAGE = mmap.PAGESIZE
_MAGIC = b"MLXMD\x00"
# The page-aligned 3x3 float32 cell precedes the frame header and scalar values.
_HEADER_OFFSET = 40
_FRAME = struct.Struct("<Qqd?7x")


def _positive(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _vector_bytes(n_atoms: int) -> int:
    size = n_atoms * 3 * np.dtype(np.float32).itemsize
    return (size + _PAGE - 1) // _PAGE * _PAGE


def _required_bytes(n_atoms: int, slots: int, velocities: bool) -> int:
    _positive(n_atoms, "n_atoms")
    _positive(slots, "slots")
    if type(velocities) is not bool:
        raise ValueError("velocities must be a bool")
    return _PAGE + slots * (_PAGE + (1 + velocities) * _vector_bytes(n_atoms))


def _admit(size: int, max_bytes: int) -> None:
    if sys.platform not in {"darwin", "linux"} or sys.byteorder != "little":
        raise RuntimeError("requires little-endian macOS or Linux POSIX shared memory")
    _positive(max_bytes, "max_bytes")
    if size > min(max_bytes, sys.maxsize):
        raise MemoryError(f"shared trajectory needs {size} bytes, budget is {max_bytes}")


@dataclass(frozen=True, slots=True)
class _Layout:
    name: str
    port: int
    generation: str
    n_atoms: int
    slots: int
    velocities: bool
    scalar_names: list[str]
    version: int = 1
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version != 1 or self.dtype != "float32":
            raise ValueError("unsupported trajectory layout version or dtype")
        if not isinstance(self.name, str) or not self.name or "/" in self.name:
            raise ValueError("invalid shared memory name")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("invalid loopback port")
        if (
            not isinstance(self.generation, str)
            or len(self.generation) != 32
            or any(ch not in "0123456789abcdef" for ch in self.generation)
        ):
            raise ValueError("invalid publisher generation")
        names = self.scalar_names
        if (
            not isinstance(names, list)
            or any(not isinstance(key, str) or not key for key in names)
            or len(set(names)) != len(names)
            or _HEADER_OFFSET + _FRAME.size + 8 * len(names) > _PAGE
        ):
            raise ValueError("invalid or oversized scalar schema")
        if len(self._header()) > _PAGE:
            raise ValueError("descriptor must fit in one page")

    @classmethod
    def _parse(cls, descriptor: str) -> _Layout:
        if not isinstance(descriptor, str) or len(descriptor) > _PAGE:
            raise ValueError("invalid trajectory descriptor")
        try:
            layout = cls(**json.loads(descriptor))
        except TypeError as exc:
            raise ValueError("invalid trajectory descriptor") from exc
        if descriptor != layout._encode():
            raise ValueError("expected the complete, unmodified publisher descriptor")
        return layout

    def _encode(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"), sort_keys=True)

    def _header(self) -> bytes:
        return _MAGIC + self._encode().encode("ascii") + b"\x00"

    def _size(self) -> int:
        return _required_bytes(self.n_atoms, self.slots, self.velocities)

    def _offset(self, sequence: int) -> int:
        stride = (self._size() - _PAGE) // self.slots
        return _PAGE + (sequence - 1) % self.slots * stride

    def _views(self, segment: SharedMemory, sequence: int, has_cell: bool) -> dict[str, np.ndarray]:
        offset = self._offset(sequence)
        shape = (self.n_atoms, 3)
        views = {"positions": np.ndarray(shape, np.float32, segment.buf, offset + _PAGE)}
        if self.velocities:
            start = offset + _PAGE + _vector_bytes(self.n_atoms)
            views["velocities"] = np.ndarray(shape, np.float32, segment.buf, start)
        if has_cell:
            views["cell"] = np.ndarray((3, 3), np.float32, segment.buf, offset)
        return views

    def _write_header(
        self,
        segment: SharedMemory,
        sequence: int,
        step: int,
        time: float,
        has_cell: bool,
        scalars: list[float],
    ) -> None:
        offset = self._offset(sequence) + _HEADER_OFFSET
        struct.pack_into(f"<{len(scalars)}d", segment.buf, offset + _FRAME.size, *scalars)
        _FRAME.pack_into(segment.buf, offset, sequence, step, time, has_cell)

    def _read_header(
        self, segment: SharedMemory, sequence: int
    ) -> tuple[int, float, bool, dict[str, float]]:
        offset = self._offset(sequence) + _HEADER_OFFSET
        actual, step, time, has_cell = _FRAME.unpack_from(segment.buf, offset)
        if actual != sequence:
            raise RuntimeError("shared slot sequence mismatch")
        values = struct.unpack_from(
            f"<{len(self.scalar_names)}d", segment.buf, offset + _FRAME.size
        )
        return step, time, has_cell, dict(zip(self.scalar_names, values, strict=True))


def _mlx_alias(array: np.ndarray) -> mx.array:
    if (
        array.dtype != np.float32
        or array.ndim != 2
        or array.shape[1] != 3
        or not array.size
        or not array.flags.c_contiguous
        or not array.flags.writeable
        or array.ctypes.data % _PAGE
    ):
        raise ValueError("expected page-aligned contiguous native float32 triples")
    try:
        value = mx.from_dlpack(array, copy=False)
    except (AttributeError, BufferError, TypeError, ValueError, RuntimeError) as exc:
        raise NotImplementedError("MLX cannot borrow this shared DLPack buffer") from exc
    view = np.asarray(value, copy=False)
    if (
        view.ctypes.data != array.ctypes.data
        or view.dtype != array.dtype
        or view.shape != array.shape
        or not view.flags.c_contiguous
    ):
        raise RuntimeError("MLX did not preserve shared storage and layout")
    return value
