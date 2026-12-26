"""Bounded in-memory retention, diagnostic summaries, and export byte estimation."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from mlx_atomistic.core import Cell
from mlx_atomistic.md import ReporterEvent

RetentionMode = Literal["none", "strict", "ring"]

_SCALAR_DIAGNOSTIC_FIELDS: tuple[str, ...] = (
    "potential_energy",
    "kinetic_energy",
    "total_energy",
    "temperature",
    "pressure",
    "volume",
    "constraint_max_error",
    "pair_count",
    "rebuild_count",
)
_DCD_FIXED_HEADER_BYTES = 84 + 8 + (4 + 80 + 8) + (4 + 8)
_DCD_UNIT_CELL_RECORD_BYTES = 48 + 8
_NPZ_ENTRY_ZIP_OVERHEAD_BYTES = 256
_NPZ_BASE_OVERHEAD_BYTES = 6144
_DEFAULT_STRICT_CHUNK_TARGET_BYTES = 1024 * 1024


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
        msg = f"{name} must be a positive integer"
        raise ValueError(msg)
    return int(value)


def _validate_nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        msg = f"{name} must be a non-negative integer"
        raise ValueError(msg)
    return int(value)


@dataclass(frozen=True)
class RetentionPolicy:
    """Explicit in-memory retention and diagnostic budget policy for a simulation.

    Args:
        mode: Frame retention mode, one of ``"none"`` (current state and bounded
            summary only), ``"strict"`` (retain all sampled frames up to
            ``max_bytes``, failing before execution if exceeded), or ``"ring"``
            (fixed-capacity circular buffer bounded by ``max_bytes``). Defaults
            to ``"none"``.
        max_bytes: Hard host-memory byte budget for retained frames. Required
            when ``mode`` is ``"strict"`` or ``"ring"``. Ignored when ``mode``
            is ``"none"`` (must be ``None`` or non-negative).
        retain_velocities: Whether retained frames also store float32 velocities
            alongside coordinates. Defaults to ``False``.
        max_diagnostic_records: Maximum number of recent scalar diagnostic
            records kept in the bounded summary ring. Defaults to ``256``.
    """

    mode: RetentionMode = "none"
    max_bytes: int | None = None
    retain_velocities: bool = False
    max_diagnostic_records: int = 256

    def __post_init__(self) -> None:
        if self.mode not in {"none", "strict", "ring"}:
            msg = f"unsupported retention mode {self.mode!r}, expected 'none', 'strict', or 'ring'"
            raise ValueError(msg)
        if self.mode == "none":
            if self.max_bytes is not None:
                _validate_nonnegative_int(self.max_bytes, "max_bytes")
        else:
            if self.max_bytes is None:
                msg = f"retention mode {self.mode!r} requires an explicit positive max_bytes budget"
                raise ValueError(msg)
            object.__setattr__(
                self,
                "max_bytes",
                _validate_positive_int(self.max_bytes, "max_bytes"),
            )
        object.__setattr__(self, "retain_velocities", bool(self.retain_velocities))
        object.__setattr__(
            self,
            "max_diagnostic_records",
            _validate_nonnegative_int(self.max_diagnostic_records, "max_diagnostic_records"),
        )

    @classmethod
    def none(cls, *, max_diagnostic_records: int = 256) -> RetentionPolicy:
        """Retain only the current state and bounded scalar diagnostics.

        Args:
            max_diagnostic_records: Capacity of the recent diagnostic ring.
                Defaults to ``256``.

        Returns:
            A zero-frame `RetentionPolicy`.
        """

        return cls(mode="none", max_diagnostic_records=max_diagnostic_records)

    @classmethod
    def strict(
        cls,
        *,
        max_bytes: int,
        retain_velocities: bool = False,
        max_diagnostic_records: int = 256,
    ) -> RetentionPolicy:
        """Retain every sampled frame and fail before stepping if the budget is exceeded.

        Args:
            max_bytes: Hard host-memory byte budget for retained frames.
            retain_velocities: Store velocities alongside positions when ``True``.
                Defaults to ``False``.
            max_diagnostic_records: Capacity of the recent diagnostic ring.
                Defaults to ``256``.

        Returns:
            A strict bounded `RetentionPolicy`.
        """

        return cls(
            mode="strict",
            max_bytes=max_bytes,
            retain_velocities=retain_velocities,
            max_diagnostic_records=max_diagnostic_records,
        )

    @classmethod
    def ring(
        cls,
        *,
        max_bytes: int,
        retain_velocities: bool = False,
        max_diagnostic_records: int = 256,
    ) -> RetentionPolicy:
        """Retain the most recent sampled frames inside a fixed-capacity ring buffer.

        Args:
            max_bytes: Hard host-memory byte budget for the ring buffer.
            retain_velocities: Store velocities alongside positions when ``True``.
                Defaults to ``False``.
            max_diagnostic_records: Capacity of the recent diagnostic ring.
                Defaults to ``256``.

        Returns:
            A ring-buffered `RetentionPolicy`.
        """

        return cls(
            mode="ring",
            max_bytes=max_bytes,
            retain_velocities=retain_velocities,
            max_diagnostic_records=max_diagnostic_records,
        )


def frame_record_bytes(
    n_atoms: int,
    *,
    retain_velocities: bool = False,
    store_cells: bool = False,
) -> int:
    """Return host NumPy bytes required for one retained trajectory frame."""

    atoms = _validate_positive_int(n_atoms, "n_atoms")
    coord_bytes = atoms * 3 * 4 * (2 if retain_velocities else 1)
    cell_bytes = 9 * 4 if store_cells else 0
    axis_bytes = 8 + 8  # step (int64) + time (float64)
    return coord_bytes + cell_bytes + axis_bytes


def planned_sample_count(
    start_step: int,
    steps: int,
    sample_interval: int,
    *,
    include_initial: bool,
    include_final: bool,
) -> int:
    """Count sampled frames emitted over a segment from ``start_step``."""

    start = _validate_nonnegative_int(start_step, "start_step")
    count_steps = _validate_nonnegative_int(steps, "steps")
    interval = _validate_positive_int(sample_interval, "sample_interval")
    end = start + count_steps
    total = int(include_initial)
    if count_steps > 0:
        total += end // interval - start // interval
        if include_final and end % interval != 0:
            total += 1
    return total


@dataclass(frozen=True)
class ExportEstimate:
    """Pre-export byte estimate and budget check for an explicit output target.

    Args:
        format: Normalized target format (``"dcd"``, ``"npz"``, ``"checkpoint"``,
            ``"json"``, ``"csv"``, or ``"jsonl"``).
        estimated_bytes: Estimated payload and framing bytes.
        frame_count: Number of trajectory frames included in the export.
        atom_count: Number of atoms per frame.
        includes_velocities: Whether atomic velocities are included.
        includes_cells: Whether periodic cell vectors are included.
        note: Short explanation of what the byte estimate covers.
    """

    format: str
    estimated_bytes: int
    frame_count: int
    atom_count: int
    includes_velocities: bool
    includes_cells: bool
    note: str

    def check_budget(self, max_bytes: int | None) -> None:
        """Fail closed if ``estimated_bytes`` exceeds ``max_bytes``.

        Args:
            max_bytes: Optional maximum allowed byte budget. ``None`` disables
                the check.

        Raises:
            ValueError: If ``max_bytes`` is negative or not an integer.
            MemoryError: If ``estimated_bytes`` exceeds ``max_bytes``.
        """

        if max_bytes is None:
            return
        limit = _validate_nonnegative_int(max_bytes, "max_bytes")
        if self.estimated_bytes > limit:
            msg = (
                f"{self.format} export needs approximately {self.estimated_bytes:,} bytes "
                f"({self.frame_count} frames x {self.atom_count} atoms), "
                f"exceeding budget {limit:,} bytes"
            )
            raise MemoryError(msg)


def estimate_export_bytes(
    fmt: str,
    *,
    n_atoms: int,
    n_frames: int = 0,
    has_cell: bool = False,
    include_velocities: bool = False,
    n_diagnostics: int = 0,
    has_neighbor_ref: bool = False,
    variable_cell: bool = False,
    metadata_bytes: int = 0,
) -> ExportEstimate:
    """Estimate payload bytes before writing an explicit output file or stream."""

    normalized = fmt.strip().lower().lstrip(".")
    atoms = _validate_positive_int(n_atoms, "n_atoms")
    frames = _validate_nonnegative_int(n_frames, "n_frames")
    diags = _validate_nonnegative_int(n_diagnostics, "n_diagnostics")
    meta_extra = _validate_nonnegative_int(metadata_bytes, "metadata_bytes")

    if normalized == "dcd":
        per_frame = 3 * (atoms * 4 + 8) + (_DCD_UNIT_CELL_RECORD_BYTES if has_cell else 0)
        estimated = _DCD_FIXED_HEADER_BYTES + frames * per_frame
        return ExportEstimate(
            format="dcd",
            estimated_bytes=estimated,
            frame_count=frames,
            atom_count=atoms,
            includes_velocities=False,
            includes_cells=bool(has_cell),
            note="exact 32-bit CHARMM DCD byte size including headers and Fortran markers",
        )
    if normalized == "npz":
        frame_bytes = frames * (
            atoms * 3 * 4 * (2 if include_velocities else 1)
            + (9 * 4 if variable_cell else 0)
            + 16  # int64 step and float64 time
        )
        diag_bytes = diags * (8 * 4 + 16)
        zip_overhead = _NPZ_BASE_OVERHEAD_BYTES + 16 * _NPZ_ENTRY_ZIP_OVERHEAD_BYTES + meta_extra
        estimated = frame_bytes + diag_bytes + zip_overhead
        return ExportEstimate(
            format="npz",
            estimated_bytes=estimated,
            frame_count=frames,
            atom_count=atoms,
            includes_velocities=bool(include_velocities),
            includes_cells=bool(has_cell),
            note="estimated NPZ archive payload including ZIP framing before zlib compression",
        )
    if normalized == "checkpoint":
        array_bytes = atoms * (3 * 3 * 4 + 4 + (3 * 4 if has_neighbor_ref else 0))
        zip_overhead = _NPZ_BASE_OVERHEAD_BYTES + 15 * _NPZ_ENTRY_ZIP_OVERHEAD_BYTES + meta_extra
        estimated = array_bytes + zip_overhead
        return ExportEstimate(
            format="checkpoint",
            estimated_bytes=estimated,
            frame_count=1,
            atom_count=atoms,
            includes_velocities=True,
            includes_cells=bool(has_cell),
            note="estimated checkpoint archive payload including ZIP framing before compression",
        )
    if normalized in {"json", "csv", "jsonl"}:
        per_row = 220 if normalized != "json" else 0
        estimated = max(512, diags * per_row + meta_extra + 512)
        return ExportEstimate(
            format=normalized,
            estimated_bytes=estimated,
            frame_count=0,
            atom_count=atoms,
            includes_velocities=False,
            includes_cells=bool(has_cell),
            note="approximate UTF-8 text size",
        )
    msg = f"unsupported export format {fmt!r}"
    raise ValueError(msg)


@dataclass
class _FrameChunk:
    positions: np.ndarray
    velocities: np.ndarray | None
    cells: np.ndarray | None
    steps: np.ndarray
    times: np.ndarray
    count: int = 0

    @property
    def capacity(self) -> int:
        return int(self.positions.shape[0])


class BoundedFrameStore:
    """Host-memory circular or chunked-strict frame store bounded by a hard byte budget.

    Frames are copied once from materialized MLX arrays into pre-allocated host
    NumPy buffers. In ``strict`` mode, storage grows by fixed-size chunks rather
    than copying previous arrays, so allocated bytes never exceed ``max_bytes``.
    In ``ring`` mode, a single fixed-capacity circular buffer is allocated once.
    """

    def __init__(
        self,
        *,
        n_atoms: int,
        policy: RetentionPolicy,
        store_cells: bool = False,
    ) -> None:
        self._n_atoms = _validate_positive_int(n_atoms, "n_atoms")
        self._policy = policy
        self._store_cells = bool(store_cells)
        self._per_frame_bytes = frame_record_bytes(
            self._n_atoms,
            retain_velocities=policy.retain_velocities,
            store_cells=self._store_cells,
        )
        if policy.mode == "none":
            self._capacity = 0
        else:
            assert policy.max_bytes is not None
            self._capacity = policy.max_bytes // self._per_frame_bytes
            if self._capacity < 1:
                msg = (
                    f"retention budget {policy.max_bytes:,} bytes cannot hold even one frame "
                    f"({self._per_frame_bytes:,} bytes for {self._n_atoms} atoms)"
                )
                raise MemoryError(msg)

        # Ring storage (allocated once when first frame arrives in ring mode).
        self._ring_chunk: _FrameChunk | None = None
        self._ring_write_index = 0
        # Chunked storage for strict mode (never duplicates prior chunks on growth).
        self._strict_chunks: list[_FrameChunk] = []
        self._allocated_capacity = 0
        self._count = 0
        self._total_seen = 0
        self._dropped_frames = 0

    @property
    def policy(self) -> RetentionPolicy:
        """Active retention policy."""

        return self._policy

    @property
    def n_atoms(self) -> int:
        """Atom count per stored frame."""

        return self._n_atoms

    @property
    def capacity(self) -> int:
        """Maximum number of frames allowed by the byte budget."""

        return self._capacity

    @property
    def retained_count(self) -> int:
        """Number of frames currently stored in memory."""

        return self._count

    @property
    def total_seen(self) -> int:
        """Total sample events observed since store creation or last clear."""

        return self._total_seen

    @property
    def dropped_frames(self) -> int:
        """Frames not kept due to ``none`` mode or ``ring`` overwrite."""

        return self._dropped_frames

    @property
    def per_frame_bytes(self) -> int:
        """Host NumPy byte footprint of a single retained frame."""

        return self._per_frame_bytes

    @property
    def allocated_bytes(self) -> int:
        """Currently allocated host NumPy storage bytes (never exceeds ``max_bytes``)."""

        return self._allocated_capacity * self._per_frame_bytes

    @property
    def store_cells(self) -> bool:
        """Whether per-frame 3x3 cell matrices are stored."""

        return self._store_cells

    def _allocate_chunk(self, cap: int) -> _FrameChunk:
        return _FrameChunk(
            positions=np.empty((cap, self._n_atoms, 3), dtype=np.float32),
            velocities=(
                np.empty((cap, self._n_atoms, 3), dtype=np.float32)
                if self._policy.retain_velocities
                else None
            ),
            cells=(
                np.empty((cap, 3, 3), dtype=np.float32)
                if self._store_cells
                else None
            ),
            steps=np.empty((cap,), dtype=np.int64),
            times=np.empty((cap,), dtype=np.float64),
            count=0,
        )

    def preflight_segment(self, planned_new_frames: int) -> None:
        """Validate budget before allocating or executing a new run segment."""

        new_frames = _validate_nonnegative_int(planned_new_frames, "planned_new_frames")
        if self._policy.mode == "none" or new_frames == 0:
            return
        if self._policy.mode == "strict":
            needed_frames = self._count + new_frames
            needed_bytes = needed_frames * self._per_frame_bytes
            assert self._policy.max_bytes is not None
            if needed_bytes > self._policy.max_bytes:
                msg = (
                    f"strict frame retention needs {needed_bytes:,} bytes "
                    f"({needed_frames} frames x {self._per_frame_bytes:,} bytes/frame), "
                    f"exceeding max_bytes {self._policy.max_bytes:,}"
                )
                raise MemoryError(msg)
        elif self._policy.mode == "ring" and self._ring_chunk is None:
            self._ring_chunk = self._allocate_chunk(self._capacity)
            self._allocated_capacity = self._capacity

    def _ensure_strict_write_chunk(self) -> _FrameChunk:
        if self._strict_chunks and self._strict_chunks[-1].count < self._strict_chunks[-1].capacity:
            return self._strict_chunks[-1]
        remaining = self._capacity - self._allocated_capacity
        if remaining <= 0:
            assert self._policy.max_bytes is not None
            msg = f"strict frame retention exceeded max_bytes {self._policy.max_bytes:,}"
            raise MemoryError(msg)
        default_chunk_frames = max(1, _DEFAULT_STRICT_CHUNK_TARGET_BYTES // self._per_frame_bytes)
        cap = min(remaining, max(16, min(default_chunk_frames, remaining)))
        chunk = self._allocate_chunk(cap)
        self._strict_chunks.append(chunk)
        self._allocated_capacity += cap
        return chunk

    def append(
        self,
        *,
        step: int,
        time: float,
        positions: Any,
        velocities: Any | None = None,
        cell: Cell | None = None,
    ) -> None:
        """Record one sampled frame according to the configured retention policy."""

        self._total_seen += 1
        if self._policy.mode == "none":
            self._dropped_frames += 1
            return

        pos_np = np.asarray(positions, dtype=np.float32)
        if pos_np.shape != (self._n_atoms, 3):
            msg = f"expected positions shape {(self._n_atoms, 3)}, got {pos_np.shape}"
            raise ValueError(msg)
        vel_np: np.ndarray | None = None
        if self._policy.retain_velocities:
            if velocities is None:
                msg = "retain_velocities=True requires frame velocities"
                raise ValueError(msg)
            vel_np = np.asarray(velocities, dtype=np.float32)
            if vel_np.shape != (self._n_atoms, 3):
                msg = f"expected velocities shape {(self._n_atoms, 3)}, got {vel_np.shape}"
                raise ValueError(msg)
        cell_np = (
            None
            if not self._store_cells
            else (
                np.zeros((3, 3), dtype=np.float32)
                if cell is None
                else np.asarray(cell.matrix, dtype=np.float32)
            )
        )

        if self._policy.mode == "strict":
            if self._count >= self._capacity:
                assert self._policy.max_bytes is not None
                msg = (
                    f"strict frame retention exceeded max_bytes {self._policy.max_bytes:,} "
                    f"at step {step}"
                )
                raise MemoryError(msg)
            chunk = self._ensure_strict_write_chunk()
            idx = chunk.count
            chunk.positions[idx] = pos_np
            if chunk.velocities is not None and vel_np is not None:
                chunk.velocities[idx] = vel_np
            if chunk.cells is not None and cell_np is not None:
                chunk.cells[idx] = cell_np
            chunk.steps[idx] = int(step)
            chunk.times[idx] = float(time)
            chunk.count += 1
            self._count += 1
            return

        # Ring mode: single fixed allocation, zero resize copies.
        if self._ring_chunk is None:
            self._ring_chunk = self._allocate_chunk(self._capacity)
            self._allocated_capacity = self._capacity
        ring = self._ring_chunk
        idx = self._ring_write_index
        ring.positions[idx] = pos_np
        if ring.velocities is not None and vel_np is not None:
            ring.velocities[idx] = vel_np
        if ring.cells is not None and cell_np is not None:
            ring.cells[idx] = cell_np
        ring.steps[idx] = int(step)
        ring.times[idx] = float(time)
        if self._count < ring.capacity:
            self._count += 1
            ring.count = self._count
        else:
            self._dropped_frames += 1
        self._ring_write_index = (idx + 1) % ring.capacity

    def __call__(self, event: ReporterEvent) -> None:
        """Consume a runtime reporter event, recording ``"sample"`` frames."""

        if event.event_type != "sample":
            return
        self.append(
            step=int(event.step),
            time=float(event.time),
            positions=event.state.positions,
            velocities=event.state.velocities if self._policy.retain_velocities else None,
            cell=event.cell,
        )

    def iter_chunk_views(
        self,
    ) -> Iterator[
        tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray]
    ]:
        """Yield zero-copy chronological views ``(positions, velocities, cells, steps, times)``."""

        if self._count == 0:
            return
        if self._policy.mode == "strict":
            for chunk in self._strict_chunks:
                if chunk.count == 0:
                    continue
                n = chunk.count
                yield (
                    chunk.positions[:n],
                    None if chunk.velocities is None else chunk.velocities[:n],
                    None if chunk.cells is None else chunk.cells[:n],
                    chunk.steps[:n],
                    chunk.times[:n],
                )
            return
        ring = self._ring_chunk
        if ring is None:
            return
        if self._count < ring.capacity or self._ring_write_index == 0:
            n = self._count
            yield (
                ring.positions[:n],
                None if ring.velocities is None else ring.velocities[:n],
                None if ring.cells is None else ring.cells[:n],
                ring.steps[:n],
                ring.times[:n],
            )
            return
        split = self._ring_write_index
        yield (
            ring.positions[split:],
            None if ring.velocities is None else ring.velocities[split:],
            None if ring.cells is None else ring.cells[split:],
            ring.steps[split:],
            ring.times[split:],
        )
        yield (
            ring.positions[:split],
            None if ring.velocities is None else ring.velocities[:split],
            None if ring.cells is None else ring.cells[:split],
            ring.steps[:split],
            ring.times[:split],
        )

    def first_and_last_steps(self) -> tuple[int | None, int | None]:
        """Return ``(first_step, last_step)`` in O(1) without copying frame arrays."""

        if self._count == 0:
            return None, None
        first_step: int | None = None
        last_step: int | None = None
        for _, _, _, steps_view, _ in self.iter_chunk_views():
            if steps_view.size == 0:
                continue
            if first_step is None:
                first_step = int(steps_view[0])
            last_step = int(steps_view[-1])
        return first_step, last_step

    def first_step_stride(self) -> int:
        """Infer initial step stride between the first two retained frames in O(1)."""

        first: int | None = None
        for _, _, _, steps_view, _ in self.iter_chunk_views():
            for val in steps_view:
                ival = int(val)
                if first is None:
                    first = ival
                else:
                    delta = ival - first
                    return delta if delta > 0 else 1
        return 1

    def has_nonzero_cells(self) -> bool:
        """Check whether any retained frame stores a non-zero periodic cell matrix."""

        if not self._store_cells or self._count == 0:
            return False
        for _, _, cells_view, _, _ in self.iter_chunk_views():
            if cells_view is not None and bool(np.any(cells_view)):
                return True
        return False

    def positions(self) -> np.ndarray:
        """Return retained positions in chronological order, shape ``(n_frames, n_atoms, 3)``."""

        if self._count == 0:
            return np.empty((0, self._n_atoms, 3), dtype=np.float32)
        chunks = [pos for pos, _, _, _, _ in self.iter_chunk_views()]
        if len(chunks) == 1:
            return chunks[0].copy()
        return np.concatenate(chunks, axis=0)

    def velocities(self) -> np.ndarray | None:
        """Return retained velocities in chronological order, or ``None`` if disabled."""

        if not self._policy.retain_velocities:
            return None
        if self._count == 0:
            return np.empty((0, self._n_atoms, 3), dtype=np.float32)
        chunks = [vel for _, vel, _, _, _ in self.iter_chunk_views() if vel is not None]
        if len(chunks) == 1:
            return chunks[0].copy()
        return np.concatenate(chunks, axis=0)

    def cells(self) -> np.ndarray | None:
        """Return retained per-frame 3x3 cell matrices, or ``None`` when unstored."""

        if not self._store_cells:
            return None
        if self._count == 0:
            return np.empty((0, 3, 3), dtype=np.float32)
        chunks = [cells for _, _, cells, _, _ in self.iter_chunk_views() if cells is not None]
        if len(chunks) == 1:
            return chunks[0].copy()
        return np.concatenate(chunks, axis=0)

    def steps(self) -> np.ndarray:
        """Return retained step indices in chronological order."""

        if self._count == 0:
            return np.empty((0,), dtype=np.int64)
        chunks = [steps for _, _, _, steps, _ in self.iter_chunk_views()]
        if len(chunks) == 1:
            return chunks[0].copy()
        return np.concatenate(chunks, axis=0)

    def times(self) -> np.ndarray:
        """Return retained simulation times in chronological order."""

        if self._count == 0:
            return np.empty((0,), dtype=np.float64)
        chunks = [times for _, _, _, _, times in self.iter_chunk_views()]
        if len(chunks) == 1:
            return chunks[0].copy()
        return np.concatenate(chunks, axis=0)

    def clear(self) -> None:
        """Reset retained frame counts and drop strict chunks."""

        self._strict_chunks.clear()
        if self._ring_chunk is not None:
            self._ring_chunk.count = 0
            self._ring_write_index = 0
        else:
            self._allocated_capacity = 0
        if self._policy.mode == "strict":
            self._allocated_capacity = 0
        self._count = 0
        self._total_seen = 0
        self._dropped_frames = 0

    def metadata(self) -> dict[str, Any]:
        """Return exact provenance metadata describing retained and dropped frames."""

        first_step, last_step = self.first_and_last_steps()
        return {
            "retention_mode": self._policy.mode,
            "max_bytes": self._policy.max_bytes,
            "allocated_bytes": self.allocated_bytes,
            "per_frame_bytes": self._per_frame_bytes,
            "retain_velocities": self._policy.retain_velocities,
            "store_cells": self._store_cells,
            "capacity_frames": self._capacity,
            "retained_frames": self._count,
            "total_seen_frames": self._total_seen,
            "dropped_frames": self._dropped_frames,
            "first_retained_step": first_step,
            "last_retained_step": last_step,
        }


def _to_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.shape != ():
        return None
    val = float(arr.item())
    return val if np.isfinite(val) else val


@dataclass
class _RunningScalarStats:
    count: int = 0
    total: float = 0.0
    minimum: float = float("inf")
    maximum: float = float("-inf")
    latest: float | None = None

    def update(self, value: float | None) -> None:
        if value is None:
            return
        self.count += 1
        self.total += value
        if value < self.minimum:
            self.minimum = value
        if value > self.maximum:
            self.maximum = value
        self.latest = value

    def to_dict(self) -> dict[str, float | int | None]:
        if self.count == 0:
            return {"count": 0, "latest": None, "mean": None, "min": None, "max": None}
        return {
            "count": self.count,
            "latest": self.latest,
            "mean": self.total / self.count,
            "min": self.minimum,
            "max": self.maximum,
        }


class BoundedDiagnosticSummary:
    """O(1) running scalar diagnostics plus a bounded ring of recent records."""

    def __init__(self, *, max_records: int = 256) -> None:
        self._max_records = _validate_nonnegative_int(max_records, "max_records")
        self._records: deque[dict[str, Any]] = deque(maxlen=self._max_records)
        self._stats: dict[str, _RunningScalarStats] = {
            name: _RunningScalarStats() for name in _SCALAR_DIAGNOSTIC_FIELDS
        }
        self._total_records = 0
        self._dropped_records = 0
        self._last_step: int | None = None
        self._last_time: float | None = None
        self._latest_record: dict[str, Any] | None = None
        self._has_pressure_measurements = False

    @property
    def max_records(self) -> int:
        """Maximum recent scalar records retained in the ring."""

        return self._max_records

    @property
    def total_records(self) -> int:
        """Total diagnostic events observed."""

        return self._total_records

    @property
    def dropped_records(self) -> int:
        """Older diagnostic records evicted from the bounded ring."""

        return self._dropped_records

    @property
    def retained_records(self) -> int:
        """Number of diagnostic records currently retained."""

        return len(self._records)

    @property
    def last_step(self) -> int | None:
        """Step index of the latest observed diagnostic event."""

        return self._last_step

    @property
    def last_time(self) -> float | None:
        """Simulation time of the latest observed diagnostic event."""

        return self._last_time

    @property
    def has_pressure_measurements(self) -> bool:
        """Whether any observed diagnostic event carried measured pressure."""

        return self._has_pressure_measurements

    @property
    def latest(self) -> dict[str, Any] | None:
        """Copy of the most recent diagnostic record, or ``None`` if empty."""

        return None if self._latest_record is None else dict(self._latest_record)

    def records(self) -> list[dict[str, Any]]:
        """Return retained recent diagnostic records in chronological order."""

        return [dict(item) for item in self._records]

    def __call__(self, event: ReporterEvent) -> None:
        """Consume a runtime reporter event, recording ``"diagnostic"`` scalars."""

        if event.event_type != "diagnostic":
            return
        volume = None if event.cell is None else _to_float_or_none(event.cell.volume)
        pressure_val = _to_float_or_none(event.pressure)
        virial_present = event.virial_tensor is not None and bool(
            np.any(np.asarray(event.virial_tensor) != 0.0)
        )
        if pressure_val is not None and (pressure_val != 0.0 or virial_present):
            self._has_pressure_measurements = True
        record: dict[str, Any] = {
            "step": int(event.step),
            "time": float(event.time),
            "ensemble": str(event.ensemble),
            "potential_energy": _to_float_or_none(event.potential_energy),
            "kinetic_energy": _to_float_or_none(event.kinetic_energy),
            "total_energy": _to_float_or_none(event.total_energy),
            "temperature": _to_float_or_none(event.temperature),
            "pressure": pressure_val,
            "volume": volume,
            "pair_count": _to_float_or_none(event.pair_count),
            "rebuild_count": _to_float_or_none(event.rebuild_count),
            "constraint_max_error": _to_float_or_none(event.constraint_max_error),
        }
        for name in _SCALAR_DIAGNOSTIC_FIELDS:
            self._stats[name].update(record[name])
        self._total_records += 1
        self._last_step = int(event.step)
        self._last_time = float(event.time)
        self._latest_record = record
        if self._max_records == 0:
            self._dropped_records += 1
        else:
            if len(self._records) == self._max_records:
                self._dropped_records += 1
            self._records.append(record)

    def summary(self) -> dict[str, Any]:
        """Return bounded summary statistics across all observed diagnostics."""

        return {
            "total_records": self._total_records,
            "retained_records": len(self._records),
            "dropped_records": self._dropped_records,
            "max_records": self._max_records,
            "last_step": self._last_step,
            "last_time": self._last_time,
            "latest": self.latest,
            "stats": {name: stat.to_dict() for name, stat in self._stats.items()},
        }

    def clear(self) -> None:
        """Reset retained records and running summary counters."""

        self._records.clear()
        self._stats = {name: _RunningScalarStats() for name in _SCALAR_DIAGNOSTIC_FIELDS}
        self._total_records = 0
        self._dropped_records = 0
        self._last_step = None
        self._last_time = None
        self._latest_record = None
        self._has_pressure_measurements = False
