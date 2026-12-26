"""Bounded in-memory retention, diagnostic summaries, and export byte estimation."""

from __future__ import annotations

from collections import deque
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
_NPZ_METADATA_OVERHEAD_BYTES = 4096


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
        estimated_bytes: Estimated uncompressed payload and framing bytes.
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
) -> ExportEstimate:
    """Estimate payload bytes before writing an explicit output file or stream."""

    normalized = fmt.strip().lower().lstrip(".")
    atoms = _validate_positive_int(n_atoms, "n_atoms")
    frames = _validate_nonnegative_int(n_frames, "n_frames")
    diags = _validate_nonnegative_int(n_diagnostics, "n_diagnostics")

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
            + 8
        )
        # Uncompressed scalar diagnostics + metadata before ZIP compression.
        diag_bytes = diags * (10 * 4 + 2 * 9 * 4)
        estimated = frame_bytes + diag_bytes + _NPZ_METADATA_OVERHEAD_BYTES
        return ExportEstimate(
            format="npz",
            estimated_bytes=estimated,
            frame_count=frames,
            atom_count=atoms,
            includes_velocities=bool(include_velocities),
            includes_cells=bool(has_cell),
            note="uncompressed NPZ array payload before zlib compression",
        )
    if normalized == "checkpoint":
        # positions + velocities + forces (3 * 4 * 3) + masses (4) + optional neighbor ref (12)
        array_bytes = atoms * (3 * 3 * 4 + 4 + (3 * 4 if has_neighbor_ref else 0))
        estimated = array_bytes + _NPZ_METADATA_OVERHEAD_BYTES
        return ExportEstimate(
            format="checkpoint",
            estimated_bytes=estimated,
            frame_count=1,
            atom_count=atoms,
            includes_velocities=True,
            includes_cells=bool(has_cell),
            note="uncompressed checkpoint state arrays before zlib compression",
        )
    if normalized in {"json", "csv", "jsonl"}:
        per_row = 220 if normalized != "json" else 0
        estimated = max(512, diags * per_row + 512)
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


class BoundedFrameStore:
    """Host-memory circular or strict frame store bounded by a hard byte budget.

    Note:
        Frames are copied once from materialized MLX arrays into pre-allocated
        host NumPy buffers. On Apple Silicon unified memory this avoids keeping
        historical frames in live MLX device graphs, while still counting toward
        total system memory.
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

        self._positions: np.ndarray | None = None
        self._velocities: np.ndarray | None = None
        self._cells: np.ndarray | None = None
        self._steps: np.ndarray | None = None
        self._times: np.ndarray | None = None
        self._allocated_capacity = 0
        self._count = 0
        self._write_index = 0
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
        """Currently allocated host NumPy storage bytes."""

        return self._allocated_capacity * self._per_frame_bytes

    @property
    def store_cells(self) -> bool:
        """Whether per-frame 3x3 cell matrices are stored."""

        return self._store_cells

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
            self._ensure_capacity(needed_frames)
        elif self._policy.mode == "ring":
            target = min(self._capacity, self._count + new_frames)
            self._ensure_capacity(target)

    def _ensure_capacity(self, required: int) -> None:
        if required <= self._allocated_capacity or required <= 0:
            return
        if self._policy.mode == "ring":
            new_cap = self._capacity
        else:
            new_cap = min(self._capacity, max(required, self._allocated_capacity * 2, 16))
        if new_cap < required:
            msg = (
                f"cannot allocate {required} frames inside budget capacity {self._capacity}"
            )
            raise MemoryError(msg)

        new_pos = np.empty((new_cap, self._n_atoms, 3), dtype=np.float32)
        new_vel = (
            np.empty((new_cap, self._n_atoms, 3), dtype=np.float32)
            if self._policy.retain_velocities
            else None
        )
        new_cells = (
            np.empty((new_cap, 3, 3), dtype=np.float32)
            if self._store_cells
            else None
        )
        new_steps = np.empty((new_cap,), dtype=np.int64)
        new_times = np.empty((new_cap,), dtype=np.float64)

        if self._count > 0:
            ordered_pos = self.positions()
            new_pos[: self._count] = ordered_pos
            if new_vel is not None:
                ordered_vel = self.velocities()
                assert ordered_vel is not None
                new_vel[: self._count] = ordered_vel
            if new_cells is not None:
                ordered_cells = self.cells()
                assert ordered_cells is not None
                new_cells[: self._count] = ordered_cells
            new_steps[: self._count] = self.steps()
            new_times[: self._count] = self.times()
            self._write_index = self._count % new_cap

        self._positions = new_pos
        self._velocities = new_vel
        self._cells = new_cells
        self._steps = new_steps
        self._times = new_times
        self._allocated_capacity = new_cap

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
        if self._policy.mode == "strict":
            if self._count >= self._capacity:
                assert self._policy.max_bytes is not None
                msg = (
                    f"strict frame retention exceeded max_bytes {self._policy.max_bytes:,} "
                    f"at step {step}"
                )
                raise MemoryError(msg)
            self._ensure_capacity(self._count + 1)
        else:
            self._ensure_capacity(min(self._capacity, self._count + 1))

        assert self._positions is not None
        assert self._steps is not None
        assert self._times is not None

        pos_np = np.asarray(positions, dtype=np.float32)
        if pos_np.shape != (self._n_atoms, 3):
            msg = f"expected positions shape {(self._n_atoms, 3)}, got {pos_np.shape}"
            raise ValueError(msg)

        idx = self._write_index
        self._positions[idx] = pos_np
        if self._velocities is not None:
            if velocities is None:
                msg = "retain_velocities=True requires frame velocities"
                raise ValueError(msg)
            vel_np = np.asarray(velocities, dtype=np.float32)
            if vel_np.shape != (self._n_atoms, 3):
                msg = f"expected velocities shape {(self._n_atoms, 3)}, got {vel_np.shape}"
                raise ValueError(msg)
            self._velocities[idx] = vel_np
        if self._cells is not None:
            if cell is None:
                self._cells[idx] = 0.0
            else:
                self._cells[idx] = np.asarray(cell.matrix, dtype=np.float32)
        self._steps[idx] = int(step)
        self._times[idx] = float(time)

        if self._count < self._allocated_capacity:
            self._count += 1
        else:
            self._dropped_frames += 1
        self._write_index = (idx + 1) % self._allocated_capacity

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

    def _ordered_indices(self) -> np.ndarray:
        if self._count == 0:
            return np.empty((0,), dtype=np.int64)
        if self._count < self._allocated_capacity or self._write_index == 0:
            return np.arange(self._count, dtype=np.int64)
        return np.concatenate(
            (
                np.arange(self._write_index, self._allocated_capacity, dtype=np.int64),
                np.arange(0, self._write_index, dtype=np.int64),
            )
        )

    def positions(self) -> np.ndarray:
        """Return retained positions in chronological order, shape ``(n_frames, n_atoms, 3)``."""

        if self._count == 0 or self._positions is None:
            return np.empty((0, self._n_atoms, 3), dtype=np.float32)
        if self._count < self._allocated_capacity or self._write_index == 0:
            return self._positions[: self._count].copy()
        return self._positions[self._ordered_indices()]

    def velocities(self) -> np.ndarray | None:
        """Return retained velocities in chronological order, or ``None`` if disabled."""

        if not self._policy.retain_velocities:
            return None
        if self._count == 0 or self._velocities is None:
            return np.empty((0, self._n_atoms, 3), dtype=np.float32)
        if self._count < self._allocated_capacity or self._write_index == 0:
            return self._velocities[: self._count].copy()
        return self._velocities[self._ordered_indices()]

    def cells(self) -> np.ndarray | None:
        """Return retained per-frame 3x3 cell matrices, or ``None`` when unstored."""

        if not self._store_cells:
            return None
        if self._count == 0 or self._cells is None:
            return np.empty((0, 3, 3), dtype=np.float32)
        if self._count < self._allocated_capacity or self._write_index == 0:
            return self._cells[: self._count].copy()
        return self._cells[self._ordered_indices()]

    def steps(self) -> np.ndarray:
        """Return retained step indices in chronological order."""

        if self._count == 0 or self._steps is None:
            return np.empty((0,), dtype=np.int64)
        if self._count < self._allocated_capacity or self._write_index == 0:
            return self._steps[: self._count].copy()
        return self._steps[self._ordered_indices()]

    def times(self) -> np.ndarray:
        """Return retained simulation times in chronological order."""

        if self._count == 0 or self._times is None:
            return np.empty((0,), dtype=np.float64)
        if self._count < self._allocated_capacity or self._write_index == 0:
            return self._times[: self._count].copy()
        return self._times[self._ordered_indices()]

    def clear(self) -> None:
        """Release retained frame counts while keeping allocation capacity bounded."""

        self._count = 0
        self._write_index = 0
        self._total_seen = 0
        self._dropped_frames = 0

    def metadata(self) -> dict[str, Any]:
        """Return exact provenance metadata describing retained and dropped frames."""

        steps_arr = self.steps()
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
            "first_retained_step": None if steps_arr.size == 0 else int(steps_arr[0]),
            "last_retained_step": None if steps_arr.size == 0 else int(steps_arr[-1]),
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
        record: dict[str, Any] = {
            "step": int(event.step),
            "time": float(event.time),
            "ensemble": str(event.ensemble),
            "potential_energy": _to_float_or_none(event.potential_energy),
            "kinetic_energy": _to_float_or_none(event.kinetic_energy),
            "total_energy": _to_float_or_none(event.total_energy),
            "temperature": _to_float_or_none(event.temperature),
            "pressure": _to_float_or_none(event.pressure),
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
