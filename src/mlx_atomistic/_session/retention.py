"""Bounded in-memory retention, diagnostic summaries, and export byte estimation."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from mlx_atomistic.core import Cell
from mlx_atomistic.md import ReporterEvent

RetentionMode = Literal["none", "strict", "ring", "decimate"]

_CELL_BYTES = 3 * 3 * 4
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
            (keep recent samples) or ``"decimate"`` (double the sampling stride
            whenever the fixed buffer fills). Defaults to ``"none"``.
        max_bytes: Hard host-memory byte budget required for any frame retention.
        retain_velocities: Whether retained frames also store float32 velocities
            alongside coordinates. Defaults to ``False``.
        max_diagnostic_records: Maximum number of recent scalar diagnostic
            records and completed block means to keep for each history.
        diagnostic_block_size: Optional number of diagnostic events in a non-overlapping block.
    """

    mode: RetentionMode = "none"
    max_bytes: int | None = None
    retain_velocities: bool = False
    max_diagnostic_records: int = 256
    diagnostic_block_size: int | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"none", "strict", "ring", "decimate"}:
            msg = f"unsupported retention mode {self.mode!r}"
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

        if self.diagnostic_block_size is not None:
            object.__setattr__(
                self,
                "diagnostic_block_size",
                _validate_positive_int(self.diagnostic_block_size, "diagnostic_block_size"),
            )

    @classmethod
    def none(
        cls, *, max_diagnostic_records: int = 256, diagnostic_block_size: int | None = None
    ) -> RetentionPolicy:
        """Retain only the current state and bounded scalar diagnostics.

        Args:
            max_diagnostic_records: Capacity of the recent diagnostic ring.
                Defaults to ``256``.
            diagnostic_block_size: Optional number of diagnostic events per block mean.

        Returns:
            A zero-frame `RetentionPolicy`.
        """

        return cls(
            mode="none",
            max_diagnostic_records=max_diagnostic_records,
            diagnostic_block_size=diagnostic_block_size,
        )

    @classmethod
    def strict(
        cls,
        *,
        max_bytes: int,
        retain_velocities: bool = False,
        max_diagnostic_records: int = 256,
        diagnostic_block_size: int | None = None,
    ) -> RetentionPolicy:
        """Retain every sampled frame and fail before stepping if the budget is exceeded.

        Args:
            max_bytes: Hard host-memory byte budget for retained frames.
            retain_velocities: Store velocities alongside positions when ``True``.
                Defaults to ``False``.
            max_diagnostic_records: Capacity of the recent diagnostic ring.
                Defaults to ``256``.
            diagnostic_block_size: Optional number of diagnostic events per block mean.

        Returns:
            A strict bounded `RetentionPolicy`.
        """

        return cls(
            mode="strict",
            max_bytes=max_bytes,
            retain_velocities=retain_velocities,
            max_diagnostic_records=max_diagnostic_records,
            diagnostic_block_size=diagnostic_block_size,
        )

    @classmethod
    def ring(
        cls,
        *,
        max_bytes: int,
        retain_velocities: bool = False,
        max_diagnostic_records: int = 256,
        diagnostic_block_size: int | None = None,
    ) -> RetentionPolicy:
        """Retain the most recent sampled frames inside a fixed-capacity ring buffer.

        Args:
            max_bytes: Hard host-memory byte budget for the ring buffer.
            retain_velocities: Store velocities alongside positions when ``True``.
                Defaults to ``False``.
            max_diagnostic_records: Capacity of the recent diagnostic ring.
                Defaults to ``256``.
            diagnostic_block_size: Optional number of diagnostic events per block mean.

        Returns:
            A ring-buffered `RetentionPolicy`.
        """

        return cls(
            mode="ring",
            max_bytes=max_bytes,
            retain_velocities=retain_velocities,
            max_diagnostic_records=max_diagnostic_records,
            diagnostic_block_size=diagnostic_block_size,
        )

    @classmethod
    def decimate(
        cls,
        *,
        max_bytes: int,
        retain_velocities: bool = False,
        max_diagnostic_records: int = 256,
        diagnostic_block_size: int | None = None,
    ) -> RetentionPolicy:
        """Keep the first sample and progressively thin later samples in place.

        Args:
            max_bytes: Host storage budget for at least two frames.
            retain_velocities: Store velocities alongside coordinates.
            max_diagnostic_records: Maximum recent rows and completed blocks per history.
            diagnostic_block_size: Optional number of diagnostic events per block mean.

        Returns:
            A retention policy that never changes integration or reporter cadence.
        """
        return cls(
            mode="decimate",
            max_bytes=max_bytes,
            retain_velocities=retain_velocities,
            max_diagnostic_records=max_diagnostic_records,
            diagnostic_block_size=diagnostic_block_size,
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
    cell_bytes = _CELL_BYTES if store_cells else 0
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
    checkpoint_payload_bytes: int | None = None,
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
        if checkpoint_payload_bytes is None:
            array_bytes = atoms * (3 * 3 * 4 + 4 + (3 * 4 if has_neighbor_ref else 0))
            payload = array_bytes + meta_extra
        else:
            payload = _validate_nonnegative_int(
                checkpoint_payload_bytes, "checkpoint_payload_bytes"
            )
        estimated = payload + _NPZ_BASE_OVERHEAD_BYTES + 19 * _NPZ_ENTRY_ZIP_OVERHEAD_BYTES
        return ExportEstimate(
            format="checkpoint",
            estimated_bytes=estimated,
            frame_count=1,
            atom_count=atoms,
            includes_velocities=True,
            includes_cells=bool(has_cell),
            note="estimated checkpoint arrays, metadata and ZIP framing before compression",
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

    def keep_even_rows(self) -> None:
        """Compact in place without allocating a second trajectory or overlapping views."""
        kept = (self.count + 1) // 2
        # Row zero stays put. Each destination range ends before its source begins.
        start = 1
        while start < kept:
            stop = min(2 * start, kept)
            for values in (self.positions, self.velocities, self.cells, self.steps, self.times):
                if values is not None and values.flags.writeable:
                    values[start:stop] = values[2 * start : 2 * stop : 2]
            start = stop
        self.count = kept


class BoundedFrameStore:
    """Host-memory frame store bounded by a hard byte budget.

    Frames are copied once from materialized MLX arrays into pre-allocated host
    NumPy buffers. In ``strict`` mode, storage grows by fixed-size chunks rather
    than copying previous arrays, so allocated bytes never exceed ``max_bytes``.
    The ring and decimation policies each use one fixed-capacity allocation.
    """

    _needs_energy_by_term = False

    def __init__(
        self,
        *,
        n_atoms: int,
        policy: RetentionPolicy,
        store_cells: bool = False,
        fixed_cell: Cell | None = None,
    ) -> None:
        self._n_atoms = _validate_positive_int(n_atoms, "n_atoms")
        self._policy = policy
        self._store_cells = bool(store_cells or fixed_cell is not None)
        # Reserve space for a future box change, but use one matrix until then.
        self._fixed_cell = fixed_cell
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

        if policy.mode == "decimate" and self._capacity < 2:
            raise MemoryError("decimation requires a budget for at least two frames")

        self._fixed_chunk: _FrameChunk | None = None
        self._write_index = 0
        # Chunked storage for strict mode (never duplicates prior chunks on growth).
        self._strict_chunks: list[_FrameChunk] = []
        self._allocated_capacity = 0
        self._count = 0
        self._total_seen = 0
        self._sample_stride = 1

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
        """Number of observed frames no longer available in this store."""
        return self._total_seen - self._count

    @property
    def per_frame_bytes(self) -> int:
        """Host NumPy byte footprint of a single retained frame."""

        return self._per_frame_bytes

    @property
    def allocated_bytes(self) -> int:
        """Currently allocated host NumPy storage bytes (never exceeds ``max_bytes``)."""

        size = self._per_frame_bytes - (_CELL_BYTES if self._fixed_cell is not None else 0)
        return self._allocated_capacity * size

    @property
    def store_cells(self) -> bool:
        """Whether per-frame 3x3 cell matrices are stored."""

        return self._store_cells

    @property
    def fixed_cell(self) -> Cell | None:
        """The single cell shared by all retained frames, when known."""

        return self._fixed_cell

    def prepare_cell_change(self) -> None:
        """Materialize earlier cells only when the caller actually changes a fixed box."""
        if self._fixed_cell is None:
            return
        chunks = self._strict_chunks if self._fixed_chunk is None else [self._fixed_chunk]
        for chunk in chunks:
            if chunk.cells is not None:
                cells = np.empty_like(chunk.cells, order="C")
                cells[: chunk.count] = chunk.cells[: chunk.count]
                chunk.cells = cells
        self._fixed_cell = None

    def _allocate_chunk(self, cap: int) -> _FrameChunk:
        cells = None
        if self._fixed_cell is not None:
            cells = np.broadcast_to(np.asarray(self._fixed_cell.matrix), (cap, 3, 3))
        elif self._store_cells:
            cells = np.empty((cap, 3, 3), dtype=np.float32)
        return _FrameChunk(
            positions=np.empty((cap, self._n_atoms, 3), dtype=np.float32),
            velocities=(
                np.empty((cap, self._n_atoms, 3), dtype=np.float32)
                if self._policy.retain_velocities
                else None
            ),
            cells=cells,
            steps=np.empty((cap,), dtype=np.int64),
            times=np.empty((cap,), dtype=np.float64),
            count=0,
        )

    def _strict_chunk_size(self) -> int:
        return max(1, _DEFAULT_STRICT_CHUNK_TARGET_BYTES // self._per_frame_bytes)

    def projected_bytes(self, planned_new_frames: int) -> int:
        """Check frame capacity and return projected allocation including unused slots."""
        new_frames = _validate_nonnegative_int(planned_new_frames, "planned_new_frames")
        if self._policy.mode == "none" or new_frames == 0:
            return self.allocated_bytes
        if self._policy.mode != "strict":
            return self._capacity * self._per_frame_bytes

        needed = self._count + new_frames
        if needed > self._capacity:
            raise MemoryError(
                f"strict frame retention needs {needed * self._per_frame_bytes:,} bytes "
                f"({needed} frames x {self._per_frame_bytes:,} bytes/frame), "
                f"exceeding max_bytes {self._policy.max_bytes:,}"
            )
        size = self._strict_chunk_size()
        slots = min(self._capacity, ((needed + size - 1) // size) * size)
        return slots * self._per_frame_bytes

    def preflight_segment(self, planned_new_frames: int) -> None:
        """Validate the entire segment before committing its first integration step."""
        allocated = self.projected_bytes(planned_new_frames)
        if allocated and self._policy.mode in {"ring", "decimate"} and self._fixed_chunk is None:
            self._fixed_chunk = self._allocate_chunk(self._capacity)
            self._allocated_capacity = self._capacity

    def _ensure_strict_write_chunk(self) -> _FrameChunk:
        if self._strict_chunks and self._strict_chunks[-1].count < self._strict_chunks[-1].capacity:
            return self._strict_chunks[-1]
        remaining = self._capacity - self._allocated_capacity
        if remaining <= 0:
            assert self._policy.max_bytes is not None
            msg = f"strict frame retention exceeded max_bytes {self._policy.max_bytes:,}"
            raise MemoryError(msg)
        cap = min(remaining, self._strict_chunk_size())
        chunk = self._allocate_chunk(cap)
        self._strict_chunks.append(chunk)
        self._allocated_capacity += cap
        return chunk

    def _validate_frame_shape_fast(self, value: Any, *, name: str) -> bool:
        expected = (self._n_atoms, 3)
        shape = getattr(value, "shape", None)
        if isinstance(shape, tuple):
            actual = tuple(int(dim) for dim in shape)
            if actual != expected:
                msg = f"expected {name} shape {expected}, got {actual}"
                raise ValueError(msg)
            return True
        return False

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

        index = self._total_seen
        if self._policy.mode == "none" or index % self._sample_stride:
            self._total_seen += 1
            return

        will_decimate = self._policy.mode == "decimate" and self._count == self._capacity
        skip_after_decimate = will_decimate and bool(index % (self._sample_stride * 2))

        # Validate shapes before decimation mutates retained history or stride.
        pos_shape_ok = self._validate_frame_shape_fast(positions, name="positions")
        if self._policy.retain_velocities:
            if velocities is None:
                msg = "retain_velocities=True requires frame velocities"
                raise ValueError(msg)
            vel_shape_ok = self._validate_frame_shape_fast(velocities, name="velocities")
        else:
            vel_shape_ok = True

        if skip_after_decimate:
            if not pos_shape_ok and isinstance(positions, (list, tuple)):
                pos_shape = np.asarray(positions, dtype=np.float32).shape
                if pos_shape != (self._n_atoms, 3):
                    msg = f"expected positions shape {(self._n_atoms, 3)}, got {pos_shape}"
                    raise ValueError(msg)
            if (
                self._policy.retain_velocities
                and not vel_shape_ok
                and isinstance(velocities, (list, tuple))
            ):
                vel_shape = np.asarray(velocities, dtype=np.float32).shape
                if vel_shape != (self._n_atoms, 3):
                    msg = f"expected velocities shape {(self._n_atoms, 3)}, got {vel_shape}"
                    raise ValueError(msg)
            assert self._fixed_chunk is not None
            self._fixed_chunk.keep_even_rows()
            self._count = self._write_index = self._fixed_chunk.count
            self._sample_stride *= 2
            self._total_seen += 1
            return

        pos_np = np.asarray(positions, dtype=np.float32)
        if pos_np.shape != (self._n_atoms, 3):
            msg = f"expected positions shape {(self._n_atoms, 3)}, got {pos_np.shape}"
            raise ValueError(msg)
        vel_np: np.ndarray | None = None
        if self._policy.retain_velocities:
            vel_np = np.asarray(velocities, dtype=np.float32)
            if vel_np.shape != (self._n_atoms, 3):
                msg = f"expected velocities shape {(self._n_atoms, 3)}, got {vel_np.shape}"
                raise ValueError(msg)

        step_int = int(step)
        time_float = float(time)

        if will_decimate:
            assert self._fixed_chunk is not None
            self._fixed_chunk.keep_even_rows()
            self._count = self._write_index = self._fixed_chunk.count
            self._sample_stride *= 2

        if self._store_cells and self._fixed_cell is not None and (
            cell is None
            or (
                cell is not self._fixed_cell
                and not np.array_equal(
                    np.asarray(cell.matrix),
                    np.asarray(self._fixed_cell.matrix),
                )
            )
        ):
            self.prepare_cell_change()
        cell_np = (
            None
            if not self._store_cells or self._fixed_cell is not None
            else (
                np.zeros((3, 3), dtype=np.float32)
                if cell is None
                else np.asarray(cell.matrix, dtype=np.float32)
            )
        )

        if self._policy.mode == "strict":
            chunk = self._ensure_strict_write_chunk()
            idx = chunk.count
        else:
            if self._fixed_chunk is None:
                self.preflight_segment(1)
            assert self._fixed_chunk is not None
            chunk = self._fixed_chunk
            idx = self._write_index
            self._write_index = (idx + 1) % chunk.capacity

        chunk.positions[idx] = pos_np
        if chunk.velocities is not None and vel_np is not None:
            chunk.velocities[idx] = vel_np
        if chunk.cells is not None and cell_np is not None:
            chunk.cells[idx] = cell_np
        chunk.steps[idx] = step_int
        chunk.times[idx] = time_float
        self._total_seen += 1
        if chunk.count < chunk.capacity:
            chunk.count += 1
            self._count += 1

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
    ) -> Iterator[tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray]]:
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
        ring = self._fixed_chunk
        if ring is None:
            return
        if self._count < ring.capacity or self._write_index == 0:
            n = self._count
            yield (
                ring.positions[:n],
                None if ring.velocities is None else ring.velocities[:n],
                None if ring.cells is None else ring.cells[:n],
                ring.steps[:n],
                ring.times[:n],
            )
            return
        split = self._write_index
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
        if self._policy.mode == "strict":
            last = self._strict_chunks[-1]
            return int(self._strict_chunks[0].steps[0]), int(last.steps[last.count - 1])
        chunk = self._fixed_chunk
        assert chunk is not None
        first = self._write_index if self._count == self._capacity else 0
        return int(chunk.steps[first]), int(chunk.steps[self._write_index - 1])

    def uniform_step_stride(self) -> int | None:
        """Return the exact step spacing, or None for irregular or single-frame samples."""
        if self._count < 2:
            return None
        first, last = self.first_and_last_steps()
        assert first is not None and last is not None
        stride, remainder = divmod(last - first, self._count - 1)
        if remainder or stride <= 0:
            return None
        expected = first
        for _, _, _, steps, _ in self.iter_chunk_views():
            for start in range(0, len(steps), 4096):
                block = steps[start : start + 4096]
                if int(block[0]) != expected or np.any(np.diff(block) != stride):
                    return None
                expected += len(block) * stride
        return stride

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
        if self._fixed_cell is not None:
            return np.broadcast_to(np.asarray(self._fixed_cell.matrix), (self._count, 3, 3))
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
        if self._fixed_chunk is not None:
            self._fixed_chunk.count = 0
            self._write_index = 0
        else:
            self._allocated_capacity = 0
        self._count = 0
        self._total_seen = 0
        self._sample_stride = 1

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
            "dropped_frames": self.dropped_frames,
            "sample_event_stride": self._sample_stride,
            "first_retained_step": first_step,
            "last_retained_step": last_step,
        }
