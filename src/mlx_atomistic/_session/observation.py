"""Online thermodynamic statistics with bounded, optional history."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

from mlx_atomistic._session.retention import _validate_nonnegative_int, _validate_positive_int
from mlx_atomistic.md import ReporterEvent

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


@dataclass(slots=True)
class _Moments:
    """Welford statistics for finite observations. Missing measurements do not count."""

    count: int = 0
    nonfinite_count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    minimum: float = math.inf
    maximum: float = -math.inf
    latest: float | None = None

    def update(self, raw: Any) -> float | None:
        self.latest = None
        if raw is None:
            return None
        value = float(raw)
        if not math.isfinite(value):
            self.nonfinite_count += 1
            return None
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)
        self.latest = value
        return value

    def summary(self) -> dict[str, float | int | None]:
        return {
            "count": self.count,
            "nonfinite_count": self.nonfinite_count,
            "latest": self.latest,
            "mean": self.mean if self.count else None,
            "sample_variance": self.m2 / (self.count - 1) if self.count > 1 else None,
            "min": self.minimum if self.count else None,
            "max": self.maximum if self.count else None,
        }


def _moments() -> dict[str, _Moments]:
    return {name: _Moments() for name in _SCALAR_DIAGNOSTIC_FIELDS}


class BoundedDiagnosticSummary:
    """Accumulate all diagnostic events while keeping only bounded recent rows and means."""

    _needs_energy_by_term = False

    def __init__(
        self,
        *,
        max_records: int = 256,
        block_size: int | None = None,
        measure_pressure: bool = True,
    ) -> None:
        self._max_records = _validate_nonnegative_int(max_records, "max_records")
        self._block_size = (
            None if block_size is None else _validate_positive_int(block_size, "block_size")
        )
        self._measure_pressure = measure_pressure
        self._records: deque[dict[str, Any]] = deque(maxlen=self._max_records)
        self._blocks: deque[dict[str, Any]] = deque(maxlen=self._max_records)
        self.clear()

    def clear(self) -> None:
        """Start a new observation window without changing integration state."""
        self._records.clear()
        self._blocks.clear()
        self._stats = _moments()
        self._partial = _moments() if self._block_size else None
        self._block_start = 0
        self._total_records = 0
        self._latest: dict[str, Any] | None = None
        self._latest_invalidated = False

    def invalidate_latest(self) -> None:
        """Retire measurements after a state change, preserving history and its cursor."""
        self._latest_invalidated = self._latest is not None
        for stat in self._stats.values():
            stat.latest = None

    @property
    def max_records(self) -> int:
        """Maximum retained records per history."""
        return self._max_records

    @property
    def total_records(self) -> int:
        """Diagnostic events since creation or clear."""
        return self._total_records

    @property
    def dropped_records(self) -> int:
        """Number of records outside the recent window."""
        return self._total_records - len(self._records)

    @property
    def retained_records(self) -> int:
        """Number of recent records available."""
        return len(self._records)

    @property
    def last_step(self) -> int | None:
        """Step of the latest observed diagnostic event."""
        return None if self._latest is None else self._latest["step"]

    @property
    def last_time(self) -> float | None:
        """Time of the latest observed diagnostic event."""
        return None if self._latest is None else self._latest["time"]

    @property
    def latest(self) -> dict[str, Any] | None:
        """Copy of the most recent record, or ``None`` if absent or invalidated."""
        if self._latest is None or self._latest_invalidated:
            return None
        return self._latest.copy()

    def records(self) -> list[dict[str, Any]]:
        """Return copies of recent diagnostic events in chronological order."""
        return [row.copy() for row in self._records]

    def block_means(self) -> list[dict[str, Any]]:
        """Return complete, non-overlapping blocks in chronological order."""
        return [row.copy() for row in self._blocks]

    def __call__(self, event: ReporterEvent) -> None:
        """Observe scalar measurements without reading the virial or pressure tensor."""
        if event.event_type != "diagnostic":
            return
        step = int(event.step)
        row = {"step": step, "time": float(event.time), "ensemble": event.ensemble}
        for name, stat in self._stats.items():
            if name == "volume":
                raw = None if event.cell is None else event.cell.volume
            elif name == "pressure" and not self._measure_pressure:
                raw = None
            else:
                raw = getattr(event, name)
            value = stat.update(raw)
            row[name] = value
            if self._partial is not None:
                self._partial[name].update(value)
        self._latest = row
        self._latest_invalidated = False
        self._records.append(row)
        if self._block_size and self._partial is not None:
            if self._total_records % self._block_size == 0:
                self._block_start = step
            if (self._total_records + 1) % self._block_size == 0:
                self._blocks.append(
                    {
                        "start_step": self._block_start,
                        "end_step": step,
                        **{k: v.mean if v.count else None for k, v in self._partial.items()},
                    }
                )
                self._partial = _moments()
        self._total_records += 1

    def summary(self) -> dict[str, Any]:
        """Return aggregate statistics independent of history eviction."""
        complete, partial = (
            divmod(self._total_records, self._block_size) if self._block_size else (0, 0)
        )
        return {
            "total_records": self.total_records,
            "retained_records": self.retained_records,
            "dropped_records": self.dropped_records,
            "max_records": self.max_records,
            "last_step": self.last_step,
            "last_time": self.last_time,
            "latest": self.latest,
            "latest_invalidated": self._latest_invalidated,
            "stats": {name: stat.summary() for name, stat in self._stats.items()},
            "block_size": self._block_size,
            "completed_blocks": complete,
            "retained_blocks": len(self._blocks),
            "partial_block_records": partial,
        }
