"""Bounded statistics for a single trajectory of hydrogen-bond paths."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from . import _admission
from .analysis import (
    _image_cells,
    _inspect_geometry_positions,
    _NonFinitePositionsError,
    _normalize_cells,
)
from .hbond_paths import HBondPathQuery, HBondSearchLimitError, _index

if TYPE_CHECKING:
    from ._md_state import ReporterEvent
    from .core import Cell


@dataclass(frozen=True, slots=True)
class HBondOccupancy:
    """Frame-level presence of a path, with no weighting by path multiplicity.

    Attributes:
        hits: Resolved frames with at least one matching path.
        fraction: Hits divided by resolved frames, or None if none were resolved.
        bounds: Lower and upper fractions across observed frames if every
            unresolved frame were a miss or a hit. None before the first sample.
        current_run: Consecutive positive samples ending at the last observation.
        longest_run: Longest uninterrupted run of positive samples.
    """

    hits: int = 0
    fraction: float | None = None
    bounds: tuple[float, float] | None = None
    current_run: int = 0
    longest_run: int = 0

    def _next(self, hit: bool, gap: bool, observed: int, unresolved: int) -> HBondOccupancy:
        hits = self.hits + int(hit)
        resolved = observed - unresolved
        run = (1 if gap else self.current_run + 1) if hit else 0
        return HBondOccupancy(
            hits,
            hits / resolved if resolved else None,
            (hits / observed, (hits + unresolved) / observed),
            run,
            max(run, self.longest_run),
        )


@dataclass(frozen=True, slots=True)
class OnlineHBondPathSummary:
    """Immutable frame counts and run lengths for one sampling grid.

    Attributes:
        observed: On-grid observations including unresolved searches.
        unresolved: Observations that exceeded a search cap.
        limit_counts: Immutable sorted pairs of cap name and occurrence count.
        last_step: Most recent observed step, or None before the first observation.
        stride_breaks: Number of nonconsecutive intervals between observed steps.
        path: Presence of any qualifying path.
        internal_water: Presence of paths containing at least one internal water.
            None if water identities were not supplied.
    """

    observed: int = 0
    unresolved: int = 0
    limit_counts: tuple[tuple[str, int], ...] = ()
    last_step: int | None = None
    stride_breaks: int = 0
    path: HBondOccupancy = HBondOccupancy()
    internal_water: HBondOccupancy | None = None

    @property
    def resolved(self) -> int:
        """Return the number of complete searches, including those with no hits."""
        return self.observed - self.unresolved


class OnlineHBondPaths:
    """Observe a single fixed-topology trajectory without retaining coordinates.

    A search limit makes a sample unresolved and ends both runs. Missing
    samples also break runs but do not enter occupancy denominators.
    Counts are in samples. Use a new instance for each trajectory.
    Attach this object directly so MD can validate and budget each segment.
    Call clear() before reusing a reporter after a checkpoint rewind.
    """

    _needs_energy_by_term = False

    def __init__(self, query: HBondPathQuery, *, stride_steps: int = 1) -> None:
        """Start an empty series.

        Args:
            query: Single-frame query with fixed geometry and limits.
            stride_steps: Positive observation interval on a grid anchored at step zero.
        """
        if not isinstance(query, HBondPathQuery):
            raise TypeError("query must be an HBondPathQuery")
        self._query = query
        self._stride = _index(stride_steps, "stride_steps")
        self.clear()

    def clear(self) -> None:
        """Discard the summary and release the frame layout for a new trajectory."""
        self._layout: tuple[int, bool] | None = None
        self._summary = OnlineHBondPathSummary(
            internal_water=None if self._query.water_oxygens is None else HBondOccupancy()
        )

    def summary(self) -> OnlineHBondPathSummary:
        """Return an immutable snapshot without consuming the next frame."""
        return self._summary

    def _check_layout(self, atoms: int, periodic: bool) -> None:
        if self._layout is not None and self._layout != (atoms, periodic):
            raise ValueError("atom count and periodicity must remain fixed within a series")

    def _md_sample_workspace(
        self,
        *,
        n_atoms: int,
        cell: Cell | None,
        start_step: int,
        steps: int,
        sample_interval: int,
        include_initial: bool,
    ) -> tuple[_admission.Workspace, int]:
        """Check an MD segment without committing observations or requesting memory."""
        if sample_interval != self._stride:
            raise ValueError("sample_interval must equal the path reporter stride_steps")
        self._check_layout(n_atoms, cell is not None)
        previous = self._summary.last_step
        initial = include_initial and start_step % self._stride == 0
        if previous is not None and (start_step < previous or initial and start_step == previous):
            raise ValueError("repeated or rewound samples require a new reporter or clear()")
        _image_cells(_normalize_cells(cell, 1, is_single_frame=True))
        # The integrators expose one FP32 real-atom frame per event. Forced
        # off-grid final frames are ignored to keep split and whole runs equal.
        size = self._query._forecast(n_atoms, cell, 12 * n_atoms, False)
        if not initial and (start_step + steps) // self._stride == start_step // self._stride:
            size = 0
        return self._query._workspace, size

    def __call__(self, event: ReporterEvent) -> None:
        """Observe only on-grid MD samples with their actual periodic cells.

        Args:
            event: Integrator event for the current segment.
        """
        if event.event_type == "sample" and event.step % self._stride == 0:
            try:
                self.observe_frame(event.state.positions, step=event.step, cell=event.cell)
            except _NonFinitePositionsError as exc:
                # A sample can arrive before the integrator checks this boundary.
                raise FloatingPointError("nonfinite MD sample positions") from exc

    def observe_frame(self, positions: Any, *, step: int, cell: Any = None) -> None:
        """Observe one frame. Invalid inputs and memory refusals leave the series unchanged.

        Args:
            positions: A single (N, 3) frame in Angstrom.
            step: Strictly increasing nonnegative multiple of the sampling stride.
            cell: Periodic cell for this frame, or None for open geometry.
        """
        step = _index(step, "step", minimum=0)
        old = self._summary
        if step % self._stride or old.last_step is not None and step <= old.last_step:
            raise ValueError("step must increase strictly on the stride_steps grid")
        _, atoms, _, _, _ = _inspect_geometry_positions(positions)
        self._check_layout(atoms, cell is not None)
        gap = old.last_step is not None and step - old.last_step != self._stride
        observed = old.observed + 1
        unresolved = old.unresolved
        limits = old.limit_counts
        try:
            result = self._query.evaluate(positions, cell=cell)
        except HBondSearchLimitError as exc:
            hit = wet = False
            unresolved += 1
            counts = dict(limits)
            counts[exc.name] = counts.get(exc.name, 0) + 1
            limits = tuple(sorted(counts.items()))
        else:
            hit = len(result.offsets) > 1
            flags = result.contains_internal_water
            wet = flags is not None and bool(flags.any())

        water = old.internal_water
        new = OnlineHBondPathSummary(
            observed=observed,
            unresolved=unresolved,
            limit_counts=limits,
            last_step=step,
            stride_breaks=old.stride_breaks + int(gap),
            path=old.path._next(hit, gap, observed, unresolved),
            internal_water=None if water is None else water._next(wet, gap, observed, unresolved),
        )
        self._layout = (atoms, cell is not None)
        self._summary = new
