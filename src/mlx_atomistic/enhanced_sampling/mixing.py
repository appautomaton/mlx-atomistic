"""Check whether a hidden state mixed in runs that were biased along one coordinate."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from math import isclose, nan
from statistics import NormalDist
from typing import Literal

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._autocorrelation import _declared_shape, autocorrelation_bytes
from mlx_atomistic.enhanced_sampling._mbar_helpers import (
    _as_real_float64_array,
    _freeze_array,
    _geyer_ips_1d,
    _validate_positive_scalar,
)

MixingStatus = Literal["pass", "conflict", "insufficient", "not_applicable"]
_LEVELS = ("start", "window", "run")
# Just below sqrt(1/2), so that rounding cannot break the bound it is used for.
_HALF_ROOT = 0.7071


@dataclass(frozen=True, eq=False)
class HiddenStateRun:
    """One continuous trajectory of a biased coordinate and a hidden state.

    The frames must be consecutive and evenly spaced, without gaps. All runs in
    one analysis must share the same spacing.

    Args:
        start: Name or number of the independent starting point. Runs that share
            a starting structure or continue one another share an identifier.
        window: Name or number of the bias. Unbiased runs form a window as well.
        coordinate: Biased coordinate for each stored frame, shape ``(N,)``.
        state: Hidden state for each stored frame, shape ``(N,)``. Use the
            integers 0 and 1 for the two state cores and -1 between them.
        sample_interval: Optional time between stored frames, in any unit. Give
            it for every run or for none. Defaults to ``None``.
    """

    start: str | int
    window: str | int
    coordinate: np.ndarray
    state: np.ndarray
    sample_interval: float | None = None


@dataclass(frozen=True, slots=True)
class HiddenStateRunSummary:
    """Hidden-state evidence contained in one run.

    Args:
        start: Start identifier of the run.
        window: Window identifier of the run.
        n_samples: Number of stored frames.
        effective_samples: Independent observations of the core visited last. A
            run that stays with one core holds one observation, whatever its
            length.
        forward_passages: Sustained passages from state 0 to state 1.
        reverse_passages: Sustained passages from state 1 to state 0.
        duration: Time spanned by the frames, or ``None`` without a sample
            interval.
        independent_sample_time: Time between independent observations of the
            hidden state. ``None`` without a sample interval, or if the run
            stays with one core.
    """

    start: str | int
    window: str | int
    n_samples: int
    effective_samples: float
    forward_passages: int
    reverse_passages: int
    duration: float | None
    independent_sample_time: float | None


@dataclass(frozen=True, slots=True)
class HiddenStateComparison:
    """Difference between two values that agree in a mixed ensemble.

    Args:
        kind: ``"start"``, ``"window"`` and ``"run"`` compare groups of runs in
            one coordinate bin. ``"drift"`` compares the first and second halves
            of all runs, and ``"start_drift"``, ``"window_drift"`` and
            ``"run_drift"`` those of one group. ``"estimate"`` compares the
            supplied estimates.
        label: Identifier of the group. A run uses ``(start, window)``. ``None``
            stands for all runs.
        reference_label: Identifier of the second group. ``None`` stands for all
            other groups, or for the second halves of the same runs.
        coordinate_bin: Lower and upper edge of the bin, or ``None`` for an
            estimate.
        state: ``1`` for the share of state 1 among the frames in a core. ``-1``
            for the share of frames between the cores. ``None`` for an estimate.
        value: Share or estimate of the group, or the share in the first halves.
        reference: The same quantity for the second side.
        lower: Lower limit of ``value - reference``. For starts, windows and
            estimates that agree or stay unresolved, these are the lowest and
            highest value with the widest error bars of all. No pair then differs
            by more than ``-lower`` in either direction.
        upper: Upper limit of ``value - reference``. It describes the two reported
            sides only.
        effective_samples: Effective samples behind ``value`` and ``reference``.
            Both are ``nan`` for an estimate.
        status: ``"agree"`` when the limits lie within the tolerance and
            ``"unresolved"`` when they do not. ``"conflict"`` when the difference
            exceeds the tolerance after a correction for the number of tests. A
            conflict uses the error bars that the runs report themselves.
    """

    kind: str
    label: str | int | tuple[str | int, str | int] | None
    reference_label: str | int | tuple[str | int, str | int] | None
    coordinate_bin: tuple[float, float] | None
    state: int | None
    value: float
    reference: float
    lower: float
    upper: float
    effective_samples: tuple[float, float]
    status: Literal["agree", "conflict", "unresolved"]


@dataclass(frozen=True)
class HiddenStateMixingResult:
    """Verdict on hidden-state mixing with the evidence behind it.

    Args:
        verdict: ``"conflict"`` if any check found a contradiction, else
            ``"insufficient"`` if any check lacks evidence, else ``"pass"``.
        checks: Status of each check. The keys are ``"starts"``, ``"windows"``,
            ``"runs"``, ``"drift"``, ``"passages"``, ``"coverage"`` and
            ``"estimates"``. A check that has no input is ``"not_applicable"``.
        reasons: One sentence for each check that did not pass.
        comparisons: Every comparison that a pass requires, and every conflict.
        runs: Hidden-state evidence of each run, in input order.
        starts: Start identifiers in order of first appearance.
        windows: Window identifiers in order of first appearance.
        coordinate_edges: Bin edges, shape ``(B + 1,)``.
        start_effective_samples: Independent hidden-state evidence of each start
            in each bin, shape ``(S, B)``. Only frames in a core count, and no run
            adds more than its number of state changes inside the range.
        window_effective_samples: The same for each window, shape ``(W, B)``.
    """

    verdict: Literal["pass", "conflict", "insufficient"]
    checks: Mapping[str, MixingStatus]
    reasons: tuple[str, ...]
    comparisons: tuple[HiddenStateComparison, ...]
    runs: tuple[HiddenStateRunSummary, ...]
    starts: tuple[str | int, ...]
    windows: tuple[str | int, ...]
    coordinate_edges: np.ndarray = field(repr=False)
    start_effective_samples: np.ndarray = field(repr=False)
    window_effective_samples: np.ndarray = field(repr=False)

    @property
    def passed(self) -> bool:
        """Return whether every applicable check passed."""

        return self.verdict == "pass"


@dataclass(frozen=True)
class _Tests:
    """Comparisons of one kind as columns. Row ``-1`` stands for pooled runs."""

    kind: str
    rows: np.ndarray
    others: np.ndarray
    states: np.ndarray
    bins: np.ndarray
    value: np.ndarray
    reference: np.ndarray
    # Effective samples of both sides, or their standard errors for estimates.
    first: np.ndarray
    second: np.ndarray

    def limits(self, z: float) -> tuple[np.ndarray, np.ndarray]:
        difference = self.value - self.reference
        if self.kind == "estimate":
            half = z * np.hypot(self.first, self.second)
            return difference - half, difference + half
        # Newcombe's interval from two Wilson intervals. It keeps a nonzero
        # width when a share is exactly 0 or 1.
        low_a, high_a = _wilson_interval(self.value, self.first, z)
        low_b, high_b = _wilson_interval(self.reference, self.second, z)
        return (
            difference - np.hypot(self.value - low_a, high_b - self.reference),
            difference + np.hypot(high_a - self.value, self.reference - low_b),
        )


@dataclass(frozen=True)
class _Shares:
    """Shares of all runs, or of groups of runs, for one part of each trajectory.

    ``claimed`` counts the effective samples that a run reports for itself. A run
    that never leaves its core claims many. ``proven`` never exceeds the number
    of times that the state changed inside the reported range, and is zero for
    such a run. Claims reveal a contradiction. Only proven samples support a pass.
    The arrays have the shape ``(groups, 2, B)``. The two rows hold the share of
    state 1 among the frames in a core and the share of frames between cores.
    """

    claimed: np.ndarray
    proven: np.ndarray
    claimed_share: np.ndarray
    proven_share: np.ndarray

    def grouped(self, code: np.ndarray, n_groups: int) -> _Shares:
        """Pool runs with weights equal to their effective samples."""

        def pool(size: np.ndarray, share: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            total = np.zeros((n_groups, *size.shape[1:]))
            weighted = np.zeros_like(total)
            np.add.at(total, code, size)
            np.add.at(weighted, code, size * share)
            np.divide(weighted, total, out=weighted, where=total > 0.0)
            return total, np.clip(weighted, 0.0, 1.0, out=weighted)

        claimed, claimed_share = pool(self.claimed, self.claimed_share)
        proven, proven_share = pool(self.proven, self.proven_share)
        return _Shares(claimed, proven, claimed_share, proven_share)


def _wilson_interval(
    share: np.ndarray, size: np.ndarray, z: float
) -> tuple[np.ndarray, np.ndarray]:
    ratio = z * z / size
    center = (share + 0.5 * ratio) / (1.0 + ratio)
    half = np.sqrt(ratio * (share * (1.0 - share) + 0.25 * ratio)) / (1.0 + ratio)
    return np.maximum(center - half, 0.0), np.minimum(center + half, 1.0)


def _validate_count(value: object, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    count = int(value)
    if count < 1:
        raise ValueError(f"{name} must be at least 1")
    return count


def _validate_fraction(value: object, *, name: str, above: float = 0.0) -> float:
    fraction = _validate_positive_scalar(value, name=name)
    if not above < fraction < 1.0:
        raise ValueError(f"{name} must be between {above:g} and 1")
    return fraction


def _validate_identifier(value: object, *, name: str) -> str | int:
    """Accept text and integers. Other types can compare equal by accident."""

    if isinstance(value, str) and value.strip():
        return str(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return int(value)
    raise ValueError(f"{name} must be an integer or a non-empty string, got {value!r}")


def _validate_edges(value: object, period: float | None) -> np.ndarray:
    edges = _as_real_float64_array(value, name="coordinate_edges")
    if edges.ndim != 1 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0.0):
        raise ValueError("coordinate_edges must be finite and increase strictly")
    if period is not None and edges[-1] - edges[0] > period * (1.0 + 1e-12):
        raise ValueError("coordinate_edges must not span more than coordinate_period")
    return edges


def _declared_length(run: HiddenStateRun, name: str) -> int:
    """Return the number of frames without reading or converting them."""

    shape = _declared_shape(run.coordinate)
    if len(shape) != 1 or shape[0] < 1:
        raise ValueError(f"coordinate of {name} must be a non-empty 1D array")
    if _declared_shape(run.state) != shape:
        raise ValueError(f"state of {name} must have the shape of its coordinate")
    return shape[0]


def _read_run(run: HiddenStateRun, name: str) -> tuple[np.ndarray, np.ndarray]:
    coordinate = _as_real_float64_array(run.coordinate, name=f"coordinate of {name}")
    if not np.all(np.isfinite(coordinate)):
        raise ValueError(f"coordinate of {name} must be finite")
    raw = np.asarray(run.state)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"state of {name} must contain integers")
    if raw.shape != coordinate.shape:
        raise ValueError(f"state of {name} must have the shape of its coordinate")
    if np.any((raw < -1) | (raw > 1)):
        raise ValueError(f"state of {name} must contain only -1, 0 and 1")
    return np.ascontiguousarray(coordinate), raw.astype(np.int8)


def _workspace_bytes(
    n_runs: int, n_bins: int, longest: int, n_frames: int, floor: float
) -> int:
    """Forecast every array and object that is alive at the same time.

    A group needs ``floor`` effective samples in a bin before it is compared, and
    all groups share the stored frames. That bounds the comparisons as well.
    """

    cells = n_runs * n_bins
    compared = min(cells, int(min(n_frames / floor, cells)) + 1) + n_bins
    return (
        autocorrelation_bytes(longest)
        + 96 * longest
        # Tables for each run and bin, and their sums over groups.
        + 1024 * cells
        # Two quantities on three levels, each with whole runs and halves. A
        # test and its public record take about 512 bytes.
        + 8192 * compared
        + 4096 * n_runs
        + 65_536
    )


def _sustained_passages(state: np.ndarray, min_dwell: int) -> tuple[int, int]:
    """Count passages between visits with enough frames inside the core."""

    labels = state[state >= 0]
    if labels.size == 0:
        return 0, 0
    changed = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    first = np.concatenate(([0], changed))
    last = np.concatenate((changed - 1, [labels.size - 1]))
    kept = labels[first][last - first + 1 >= min_dwell]
    steps = np.diff(kept)
    return int(np.count_nonzero(steps == 1)), int(np.count_nonzero(steps == -1))


def _last_core(state: np.ndarray) -> np.ndarray:
    """Return the core visited last at each frame, as 0.0 or 1.0.

    Frames before the first visit take its core. Leaving a core and returning to
    it is no new observation of the hidden state.
    """

    visited = np.flatnonzero(state >= 0)
    if visited.size == 0:
        return np.zeros(state.size)
    latest = np.searchsorted(visited, np.arange(state.size), side="right") - 1
    return state[visited[np.maximum(latest, 0)]].astype(np.float64)


def _hidden_observations(core: np.ndarray) -> float:
    """Return the independent observations of the hidden state in a series."""

    if np.all(core == core[0]):
        return 1.0
    return max(1.0, core.size / _geyer_ips_1d(core))


def _coordinate_inefficiency(coordinate: np.ndarray, period: float | None) -> float:
    if period is None:
        return _geyer_ips_1d(coordinate)
    angle = coordinate * (2.0 * np.pi / period)
    return max(_geyer_ips_1d(np.cos(angle)), _geyer_ips_1d(np.sin(angle)))


def _measure_shares(
    bins: np.ndarray, state: np.ndarray, core: np.ndarray, coordinate_g: float, n_bins: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return claimed samples, proven samples and shares, each with shape ``(2, B)``.

    A share is a ratio of two correlated sums. Its variance follows from the
    series that is zero outside the bin and holds the deviation from the share
    inside it. If the share is 0 or 1, that series has no correlation to
    measure, so the biased coordinate sets the minimum.
    """

    claimed = np.zeros((2, n_bins))
    shares = np.zeros((2, n_bins))
    observations = _hidden_observations(core)
    # Changes outside the range say nothing about the shares inside it.
    seen = state[(bins >= 0) & (state >= 0)]
    changes = float(np.count_nonzero(seen[1:] != seen[:-1]))
    for row, (counted, marked) in enumerate(((state >= 0, state == 1), (None, state == -1))):
        inside = bins >= 0 if counted is None else (bins >= 0) & counted
        counts = np.bincount(bins[inside], minlength=n_bins)
        marks = np.bincount(bins[inside & marked], minlength=n_bins)
        for index in np.flatnonzero(counts):
            share = marks[index] / counts[index]
            shares[row, index] = share
            g = coordinate_g
            if 0.0 < share < 1.0:
                here = inside & (bins == index)
                g = max(g, _geyer_ips_1d(np.where(here, marked - share, 0.0)))
            claimed[row, index] = counts[index] / g
        if observations > 1.0:
            # A slow hidden state limits the evidence in every bin.
            np.minimum(claimed[row], observations, out=claimed[row])
    return claimed, np.minimum(claimed, min(observations, changes)), shares


def _select(
    kind: str,
    index: tuple[np.ndarray, np.ndarray, np.ndarray],
    others: np.ndarray,
    value: tuple[np.ndarray, np.ndarray],
    reference: tuple[np.ndarray, np.ndarray],
) -> _Tests:
    """Build tests from ``(share, size)`` pairs."""

    rows, states, bins = index
    return _Tests(kind, rows, others, states, bins, value[0], reference[0], value[1], reference[1])


def _group_family(size: np.ndarray, floor: float) -> int:
    """Count the tests that `_compare_groups` stands for."""

    count = np.count_nonzero(size >= floor, axis=0)
    return int(np.sum(count * (count - 1) // 2) + np.sum(count[count > 2]))


def _strongest_pairs(
    value: np.ndarray, below: np.ndarray, above: np.ndarray, tolerance: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the pair with the highest lower limit in each column of ``(G, C)``.

    ``below`` and ``above`` are the error bars, infinite for a group that takes no
    part. The lower limit of a pair is ``value_i - value_j - hypot(below_i,
    above_j)``, which is what `_Tests.limits` returns. As ``hypot(a, b)`` is at
    least ``(a + b) / sqrt(2)``, one number for each group bounds all its pairs.
    Groups are compared with all others one at a time, from the highest bound
    down. A column stops when no pair left can exceed the tolerance or the best
    pair so far. If none exceeds the tolerance, the first candidate is returned.
    No array is larger than ``value``.
    """

    reach = value - _HALF_ROOT * below
    base = value + _HALF_ROOT * above
    order = np.argsort(-reach, axis=0)
    active = np.arange(value.shape[1])
    lowest = np.min(base, axis=0)
    high = order[0].copy()
    base[high, active] = np.inf
    low = np.argmin(base, axis=0)
    best = np.full(active.size, tolerance)
    for ranked in order:
        active = active[reach[ranked[active], active] - lowest[active] > best[active]]
        if not active.size:
            break
        row = ranked[active]
        limit = value[row, active] - value[:, active]
        limit -= np.hypot(below[row, active], above[:, active])
        other = np.argmax(limit, axis=0)
        found = limit[other, np.arange(active.size)]
        better = found > best[active]
        column = active[better]
        high[column], low[column], best[column] = row[better], other[better], found[better]
    return high, low


def _compare_groups(
    kind: str, size: np.ndarray, share: np.ndarray, floor: float, z: float, tolerance: float
) -> list[_Tests]:
    """Screen the groups that have enough samples in each bin for a conflict.

    Each bin reports the pair whose shares are apart the most beyond both of
    their error bars. An uncertain outlier therefore cannot hide two precise
    groups, and a precise pair cannot hide an uncertain one. With more than two
    groups, each one is also tested against all others together.
    """

    enough = size >= floor
    count = np.count_nonzero(enough, axis=0)
    tests = []
    states, bins = np.nonzero(count >= 2)
    if states.size:
        member = enough[:, states, bins]
        value = share[:, states, bins]
        low, high = _wilson_interval(value, np.where(member, size[:, states, bins], 1.0), z)
        one, two = _strongest_pairs(
            value,
            np.where(member, value - low, np.inf),
            np.where(member, high - value, np.inf),
            tolerance,
        )
        tests.append(
            _select(
                kind,
                (one, states, bins),
                two,
                (share[one, states, bins], size[one, states, bins]),
                (share[two, states, bins], size[two, states, bins]),
            )
        )
    index = np.nonzero(enough & (count > 2))
    if index[0].size:
        kept = np.where(enough, size, 0.0)
        rest = np.sum(kept, axis=0)[index[1:]] - size[index]
        weighted = np.sum(kept * share, axis=0)[index[1:]] - size[index] * share[index]
        tests.append(
            _select(
                kind,
                index,
                np.full(index[0].size, -1),
                (share[index], size[index]),
                (np.clip(weighted / rest, 0.0, 1.0), rest),
            )
        )
    return tests


def _compare_halves(
    kind: str,
    sizes: tuple[np.ndarray, np.ndarray],
    shares: tuple[np.ndarray, np.ndarray],
    floor: float,
) -> list[_Tests]:
    """Compare the first and second halves of each group that has enough of both."""

    index = np.nonzero(np.minimum(*sizes) >= floor)
    if not index[0].size:
        return []
    rows = np.full(index[0].size, -1) if kind == "drift" else index[0]
    first, second = ((share[index], size[index]) for share, size in zip(shares, sizes, strict=True))
    return [
        _select(
            kind,
            (rows, index[1], index[2]),
            np.full(index[0].size, -1),
            first,
            second,
        )
    ]


def _estimate_pair(value: np.ndarray, error: np.ndarray, one: int, two: int) -> _Tests:
    rows, others, blank = np.array([one]), np.array([two]), np.array([-1])
    return _Tests(
        "estimate", rows, others, blank, blank, value[rows], value[others], error[rows],
        error[others],
    )


def _range_tests(
    kind: str, size: np.ndarray, share: np.ndarray, member: np.ndarray, z: float
) -> list[tuple[_Tests, tuple[np.ndarray, np.ndarray]]]:
    """Return the lowest and highest share of the members in each bin.

    The limits hold the full range plus the widest error bar on each side. They
    bound the difference of every pair of members at linear cost.
    """

    states, bins = np.nonzero(np.count_nonzero(member, axis=0) >= 2)
    if not states.size:
        return []
    kept = np.where(member, share, np.nan)[:, states, bins]
    counted = np.where(member, size, 1.0)[:, states, bins]
    column = np.arange(states.size)
    low = np.nanargmin(kept, axis=0)
    # The last maximum differs from the first minimum if all shares are equal.
    high = size.shape[0] - 1 - np.nanargmax(kept[::-1], axis=0)
    lower, upper = _wilson_interval(kept, counted, z)
    half = np.hypot(np.nanmax(kept - lower, axis=0), np.nanmax(upper - kept, axis=0))
    span = kept[low, column] - kept[high, column]
    pair = _select(
        kind,
        (low, states, bins),
        high,
        (kept[low, column], counted[low, column]),
        (kept[high, column], counted[high, column]),
    )
    return [(pair, (span - half, span + half))]


def _plan_window_links(evidence: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Choose the bins that link the windows from the evidence alone.

    The plan never looks at the shares. Searching for a bin that happens to agree
    would need a correction for every candidate. In each bin the window with the
    most evidence leads, and the strongest links that connect all windows are
    kept. Returns the members of each bin, shape ``(W, B)``, and a mask of the
    windows that the plan connects to the first one.
    """

    present = evidence >= floor
    lead = np.argmax(evidence, axis=0)
    rows, bins = np.nonzero(present & (np.arange(evidence.shape[0])[:, None] != lead))
    order = np.argsort(-evidence[rows, bins], kind="stable")
    root = list(range(evidence.shape[0]))

    def find(row: int) -> int:
        while root[row] != row:
            root[row] = root[root[row]]
            row = root[row]
        return row

    member = np.zeros_like(present)
    for row, column in zip(rows[order].tolist(), bins[order].tolist(), strict=True):
        one, two = find(row), find(int(lead[column]))
        if one != two:
            root[one] = two
            member[[row, lead[column]], column] = True
    first = find(0)
    return member, np.array([find(row) == first for row in range(len(root))])


def _bin_names(edges: np.ndarray, indices: np.ndarray) -> str:
    names = [f"[{edges[index]:g}, {edges[index + 1]:g})" for index in indices[:4]]
    more = f" and {indices.size - 4} more" if indices.size > 4 else ""
    return ", ".join(names) + more


def _names(labels: Sequence[object]) -> str:
    more = f" and {len(labels) - 4} more" if len(labels) > 4 else ""
    return ", ".join(map(repr, labels[:4])) + more


def diagnose_hidden_state_mixing(
    runs: Sequence[HiddenStateRun],
    *,
    coordinate_edges: np.ndarray,
    population_tolerance: float,
    min_effective_samples: float,
    min_passages: int,
    min_dwell_samples: int,
    coordinate_period: float | None = None,
    confidence: float = 0.95,
    start_estimates: Mapping[str | int, tuple[float, float]] | None = None,
    estimate_tolerance: float | None = None,
) -> HiddenStateMixingResult:
    """Check whether a known hidden state mixed under a bias on one coordinate.

    The bias must depend on ``coordinate`` alone. In equilibrium the share of
    each hidden state at a given coordinate is then the same in every window and
    from every start. MBAR convergence and window overlap do not test this.

    The check compares the shares in matched coordinate bins between starts,
    windows, single runs and the two halves of the runs. It also counts the
    sustained passages in both directions. Effective samples include the
    correlation in time. The function reads recorded samples only. It cannot
    find a slow motion that ``state`` does not describe.

    **Conflict** means that parts of the data which agree in a mixed ensemble
    differ by more than the tolerance and their own error bars. Starts, windows,
    single runs and the two halves of each of these are screened for it wherever
    both sides have enough samples. **Insufficient** means that the evidence is
    too weak to decide. A **pass** needs all of these:

    - At least two starts that each cover every bin. In each bin the full range
      over the starts, with its error bars, fits the tolerance.
    - Shared bins link all windows. The links with the most evidence are chosen
      before any share is compared. The full range of the windows linked in a bin,
      with its error bars, fits the tolerance. Other overlaps are only screened
      for a conflict.
    - The first and second halves of all runs together agree in every bin.
    - Each start has ``min_passages`` in both directions.
    - The supplied estimates of the starts agree, if there are any.

    Only changes between the cores that show inside the reported range support a
    pass. A run or half without one supports none there, so a range in which the
    state never changes stays insufficient. Such a run can still conflict.

    The criteria depend on the system and on the accuracy you need, so they have
    no defaults. Fix them before you look at the result.

    Args:
        runs: Recorded runs with a common frame spacing. Each pair of start and
            window appears once.
        coordinate_edges: Strictly increasing bin edges over the range that the
            verdict covers. Frames outside it count only as passages. The bias
            varies inside a bin and shifts the shares slightly, so keep the bins
            narrow.
        population_tolerance: Largest acceptable difference between two shares,
            between 0 and 1.
        min_effective_samples: Effective samples that a group needs in a bin
            before it is compared, and in each half before a drift is tested.
        min_passages: Sustained passages that each start needs in each direction.
        min_dwell_samples: Frames inside a core that a visit needs to count in a
            passage. Frames between the cores do not count.
        coordinate_period: Period of the coordinate, such as ``2 * pi`` for a
            torsion. Defaults to ``None``.
        confidence: Two-sided confidence of the comparisons, above 0.5 and below
            1. Defaults to ``0.95``.
        start_estimates: Optional final result from each start alone, as a value
            and its standard error. Defaults to ``None``.
        estimate_tolerance: Largest acceptable difference between two of these
            estimates, in their unit. Required with ``start_estimates``. Defaults
            to ``None``.

    Returns:
        ``HiddenStateMixingResult`` with the verdict, the status of each check
        and the comparisons.

    Raises:
        ValueError: If an input is invalid, a start and window pair repeats or
            two runs hold identical data.
        MemoryError: If the workspace exceeds the shared memory budget.
    """

    runs = tuple(runs)
    if not runs:
        raise ValueError("runs must not be empty")
    tolerance = _validate_fraction(population_tolerance, name="population_tolerance")
    floor = _validate_positive_scalar(min_effective_samples, name="min_effective_samples")
    needed = _validate_count(min_passages, name="min_passages")
    dwell = _validate_count(min_dwell_samples, name="min_dwell_samples")
    confidence = _validate_fraction(confidence, name="confidence", above=0.5)
    period = None
    if coordinate_period is not None:
        period = _validate_positive_scalar(coordinate_period, name="coordinate_period")
    if (start_estimates is None) != (estimate_tolerance is None):
        raise ValueError("start_estimates and estimate_tolerance must be given together")
    if estimate_tolerance is not None:
        estimate_tolerance = _validate_positive_scalar(
            estimate_tolerance, name="estimate_tolerance"
        )
    edge_shape = _declared_shape(coordinate_edges)
    if len(edge_shape) != 1 or edge_shape[0] < 2:
        raise ValueError("coordinate_edges must be a 1D array with at least two edges")
    n_bins = edge_shape[0] - 1

    # Identifiers and declared lengths need no conversion. The forecast comes
    # before anything that grows with the frames, bins, runs or starts.
    longest = n_frames = 0
    for run in runs:
        _validate_identifier(run.start, name="start")
        _validate_identifier(run.window, name="window")
        if (run.sample_interval is None) != (runs[0].sample_interval is None):
            raise ValueError("give sample_interval for every run or for none")
        if run.sample_interval is not None:
            interval = _validate_positive_scalar(run.sample_interval, name="sample_interval")
            if not isclose(interval, float(runs[0].sample_interval), rel_tol=1e-6):
                raise ValueError("all runs must share one sample_interval")
        length = _declared_length(run, f"run {(run.start, run.window)!r}")
        longest, n_frames = max(longest, length), n_frames + length
    _admission.admit(
        additional_bytes=_workspace_bytes(len(runs), n_bins, longest, n_frames, floor)
    )

    edges = _validate_edges(coordinate_edges, period)
    keys = [
        (_validate_identifier(run.start, name="start"),
         _validate_identifier(run.window, name="window"))
        for run in runs
    ]
    if len(set(keys)) != len(keys):
        raise ValueError(
            "each start and window pair must appear once. Join the segments of one run, "
            "and give an independent repeat its own start"
        )
    start_rows = {name: row for row, name in enumerate(dict.fromkeys(key[0] for key in keys))}
    window_rows = {name: row for row, name in enumerate(dict.fromkeys(key[1] for key in keys))}
    starts, windows = tuple(start_rows), tuple(window_rows)
    labels = {"start": starts, "window": windows, "run": keys}
    codes = {
        "start": np.array([start_rows[key[0]] for key in keys]),
        "window": np.array([window_rows[key[1]] for key in keys]),
        "run": np.arange(len(keys)),
    }
    table = np.empty((0, 2))
    if start_estimates is not None:
        if set(start_estimates) != set(starts):
            raise ValueError("start_estimates must hold one estimate for each start")
        table = np.array([[float(item) for item in start_estimates[name]] for name in starts])
        if table.shape != (len(starts), 2) or not np.all(np.isfinite(table)):
            raise ValueError("start_estimates needs a finite value and error for each start")
        if np.any(table[:, 1] < 0.0):
            raise ValueError("start_estimates needs nonnegative errors")

    # Whole runs, first halves and second halves.
    claimed, proven, shares = np.zeros((3, 3, len(runs), 2, n_bins))
    summaries: list[HiddenStateRunSummary] = []
    seen: dict[bytes, tuple[str | int, str | int]] = {}
    between = False
    for row, run in enumerate(runs):
        coordinate, state = _read_run(run, f"run {keys[row]!r}")
        digest = sha256(coordinate)
        digest.update(state)
        twin = seen.setdefault(digest.digest(), keys[row])
        if twin != keys[row]:
            raise ValueError(f"runs {twin!r} and {keys[row]!r} hold identical data")
        coordinate_g = _coordinate_inefficiency(coordinate, period)
        if period is not None:
            coordinate = edges[0] + np.mod(coordinate - edges[0], period)
        bins = np.searchsorted(edges, coordinate, side="right") - 1
        bins[coordinate == edges[-1]] = n_bins - 1
        bins[bins >= n_bins] = -1
        between = between or bool(np.any(state == -1))
        core = _last_core(state)
        half = state.size // 2
        for part, cut in enumerate((slice(None), slice(None, half), slice(half, None))):
            if bins[cut].size:
                claimed[part, row], proven[part, row], shares[part, row] = _measure_shares(
                    bins[cut], state[cut], core[cut], coordinate_g, n_bins
                )
        observations = _hidden_observations(core)
        forward, reverse = _sustained_passages(state, dwell)
        interval = None if run.sample_interval is None else float(run.sample_interval)
        summaries.append(
            HiddenStateRunSummary(
                start=keys[row][0],
                window=keys[row][1],
                n_samples=state.size,
                effective_samples=observations,
                forward_passages=forward,
                reverse_passages=reverse,
                duration=None if interval is None else interval * (state.size - 1),
                independent_sample_time=(
                    None
                    if interval is None or np.all(core == core[0])
                    else interval * state.size / observations
                ),
            )
        )

    # Without frames between the cores, the second quantity is zero everywhere.
    kept = slice(None) if between else slice(1)
    parts = [
        _Shares(claimed[part, :, kept], proven[part, :, kept], *[shares[part, :, kept]] * 2)
        for part in range(3)
    ]
    # A pass needs every comparison to agree, so each one keeps the requested
    # confidence. One conflict is enough, so all screens share the error rate.
    # The lower tail stays accurate where one minus a small number does not.
    normal = NormalDist()
    tail = 0.5 * (1.0 - confidence)
    z_agree = -normal.inv_cdf(tail)
    # Comparisons that a pass requires, with their limits.
    needs: list[tuple[_Tests, tuple[np.ndarray, np.ndarray]]] = []
    halves: list[_Tests] = []
    screened: dict[str, _Shares] = {}
    support = {}
    linked = np.ones(1, dtype=bool)
    for level in _LEVELS:
        whole, early, late = (
            parts
            if level == "run"
            else [part.grouped(codes[level], len(labels[level])) for part in parts]
        )
        screened[level] = whole
        halves += _compare_halves(
            f"{level}_drift",
            (early.claimed, late.claimed),
            (early.claimed_share, late.claimed_share),
            floor,
        )
        if level == "run":
            continue
        support[level] = _freeze_array(np.min(whole.proven, axis=1), dtype=np.float64)
        member = whole.proven >= floor
        if level == "window":
            planned, linked = _plan_window_links(support[level], floor)
            member = np.broadcast_to(planned[:, None, :], member.shape)
        needs += _range_tests(level, whole.proven, whole.proven_share, member, z_agree)
    _, early, late = (part.grouped(np.zeros(len(runs), dtype=np.int64), 1) for part in parts)
    halves += _compare_halves(
        "drift", (early.claimed, late.claimed), (early.claimed_share, late.claimed_share), floor
    )
    needs += [
        (item, item.limits(z_agree))
        for item in _compare_halves(
            "drift", (early.proven, late.proven), (early.proven_share, late.proven_share), floor
        )
    ]
    n_tables = table.shape[0]
    family = (
        sum(_group_family(item.claimed, floor) for item in screened.values())
        + sum(item.rows.size for item in halves)
        + n_tables * (n_tables - 1) // 2
    )
    z_conflict = -normal.inv_cdf(tail / max(1, family))
    screens = halves
    for level, item in screened.items():
        screens += _compare_groups(
            level, item.claimed, item.claimed_share, floor, z_conflict, tolerance
        )
    if n_tables > 1 and estimate_tolerance is not None:
        value, error = table.T
        bar = z_conflict * error[:, None]
        one, two = _strongest_pairs(value[:, None], bar, bar, estimate_tolerance)
        screens.append(_estimate_pair(value, error, int(one[0]), int(two[0])))
        low, high = int(np.argmin(value)), n_tables - 1 - int(np.argmax(value[::-1]))
        half = z_agree * float(np.hypot(*np.sort(error)[-2:]))
        span = np.array([value[low] - value[high]])
        needs.append((_estimate_pair(value, error, low, high), (span - half, span + half)))
    comparisons: list[HiddenStateComparison] = []
    conflicts: dict[str, list[HiddenStateComparison]] = {}
    unresolved: dict[str, int] = {}

    def describe(
        item: _Tests,
        limits: tuple[np.ndarray, np.ndarray],
        picked: np.ndarray,
        status: Sequence[Literal["agree", "conflict", "unresolved"]],
    ) -> None:
        """Turn the chosen rows into public records."""

        names = labels.get(item.kind.removesuffix("_drift"), starts)
        is_estimate = item.kind == "estimate"
        for index in picked:
            other, column = int(item.others[index]), int(item.bins[index])
            entry = HiddenStateComparison(
                kind=item.kind,
                label=None if item.rows[index] < 0 else names[item.rows[index]],
                reference_label=None if other < 0 else names[other],
                coordinate_bin=(
                    None if is_estimate else (float(edges[column]), float(edges[column + 1]))
                ),
                state=None if is_estimate else (1, -1)[item.states[index]],
                value=float(item.value[index]),
                reference=float(item.reference[index]),
                lower=float(limits[0][index]),
                upper=float(limits[1][index]),
                effective_samples=(
                    (nan, nan)
                    if is_estimate
                    else (float(item.first[index]), float(item.second[index]))
                ),
                status=status[index],
            )
            comparisons.append(entry)
            if entry.status == "conflict":
                conflicts.setdefault(item.kind, []).append(entry)

    def allowed(item: _Tests) -> float:
        if item.kind == "estimate" and estimate_tolerance is not None:
            return estimate_tolerance
        return tolerance

    for item in screens:
        lower, upper = item.limits(z_conflict)
        found = np.flatnonzero((lower > allowed(item)) | (upper < -allowed(item)))
        if found.size:
            describe(item, item.limits(z_agree), found, ["conflict"] * item.rows.size)
    for item, limits in needs:
        agree = (limits[0] >= -allowed(item)) & (limits[1] <= allowed(item))
        unresolved[item.kind] = unresolved.get(item.kind, 0) + int(np.count_nonzero(~agree))
        describe(
            item,
            limits,
            np.arange(agree.size),
            ["agree" if shown else "unresolved" for shown in agree],
        )

    checks: dict[str, MixingStatus] = {}
    reasons: list[str] = []

    def record(name: str, status: MixingStatus, reason: str = "") -> None:
        checks[name] = status
        if reason:
            reasons.append(f"{name}: {reason}")

    def judge(name: str, kinds: Sequence[str], missing: str) -> None:
        """Report a conflict first, then missing evidence."""

        found = [entry for kind in kinds for entry in conflicts.get(kind, ())]
        if not found:
            record(name, "insufficient" if missing else "pass", missing)
            return
        worst = max(found, key=lambda entry: abs(entry.value - entry.reference))
        whose = "" if worst.label is None else f" for {worst.label!r}"
        where = ""
        if worst.coordinate_bin is not None:
            where = " in [{:g}, {:g})".format(*worst.coordinate_bin)
        share = " between the cores" if worst.state == -1 else ""
        record(
            name,
            "conflict",
            f"{len(found)} tests conflict. The largest ({worst.kind}) is {worst.value:.3g} "
            f"against {worst.reference:.3g}{share}{whose}{where}.",
        )

    n_quantities = parts[0].proven.shape[1]

    def gap(kind: str) -> str:
        """Explain which required comparisons are missing or unresolved."""

        found = [item for item, _ in needs if item.kind == kind]
        if kind in ("start", "drift"):
            filled = np.zeros((n_quantities, n_bins), dtype=bool)
            for item in found:
                filled[item.states, item.bins] = True
            empty = np.flatnonzero(~np.all(filled, axis=0))
            if empty.size:
                return f"no comparison has enough evidence in {_bin_names(edges, empty)}."
        left, total = unresolved.get(kind, 0), sum(item.rows.size for item in found)
        if not left:
            return ""
        return f"{left} of {total} comparisons cannot exclude a difference above the tolerance."

    one_start = "one start cannot show that the result is independent of the start."
    judge("starts", ("start",), one_start if len(starts) < 2 else gap("start"))
    if len(windows) < 2:
        record("windows", "not_applicable")
    else:
        apart = [name for name, found in zip(windows, linked, strict=True) if not found]
        judge(
            "windows",
            ("window",),
            f"no bin with enough evidence links {_names(apart)} to {windows[0]!r}."
            if apart
            else gap("window"),
        )
    # Single runs are screened for contradictions only. Agreement rests on the
    # pooled groups, so runs that are too short to compare do not block a pass.
    if any(item.kind == "run" for item in screens):
        judge("runs", ("run",), "")
    else:
        record("runs", "not_applicable")
    judge(
        "drift",
        ("drift", *(f"{level}_drift" for level in _LEVELS)),
        gap("drift"),
    )

    passages = np.zeros((len(starts), 2), dtype=np.int64)
    np.add.at(
        passages,
        codes["start"],
        [(item.forward_passages, item.reverse_passages) for item in summaries],
    )
    short = np.flatnonzero(np.min(passages, axis=1) < needed)
    if short.size:
        worst = short[np.argmin(np.min(passages[short], axis=1))]
        record(
            "passages",
            "insufficient",
            f"{short.size} of {len(starts)} starts have fewer than {needed} in a direction. "
            f"Start {starts[worst]!r} has {passages[worst, 0]} forward and "
            f"{passages[worst, 1]} reverse.",
        )
    else:
        record("passages", "pass")
    covered = support["start"] >= floor
    common = int(np.count_nonzero(np.all(covered, axis=1)))
    if common < 2:
        thin = np.flatnonzero(np.count_nonzero(covered, axis=0) < 2)
        where = f" Fewer than two reach {_bin_names(edges, thin)}." if thin.size else ""
        record(
            "coverage",
            "insufficient",
            f"{common} of {len(starts)} starts have enough evidence in every bin, and two are "
            f"needed.{where}",
        )
    else:
        record("coverage", "pass")
    if start_estimates is None:
        record("estimates", "not_applicable")
    else:
        judge(
            "estimates", ("estimate",), one_start if len(starts) < 2 else gap("estimate")
        )

    statuses = checks.values()
    verdict: Literal["pass", "conflict", "insufficient"] = "pass"
    if "conflict" in statuses:
        verdict = "conflict"
    elif "insufficient" in statuses:
        verdict = "insufficient"
    return HiddenStateMixingResult(
        verdict=verdict,
        checks=checks,
        reasons=tuple(reasons),
        comparisons=tuple(comparisons),
        runs=tuple(summaries),
        starts=starts,
        windows=windows,
        coordinate_edges=_freeze_array(edges, dtype=np.float64),
        start_effective_samples=support["start"],
        window_effective_samples=support["window"],
    )


__all__ = [
    "HiddenStateComparison",
    "HiddenStateMixingResult",
    "HiddenStateRun",
    "HiddenStateRunSummary",
    "diagnose_hidden_state_mixing",
]
