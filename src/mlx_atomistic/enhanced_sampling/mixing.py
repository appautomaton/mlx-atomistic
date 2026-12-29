"""Check whether a hidden state mixed in runs that were biased along one coordinate."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import combinations
from math import inf, isfinite, nan, sqrt
from statistics import NormalDist
from typing import Literal

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._autocorrelation import autocorrelation_bytes, series_length
from mlx_atomistic.enhanced_sampling._mbar_helpers import (
    _as_real_float64_array,
    _freeze_array,
    _geyer_ips_1d,
    _validate_positive_scalar,
)

MixingStatus = Literal["pass", "conflict", "insufficient", "not_applicable"]
_Kind = Literal["start", "window", "run", "drift", "estimate"]


@dataclass(frozen=True, eq=False)
class HiddenStateRun:
    """One continuous trajectory of a biased coordinate and a hidden state.

    Args:
        start: Identifier of the independent starting point. Runs that share a
            starting structure or continue one another share an identifier.
        window: Identifier of the bias. Unbiased runs form a window as well.
        coordinate: Biased coordinate for each stored frame, shape ``(N,)``.
        state: Hidden state for each stored frame, shape ``(N,)``. Use the
            integers 0 and 1 for the two state cores and -1 between them.
        sample_interval: Optional time between stored frames, in any unit.
            Defaults to ``None``.
    """

    start: Hashable
    window: Hashable
    coordinate: np.ndarray
    state: np.ndarray
    sample_interval: float | None = None


@dataclass(frozen=True)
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

    start: Hashable
    window: Hashable
    n_samples: int
    effective_samples: float
    forward_passages: int
    reverse_passages: int
    duration: float | None
    independent_sample_time: float | None


@dataclass(frozen=True)
class HiddenStateComparison:
    """Difference between two estimates that agree in a mixed ensemble.

    Args:
        kind: ``"start"``, ``"window"`` and ``"run"`` compare one group with the
            other groups in the same coordinate bin. ``"drift"`` compares the
            first halves of all runs with the second halves. ``"estimate"``
            compares the supplied estimates of two starts.
        label: Identifier of the group. A run uses ``(start, window)``, an
            estimate the two start identifiers and a drift ``None``.
        coordinate_bin: Lower and upper edge of the bin, or ``None`` for an
            estimate.
        state: Hidden state whose share is compared, or ``None`` for an
            estimate.
        value: Share in the group, share in the first halves, or first estimate.
        reference: Share in the other groups, share in the second halves, or
            second estimate.
        lower: Lower limit of ``value - reference`` at the requested confidence.
        upper: Upper limit of ``value - reference`` at the requested confidence.
        effective_samples: Effective samples behind ``value`` and ``reference``.
            Both are ``nan`` for an estimate.
        status: ``"agree"`` when the limits lie within the tolerance,
            ``"conflict"`` when the difference exceeds the tolerance after a
            correction for the number of comparisons, else ``"unresolved"``.
    """

    kind: _Kind
    label: Hashable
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
        comparisons: Every comparison that the verdict rests on.
        runs: Hidden-state evidence of each run, in input order.
        starts: Start identifiers in order of first appearance.
        windows: Window identifiers in order of first appearance.
        coordinate_edges: Bin edges, shape ``(B + 1,)``.
        start_effective_samples: Effective samples of each start in each bin,
            shape ``(S, B)``.
        window_effective_samples: Effective samples of each window in each bin,
            shape ``(W, B)``. Two windows overlap where both have enough.
    """

    verdict: Literal["pass", "conflict", "insufficient"]
    checks: Mapping[str, MixingStatus]
    reasons: tuple[str, ...]
    comparisons: tuple[HiddenStateComparison, ...]
    runs: tuple[HiddenStateRunSummary, ...]
    starts: tuple[Hashable, ...]
    windows: tuple[Hashable, ...]
    coordinate_edges: np.ndarray = field(repr=False)
    start_effective_samples: np.ndarray = field(repr=False)
    window_effective_samples: np.ndarray = field(repr=False)

    @property
    def passed(self) -> bool:
        """Return whether every applicable check passed."""

        return self.verdict == "pass"


@dataclass(frozen=True)
class _Difference:
    """One comparison before the number of comparisons is known."""

    kind: _Kind
    label: Hashable
    groups: tuple[Hashable, ...]
    bin_index: int | None
    state: int | None
    value: float
    reference: float
    sizes: tuple[float, float]
    tolerance: float
    standard_error: float | None = None
    comparable: bool = True

    def limits(self, z: float) -> tuple[float, float]:
        difference = self.value - self.reference
        if self.standard_error is not None:
            return difference - z * self.standard_error, difference + z * self.standard_error
        if not min(self.sizes) > 0.0:
            return -1.0, 1.0
        # Newcombe's interval from two Wilson intervals. It keeps a nonzero
        # width when a share is exactly 0 or 1.
        low_a, high_a = _wilson_interval(self.value, self.sizes[0], z)
        low_b, high_b = _wilson_interval(self.reference, self.sizes[1], z)
        return (
            difference - sqrt((self.value - low_a) ** 2 + (high_b - self.reference) ** 2),
            difference + sqrt((high_a - self.value) ** 2 + (self.reference - low_b) ** 2),
        )


def _wilson_interval(share: float, size: float, z: float) -> tuple[float, float]:
    scale = 1.0 + z * z / size
    center = (share + 0.5 * z * z / size) / scale
    half = z * sqrt(share * (1.0 - share) / size + 0.25 * z * z / size**2) / scale
    return max(0.0, center - half), min(1.0, center + half)


def _validate_count(value: object, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    count = int(value)
    if count < 1:
        raise ValueError(f"{name} must be at least 1")
    return count


def _validate_fraction(value: object, *, name: str) -> float:
    fraction = _validate_positive_scalar(value, name=name)
    if fraction >= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return fraction


def _validate_edges(value: object, period: float | None) -> np.ndarray:
    edges = _as_real_float64_array(value, name="coordinate_edges")
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.isfinite(edges)):
        raise ValueError("coordinate_edges must be a finite 1D array with at least two edges")
    if np.any(np.diff(edges) <= 0.0):
        raise ValueError("coordinate_edges must increase strictly")
    if period is not None and edges[-1] - edges[0] > period * (1.0 + 1e-12):
        raise ValueError("coordinate_edges must not span more than coordinate_period")
    return edges


def _read_run(run: HiddenStateRun) -> tuple[np.ndarray, np.ndarray]:
    name = f"run {(run.start, run.window)!r}"
    coordinate = _as_real_float64_array(run.coordinate, name=f"coordinate of {name}")
    if coordinate.ndim != 1 or coordinate.size < 1 or not np.all(np.isfinite(coordinate)):
        raise ValueError(f"coordinate of {name} must be a finite, non-empty 1D array")
    raw = np.asarray(run.state)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"state of {name} must contain integers")
    if raw.shape != coordinate.shape:
        raise ValueError(f"state of {name} must have the shape of its coordinate")
    if np.any((raw < -1) | (raw > 1)):
        raise ValueError(f"state of {name} must contain only -1, 0 and 1")
    return coordinate, raw.astype(np.int8)


def _sustained_passages(state: np.ndarray, min_dwell: int) -> tuple[int, int]:
    """Count passages between visits that last, ignoring brief recrossings."""

    visited = np.flatnonzero(state >= 0)
    if visited.size == 0:
        return 0, 0
    labels = state[visited]
    changed = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    first = np.concatenate(([0], changed))
    last = np.concatenate((changed - 1, [labels.size - 1]))
    kept = labels[first][visited[last] - visited[first] + 1 >= min_dwell]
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


def _coordinate_inefficiency(coordinate: np.ndarray, period: float | None) -> float:
    if period is None:
        return _geyer_ips_1d(coordinate)
    angle = coordinate * (2.0 * np.pi / period)
    return max(_geyer_ips_1d(np.cos(angle)), _geyer_ips_1d(np.sin(angle)))


def _matched_shares(
    bins: np.ndarray,
    indicators: Sequence[np.ndarray],
    core: np.ndarray,
    *,
    n_bins: int,
    coordinate_g: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return effective samples per bin and the share of each state per bin.

    The share in a bin is a ratio of two correlated sums. Its variance follows
    from the series that is zero outside the bin and holds the deviation from
    the share inside it. If the state never changes in the bin, that series has
    no correlation to measure, so the biased coordinate sets the minimum.
    """

    counts = np.bincount(bins[bins >= 0], minlength=n_bins).astype(np.float64)
    # A slow hidden state limits the evidence in every bin.
    sizes = np.minimum(counts / coordinate_g, bins.size / _geyer_ips_1d(core))
    shares = np.full((len(indicators), n_bins), nan)
    for row, indicator in enumerate(indicators):
        for index in np.flatnonzero(counts):
            inside = bins == index
            share = float(np.mean(indicator[inside]))
            shares[row, index] = share
            if 0.0 < share < 1.0:
                deviation = np.where(inside, indicator - share, 0.0)
                sizes[index] = min(sizes[index], counts[index] / _geyer_ips_1d(deviation))
    return sizes, shares


def _pool(sizes: np.ndarray, shares: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Combine runs with weights equal to their effective samples."""

    total = np.sum(sizes, axis=0)
    weighted = np.sum(sizes[:, None, :] * np.nan_to_num(shares), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return total, np.where(total > 0.0, np.clip(weighted / total, 0.0, 1.0), nan)


def _connected(present: np.ndarray) -> bool:
    """Return whether every row reaches the first one through shared columns."""

    linked = present @ present.T
    reached = np.zeros(present.shape[0], dtype=bool)
    reached[0] = True
    while True:
        grown = reached | np.any(linked[reached], axis=0)
        if np.array_equal(grown, reached):
            return bool(np.all(reached)) and bool(np.any(present[0]))
        reached = grown


def _group_differences(
    kind: _Kind,
    groups: Mapping[Hashable, list[int]],
    sizes: np.ndarray,
    shares: np.ndarray,
    *,
    states: Sequence[int],
    floor: float,
    tolerance: float,
) -> list[_Difference]:
    """Compare each group with the other groups that have enough samples in a bin."""

    found = []
    totals = {label: np.sum(sizes[rows], axis=0) for label, rows in groups.items()}
    for index in range(sizes.shape[1]):
        labels = [label for label in groups if totals[label][index] >= floor]
        if len(labels) < 2:
            continue
        # With two groups, the second comparison would repeat the first.
        for label in labels[:1] if len(labels) == 2 else labels:
            others = [row for other in labels if other != label for row in groups[other]]
            size, share = _pool(sizes[groups[label]], shares[groups[label]])
            other_size, other_share = _pool(sizes[others], shares[others])
            found.extend(
                _Difference(
                    kind=kind,
                    label=label,
                    groups=tuple(labels) if len(labels) == 2 else (label,),
                    bin_index=index,
                    state=state,
                    value=float(share[row, index]),
                    reference=float(other_share[row, index]),
                    sizes=(float(size[index]), float(other_size[index])),
                    tolerance=tolerance,
                )
                for row, state in enumerate(states)
            )
    return found


def _drift_differences(
    sizes: np.ndarray,
    shares: np.ndarray,
    *,
    states: Sequence[int],
    floor: float,
    tolerance: float,
) -> list[_Difference]:
    """Compare the first and second halves of all runs in each bin.

    Runs that drift in opposite directions cancel here, but they then disagree
    with each other. The other comparisons cover that case. Each half measures
    its own correlation, because a drift makes a whole run look correlated.
    """

    whole = np.sum(sizes[0], axis=0)
    early_size, early = _pool(sizes[1], shares[1])
    late_size, late = _pool(sizes[2], shares[2])
    enough = np.minimum(early_size, late_size) >= floor
    return [
        _Difference(
            kind="drift",
            label=None,
            groups=(),
            bin_index=int(index),
            state=state,
            value=float(early[row, index]),
            reference=float(late[row, index]),
            sizes=(float(early_size[index]), float(late_size[index])),
            tolerance=tolerance,
            comparable=bool(enough[index]),
        )
        for index in np.flatnonzero(enough | (whole >= 2.0 * floor))
        for row, state in enumerate(states)
    ]


def _estimate_differences(
    estimates: Mapping[Hashable, tuple[float, float]],
    starts: Sequence[Hashable],
    tolerance: float,
) -> list[_Difference]:
    if set(estimates) != set(starts):
        raise ValueError("start_estimates must hold one estimate for each start")
    checked = {}
    for start in starts:
        value, error = (float(item) for item in estimates[start])
        if not isfinite(value) or not isfinite(error) or error < 0.0:
            raise ValueError(f"estimate of start {start!r} needs a finite value and error")
        checked[start] = value, error
    return [
        _Difference(
            kind="estimate",
            label=(one, two),
            groups=(one, two),
            bin_index=None,
            state=None,
            value=checked[one][0],
            reference=checked[two][0],
            sizes=(nan, nan),
            tolerance=tolerance,
            standard_error=sqrt(checked[one][1] ** 2 + checked[two][1] ** 2),
        )
        for one, two in combinations(starts, 2)
    ]


def _judge(
    differences: Sequence[_Difference],
    edges: np.ndarray,
    confidence: float,
) -> list[tuple[_Difference, HiddenStateComparison]]:
    # A pass needs every comparison to agree, so each one keeps the requested
    # confidence. A conflict needs only one, so the error rate is shared.
    normal = NormalDist()
    z_agree = normal.inv_cdf(0.5 + 0.5 * confidence)
    z_conflict = normal.inv_cdf(1.0 - 0.5 * (1.0 - confidence) / max(1, len(differences)))
    judged = []
    for item in differences:
        lower, upper = item.limits(z_agree)
        strict_lower, strict_upper = item.limits(z_conflict)
        status: Literal["agree", "conflict", "unresolved"] = "unresolved"
        if item.comparable:
            if strict_lower > item.tolerance or strict_upper < -item.tolerance:
                status = "conflict"
            elif lower >= -item.tolerance and upper <= item.tolerance:
                status = "agree"
        bounds = None
        if item.bin_index is not None:
            bounds = float(edges[item.bin_index]), float(edges[item.bin_index + 1])
        judged.append(
            (
                item,
                HiddenStateComparison(
                    kind=item.kind,
                    label=item.label,
                    coordinate_bin=bounds,
                    state=item.state,
                    value=item.value,
                    reference=item.reference,
                    lower=lower,
                    upper=upper,
                    effective_samples=item.sizes,
                    status=status,
                ),
            )
        )
    return judged


def _bin_names(edges: np.ndarray, indices: Sequence[int]) -> str:
    return ", ".join(f"[{edges[index]:g}, {edges[index + 1]:g})" for index in indices)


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
    start_estimates: Mapping[Hashable, tuple[float, float]] | None = None,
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
    differ by more than the tolerance and their own error bars. **Insufficient**
    means that the evidence is too weak to decide. A **pass** needs all of these:

    - At least two starts, which agree in every bin.
    - Every window agrees with the others in some bin, and shared bins link all
      windows. No single run contradicts the rest where it can be compared.
    - The first and second halves of the runs agree in every bin.
    - Each start has ``min_passages`` in both directions.
    - The supplied estimates of the starts agree, if there are any.

    The criteria depend on the system and on the accuracy you need, so they have
    no defaults. Fix them before you look at the result.

    Args:
        runs: Recorded runs. Each pair of start and window appears once.
        coordinate_edges: Strictly increasing bin edges over the range that the
            verdict covers. Frames outside it count only as passages. The bias
            varies inside a bin and shifts the shares slightly, so keep the bins
            narrow.
        population_tolerance: Largest acceptable difference between two shares,
            between 0 and 1.
        min_effective_samples: Effective samples that a group needs in a bin
            before it is compared.
        min_passages: Sustained passages that each start needs in each direction.
        min_dwell_samples: Frames that a visit to a state core must span to count
            in a passage.
        coordinate_period: Period of the coordinate, such as ``2 * pi`` for a
            torsion. Defaults to ``None``.
        confidence: Two-sided confidence of the comparisons. Defaults to ``0.95``.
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
    keys = [(run.start, run.window) for run in runs]
    if len(set(keys)) != len(keys):
        raise ValueError(
            "each start and window pair must appear once. Join the segments of one run, "
            "and give an independent repeat its own start"
        )
    tolerance = _validate_fraction(population_tolerance, name="population_tolerance")
    floor = _validate_positive_scalar(min_effective_samples, name="min_effective_samples")
    needed = _validate_count(min_passages, name="min_passages")
    dwell = _validate_count(min_dwell_samples, name="min_dwell_samples")
    confidence = _validate_fraction(confidence, name="confidence")
    period = None
    if coordinate_period is not None:
        period = _validate_positive_scalar(coordinate_period, name="coordinate_period")
    edges = _validate_edges(coordinate_edges, period)
    if (start_estimates is None) != (estimate_tolerance is None):
        raise ValueError("start_estimates and estimate_tolerance must be given together")
    starts = tuple(dict.fromkeys(run.start for run in runs))
    windows = tuple(dict.fromkeys(run.window for run in runs))
    estimates: list[_Difference] = []
    if start_estimates is not None:
        limit = _validate_positive_scalar(estimate_tolerance, name="estimate_tolerance")
        estimates = _estimate_differences(start_estimates, starts, limit)

    # Runs are processed one at a time, so the longest one sets the peak.
    longest = max(series_length(run.coordinate) for run in runs)
    _admission.admit(additional_bytes=autocorrelation_bytes(longest) + 96 * longest)

    n_bins = edges.size - 1
    # Both states are compared if some frames belong to neither. Otherwise the
    # two shares add up to one and carry the same information.
    between = any(bool(np.any(np.asarray(run.state) == -1)) for run in runs)
    states = (1, 0) if between else (1,)
    # Whole runs, first halves and second halves.
    sizes = np.zeros((3, len(runs), n_bins))
    shares = np.full((3, len(runs), len(states), n_bins), nan)
    summaries = []
    seen: dict[bytes, tuple[Hashable, Hashable]] = {}
    for row, run in enumerate(runs):
        coordinate, state = _read_run(run)
        digest = sha256(np.ascontiguousarray(coordinate))
        digest.update(state)
        twin = seen.setdefault(digest.digest(), keys[row])
        if twin != keys[row]:
            raise ValueError(f"runs {twin!r} and {keys[row]!r} hold identical data")
        interval = run.sample_interval
        if interval is not None:
            interval = _validate_positive_scalar(interval, name="sample_interval")

        coordinate_g = _coordinate_inefficiency(coordinate, period)
        if period is not None:
            coordinate = edges[0] + np.mod(coordinate - edges[0], period)
        bins = np.searchsorted(edges, coordinate, side="right") - 1
        bins[coordinate == edges[-1]] = n_bins - 1
        bins[bins >= n_bins] = -1
        indicators = [(state == label).astype(np.float64) for label in states]
        core = _last_core(state)
        half = state.size // 2
        for part, cut in enumerate((slice(None), slice(None, half), slice(half, None))):
            if bins[cut].size:
                sizes[part, row], shares[part, row] = _matched_shares(
                    bins[cut],
                    [indicator[cut] for indicator in indicators],
                    core[cut],
                    n_bins=n_bins,
                    coordinate_g=coordinate_g,
                )
        changes = bool(np.any(core != core[0]))
        hidden_g = _geyer_ips_1d(core) if changes else inf
        forward, reverse = _sustained_passages(state, dwell)
        summaries.append(
            HiddenStateRunSummary(
                start=run.start,
                window=run.window,
                n_samples=state.size,
                effective_samples=max(1.0, state.size / hidden_g),
                forward_passages=forward,
                reverse_passages=reverse,
                duration=None if interval is None else interval * (state.size - 1),
                independent_sample_time=(
                    None if interval is None or not changes else interval * hidden_g
                ),
            )
        )

    by_start = {start: [i for i, key in enumerate(keys) if key[0] == start] for start in starts}
    by_window = {name: [i for i, key in enumerate(keys) if key[1] == name] for name in windows}
    by_run: dict[Hashable, list[int]] = {key: [i] for i, key in enumerate(keys)}
    kinds: tuple[tuple[_Kind, dict[Hashable, list[int]]], ...] = (
        ("start", by_start),
        ("window", by_window),
        ("run", by_run),
    )
    differences = list(estimates)
    for kind, groups in kinds:
        differences += _group_differences(
            kind,
            groups,
            sizes[0],
            shares[0],
            states=states,
            floor=floor,
            tolerance=tolerance,
        )
    differences += _drift_differences(
        sizes, shares, states=states, floor=floor, tolerance=tolerance
    )
    judged = _judge(differences, edges, confidence)

    start_sizes = np.stack([np.sum(sizes[0][rows], axis=0) for rows in by_start.values()])
    window_sizes = np.stack([np.sum(sizes[0][rows], axis=0) for rows in by_window.values()])
    checks: dict[str, MixingStatus] = {}
    reasons: list[str] = []

    def record(name: str, status: MixingStatus, reason: str = "") -> None:
        checks[name] = status
        if reason:
            reasons.append(f"{name}: {reason}")

    def compared(name: str, kind: _Kind, missing: str = "", *, all_agree: bool = True) -> None:
        """Record one check from its comparisons. A missing one lacks evidence."""

        found = [entry for item, entry in judged if item.kind == kind]
        conflicts = [entry for entry in found if entry.status == "conflict"]
        unresolved = [entry for entry in found if entry.status == "unresolved"]
        if conflicts:
            worst = max(conflicts, key=lambda entry: abs(entry.value - entry.reference))
            whose = "" if worst.label is None else f" for {worst.label!r}"
            where = ""
            if worst.coordinate_bin is not None:
                where = " in [{:g}, {:g})".format(*worst.coordinate_bin)
            record(
                name,
                "conflict",
                f"{len(conflicts)} of {len(found)} comparisons conflict. The largest is "
                f"{worst.value:.3g} against {worst.reference:.3g}{whose}{where}.",
            )
        elif missing or not found:
            record(name, "insufficient", missing or "no bin has enough effective samples.")
        elif unresolved and all_agree:
            record(
                name,
                "insufficient",
                f"{len(unresolved)} of {len(found)} comparisons cannot exclude a difference "
                "above the tolerance.",
            )
        else:
            record(name, "pass")

    one_start = "one start cannot show that the result is independent of the start."
    compared("starts", "start", one_start if len(starts) < 2 else "")
    if len(windows) < 2:
        record("windows", "not_applicable")
    else:
        agreed = {
            label
            for item, entry in judged
            if item.kind == "window" and entry.status == "agree"
            for label in item.groups
        }
        lone = [label for label in windows if label not in agreed]
        compared(
            "windows",
            "window",
            f"no bin shows agreement for {', '.join(map(repr, lone))}." if lone else "",
            all_agree=False,
        )
    # Single runs are screened for contradictions only. Agreement rests on the
    # pooled groups, so runs that are too short to compare do not block a pass.
    if any(item.kind == "run" for item, _ in judged):
        compared("runs", "run", all_agree=False)
    else:
        record("runs", "not_applicable")
    compared("drift", "drift")

    short = []
    for start, rows in by_start.items():
        forward = sum(summaries[row].forward_passages for row in rows)
        reverse = sum(summaries[row].reverse_passages for row in rows)
        if min(forward, reverse) < needed:
            short.append(f"start {start!r} has {forward} forward and {reverse} reverse")
    if short:
        record("passages", "insufficient", f"{', '.join(short)}, and {needed} each are needed.")
    else:
        record("passages", "pass")

    gaps = np.flatnonzero(np.count_nonzero(start_sizes >= floor, axis=0) < 2)
    if gaps.size:
        record(
            "coverage",
            "insufficient",
            f"fewer than two starts have enough effective samples in {_bin_names(edges, gaps)}.",
        )
    elif not _connected(window_sizes >= floor):
        record("coverage", "insufficient", "shared bins do not link all windows.")
    else:
        record("coverage", "pass")
    if start_estimates is None:
        record("estimates", "not_applicable")
    else:
        compared("estimates", "estimate", one_start if len(starts) < 2 else "")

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
        comparisons=tuple(entry for _, entry in judged),
        runs=tuple(summaries),
        starts=starts,
        windows=windows,
        coordinate_edges=_freeze_array(edges, dtype=np.float64),
        start_effective_samples=_freeze_array(start_sizes, dtype=np.float64),
        window_effective_samples=_freeze_array(window_sizes, dtype=np.float64),
    )


__all__ = [
    "HiddenStateComparison",
    "HiddenStateMixingResult",
    "HiddenStateRun",
    "HiddenStateRunSummary",
    "diagnose_hidden_state_mixing",
]
