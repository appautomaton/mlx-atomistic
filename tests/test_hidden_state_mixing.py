"""Hidden-state mixing checks against a two-dimensional model integrated on a grid.

The energy has two wells along the biased coordinate ``x`` and two along the
hidden coordinate ``h``. Every reference value is a sum over the grid. The
samples come from that same grid, so the reference has no discretization error.
"""

from __future__ import annotations

import tracemalloc
from dataclasses import dataclass, replace
from functools import cache
from math import hypot, sqrt

import numpy as np
import pytest
from scipy.special import logsumexp

from mlx_atomistic import _admission
from mlx_atomistic.enhanced_sampling import (
    HiddenStateRun,
    diagnose_hidden_state_mixing,
    pmf_1d_from_mbar,
    solve_mbar,
)
from mlx_atomistic.enhanced_sampling.mixing import (
    _compare_groups,
    _plan_window_links,
    _range_tests,
    _strongest_pairs,
)

SEEDS = tuple(range(20))
X = np.linspace(-2.0, 2.0, 401)
H = np.linspace(-1.8, 1.8, 73)
CENTERS = np.linspace(-1.5, 1.5, 6)
# Offset by half a grid step, so that no grid point lies on an edge.
EDGES = np.linspace(-1.505, 1.495, 11)
STATE = np.where(H < -0.5, 0, np.where(H > 0.5, 1, -1)).astype(np.int8)
SPRING = 12.0
CRITERIA = {
    "coordinate_edges": EDGES,
    "population_tolerance": 0.15,
    "min_effective_samples": 100.0,
    "min_passages": 12,
    "min_dwell_samples": 2,
}

# Reduced energies. The coupling favors h > 0 on the left and h < 0 on the right.
ENERGY = (
    3.0 * (X[:, None] ** 2 - 1.0) ** 2
    + 0.6 * X[:, None]
    + 3.0 * (H[None, :] ** 2 - 1.0) ** 2
    + 0.8 * X[:, None] * H[None, :]
    + 0.15 * H[None, :]
)
BIAS = 0.5 * SPRING * (X[None, :] - CENTERS[:, None]) ** 2


def _cumulative(log_density: np.ndarray) -> np.ndarray:
    """Return the cumulative distribution along the last axis."""

    total = np.cumsum(np.exp(log_density - np.max(log_density, axis=-1, keepdims=True)), axis=-1)
    return total / total[..., -1:]


def _draw(cumulative: np.ndarray, uniform: np.ndarray) -> np.ndarray:
    """Draw one grid index from each row."""

    return np.minimum(np.sum(cumulative < uniform[:, None], axis=1), cumulative.shape[1] - 1)


@cache
def _tables() -> tuple[np.ndarray, ...]:
    marginal = _cumulative(logsumexp(-ENERGY, axis=1)[None, :] - BIAS)
    along_x = _cumulative(-ENERGY.T[None, :, :] - BIAS[:, None, :])
    along_h = _cumulative(-ENERGY)
    well = H > 0.0
    within = np.stack(
        [_cumulative(np.where(well == side, -ENERGY, -np.inf)) for side in (False, True)]
    )
    return marginal, along_x, along_h, within


def _independent(seed: int, n_frames: int, n_starts: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Draw independent frames, shape ``(n_starts, windows, n_frames)``."""

    marginal, _, along_h, _ = _tables()
    rng = np.random.default_rng([seed, 1])
    shape = (n_starts, CENTERS.size, n_frames)
    x = np.empty(shape, dtype=np.int64)
    h = np.empty(shape, dtype=np.int64)
    for start in range(n_starts):
        for window in range(CENTERS.size):
            x[start, window] = np.searchsorted(marginal[window], rng.random(n_frames))
            h[start, window] = _draw(along_h[x[start, window]], rng.random(n_frames))
    return x, h


def _chains(
    seeds: tuple[int, ...], n_frames: int, wells: np.ndarray, hop: float
) -> tuple[np.ndarray, np.ndarray]:
    """Run Gibbs chains that change the hidden well with probability ``hop``.

    Each move draws from an exact conditional distribution. With ``hop > 0`` the
    window distribution is stationary. With ``hop = 0`` a chain samples only the
    well it started in. The shape is ``(seeds, starts, windows, n_frames)``.
    """

    _, along_x, along_h, within = _tables()
    n_starts, n_windows = wells.shape
    n_chains = n_starts * n_windows
    window = np.tile(np.arange(n_windows), n_starts * len(seeds))
    well = np.tile(wells.reshape(-1), len(seeds)).astype(np.int64)
    streams = [np.random.default_rng([seed, 2]) for seed in seeds]
    uniform = np.concatenate([rng.random((n_chains, n_frames, 3)) for rng in streams])
    h = np.where(well == 1, np.argmin(np.abs(H - 1.0)), np.argmin(np.abs(H + 1.0)))
    x_out = np.empty((window.size, n_frames), dtype=np.int16)
    h_out = np.empty_like(x_out)
    for frame in range(n_frames):
        draw = uniform[:, frame]
        x = _draw(along_x[window, h], draw[:, 0])
        free = draw[:, 2] < hop
        h = np.where(free, _draw(along_h[x], draw[:, 1]), _draw(within[well, x], draw[:, 1]))
        well = (H[h] > 0.0).astype(np.int64)
        x_out[:, frame], h_out[:, frame] = x, h
    shape = (len(seeds), n_starts, n_windows, n_frames)
    return x_out.reshape(shape).astype(np.int64), h_out.reshape(shape).astype(np.int64)


OPPOSITE_STARTS = np.array([[0] * CENTERS.size, [1] * CENTERS.size])
# Both starts put the left windows in the left hidden well and the others in the
# right one. Each side then keeps the well that its coordinate disfavors.
SAME_TRAP = np.tile((CENTERS > 0.0).astype(np.int64), (2, 1))


@cache
def _correlated() -> tuple[np.ndarray, np.ndarray]:
    return _chains(SEEDS, 6_000, OPPOSITE_STARTS, hop=0.3)


@cache
def _trapped() -> tuple[np.ndarray, np.ndarray]:
    return _chains(SEEDS, 5_000, SAME_TRAP, hop=0.0)


def _runs(x: np.ndarray, h: np.ndarray, **kwargs) -> list[HiddenStateRun]:
    return [
        HiddenStateRun(f"start {start}", window, X[x[start, window]], STATE[h[start, window]],
                       **kwargs)
        for start in range(x.shape[0])
        for window in range(x.shape[1])
    ]


def _exact_shares() -> np.ndarray:
    """Return state 1 as a share of the core frames, shape ``(windows, bins)``."""

    log_density = -ENERGY[None] - BIAS[:, :, None]
    density = np.exp(log_density - np.max(log_density, axis=(1, 2), keepdims=True))
    inside = np.searchsorted(EDGES, X, side="right")[None, :] == np.arange(1, EDGES.size)[:, None]
    state_one = np.einsum("bx,wxh->wb", inside, density[:, :, STATE == 1])
    return state_one / np.einsum("bx,wxh->wb", inside, density[:, :, STATE >= 0])


@dataclass(frozen=True)
class _Profile:
    supported: bool
    free_energy: np.ndarray
    barrier: float
    barrier_error: float


def _barrier(profile: np.ndarray) -> float:
    """Return the height of the central bins above the left basin."""

    return float(np.min(profile[4:6]) - np.min(profile[:4]))


def _profile(x: np.ndarray) -> _Profile:
    """Solve MBAR for all samples of ``x``, shape ``(starts, windows, frames)``."""

    pooled = np.concatenate([x[:, window].reshape(-1) for window in range(CENTERS.size)])
    counts = np.full(CENTERS.size, x.shape[0] * x.shape[2])
    u_kn = BIAS[:, pooled]
    solved = solve_mbar(u_kn, counts)
    pmf = pmf_1d_from_mbar(
        X[pooled], solved, u_kn, counts, bins=EDGES.size - 1,
        range_bounds=(EDGES[0], EDGES[-1]), periodic=False, kbt=1.0,
    )
    return _Profile(
        solved.supports_estimate and not np.any(np.isnan(pmf.free_energy)),
        pmf.free_energy,
        _barrier(pmf.free_energy),
        float(np.max(pmf.uncertainty)),
    )


def _exact_profile() -> np.ndarray:
    log_density = logsumexp(-ENERGY, axis=1)
    index = np.searchsorted(EDGES, X, side="right") - 1
    profile = np.array([-logsumexp(log_density[index == row]) for row in range(EDGES.size - 1)])
    return profile - np.min(profile)


def test_reference_shares_match_across_windows_only_in_equilibrium():
    shares = _exact_shares()
    # The bias still varies inside a bin. The remaining spread between windows
    # that reach a bin has to stay well below the tolerance used here.
    density = np.exp(logsumexp(-ENERGY, axis=1)[None, :] - BIAS)
    index = np.searchsorted(EDGES, X, side="right") - 1
    weight = np.stack([np.sum(density[:, index == row], axis=1) for row in range(EDGES.size - 1)])
    reached = (weight / np.sum(density, axis=1)).T > 0.02
    spread = np.nanmax(np.where(reached, shares, np.nan), axis=0) - np.nanmin(
        np.where(reached, shares, np.nan), axis=0
    )
    assert np.max(spread) < 0.05
    assert np.min(shares[reached]) < 0.25 and np.max(shares[reached]) > 0.75

    x, h = _independent(0, 20_000)
    result = diagnose_hidden_state_mixing(_runs(x, h), **CRITERIA)
    links = [item for item in result.comparisons if item.kind == "window" and item.state == 1]
    assert {name for item in links for name in (item.label, item.reference_label)} == set(range(6))
    for item in links:
        column = int(np.searchsorted(EDGES, np.mean(item.coordinate_bin))) - 1
        error = 0.5 * (item.upper - item.lower)
        assert abs(item.value - shares[item.label, column]) < 1.5 * error
        assert abs(item.reference - shares[item.reference_label, column]) < 1.5 * error


def test_mixed_runs_pass_for_independent_and_correlated_draws():
    exact = _exact_profile()
    outcomes = {"independent": [], "correlated": []}
    widths = {"independent": [], "correlated": []}
    errors = {"independent": [], "correlated": []}
    covered = {"independent": [], "correlated": []}
    chains = _correlated()
    for seed in SEEDS:
        samples = {
            "independent": _independent(seed, 6_000),
            "correlated": (chains[0][seed], chains[1][seed]),
        }
        for name, (x, h) in samples.items():
            result = diagnose_hidden_state_mixing(_runs(x, h), **CRITERIA)
            outcomes[name].append(result.verdict)
            between_starts = [c for c in result.comparisons if c.kind == "start"]
            widths[name].append(np.mean([c.upper - c.lower for c in between_starts]))
            # Both starts sample the same windows, so the true difference is zero.
            covered[name] += [c.lower <= 0.0 <= c.upper for c in between_starts if c.state == 1]
            profile = _profile(x[:, :, ::12])
            assert profile.supported
            errors[name].append(np.max(np.abs(profile.free_energy - exact)))
    for name, verdicts in outcomes.items():
        assert verdicts.count("pass") >= len(SEEDS) - 1, (name, verdicts)
        assert np.median(errors[name]) < 0.25
        # Nominal coverage is 0.95 over 200 intervals.
        assert len(covered[name]) == 10 * len(SEEDS) and np.mean(covered[name]) > 0.91
    # The same number of correlated frames gives a wider interval for every seed.
    assert np.all(np.array(widths["correlated"]) > np.array(widths["independent"]))


def test_trapped_windows_conflict_although_mbar_converges_and_both_starts_agree():
    exact = _exact_profile()
    chains = _trapped()
    for seed in SEEDS:
        x, h = chains[0][seed], chains[1][seed]
        pooled = _profile(x[:, :, ::5])
        assert pooled.supported
        assert np.max(np.abs(pooled.free_energy - exact)) > 0.5
        assert abs(pooled.barrier - _barrier(exact)) > 4.0 * pooled.barrier_error

        alone = [_profile(x[start : start + 1, :, ::10]) for start in range(2)]
        assert all(part.supported for part in alone)
        result = diagnose_hidden_state_mixing(
            _runs(x, h),
            start_estimates={
                f"start {start}": (part.barrier, part.barrier_error)
                for start, part in enumerate(alone)
            },
            estimate_tolerance=1.0,
            **CRITERIA,
        )
        assert result.verdict == "conflict" and not result.passed
        assert result.checks["windows"] == "conflict"
        # Repeating the same setup from a second start hides the error.
        assert result.checks["starts"] != "conflict"
        assert result.checks["estimates"] == "pass"
        assert result.checks["passages"] == "insufficient"
        assert all(run.effective_samples == 1.0 for run in result.runs)
        assert not any(run.forward_passages or run.reverse_passages for run in result.runs)
        assert np.all(result.start_effective_samples == 0.0)


def test_opposite_trapped_starts_conflict_at_matched_coordinate():
    x, h = _chains((3,), 1_000, OPPOSITE_STARTS, hop=0.0)
    result = diagnose_hidden_state_mixing(_runs(x[0], h[0]), **CRITERIA)
    assert result.verdict == result.checks["starts"] == "conflict"
    worst = [c for c in result.comparisons if c.kind == "start" and c.state == 1]
    assert len(worst) == EDGES.size - 1 and {c.status for c in worst} == {"conflict"}
    assert all({c.value, c.reference} == {0.0, 1.0} for c in worst)
    assert any(reason.startswith("starts: ") for reason in result.reasons)


def test_one_start_is_missing_evidence_even_if_it_mixed():
    x, h = _correlated()
    result = diagnose_hidden_state_mixing(_runs(x[0, :1], h[0, :1]), **CRITERIA)
    assert result.verdict == "insufficient"
    assert result.checks["starts"] == result.checks["coverage"] == "insufficient"
    assert result.checks["windows"] == result.checks["passages"] == "pass"
    assert "one start" in " ".join(result.reasons)


@pytest.mark.parametrize("frames", [20, 200])
def test_short_mixed_runs_are_insufficient_rather_than_conflicting(frames):
    x, h = _correlated()
    for seed in SEEDS:
        runs = _runs(x[seed, :, :, :frames], h[seed, :, :, :frames])
        assert diagnose_hidden_state_mixing(runs, **CRITERIA).verdict == "insufficient"


def test_many_short_runs_can_pass_on_pooled_evidence():
    shares = {(start, window): np.full(150, 0.5) for start in range(16) for window in range(4)}
    result = diagnose_hidden_state_mixing(
        _coin_runs(shares, seed=19),
        **{**ONE_BIN, "population_tolerance": 0.3, "min_effective_samples": 160.0},
    )
    # No run has 160 frames, so only starts and windows can be compared.
    assert result.checks["runs"] == "not_applicable" and result.passed
    # One record covers every pair, so the report does not grow with the runs.
    assert [item.kind for item in result.comparisons] == ["start", "window", "drift"]


def test_changing_shares_within_every_run_are_reported_as_drift():
    rng = np.random.default_rng(8)
    x, _ = _independent(8, 6_000)
    share = np.where(np.arange(6_000) < 3_000, 0.75, 0.25)
    runs = [
        replace(run, state=(rng.random(6_000) < share).astype(np.int64))
        for run in _runs(x, np.zeros_like(x))
    ]
    result = diagnose_hidden_state_mixing(runs, **CRITERIA)
    assert result.verdict == result.checks["drift"] == "conflict"
    # Every run changes in the same way, so no other check finds a contradiction.
    # The change makes whole runs look correlated, which leaves too few samples.
    assert [name for name, status in result.checks.items() if status == "conflict"] == ["drift"]
    assert result.checks["passages"] == "pass"
    assert all(run.effective_samples < 60 for run in result.runs)


def test_estimates_of_the_starts_can_conflict_lack_precision_or_be_left_out():
    x, h = _independent(5, 6_000)
    runs = _runs(x, h)
    assert diagnose_hidden_state_mixing(runs, **CRITERIA).checks["estimates"] == "not_applicable"
    for second, error, expected in (
        (1.2, 0.1, "pass"), (4.0, 0.1, "conflict"), (1.2, 2.0, "insufficient"),
    ):
        result = diagnose_hidden_state_mixing(
            runs,
            start_estimates={"start 0": (1.0, 0.1), "start 1": (second, error)},
            estimate_tolerance=0.6,
            **CRITERIA,
        )
        assert result.checks["estimates"] == expected
        assert result.verdict == expected
        entry = next(c for c in result.comparisons if c.kind == "estimate")
        assert {entry.label, entry.reference_label} == {"start 0", "start 1"}
        assert entry.coordinate_bin is None


ONE_BIN = {**CRITERIA, "coordinate_edges": [0.0, 1.0], "min_dwell_samples": 1}


def _two_runs(coordinate, state, other_state=None, **kwargs):
    other = coordinate[::-1].copy()
    return [
        HiddenStateRun("a", "free", coordinate, state, **kwargs),
        HiddenStateRun("b", "free", other, state if other_state is None else other_state, **kwargs),
    ]


def _coin_runs(shares, *, seed=0, coordinate=None):
    """Build runs of independent frames from ``{(start, window): share per frame}``."""

    rng = np.random.default_rng(seed)
    runs = []
    for (start, window), share in shares.items():
        share = np.asarray(share, dtype=np.float64)
        x = rng.random(share.size) if coordinate is None else coordinate(rng, window, share.size)
        runs.append(HiddenStateRun(start, window, x, (rng.random(share.size) < share).astype(int)))
    return runs


def test_visits_count_core_frames_only_and_both_directions_are_needed():
    state = np.array([0] * 6 + [-1, 1, -1] + [0] * 6 + [-1, -1] + [1] * 3 + [-1] + [1] * 3)

    def passages(dwell, state=state):
        coordinate = np.linspace(0.0, 1.0, state.size)
        result = diagnose_hidden_state_mixing(
            _two_runs(coordinate, state), **{**ONE_BIN, "min_dwell_samples": dwell}
        )
        assert result.checks["passages"] == "insufficient"
        return result.runs[0].forward_passages, result.runs[0].reverse_passages

    assert passages(1) == (2, 1)
    # The last visit spans seven frames, and six of them lie in the core.
    assert passages(6) == (1, 0)
    assert passages(7) == (0, 0)
    # Each visit spans four frames and holds two in the core.
    gaps = np.tile([0, -1, -1, 0, 1, -1, -1, 1], 5)
    assert passages(2, gaps) == (5, 4)
    assert passages(3, gaps) == (0, 0)


def test_opposite_drifts_cannot_cancel():
    n = 4_000
    flat, falling = np.full(2 * n, 0.5), np.repeat([0.85, 0.15], n)
    # The two drifting runs cancel in every pooled half and look too correlated
    # as a whole to contradict anything.
    runs = _coin_runs(
        {(0, 0): falling, (0, 1): flat, (1, 0): flat, (1, 1): falling[::-1]}, seed=3
    )
    result = diagnose_hidden_state_mixing(runs, **ONE_BIN)
    assert result.verdict == result.checks["drift"] == "conflict"
    assert {c.kind for c in result.comparisons if c.status == "conflict"} >= {"run_drift"}
    assert [c.status for c in result.comparisons if c.kind == "drift"] == ["agree"]

    # A repeating pattern and its complement, in one window.
    pattern = np.tile([0] * 8 + [1] * 4, 400)
    x = np.random.default_rng(4).random(2 * pattern.size)
    runs = _two_runs(
        x, np.concatenate([pattern, 1 - pattern]), np.concatenate([1 - pattern, pattern])
    )
    result = diagnose_hidden_state_mixing(runs, **ONE_BIN)
    assert result.verdict == result.checks["drift"] == "conflict"


def test_opposite_drifts_in_short_runs_are_found_in_their_group():
    # Each run is too short to test alone. One start rises and the other falls.
    rising = np.repeat([0.2, 0.8], 90)
    shares = {
        (start, window): rising if start else rising[::-1]
        for start in range(2)
        for window in range(20)
    }
    result = diagnose_hidden_state_mixing(_coin_runs(shares, seed=5), **ONE_BIN)
    assert result.checks["runs"] == "not_applicable"
    assert result.verdict == result.checks["drift"] == "conflict"
    assert {c.kind for c in result.comparisons if c.status == "conflict"} == {"start_drift"}


def test_frames_between_the_cores_are_no_evidence_for_either_state():
    # The cores are visited only outside the bin, which holds frames between them.
    state = np.tile([0] * 4 + [-1] * 4 + [1] * 4 + [-1] * 4, 500)
    rng = np.random.default_rng(6)
    runs = [
        HiddenStateRun(start, "w", np.where(state < 0, 0.5, 2.0) + 0.1 * rng.random(state.size),
                       state)
        for start in ("a", "b")
    ]
    result = diagnose_hidden_state_mixing(runs, **{**ONE_BIN, "min_dwell_samples": 4})
    assert result.checks["passages"] == "pass"
    assert result.verdict == result.checks["coverage"] == result.checks["starts"] == "insufficient"
    assert result.checks["drift"] == "insufficient"
    assert np.all(result.start_effective_samples == 0.0)


def test_unequal_time_between_the_cores_is_a_conflict():
    rng = np.random.default_rng(7)
    runs = []
    for start, between in (("a", 0.1), ("b", 0.6)):
        state = np.where(rng.random(6_000) < between, -1, rng.integers(0, 2, 6_000))
        runs.append(HiddenStateRun(start, "w", rng.random(6_000), state))
    result = diagnose_hidden_state_mixing(runs, **ONE_BIN)
    assert result.verdict == result.checks["starts"] == "conflict"
    assert {c.state for c in result.comparisons if c.status == "conflict"} == {-1}
    assert "between the cores" in result.reasons[0]


def test_runs_that_never_change_state_support_no_pass():
    # The share of the second window is small, so nothing contradicts the first.
    rng = np.random.default_rng(8)
    pattern = np.tile([0] * 60 + [1] * 4, 200)
    runs = [
        HiddenStateRun(start, window, rng.random(pattern.size), state)
        for start in ("a", "b")
        for window, state in (("stuck", np.zeros_like(pattern)), ("mixed", pattern))
    ]
    result = diagnose_hidden_state_mixing(runs, **{**ONE_BIN, "min_dwell_samples": 4})
    assert result.verdict == result.checks["windows"] == "insufficient"
    assert np.all(result.window_effective_samples[0] == 0.0)
    assert np.all(result.window_effective_samples[1] > 100.0)
    # Many stuck windows from one start do not add up to evidence either.
    stuck = [
        HiddenStateRun(start, window, rng.random(500), np.zeros(500, dtype=int))
        for start in ("a", "b")
        for window in range(150)
    ]
    result = diagnose_hidden_state_mixing(stuck, **ONE_BIN)
    assert result.verdict == "insufficient" and np.all(result.start_effective_samples == 0.0)


def test_changes_outside_the_range_support_no_pass_inside_it():
    # The state changes only while the coordinate is outside the reported range.
    state = np.tile([0] * 4 + [1] * 4, 1_000)
    runs = [
        HiddenStateRun(start, "w", np.where(state == 0, 0.5, 1.5) + offset, state)
        for start, offset in (("a", 0.0), ("b", 0.1))
    ]
    criteria = {**ONE_BIN, "min_dwell_samples": 4}
    result = diagnose_hidden_state_mixing(runs, **criteria)
    assert result.verdict == result.checks["coverage"] == result.checks["drift"] == "insufficient"
    assert np.all(result.start_effective_samples == 0.0)
    # The full trajectory still counts for passages and correlation times.
    assert result.checks["passages"] == "pass"
    assert result.runs[0].forward_passages == 1_000 and result.runs[0].effective_samples > 1_000

    # Changes inside the range in one half only support neither half comparison.
    first = np.tile([0] * 4 + [1] * 4, 500)
    late = [
        HiddenStateRun(
            run.start, "w",
            np.concatenate([np.full(first.size, 0.5), run.coordinate[first.size :]])
            + 1e-3 * index, state,
        )
        for index, run in enumerate(runs)
    ]
    result = diagnose_hidden_state_mixing(late, **criteria)
    assert result.checks["drift"] != "pass" and not result.passed

    # A single change inside the range is one observation, not thousands.
    x = np.where(state == 0, 0.5, 1.5)
    x[np.flatnonzero(state == 1)[2_000]] = 0.5
    single = [replace(run, coordinate=x + 0.1 * index) for index, run in enumerate(runs)]
    result = diagnose_hidden_state_mixing(single, **criteria)
    assert result.verdict == "insufficient" and np.max(result.start_effective_samples) == 2.0


def _five_windows(levels, frames, seed):
    shares = {
        (start, window): np.full(size, level)
        for start in "ab"
        for window, (level, size) in enumerate(zip(levels, frames, strict=True))
    }
    return _coin_runs(shares, seed=seed)


def test_uncertain_outliers_cannot_hide_a_precise_conflict():
    runs = _five_windows(
        (0.40, 0.41, 0.50, 0.59, 0.60), (400, 100_000, 100_000, 100_000, 400), seed=15
    )
    result = diagnose_hidden_state_mixing(runs, **ONE_BIN)
    assert result.verdict == result.checks["windows"] == "conflict"
    pairs = {
        frozenset((c.label, c.reference_label))
        for c in result.comparisons
        if c.kind == "window" and c.status == "conflict"
    }
    assert frozenset((1, 3)) in pairs

    # The same holds for the estimates of the starts.
    levels = {start: (value, error) for start, value, error in (
        (0, -0.1, 0.5), (1, 0.0, 0.001), (2, 0.5, 0.001), (3, 1.0, 0.001), (4, 1.1, 0.5),
    )}
    runs = _coin_runs({(start, 0): np.full(6_000, 0.5) for start in levels}, seed=16)
    result = diagnose_hidden_state_mixing(
        runs, **ONE_BIN, start_estimates=levels, estimate_tolerance=0.6
    )
    assert result.verdict == result.checks["estimates"] == "conflict"
    found = [c for c in result.comparisons if c.kind == "estimate" and c.status == "conflict"]
    assert [{c.label, c.reference_label} for c in found] == [{1, 3}]


def _wilson_bars(share, size, z):
    """Return the error bars from the roots of ``(p - share)^2 = z^2 p (1 - p) / size``."""

    ratio = z * z / size
    a, b, c = 1.0 + ratio, 2.0 * share + ratio, share * share
    root = sqrt(max(b * b - 4.0 * a * c, 0.0))
    return share - (b - root) / (2.0 * a), (b + root) / (2.0 * a) - share


def _all_pairs(value, bars):
    """Return the lower limit of every ordered pair, one pair at a time."""

    return {
        (one, two): value[one] - value[two] - hypot(bars[one][0], bars[two][1])
        for one in bars
        for two in bars
        if one != two
    }


def test_the_reported_pair_is_the_strongest_of_all_pairs():
    # The most precise pair is not the strongest one in either case.
    share = np.array([0.36, 0.50, 0.59, 0.677])
    size = np.array([300.0, 100_000.0, 100_000.0, 260.0])
    limits = _all_pairs(share, {row: _wilson_bars(share[row], size[row], 3.5) for row in range(4)})
    assert limits[2, 0] < 0.15 < limits[3, 0] == max(limits.values())
    tests = _compare_groups("window", size[:, None, None], share[:, None, None], 100.0, 3.5, 0.15)
    assert (tests[0].rows[0], tests[0].others[0]) == (3, 0)
    value, bar = np.array([[0.0], [0.22], [0.31]]), np.array([[0.1], [0.0], [0.1]])
    assert [int(row[0]) for row in _strongest_pairs(value, bar, bar, 0.15)] == [2, 0]

    rng = np.random.default_rng(19)
    conflicts = quiet = by_single_limits = 0
    for case in range(150):
        shape = (4 if case % 2 else int(rng.integers(2, 8)), 2, 4)
        # Precise and uncertain groups together, with differences near the tolerance.
        size = np.where(rng.random(shape) < 0.5, 1e5, rng.uniform(60.0, 500.0, shape))
        share = np.where(size == 1e5, rng.normal(0.5, 0.05, shape), rng.normal(0.5, 0.12, shape))
        if case % 2:
            # Variations of the four groups above.
            size = np.array([300.0, 1e5, 1e5, 260.0])[:, None, None] * rng.uniform(0.8, 1.2, shape)
            share = np.array([0.36, 0.50, 0.59, 0.677])[:, None, None] + rng.normal(0, 0.01, shape)
        share = np.clip(share, 0.0, 1.0)
        share[rng.random(shape) < 0.03] = 0.0
        tests = _compare_groups("window", size, share, 100.0, 3.5, 0.15)
        found = {}
        if tests:
            pair = tests[0]
            lower = pair.limits(3.5)[0]
            found = {
                (int(state), int(column)): (int(one), int(two), float(limit))
                for one, two, state, column, limit in zip(
                    pair.rows, pair.others, pair.states, pair.bins, lower, strict=True
                )
            }
        for cell in np.ndindex(2, 4):
            values, sizes = share[:, *cell], size[:, *cell]
            bars = {
                row: _wilson_bars(values[row], sizes[row], 3.5)
                for row in np.flatnonzero(sizes >= 100.0).tolist()
            }
            limits = _all_pairs(values, bars)
            assert (cell in found) == bool(limits)
            if not limits:
                continue
            one, two, limit = found[cell]
            assert limit == pytest.approx(limits[one, two], abs=1e-12)
            if max(limits.values()) <= 0.15:
                assert limit <= 0.15
                quiet += 1
                continue
            assert limit == pytest.approx(max(limits.values()), abs=1e-12)
            conflicts += 1
            top = max(bars, key=lambda row: values[row] - bars[row][0])
            bottom = min(bars, key=lambda row: values[row] + bars[row][1])
            by_single_limits += limits.get((top, bottom), -1.0) <= 0.15
    # The cases include pairs that the separate limits of each group would miss.
    assert conflicts > 100 and quiet > 100 and by_single_limits > 50


def test_the_strongest_pair_decides_even_if_it_is_not_the_most_precise():
    # All windows agree in the left bin, which links them. They differ in the right one.
    rng = np.random.default_rng(20)
    runs = []
    for start in "ab":
        for window, (ones, frames) in enumerate(
            ((54, 150), (25_000, 50_000), (29_500, 50_000), (88, 130))
        ):
            left = np.arange(60_000) % 2
            right = np.arange(frames) < ones
            x = np.concatenate([rng.random(left.size), 1.0 + rng.random(frames)])
            mixed = rng.permutation(x.size)
            state = np.concatenate([left, right]).astype(np.int64)[mixed]
            runs.append(HiddenStateRun(start, window, x[mixed], state))
    criteria = {**ONE_BIN, "coordinate_edges": [0.0, 1.0, 2.0]}
    result = diagnose_hidden_state_mixing(runs, **criteria)
    assert result.verdict == result.checks["windows"] == "conflict"
    (found,) = [c for c in result.comparisons if c.status == "conflict"]
    assert (found.kind, found.label, found.reference_label) == ("window", 3, 0)
    assert found.coordinate_bin == (1.0, 2.0)

    runs = _coin_runs({(start, 0): np.full(6_000, 0.5) for start in range(3)}, seed=21)
    result = diagnose_hidden_state_mixing(
        runs,
        **ONE_BIN,
        start_estimates={0: (0.0, 0.033), 1: (0.22, 0.0), 2: (0.31, 0.033)},
        estimate_tolerance=0.15,
    )
    assert result.verdict == result.checks["estimates"] == "conflict"
    (found,) = [c for c in result.comparisons if c.status == "conflict"]
    assert (found.label, found.reference_label) == (2, 0)


def test_a_chain_of_small_steps_does_not_link_windows_that_differ():
    # The ends differ by 0.18. The error bars are too wide to call it a conflict.
    runs = _five_windows((0.41, 0.50, 0.59), (1_200, 1_200, 1_200), seed=17)
    result = diagnose_hidden_state_mixing(runs, **ONE_BIN)
    assert result.verdict == result.checks["windows"] == "insufficient"


def _links(size, share, floor, z, tolerance):
    """Return whether the planned links agree for shares of shape ``(W, 1, B)``."""

    member, linked = _plan_window_links(size[:, 0], floor)
    ((_, (lower, _)),) = _range_tests("window", size, share, member[:, None], z)
    return bool(np.all(linked)) and bool(np.all(lower >= -tolerance))


def test_searching_many_bins_does_not_create_a_link():
    # Two windows differ by exactly the tolerance in every bin. Any link is false.
    rng = np.random.default_rng(18)
    n_bins, size = 20, 4_000
    false_links = 0
    for _ in range(400):
        share = np.stack([
            rng.binomial(size, level, n_bins) / size for level in (0.425, 0.575)
        ])[:, None, :]
        false_links += _links(np.full(share.shape, float(size)), share, 100.0, 1.96, 0.15)
    assert false_links <= 0.05 * 400


def test_links_use_the_bin_with_the_most_evidence_and_connect_every_window():
    evidence = np.array([[900.0, 300.0, 0.0], [500.0, 800.0, 90.0], [0.0, 400.0, 700.0]])
    member, linked = _plan_window_links(evidence, 100.0)
    # The first two windows share two bins. The left one has more evidence.
    assert member.tolist() == [[True, False, False], [True, True, False], [False, True, False]]
    assert linked.tolist() == [True, True, True]
    assert _plan_window_links(evidence, 450.0)[1].tolist() == [True, True, False]


def test_two_starts_must_cover_the_whole_reported_range():
    half = np.full(6_000, 0.5)

    def one_side(rng, window, size):
        return 0.5 * rng.random(size) + (0.5 if window == "right" else 0.0)

    def run(pairs, **options):
        runs = _coin_runs(dict.fromkeys(pairs, half), seed=9, coordinate=one_side)
        return diagnose_hidden_state_mixing(
            runs, **{**ONE_BIN, "coordinate_edges": [0.0, 0.5, 1.0], **options}
        )

    result = run([("a", "left"), ("b", "left"), ("c", "right"), ("d", "right")])
    assert result.verdict == result.checks["coverage"] == result.checks["windows"] == "insufficient"
    assert result.checks["starts"] == "pass"
    assert "0 of 4 starts" in " ".join(result.reasons)
    # The same runs in one window have no missing link, only different starts.
    runs = _coin_runs(
        {("a", "left"): half, ("b", "left"): half, ("c", "right"): half, ("d", "right"): half},
        seed=9,
        coordinate=one_side,
    )
    result = diagnose_hidden_state_mixing(
        [replace(item, window="free") for item in runs],
        **{**ONE_BIN, "coordinate_edges": [0.0, 0.5, 1.0]},
    )
    assert result.verdict == result.checks["coverage"] == "insufficient"
    assert [name for name, status in result.checks.items() if status == "insufficient"] == [
        "coverage"
    ]
    # Two starts over the range are not enough if no bin links the windows.
    result = run([(start, side) for start in "ab" for side in ("left", "right")])
    assert result.checks["coverage"] == "pass"
    assert result.verdict == result.checks["windows"] == "insufficient"
    assert "'right' to 'left'" in " ".join(result.reasons)


def test_an_unresolved_overlap_does_not_link_windows():
    # Two groups of windows meet in the middle bin with about 200 samples each.
    def place(rng, window, size):
        side = 2.0 if window >= 2 else 0.0
        return np.where(np.arange(size) % 40 == 0, 1.0, side) + rng.random(size)

    shares = {}
    for start in "ab":
        for window in range(4):
            share = np.full(4_000, 0.5)
            share[::40] = 0.43 if window < 2 else 0.57
            shares[start, window] = share
    criteria = {**ONE_BIN, "coordinate_edges": [0.0, 1.0, 2.0, 3.0]}
    result = diagnose_hidden_state_mixing(_coin_runs(shares, seed=10, coordinate=place), **criteria)
    assert np.all(result.window_effective_samples[:, 1] >= 100.0)
    assert result.checks["windows"] == "insufficient"
    links = {
        frozenset((c.label, c.reference_label)): c.status
        for c in result.comparisons
        if c.kind == "window"
    }
    assert links[frozenset((0, 1))] == links[frozenset((2, 3))] == "agree"
    assert sorted(links.values()) == ["agree", "agree", "unresolved"]


def test_the_range_over_all_starts_must_fit_the_tolerance():
    def run(*levels):
        shares = {(row, 0): np.full(40_000, level) for row, level in enumerate(levels)}
        return diagnose_hidden_state_mixing(_coin_runs(shares, seed=11), **ONE_BIN)

    # Each start lies within 0.135 of the mean of the others.
    result = run(0.41, 0.50, 0.59)
    assert result.verdict == result.checks["starts"] != "pass"
    # Two clusters of starts differ, although each one is close to the mean.
    result = run(*[0.41] * 5, *[0.59] * 5)
    assert result.verdict == result.checks["starts"] != "pass"
    assert run(0.45, 0.50, 0.55).passed


def test_effective_samples_match_a_known_chain_and_convert_to_time():
    # A symmetric two-state chain that hops with probability q has the
    # statistical inefficiency (1 - q) / q.
    rng = np.random.default_rng(21)
    q, n_frames = 0.1, 200_000
    state = np.cumsum(rng.random((2, n_frames)) < q, axis=1) % 2
    coordinate = rng.normal(size=n_frames)
    runs = _two_runs(coordinate, state[0], state[1], sample_interval=0.5)
    criteria = {**CRITERIA, "coordinate_edges": [-4.0, 0.0, 4.0]}
    result = diagnose_hidden_state_mixing(runs, **criteria)
    for run in result.runs:
        assert run.effective_samples == pytest.approx(n_frames * q / (1.0 - q), rel=0.08)
        assert run.independent_sample_time == pytest.approx(0.5 * (1.0 - q) / q, rel=0.08)
        assert run.duration == 0.5 * (n_frames - 1)
    assert np.all(result.start_effective_samples <= 0.5 * n_frames * 1.02)
    untimed = diagnose_hidden_state_mixing(
        [replace(run, sample_interval=None) for run in runs], **criteria
    )
    assert untimed.runs[0].duration is untimed.runs[0].independent_sample_time is None
    assert untimed.comparisons == result.comparisons


def test_verdict_does_not_depend_on_order_labels_or_the_origin_of_a_torsion():
    x, h = _independent(6, 6_000)
    runs = _runs(x, h)
    base = diagnose_hidden_state_mixing(runs, **CRITERIA)
    before = [run.coordinate.copy() for run in runs]
    turned = diagnose_hidden_state_mixing(runs[::-1], **CRITERIA)
    assert (turned.verdict, turned.checks) == (base.verdict, base.checks)
    swapped = [replace(run, state=np.where(run.state < 0, -1, 1 - run.state)) for run in runs]
    mirrored = diagnose_hidden_state_mixing(swapped, **CRITERIA)
    assert (mirrored.verdict, mirrored.checks) == (base.verdict, base.checks)
    shifted = [replace(run, coordinate=run.coordinate + 8.0) for run in runs]
    periodic = diagnose_hidden_state_mixing(shifted, coordinate_period=4.0, **CRITERIA)
    assert periodic.checks == base.checks
    for run, coordinate in zip(runs, before, strict=True):
        np.testing.assert_array_equal(run.coordinate, coordinate)
        assert run.coordinate.flags.writeable
    assert not base.start_effective_samples.flags.writeable


def test_invalid_input_is_refused():
    x = np.linspace(0.0, 1.0, 8)
    s = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    runs = _two_runs(x, s, sample_interval=0.5)

    def refuse(match, changed=runs, **options):
        with pytest.raises(ValueError, match=match):
            diagnose_hidden_state_mixing(changed, **{**ONE_BIN, **options})

    def first(**changes):
        return [replace(runs[0], **changes), runs[1]]

    refuse("must not be empty", [])
    refuse("must appear once", [runs[0], runs[0]])
    refuse("identical data", [runs[0], replace(runs[0], start="copy")])
    for bad in (float("nan"), 1.0, True, None, "", "  ", ("a", 1), ["a"], np.float64(2.0)):
        refuse("start must be an integer or a non-empty string", first(start=bad))
        refuse("window must be an integer or a non-empty string", first(window=bad))
    refuse("must be finite", first(coordinate=np.full(8, np.nan)))
    refuse("non-empty 1D", first(coordinate=np.zeros((8, 1))))
    refuse("non-empty 1D", first(coordinate=np.zeros(0), state=np.zeros(0, dtype=int)))
    refuse("shape of its coordinate", first(state=s[:4]))
    refuse("only -1, 0 and 1", first(state=s + 1))
    refuse("must contain integers", first(state=s == 1))
    refuse("sample_interval", first(sample_interval=0.0))
    refuse("every run or for none", first(sample_interval=None))
    refuse("share one sample_interval", first(sample_interval=0.25))
    refuse("increase strictly", coordinate_edges=[0.0, 0.0])
    refuse("at least two edges", coordinate_edges=[0.0])
    refuse("more than coordinate_period", coordinate_period=0.5)
    refuse("population_tolerance", population_tolerance=1.0)
    refuse("min_effective_samples", min_effective_samples=0.0)
    refuse("min_passages", min_passages=0)
    refuse("min_dwell_samples", min_dwell_samples=2.0)
    for bad in (1.0, 0.5, float("nan")):
        refuse("confidence", confidence=bad)
    refuse("given together", start_estimates={"a": (0.0, 1.0), "b": (0.0, 1.0)})
    refuse("one estimate for each", start_estimates={"a": (0.0, 1.0)}, estimate_tolerance=1.0)
    for bad in ((np.nan, 1.0), (0.0, np.inf)):
        refuse("finite value and error", start_estimates={"a": bad, "b": (0.0, 1.0)},
               estimate_tolerance=1.0)


def test_confidence_next_to_one_keeps_a_finite_and_growing_interval():
    runs = _coin_runs({("a", 0): np.full(9_000, 0.5), ("b", 0): np.full(9_000, 0.5)}, seed=12)
    widths = []
    for confidence in (0.95, 1.0 - 1e-9, float(np.nextafter(1.0, 0.0))):
        result = diagnose_hidden_state_mixing(runs, **ONE_BIN, confidence=confidence)
        entry = next(c for c in result.comparisons if c.kind == "start")
        widths.append(entry.upper - entry.lower)
    assert np.all(np.isfinite(widths)) and widths[0] < widths[1] < widths[2] < 1.0


class _Untouchable:
    """An array that declares its shape and refuses to be read."""

    def __init__(self, *shape):
        self.shape = shape

    def __array__(self, *_args, **_kwargs):
        pytest.fail("data was read before the forecast")


def test_memory_is_forecast_before_any_data_is_read(monkeypatch):
    requests = []

    def deny(*, additional_bytes):
        requests.append(additional_bytes)
        raise MemoryError("denied")

    monkeypatch.setattr(_admission, "admit", deny)

    def request(n_starts, n_windows, n_frames, n_bins):
        runs = [
            HiddenStateRun(start, window, _Untouchable(n_frames), _Untouchable(n_frames))
            for start in range(n_starts)
            for window in range(n_windows)
        ]
        with pytest.raises(MemoryError, match="denied"):
            diagnose_hidden_state_mixing(
                runs,
                start_estimates=_Untouchable(n_starts),
                estimate_tolerance=1.0,
                **{**CRITERIA, "coordinate_edges": _Untouchable(n_bins + 1)},
            )
        return requests.pop()

    base = request(2, 3, 1_000, 10)
    assert request(2, 3, 100_000, 10) > base + 96 * 99_000
    assert request(2, 3, 1_000, 1_000) > base + 1_024 * 6 * 990
    assert request(20, 30, 1_000, 10) > base + 4_096 * 594
    # A wrong length is found from the declared shapes alone.
    bad = [HiddenStateRun("a", 0, _Untouchable(9), _Untouchable(8))]
    with pytest.raises(ValueError, match="shape of its coordinate"):
        diagnose_hidden_state_mixing(bad, **CRITERIA)
    assert not requests


@pytest.mark.parametrize(
    ("n_starts", "n_windows", "n_frames", "n_bins", "floor", "records"),
    [(2, 2, 60_000, 4, 100.0, 40), (20, 2, 1_500, 50, 1.0, 1_000), (200, 1, 40, 60, 0.5, 200)],
    ids=["long", "many-conflicts", "many-short"],
)
def test_forecast_covers_the_measured_peak(
    monkeypatch, n_starts, n_windows, n_frames, n_bins, floor, records
):
    rng = np.random.default_rng(13)
    runs = []
    for start in range(n_starts):
        # Alternating starts disagree, which records as many conflicts as possible.
        rare = rng.random((n_windows, n_frames)) < 0.05
        between = rng.random((n_windows, n_frames)) < 0.1 * (1 + 3 * (start % 2))
        state = np.where(between, -1, np.where(rare, 1 - start % 2, start % 2))
        runs += [
            HiddenStateRun(start, window, rng.random(n_frames), state[window])
            for window in range(n_windows)
        ]
    requests = []
    monkeypatch.setattr(
        _admission, "admit", lambda *, additional_bytes: requests.append(additional_bytes)
    )
    criteria = {
        **CRITERIA,
        "coordinate_edges": np.linspace(0.0, 1.0, n_bins + 1),
        "min_effective_samples": floor,
        "population_tolerance": 1e-6,
    }
    diagnose_hidden_state_mixing(runs[:2], **criteria)
    requests.clear()
    tracemalloc.start()
    try:
        result = diagnose_hidden_state_mixing(runs, **criteria)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(requests) == 1 and len(result.comparisons) > records
    assert peak < requests[0] < 30 * peak
    assert result.start_effective_samples.shape == (n_starts, n_bins)
