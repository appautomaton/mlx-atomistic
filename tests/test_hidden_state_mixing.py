"""Hidden-state mixing checks against a two-dimensional model integrated on a grid.

The energy has two wells along the biased coordinate ``x`` and two along the
hidden coordinate ``h``. Every reference value is a sum over the grid. The
samples come from that same grid, so the reference has no discretization error.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache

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
from mlx_atomistic.enhanced_sampling import mixing as mixing_module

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
    """Return the share of state 1 in each window and bin, shape ``(windows, bins)``."""

    log_density = -ENERGY[None] - BIAS[:, :, None]
    density = np.exp(log_density - np.max(log_density, axis=(1, 2), keepdims=True))
    inside = np.searchsorted(EDGES, X, side="right")[None, :] == np.arange(1, EDGES.size)[:, None]
    state_one = np.einsum("bx,wxh->wb", inside, density[:, :, STATE == 1])
    return state_one / np.einsum("bx,wxh->wb", inside, density)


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
    for item in result.comparisons:
        if item.kind != "run" or item.state != 1:
            continue
        window = item.label[1]
        column = int(np.searchsorted(EDGES, np.mean(item.coordinate_bin))) - 1
        error = 0.5 * (item.upper - item.lower)
        assert abs(item.value - shares[window, column]) < 2.5 * error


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
        assert result.checks["starts"] == result.checks["estimates"] == "pass"
        assert result.checks["passages"] == "insufficient"
        assert all(run.effective_samples == 1.0 for run in result.runs)
        assert not any(run.forward_passages or run.reverse_passages for run in result.runs)


def test_opposite_trapped_starts_conflict_at_matched_coordinate():
    x, h = _chains((3,), 1_000, OPPOSITE_STARTS, hop=0.0)
    result = diagnose_hidden_state_mixing(_runs(x[0], h[0]), **CRITERIA)
    assert result.verdict == result.checks["starts"] == "conflict"
    worst = [c for c in result.comparisons if c.kind == "start" and c.status == "conflict"]
    assert worst and all(abs(c.value - c.reference) > 0.8 for c in worst)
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


def test_windows_without_shared_bins_lack_evidence():
    x, h = _independent(4, 6_000)
    runs = [run for run in _runs(x, h) if run.window in (0, 1, 4, 5)]
    result = diagnose_hidden_state_mixing(
        [run for run in runs if run.window in (0, 5)], **CRITERIA
    )
    assert result.verdict == result.checks["coverage"] == "insufficient"
    assert "fewer than two starts" in " ".join(result.reasons)
    # Two bins hold enough samples each, but no window reaches both of them.
    result = diagnose_hidden_state_mixing(
        runs, **{**CRITERIA, "coordinate_edges": [EDGES[0], EDGES[5], EDGES[-1]]}
    )
    assert result.verdict == result.checks["coverage"] == "insufficient"
    assert result.checks["starts"] == result.checks["windows"] == "pass"
    assert result.reasons == ("coverage: shared bins do not link all windows.",)
    assert result.window_effective_samples.shape == (4, 2)


def test_many_short_runs_can_pass_on_pooled_evidence():
    x, h = _independent(9, 400, n_starts=16)
    criteria = {
        **CRITERIA,
        "coordinate_edges": [EDGES[0], EDGES[5], EDGES[-1]],
        "population_tolerance": 0.3,
        "min_effective_samples": 410.0,
    }
    result = diagnose_hidden_state_mixing(_runs(x, h), **criteria)
    # No run has 410 frames, so only starts and windows can be compared.
    assert result.checks["runs"] == "not_applicable" and result.passed
    assert {item.kind for item in result.comparisons} == {"start", "window", "drift"}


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
        assert result.verdict == result.checks["estimates"] == expected
        entry = next(c for c in result.comparisons if c.kind == "estimate")
        assert entry.label == ("start 0", "start 1") and entry.coordinate_bin is None


def _two_runs(coordinate, state, other_state=None, **kwargs):
    other = coordinate[::-1].copy()
    return [
        HiddenStateRun("a", "free", coordinate, state, **kwargs),
        HiddenStateRun("b", "free", other, state if other_state is None else other_state, **kwargs),
    ]


def test_sustained_passages_ignore_recrossings_and_one_direction_is_not_enough():
    state = np.array([0] * 6 + [-1, 1, -1] + [0] * 6 + [-1, -1] + [1] * 3 + [-1] + [1] * 3)
    coordinate = np.linspace(0.0, 1.0, state.size)
    criteria = {**CRITERIA, "coordinate_edges": [0.0, 1.0], "min_passages": 1}
    brief = diagnose_hidden_state_mixing(
        _two_runs(coordinate, state), **{**criteria, "min_dwell_samples": 1}
    )
    assert (brief.runs[0].forward_passages, brief.runs[0].reverse_passages) == (2, 1)
    lasting = diagnose_hidden_state_mixing(
        _two_runs(coordinate, state), **{**criteria, "min_dwell_samples": 5}
    )
    # The last visit spans seven frames although it leaves the core once.
    assert (lasting.runs[0].forward_passages, lasting.runs[0].reverse_passages) == (1, 0)
    assert lasting.checks["passages"] == "insufficient"
    assert lasting.checks["windows"] == "not_applicable"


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
    runs = _two_runs(x, s)
    criteria = {**CRITERIA, "coordinate_edges": [0.0, 1.0]}

    def refuse(match, changed=runs, **options):
        with pytest.raises(ValueError, match=match):
            diagnose_hidden_state_mixing(changed, **{**criteria, **options})

    refuse("must not be empty", [])
    refuse("must appear once", [runs[0], runs[0]])
    refuse("identical data", [runs[0], replace(runs[0], start="copy")])
    refuse("finite, non-empty", [replace(runs[0], coordinate=np.full(8, np.nan)), runs[1]])
    refuse("shape of its coordinate", [replace(runs[0], state=s[:4]), runs[1]])
    refuse("only -1, 0 and 1", [replace(runs[0], state=s + 1), runs[1]])
    refuse("must contain integers", [replace(runs[0], state=s == 1), runs[1]])
    refuse("sample_interval", [replace(runs[0], sample_interval=0.0), runs[1]])
    refuse("increase strictly", coordinate_edges=[0.0, 0.0])
    refuse("more than coordinate_period", coordinate_period=0.5)
    refuse("population_tolerance", population_tolerance=1.0)
    refuse("min_effective_samples", min_effective_samples=0.0)
    refuse("min_passages", min_passages=0)
    refuse("min_dwell_samples", min_dwell_samples=2.0)
    refuse("confidence", confidence=1.0)
    refuse("given together", start_estimates={"a": (0.0, 1.0), "b": (0.0, 1.0)})
    refuse("one estimate for each", start_estimates={"a": (0.0, 1.0)}, estimate_tolerance=1.0)


def test_memory_refusal_precedes_the_analysis(monkeypatch):
    requests = []

    def deny(*, additional_bytes):
        requests.append(additional_bytes)
        raise MemoryError("denied")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(mixing_module, "_geyer_ips_1d", lambda *_: pytest.fail("analysis ran"))
    with pytest.raises(MemoryError, match="denied"):
        diagnose_hidden_state_mixing(
            _two_runs(np.linspace(0.0, 1.0, 4_096), np.zeros(4_096, dtype=np.int64)),
            **{**CRITERIA, "coordinate_edges": [0.0, 1.0]},
        )
    assert len(requests) == 1 and requests[0] > 96 * 4_096
