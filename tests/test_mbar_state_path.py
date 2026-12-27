"""Free energy paths from one solved MBAR problem against explicit differences."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.enhanced_sampling import (
    assemble_abfe_cycle,
    solve_mbar,
    state_path_from_mbar,
)


def _problem(count: int = 5, *, unsampled: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return harmonic wells along a line, with a different depth for each one."""

    centers = 0.9 * np.arange(count)
    counts = np.arange(12, 12 + count)
    if unsampled is not None:
        counts[unsampled] = 0
    rng = np.random.default_rng(7)
    samples = np.concatenate(
        [rng.normal(center, 1.0, n) for center, n in zip(centers, counts, strict=True)]
    )
    return 0.5 * (samples - centers[:, None]) ** 2 + np.sin(centers)[:, None], counts


@pytest.fixture(scope="module")
def solved():
    return solve_mbar(
        *_problem(unsampled=2), statistical_inefficiencies=np.array([1.0, 4.0, 1.0, 2.0, 9.0])
    )


def _from_steps(solved, steps):
    """Return a result with three states, zero energies and this covariance of its two steps."""

    sums = np.tri(3, 2, -1)
    return replace(
        solved, free_energies=np.zeros(3), covariance=sums @ np.asarray(steps, float) @ sums.T
    )


@pytest.mark.parametrize(
    "path",
    [range(5), [4, 3, 2, 1, 0], (0, 2, 4), np.array([3, 1]), [0, 3, 1, 3, 0], [2, 2]],
    ids=["all", "reversed", "skipping", "backward", "round trip", "same"],
)
def test_path_equals_an_explicit_difference_matrix(solved, path):
    kbt = 2.5
    result = state_path_from_mbar(solved, path, kbt=kbt)
    difference = np.zeros((len(path) - 1, 5))
    for row, (before, after) in enumerate(zip(path[:-1], path[1:], strict=True)):
        difference[row, after] += 1.0
        difference[row, before] -= 1.0
    covariance = kbt**2 * difference @ solved.covariance @ difference.T
    np.testing.assert_allclose(
        result.step_energies, kbt * difference @ solved.free_energies, atol=1e-13
    )
    np.testing.assert_allclose(result.step_covariance, covariance, atol=1e-13)
    assert result.states == tuple(path)
    assert result.free_energy_difference == pytest.approx(np.sum(result.step_energies), abs=1e-13)
    assert result.standard_error**2 == pytest.approx(np.sum(covariance), abs=1e-12)
    assert not result.step_energies.flags.writeable
    assert not result.step_covariance.flags.writeable
    if path[0] == path[-1]:
        assert result.free_energy_difference == 0.0
        assert result.standard_error == 0.0


def test_errors_of_the_steps_are_not_independent():
    result = solve_mbar(*_problem())
    every = state_path_from_mbar(result, range(5), kbt=1.0)
    direct = state_path_from_mbar(result, [0, 4], kbt=1.0)
    back = state_path_from_mbar(result, range(4, -1, -1), kbt=1.0)
    # The states in between change neither the total nor its error.
    assert every.free_energy_difference == direct.free_energy_difference
    assert every.standard_error == direct.standard_error == back.standard_error
    assert every.free_energy_difference == -back.free_energy_difference
    assert every.standard_error == pytest.approx(
        math.sqrt(np.sum(every.step_covariance)), rel=1e-12
    )
    assert math.sqrt(np.trace(every.step_covariance)) < 0.9 * every.standard_error


def test_common_zero_and_frame_target_do_not_matter(solved):
    expected = state_path_from_mbar(solved, [1, 4, 2], kbt=1.0)
    shift = np.array([0.3, -2.0, 1.0, 5.0, 0.7])
    moved = replace(
        solved,
        free_energies=solved.free_energies - 11.0,
        covariance=solved.covariance + shift[:, None] + shift,
    )
    u_kn, n_k = _problem()
    plain = solve_mbar(u_kn, n_k)
    target = solve_mbar(u_kn, n_k, target_u_n=u_kn[3])
    assert not np.allclose(plain.log_weights, target.log_weights)
    for found, reference in (
        (state_path_from_mbar(moved, [1, 4, 2], kbt=1.0), expected),
        (state_path_from_mbar(target, [1, 4], kbt=1.0), state_path_from_mbar(plain, [1, 4], kbt=1)),
    ):
        np.testing.assert_allclose(found.step_energies, reference.step_energies, atol=1e-13)
        np.testing.assert_allclose(found.step_covariance, reference.step_covariance, atol=1e-13)
        assert found.standard_error == pytest.approx(reference.standard_error, rel=1e-12)


def test_one_leg_of_a_binding_cycle_is_the_same_path():
    u_kn, n_k = _problem()
    cycle = assemble_abfe_cycle(u_kn, n_k, u_kn, n_k, restraint_correction_kj_mol=0.0, kbt=2.5)
    path = state_path_from_mbar(cycle.complex_mbar, range(5), kbt=2.5)
    assert path.free_energy_difference == pytest.approx(cycle.delta_g_complex, rel=1e-14)
    np.testing.assert_allclose(path.step_energies, cycle.complex_stage_delta_g, rtol=1e-13)
    np.testing.assert_allclose(
        np.sqrt(np.diag(path.step_covariance)), cycle.complex_stage_se, rtol=1e-12
    )
    # Two equal and independent legs.
    assert math.sqrt(2.0) * path.standard_error == pytest.approx(cycle.uncertainty, rel=1e-12)


def test_an_unidentified_solve_is_refused(solved):
    apart = np.array([[0.0, 0.0, 60.0, 60.0], [60.0, 60.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="disconnected"):
        state_path_from_mbar(solve_mbar(apart, np.array([2, 2])), [0, 1], kbt=1.0)
    with pytest.raises(ValueError, match="did not converge"):
        state_path_from_mbar(replace(solved, converged=False), [0, 1], kbt=1.0)


@pytest.mark.parametrize(
    "states",
    [[], [0], [0, 5], [-1, 0], [0, 1.0], [0, True], "01", {0, 1}, np.array([[0, 1]]), 3],
)
def test_only_ordered_indices_in_range_are_accepted(solved, states):
    with pytest.raises(ValueError, match="state"):
        state_path_from_mbar(solved, states, kbt=1.0)


def test_impossible_covariances_are_refused_and_rounding_is_not(solved):
    path = [0, 1, 2]
    good = state_path_from_mbar(_from_steps(solved, [[1.0, -0.9], [-0.9, 1.0]]), path, kbt=1.0)
    assert good.standard_error == pytest.approx(math.sqrt(0.2), rel=1e-12)
    # Each step alone has the variance 1, but their sum or their difference has a negative one.
    for cross in (-1.1, 1.1):
        with pytest.raises(ValueError, match="variance -1.000e-01"):
            state_path_from_mbar(_from_steps(solved, [[1.0, cross], [cross, 1.0]]), path, kbt=1.0)
    tiny = state_path_from_mbar(_from_steps(solved, [[-1e-15, 0.0], [0.0, 1.0]]), path, kbt=1.0)
    assert tiny.step_covariance[0, 0] == 0.0
    assert state_path_from_mbar(_from_steps(solved, np.zeros((2, 2))), path, kbt=1.0) is not None

    broken = np.array(solved.covariance)
    broken[1, 3] += 1e-6
    broken[4, 4] = math.nan
    broken = replace(solved, covariance=broken)
    with pytest.raises(ValueError, match="symmetric"):
        state_path_from_mbar(broken, [1, 3], kbt=1.0)
    with pytest.raises(ValueError, match="finite"):
        state_path_from_mbar(broken, [0, 4], kbt=1.0)
    # Values of states outside the path are not needed.
    assert state_path_from_mbar(broken, [0, 1], kbt=1.0) is not None
    with pytest.raises(ValueError, match="shapes"):
        state_path_from_mbar(replace(solved, free_energies=np.zeros(4)), [0, 1], kbt=1.0)
    with pytest.raises(ValueError, match="kbt"):
        state_path_from_mbar(solved, [0, 1], kbt=0.0)


def test_results_outside_float64_are_refused(solved):
    # The products overflow, or the differences do before they are checked or multiplied.
    huge = replace(solved, free_energies=np.array([-1e308, 1e308, 0.0, 0.0, 0.0]))
    wide = replace(solved, covariance=1e308 * np.eye(5))
    for result, kbt in ((solved, 1e200), (huge, 1.0), (wide, 1.0)):
        with pytest.raises(ValueError, match="finite in float64"):
            state_path_from_mbar(result, [0, 1], kbt=kbt)
    # A path that stays at one state is zero in every unit.
    still = state_path_from_mbar(solved, [1, 1], kbt=1e200)
    assert still.step_covariance[0, 0] == still.standard_error == 0.0


def test_repeated_states_are_checked_once(solved, monkeypatch):
    shapes = []
    original = np.linalg.eigvalsh
    monkeypatch.setattr(
        np.linalg, "eigvalsh", lambda matrix: shapes.append(matrix.shape) or original(matrix)
    )
    cycles = state_path_from_mbar(solved, [0, 1] * 5, kbt=1.0)
    assert shapes == [(1, 1)]
    once = state_path_from_mbar(solved, [0, 1], kbt=1.0)
    signs = (-1.0) ** np.arange(9)
    np.testing.assert_allclose(
        cycles.step_covariance, once.step_covariance * np.outer(signs, signs), rtol=1e-14
    )
    assert cycles.standard_error == once.standard_error


def test_one_quadratic_request_comes_before_the_path_is_read(solved, monkeypatch):
    class Unread(Sequence):
        def __len__(self):
            return 40

        def __getitem__(self, index):
            raise AssertionError("the path was read before the request")

    requests = []

    def refuse(*, additional_bytes):
        requests.append(additional_bytes)
        raise MemoryError("refused")

    monkeypatch.setattr(_admission, "admit", refuse)
    for states in ([0, 1], Unread()):
        with pytest.raises(MemoryError, match="refused"):
            state_path_from_mbar(solved, states, kbt=1.0)
    assert len(requests) == 2
    # Three square arrays of eight bytes.
    assert requests[1] - requests[0] >= 24 * (40**2 - 2**2)
