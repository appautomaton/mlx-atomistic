"""Gauss-Legendre integration of mean derivatives along one declared path."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mlx_atomistic.enhanced_sampling import integrate_mean_derivatives


def _nodes(count: int) -> np.ndarray:
    return 0.5 * (1.0 + np.polynomial.legendre.leggauss(count)[0])


@pytest.mark.parametrize("count", [2, 3, 12, 32])
def test_constant_and_highest_exact_power(count):
    nodes = _nodes(count)
    flat = integrate_mean_derivatives(nodes, [-2.5] * count, start=0, end=1)
    assert flat.free_energy_difference == pytest.approx(-2.5, rel=1e-14)
    assert math.fsum(flat.coefficients) == pytest.approx(1.0, rel=1e-14)
    # A rule with n nodes integrates powers up to 2n - 1 exactly, and not the next one.
    power = 2 * count - 1
    top = integrate_mean_derivatives(nodes, (power + 1) * nodes**power, start=0, end=1)
    assert top.free_energy_difference == pytest.approx(1.0, rel=1e-12)
    if count == 2:
        next_power = integrate_mean_derivatives(nodes, 5 * nodes**4, start=0, end=1)
        assert abs(next_power.free_energy_difference - 1.0) > 0.02


def test_direction_changes_the_sign_and_the_order():
    nodes = _nodes(5)
    slopes = np.exp(nodes)
    forward = integrate_mean_derivatives(nodes, slopes, start=0, end=1)
    backward = integrate_mean_derivatives(nodes[::-1], slopes[::-1], start=1, end=0)
    assert forward.free_energy_difference == pytest.approx(math.e - 1.0, abs=1e-11)
    assert backward.free_energy_difference == pytest.approx(1.0 - math.e, abs=1e-11)
    assert math.fsum(backward.coefficients) == pytest.approx(-1.0, rel=1e-14)
    # The complementary coordinate runs from 0 to 1 on the way back, with the opposite slope.
    removal = integrate_mean_derivatives(1.0 - nodes[::-1], -slopes[::-1], start=0, end=1)
    assert removal.free_energy_difference == pytest.approx(
        backward.free_energy_difference, rel=1e-14
    )


@pytest.mark.parametrize(("start", "end"), [(1, 0), (0, 0), (0, 0.5), (True, False), (0, None)])
def test_a_path_that_does_not_fit_the_order_is_refused(start, end):
    with pytest.raises(ValueError, match="path|start|end"):
        integrate_mean_derivatives(_nodes(4), np.ones(4), start=start, end=end)


@pytest.mark.parametrize(
    "nodes",
    [
        _nodes(12)[:6],
        _nodes(12)[6:],
        np.delete(_nodes(12), 4),
        np.concatenate([[0.0], _nodes(12), [1.0]]),
        _nodes(12)[[1, 0, *range(2, 12)]],
        np.linspace(0.0, 1.0, 12),
        np.polynomial.legendre.leggauss(12)[0],
        [*_nodes(12)[:-1], math.nan],
    ],
    ids=["first half", "second half", "one missing", "ends", "swapped", "even", "raw", "nan"],
)
def test_only_the_complete_ordered_rule_is_accepted(nodes):
    # The largest tolerance does not turn another set into the rule.
    with pytest.raises(ValueError, match=r"nodes\[\d+\]"):
        integrate_mean_derivatives(nodes, np.ones(len(nodes)), start=0, end=1, node_tolerance=1e-3)


def test_rounded_nodes_need_a_declared_tolerance():
    nodes = _nodes(12)
    rounded = np.round(nodes, 4)
    slopes = np.cos(nodes)
    with pytest.raises(ValueError, match="belongs at"):
        integrate_mean_derivatives(rounded, slopes, start=0, end=1)
    exact = integrate_mean_derivatives(nodes, slopes, start=0, end=1)
    assert exact == integrate_mean_derivatives(
        rounded, slopes, start=0, end=1, node_tolerance=5.1e-5
    )
    for tolerance in (2e-3, -1e-6, math.nan):
        with pytest.raises(ValueError, match="node_tolerance"):
            integrate_mean_derivatives(nodes, slopes, start=0, end=1, node_tolerance=tolerance)


def test_independent_errors_use_the_same_coefficients():
    # Two nodes have the weights 1/2 and 1/2, three have 5/18, 8/18 and 5/18.
    pair = integrate_mean_derivatives(
        _nodes(2)[::-1], [1.0, 1.0], start=1, end=0, standard_errors=[0.3, 0.4]
    )
    assert pair.standard_error == pytest.approx(0.25, rel=1e-14)
    triple = integrate_mean_derivatives(
        _nodes(3), np.ones(3), start=0, end=1, standard_errors=np.array([0.0, 0.9, 0.0])
    )
    assert triple.standard_error == pytest.approx(0.4, rel=1e-14)


def test_an_unknown_error_stays_unknown():
    nodes = _nodes(3)
    for errors in (None, [0.1, None, 0.2], [None] * 3):
        result = integrate_mean_derivatives(nodes, nodes, start=0, end=1, standard_errors=errors)
        assert result.standard_error is None
        assert result.free_energy_difference == pytest.approx(0.5, rel=1e-14)
    for errors in ([0.1, 0.2], [0.1, None, -0.2], [0.1, math.nan, 0.2], [0.1, True, 0.2]):
        with pytest.raises(ValueError, match="standard_errors"):
            integrate_mean_derivatives(nodes, nodes, start=0, end=1, standard_errors=errors)


@pytest.mark.parametrize(
    "slopes",
    [[1.0, 1.0], np.ones((3, 2)), [1.0, math.inf, 1.0], [1.0, None, 1.0], [1.0, 1j, 1.0], 1.0],
)
def test_incomplete_derivatives_are_refused(slopes):
    with pytest.raises(ValueError, match="mean_derivatives"):
        integrate_mean_derivatives(_nodes(3), slopes, start=0, end=1)


def test_the_number_of_windows_is_bounded_before_the_rule_is_built(monkeypatch):
    monkeypatch.setattr(np.polynomial.legendre, "leggauss", None)
    for nodes in ([0.5], [], np.zeros(33), np.zeros((3, 3)), np.array(0.5), {0.2, 0.8}):
        with pytest.raises(ValueError, match="nodes must"):
            integrate_mean_derivatives(nodes, np.ones(3), start=0, end=1)
