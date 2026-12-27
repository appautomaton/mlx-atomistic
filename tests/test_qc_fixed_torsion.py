"""Relaxation at a fixed dihedral angle, checked against minima known by other means."""

from __future__ import annotations

import itertools
import math
import tracemalloc
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from scipy.optimize import minimize

from mlx_atomistic.qc import MolecularSystem, rotate_to_dihedral, run_rhf_gradient, torsion
from mlx_atomistic.qc import fixed_torsion as module
from mlx_atomistic.qc.fixed_torsion import relax_at_dihedral

# Five atoms in mixed order. The dihedral runs over 2-4-1-3, and atom 0 is bonded to atom 1.
_SYMBOLS = ["H", "C", "H", "H", "N"]
_ATOMS, _MOVING = (2, 4, 1, 3), (0, 3)
_BONDS = {(2, 4): 1.9, (4, 1): 2.7, (1, 3): 2.1, (1, 0): 2.0}
_ANGLES = {(2, 4, 1): 1.9, (4, 1, 3): 2.0, (4, 1, 0): 1.8}
_STRETCH, _BEND, _TWIST, _PHASE = 0.4, 0.15, 0.02, 0.6
_TIGHT = {"gradient_tol": 1e-8, "angle_tol": 1e-10}


def _place(bond, angle, twist, second, third, fourth):
    """Return the position at the given distance, angle and signed dihedral from three atoms."""
    axis = (third - second) / np.linalg.norm(third - second)
    up = fourth - third - axis * ((fourth - third) @ axis)
    up /= np.linalg.norm(up)
    # Looking along the axis from the new atom's side, a clockwise turn is positive.
    side = np.cross(up, axis)
    return second + bond * (
        math.cos(angle) * axis + math.sin(angle) * (math.cos(twist) * up + math.sin(twist) * side)
    )


def _positions(internal, twist):
    """Build the five atoms from four bonds, three angles, the free twist and the dihedral."""
    first, middle, last, extra, bend_a, bend_d, bend_e, free = internal
    x = np.zeros((5, 3))
    x[1] = [middle, 0.0, 0.0]
    x[2] = [first * math.cos(bend_a), first * math.sin(bend_a), 0.0]
    x[3] = _place(last, bend_d, twist, x[1], x[4], x[2])
    x[0] = _place(extra, bend_e, free, x[1], x[4], x[2])
    return x


_REST = np.array([*_BONDS.values(), *_ANGLES.values(), 3.5])


def _dihedral(x):
    """Return the IUPAC angle from the usual two normals, independent of the tested formula."""
    a, b, c, d = (x[index] for index in _ATOMS)
    ahead, axis, behind = b - a, c - b, d - c
    left, right = np.cross(ahead, axis), np.cross(axis, behind)
    return math.atan2(np.linalg.norm(axis) * (ahead @ right), left @ right)


def _energy(x, springs=(), bend=_BEND):
    """Return harmonic bonds and angles, a cosine torsion and extra springs, in float64."""

    def length(v):
        return mx.sqrt(mx.sum(v * v))

    total = mx.array(0.0, dtype=mx.float64)
    for (i, j), rest in _BONDS.items():
        total = total + 0.5 * _STRETCH * (length(x[i] - x[j]) - rest) ** 2
    for (i, j, k), rest in _ANGLES.items():
        u, v = x[i] - x[j], x[k] - x[j]
        cosine = mx.sum(u * v) / (length(u) * length(v))
        total = total + 0.5 * bend * (mx.arccos(cosine) - rest) ** 2
    a, b, c, d = (x[index] for index in _ATOMS)
    left, right = mx.linalg.cross(b - a, c - b), mx.linalg.cross(c - b, d - c)
    angle = mx.arctan2(length(c - b) * mx.sum((b - a) * right), mx.sum(left * right))
    total = total + _TWIST * (1.0 - mx.cos(angle - _PHASE))
    for i, j, constant, rest in springs:
        total = total + 0.5 * constant * (length(x[i] - x[j]) - rest) ** 2
    return total


# The end atoms attract each other and atom 0 pushes atom 2, which couples every coordinate.
_COUPLED = ((2, 3, 0.05, 3.0), (0, 2, 0.03, 6.5), (0, 3, 0.02, 4.5))


def _callback(springs=(), bend=_BEND):
    function = mx.value_and_grad(lambda x: _energy(x, springs, bend))

    def energy_gradient(system):
        energy, gradient = function(mx.array(system.positions_bohr, dtype=mx.float64))
        return energy.item(), np.array(gradient)

    return energy_gradient


def _strained():
    """Return a molecule away from every rest value, in a general orientation."""
    strain = np.array([0.15, -0.2, 0.1, 0.2, 0.2, -0.15, 0.1, 0.3])
    x = _positions(_REST + strain, 0.4)
    rotation, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))
    rotation[:, 0] *= np.linalg.det(rotation)
    return MolecularSystem.from_positions(_SYMBOLS, x @ rotation.T + [3.0, -2.0, 1.0])


def _relax(angle, springs=(), **options):
    return relax_at_dihedral(
        _strained(), _ATOMS, _MOVING, angle, _callback(springs), **{**_TIGHT, **options}
    )


def _bonds(system):
    x = system.positions_bohr
    return np.array([np.linalg.norm(x[i] - x[j]) for i, j in _BONDS])


def _bends(system):
    x = system.positions_bohr
    bends = []
    for i, j, k in _ANGLES:
        u, v = x[i] - x[j], x[k] - x[j]
        bends.append(math.atan2(np.linalg.norm(np.cross(u, v)), u @ v))
    return np.array(bends)


@pytest.mark.parametrize(
    "target", [1.2, -1.2, 0.0, math.pi, -math.pi, 3.13, -3.13, 1.2 + 4 * math.pi]
)
def test_separable_potential_reaches_its_closed_form_minimum(target):
    result = _relax(target)

    assert result.converged and result.status == "converged" and result.steps > 0
    # Bonds and angles do not depend on the torsion here, so they return to their rest values.
    np.testing.assert_allclose(_bonds(result.system), list(_BONDS.values()), rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(_bends(result.system), list(_ANGLES.values()), rtol=0.0, atol=1e-6)
    expected = _TWIST * (1.0 - math.cos(target - _PHASE))
    assert result.energy == pytest.approx(expected, rel=0.0, abs=1e-12)
    slope = _TWIST * math.sin(target - _PHASE)
    assert abs(slope) > 1e-3
    assert result.energy_slope == pytest.approx(slope, rel=0.0, abs=1e-7)

    # The reported residuals are the ones of the returned geometry.
    angle = _dihedral(result.system.positions_bohr)
    assert math.remainder(angle - target, 2 * math.pi) == pytest.approx(0.0, abs=1e-12)
    assert math.remainder(result.dihedral_rad - angle, 2 * math.pi) == pytest.approx(0, abs=1e-12)
    assert abs(result.angle_residual_rad) < 1e-12
    assert result.projected_gradient_max <= 1e-8


def test_coupled_potential_matches_a_minimization_in_internal_coordinates():
    target, step = -2.0, 1e-4

    def internal_energy(internal, twist=target):
        x = _positions(internal, twist)
        return _energy(mx.array(x, dtype=mx.float64), _COUPLED).item()

    reference = minimize(internal_energy, _REST, method="BFGS", options={"gtol": 1e-8})
    result = _relax(target, _COUPLED)

    assert result.converged
    assert result.energy == pytest.approx(reference.fun, rel=0.0, abs=1e-11)
    np.testing.assert_allclose(_bonds(result.system), reference.x[:4], rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(_bends(result.system), reference.x[4:7], rtol=0.0, atol=1e-5)
    # The coupling has moved the minimum away from the rest values.
    assert np.max(np.abs(reference.x - _REST)) > 0.05
    slope = (
        internal_energy(reference.x, target + step) - internal_energy(reference.x, target - step)
    ) / (2 * step)
    assert result.energy_slope == pytest.approx(slope, rel=0.0, abs=1e-6)


@pytest.mark.parametrize("target", [2.2, -0.9, math.pi])
def test_the_slope_is_the_derivative_of_the_relaxed_energy(target):
    step = 1e-3
    result = _relax(target, _COUPLED)
    ahead, behind = (_relax(target + shift, _COUPLED) for shift in (step, -step))
    assert result.converged and ahead.converged and behind.converged
    slope = (ahead.energy - behind.energy) / (2 * step)
    assert abs(slope) > 1e-3
    assert result.energy_slope == pytest.approx(slope, rel=0.0, abs=1e-7)
    # The rigid rotation has the same slope at the relaxed geometry, but not at the start.
    slopes = []
    for system in (result.system, _strained()):
        rotated, tangent = rotate_to_dihedral(system, _ATOMS, _MOVING, target)
        slopes.append(np.sum(_callback(_COUPLED)(rotated)[1] * tangent))
    assert slopes[0] == pytest.approx(slope, rel=0.0, abs=1e-7)
    assert abs(slopes[1] - slope) > 1e-3


@pytest.mark.parametrize("target", [0.7, -0.7, 0.0, 3.1415, -3.1415, math.pi, -math.pi, 7.0])
def test_the_angle_gradient_matches_finite_differences(target):
    system, _ = rotate_to_dihedral(_strained(), _ATOMS, _MOVING, target)
    angle, normal, _ = module._dihedral(system.positions_bohr, list(_ATOMS))
    assert math.remainder(angle - target, 2 * math.pi) == pytest.approx(0.0, abs=1e-13)

    step, expected = 1e-5, np.zeros((4, 3))
    for row, axis in itertools.product(range(4), range(3)):
        values = []
        for shift in (step, -step):
            x = np.array(system.positions_bohr)
            x[_ATOMS[row], axis] += shift
            values.append(_dihedral(x))
        # At pi the two displaced angles can lie on both sides of the wrap.
        expected[row, axis] = math.remainder(values[0] - values[1], 2 * math.pi) / (2 * step)
    np.testing.assert_allclose(normal, expected, rtol=0.0, atol=1e-9)


def test_equivalent_targets_give_one_minimum_and_opposite_signs_do_not():
    first, *others = (_relax(turns * math.pi, _COUPLED) for turns in (1, -1, 3))
    for other in others:
        assert other.energy == pytest.approx(first.energy, rel=0.0, abs=1e-11)
        assert other.energy_slope == pytest.approx(first.energy_slope, rel=0.0, abs=1e-6)
        np.testing.assert_allclose(_bonds(other.system), _bonds(first.system), rtol=0, atol=1e-6)
    positive, negative = _relax(1.2, _COUPLED), _relax(-1.2, _COUPLED)
    assert positive.dihedral_rad == pytest.approx(1.2, rel=0.0, abs=1e-12)
    assert negative.dihedral_rad == pytest.approx(-1.2, rel=0.0, abs=1e-12)
    assert negative.energy - positive.energy > 1e-3


def test_a_penalty_minimum_is_a_different_state():
    target, stiffness = 2.2, 1.0
    energy_gradient, atoms = _callback(_COUPLED), list(_ATOMS)

    def penalized(flat):
        system = MolecularSystem.from_positions(_SYMBOLS, flat.reshape(-1, 3))
        energy, gradient = energy_gradient(system)
        angle, normal, _ = module._dihedral(system.positions_bohr, atoms)
        shift = math.remainder(angle - target, 2 * math.pi)
        gradient[atoms] += stiffness * shift * normal
        return energy + 0.5 * stiffness * shift**2, gradient.ravel()

    start, _ = rotate_to_dihedral(_strained(), _ATOMS, _MOVING, target)
    penalty = minimize(
        penalized, start.positions_bohr.ravel(), jac=True, method="BFGS", options={"gtol": 1e-8}
    )
    angle = _dihedral(penalty.x.reshape(-1, 3))
    result = _relax(target, _COUPLED)

    # The spring balances the torsional force, so the penalty state misses the target angle.
    assert result.converged and abs(result.angle_residual_rad) < 1e-12
    assert angle - target == pytest.approx(-result.energy_slope / stiffness, rel=0.05)
    assert abs(angle - target) > 1e-3
    assert abs(result.energy - penalty.fun) > 1e-6


def test_every_coordinate_except_the_angle_may_relax():
    system = _strained()
    before = np.array(system.positions_bohr)
    result = relax_at_dihedral(system, _ATOMS, _MOVING, 2.2, _callback(_COUPLED), **_TIGHT)

    np.testing.assert_array_equal(system.positions_bohr, before)
    assert result.converged and result.energy < result.start_energy - 1e-3
    rigid, _ = rotate_to_dihedral(system, _ATOMS, _MOVING, 2.2)
    assert result.start_energy == _callback(_COUPLED)(rigid)[0]
    assert np.all(np.abs(_bonds(result.system) - _bonds(rigid)) > 1e-3)
    assert np.all(np.abs(_bends(result.system) - _bends(rigid)) > 1e-3)
    # Atoms 1, 2 and 4 are not in the moving group.
    shifts = np.linalg.norm(result.system.positions_bohr - rigid.positions_bohr, axis=1)
    assert np.all(shifts > 1e-3)
    assert (result.system.symbols, result.system.charge) == (system.symbols, system.charge)


def test_a_start_that_is_already_relaxed_takes_no_step():
    relaxed = _relax(2.2, _COUPLED)
    again = relax_at_dihedral(
        relaxed.system, _ATOMS, _MOVING, 2.2, _callback(_COUPLED), gradient_tol=1e-7
    )
    assert again.converged and (again.steps, again.evaluations) == (0, 1)
    assert again.energy == again.start_energy


@pytest.mark.parametrize("max_steps", [0, 2])
def test_exhausted_steps_do_not_count_as_converged(max_steps):
    result = _relax(2.2, _COUPLED, max_steps=max_steps)
    assert not result.converged and result.status == "max_steps"
    # The angle passes, and that alone is not enough.
    assert abs(result.angle_residual_rad) < 1e-12
    assert result.projected_gradient_max > 1e-4
    assert result.steps == max_steps and result.evaluations >= max_steps + 1
    if max_steps:
        assert result.energy < result.start_energy
    else:
        rigid, _ = rotate_to_dihedral(_strained(), _ATOMS, _MOVING, 2.2)
        assert result.system == rigid and result.energy == result.start_energy


def test_a_passing_gradient_does_not_hide_an_angle_that_is_off():
    relaxed = _relax(2.2, _COUPLED).system
    # So far from the origin, float64 coordinates resolve the angle to about 1e-11 only.
    distant = MolecularSystem.from_positions(_SYMBOLS, relaxed.positions_bohr + 1e5)
    result = relax_at_dihedral(
        distant, _ATOMS, _MOVING, 2.2, _callback(_COUPLED), gradient_tol=1e-6, angle_tol=1e-15
    )
    assert result.projected_gradient_max <= 1e-6 and abs(result.angle_residual_rad) > 1e-15
    assert not result.converged and result.status == "angle_not_reached"


def test_a_wrong_gradient_sign_fails_the_line_search_at_the_start():
    def forces_instead(system):
        energy, gradient = _callback()(system)
        return energy, -gradient

    result = relax_at_dihedral(_strained(), _ATOMS, _MOVING, 2.2, forces_instead)
    assert not result.converged and result.status == "line_search_failed"
    assert result.steps == 0 and result.evaluations > 1
    assert result.system == rotate_to_dihedral(_strained(), _ATOMS, _MOVING, 2.2)[0]


def test_an_undefined_dihedral_at_the_start_is_rejected():
    x = np.array(_strained().positions_bohr)
    x[2] = x[4] + 0.7 * (x[4] - x[1])
    system = MolecularSystem.from_positions(_SYMBOLS, x)
    with pytest.raises(ValueError, match="atom 2 lies on the rotation axis"):
        relax_at_dihedral(system, _ATOMS, _MOVING, 1.0, lambda _: pytest.fail("evaluated"))


def test_a_relaxation_into_a_straight_line_stops_without_success():
    # Without bending terms, a spring pushes atom 2 away from atom 1 until the bond angle at
    # atom 4 is straight. The energy is lowest exactly where the dihedral angle disappears.
    pushed = _callback(((2, 1, 0.5, 6.0),), bend=0.0)
    result = relax_at_dihedral(_strained(), _ATOMS, _MOVING, 2.2, pushed)
    assert not result.converged and result.status == "nearly_linear"
    assert result.steps > 0 and result.energy < result.start_energy
    assert abs(result.angle_residual_rad) < 1e-9
    assert _bends(result.system)[0] > math.pi - 0.03

    again = relax_at_dihedral(result.system, _ATOMS, _MOVING, 2.2, _callback(), gradient_tol=1e3)
    assert again.status == "nearly_linear" and again.steps == 0 and not again.converged


def test_a_trial_without_a_defined_dihedral_is_shortened_and_not_evaluated():
    heights = []

    def well(system):
        height = float(system.positions_bohr[0, 1])
        heights.append(height)
        gradient = np.zeros((4, 3))
        gradient[0, 1] = height
        return 0.5 * height**2, gradient

    # The first full step puts atom 0 exactly on the axis.
    system = MolecularSystem.from_positions(
        ["H", "O", "O", "H"], [[-1.0, 0.2, 0.0], [0.0, 0.0, 0.0], [2.7, 0.0, 0.0], [3.1, 0.0, 1.8]]
    )
    result = relax_at_dihedral(system, (0, 1, 2, 3), [3], math.pi / 2, well)
    assert heights[:2] == pytest.approx([0.2, 0.1], rel=0.0, abs=1e-12)
    assert result.status == "nearly_linear" and result.energy == 0.5 * heights[-1] ** 2
    assert min(heights) > 1e-3 and result.evaluations == len(heights) == result.steps + 1


@pytest.mark.parametrize(
    ("returned", "message"),
    [
        (np.zeros((5, 3)), "must return"),
        ((0.0, np.zeros((5, 3)), 0), "must return"),
        ((0.0, np.zeros((4, 3))), "gradient must be a finite"),
        ((0.0, np.zeros(15)), "gradient must be a finite"),
        ((0.0, np.full((5, 3), math.nan)), "gradient must be a finite"),
        ((0.0, np.zeros((5, 3), dtype=complex)), "gradient must be real"),
        ((0.0, None), "gradient must contain real"),
        ((math.inf, np.zeros((5, 3))), "energy must be finite"),
        ((None, np.zeros((5, 3))), "energy must be a finite real number"),
    ],
)
@pytest.mark.parametrize("good_calls", [0, 1])
def test_a_wrong_callback_is_rejected(returned, message, good_calls):
    calls = itertools.count()
    with pytest.raises(ValueError, match=message):
        relax_at_dihedral(
            _strained(),
            _ATOMS,
            _MOVING,
            1.0,
            lambda system: _callback()(system) if next(calls) < good_calls else returned,
        )
    assert next(calls) == good_calls + 1


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"system": "HOOH"}, "system must be a MolecularSystem"),
        ({"atoms": (2, 4, 1)}, "four indices"),
        ({"moving_atoms": (0,)}, "must include the fourth atom"),
        ({"angle_rad": math.nan}, "finite real number"),
        ({"max_steps": -1}, "max_steps must not be negative"),
        ({"max_steps": 1.5}, "max_steps must be an integer"),
        ({"gradient_tol": -1e-4}, "gradient_tol must be"),
        ({"angle_tol": math.inf}, "angle_tol must be"),
    ],
)
def test_invalid_input_is_rejected_before_the_first_evaluation(changes, message):
    inputs = {
        "system": _strained(),
        "atoms": _ATOMS,
        "moving_atoms": _MOVING,
        "angle_rad": 1.0,
        "energy_gradient": lambda _: pytest.fail("evaluated"),
        **changes,
    }
    with pytest.raises(ValueError, match=message):
        relax_at_dihedral(**inputs)


def test_memory_is_requested_once_before_the_first_evaluation(monkeypatch):
    count, requests = 300, []
    x = np.random.default_rng(7).uniform(0.0, 40.0, (count, 3))
    system = MolecularSystem.from_positions(["C"] * count, x)
    weights = np.linspace(0.1, 1.0, 3 * count).reshape(-1, 3)

    def wells(molecule):
        assert len(requests) == 1
        shift = molecule.positions_bohr - x
        return 0.5 * float(np.sum(weights * shift**2)), weights * shift

    inputs = system, (0, 1, 2, 3), range(3, count), 1.0
    monkeypatch.setattr(torsion, "_admission", SimpleNamespace(ensure_workspace=lambda _: None))
    monkeypatch.setattr(module, "_admission", SimpleNamespace(ensure_workspace=requests.append))
    tracemalloc.start()
    try:
        result = relax_at_dihedral(*inputs, wells, max_steps=25, gradient_tol=0.0)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result.steps == 25
    assert len(requests) == 1 and requests[0] / 2 < peak < requests[0]

    def refuse(_):
        raise MemoryError("refused")

    monkeypatch.setattr(module, "_admission", SimpleNamespace(ensure_workspace=refuse))
    with pytest.raises(MemoryError, match="refused"):
        relax_at_dihedral(*inputs, lambda _: pytest.fail("evaluated"))


def test_hydrogen_peroxide_relaxes_at_a_right_angle():
    def rhf(system):
        result = run_rhf_gradient(system, "sto-3g", backend="cpu")
        return result.total_energy, result.gradient

    start = MolecularSystem.from_positions(
        ["H", "O", "O", "H"], [[-0.3, 1.7, 0.0], [0.0, 0.0, 0.0], [2.7, 0.0, 0.0], [3.1, 1.2, 1.3]]
    )

    def relax(angle, system=start):
        return relax_at_dihedral(system, (0, 1, 2, 3), [3], angle, rhf, gradient_tol=1e-5)

    target, step = math.pi / 2, 0.02
    result = relax(target)
    assert result.converged and result.steps > 0
    assert abs(result.angle_residual_rad) <= 1e-8 and result.projected_gradient_max <= 1e-5
    assert result.energy < result.start_energy - 1e-3
    ahead, behind = (relax(target + shift, result.system) for shift in (step, -step))
    assert ahead.converged and behind.converged
    slope = (ahead.energy - behind.energy) / (2 * step)
    assert abs(slope) > 1e-4
    assert result.energy_slope == pytest.approx(slope, rel=0.0, abs=1e-5)
