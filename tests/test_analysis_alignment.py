"""Numerical and workspace contracts for structural superposition and fluctuations."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.analysis import compute_rg, compute_rmsd, compute_rmsf, kabsch_align

_POINTS = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], dtype=np.float64)
_TURN = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float64)


@pytest.mark.parametrize(
    ("unit", "origin"), [(1e-10, 0), (1e-180, 0), (1e160, 0), (1, 2**42), (1, 2**52)]
)
def test_rigid_fit_is_independent_of_units_and_representable_origin(unit, origin):
    ref = origin + _POINTS * unit
    mobile = origin + (_POINTS @ _TURN.T) * unit
    frames = np.stack([ref, mobile])
    aligned, rmsd, rotation, _ = kabsch_align(mobile, ref)
    np.testing.assert_allclose(rotation, _TURN.T, atol=2e-14)
    np.testing.assert_allclose((aligned - origin) / unit, _POINTS, atol=2e-14)
    assert rmsd / unit < 2e-14
    np.testing.assert_allclose(compute_rmsd(frames, ref) / unit, 0, atol=2e-14)
    for target in (None, ref):
        np.testing.assert_allclose(compute_rmsf(frames, reference=target) / unit, 0, atol=2e-14)
    np.testing.assert_allclose(compute_rg(frames) / unit, np.sqrt(2.625), rtol=1e-14)
    reflected = origin + _POINTS * [-unit, unit, unit]
    _, error, rotation, _ = kabsch_align(reflected, ref)
    assert np.linalg.det(rotation) == pytest.approx(1.0) and error / unit > 0.1


def test_weight_scale_selection_order_and_one_effective_fit_site():
    mobile = _POINTS.copy()
    mobile[1, 0] += 2
    weights = np.array([1e308, 1e308, 0, 0])
    before = weights.copy()
    assert compute_rg(_POINTS, masses=weights) == pytest.approx(0.5)
    assert compute_rmsd(mobile, _POINTS, weights=weights, align=False) == pytest.approx(np.sqrt(2))
    for indices in (np.array([3, 1, 2, 0]), mx.array([3, 1, 2, 0])):
        assert compute_rg(_POINTS, masses=weights, atom_indices=indices) == pytest.approx(0.5)
        fitted = compute_rmsd(mobile, _POINTS, atom_indices=indices, weights=weights)
        assert fitted == pytest.approx(1)
    np.testing.assert_array_equal(weights, before)

    for options in (dict(atom_indices=[1]), dict(weights=[0, 1, 0, 0])):
        aligned, error, rotation, translation = kabsch_align(mobile, _POINTS, **options)
        np.testing.assert_array_equal(rotation, np.eye(3))
        np.testing.assert_array_equal(translation, [-2, 0, 0])
        np.testing.assert_array_equal(aligned, mobile + translation)
        assert error == 0


def test_unselected_motion_does_not_enter_the_fit_and_raw_fluctuations_keep_precision():
    mobile = _POINTS @ _TURN.T
    mobile[3] += [3, 4, 5]
    subset = [2, 0, 1]
    aligned, error, _, _ = kabsch_align(mobile, _POINTS[subset], atom_indices=subset)
    np.testing.assert_allclose(aligned[:3], _POINTS[:3], atol=1e-14)
    assert error < 1e-14 and np.linalg.norm(aligned[3] - _POINTS[3]) > 5
    frames = np.stack([_POINTS, _POINTS]) + 2**52
    frames[1, 0, 0] += 1
    np.testing.assert_allclose(compute_rmsf(frames, align=False), [0.5, 0, 0, 0])


@pytest.mark.parametrize("ids", [[], [0, 1.5, 3], [False, 1, 3], ["0", "1", "3"], [4], [-1]])
def test_fit_selectors_are_nonempty_integer_indices(ids):
    for function, args in (
        (kabsch_align, (_POINTS, _POINTS)),
        (compute_rmsd, (_POINTS, _POINTS)),
        (compute_rmsf, (_POINTS[None],)),
        (compute_rg, (_POINTS,)),
    ):
        with pytest.raises(ValueError):
            function(*args, atom_indices=ids)


@pytest.mark.parametrize("bad", [-1, np.inf, np.nan, True, 1j, "2"])
def test_invalid_or_zero_selected_weights_are_refused(bad):
    for values in ([1, bad, 2, 3], [0, 0, 0, 1]):
        with pytest.raises(ValueError, match="weights"):
            compute_rg(_POINTS, atom_indices=[0, 1, 2], masses=values)
        with pytest.raises(ValueError, match="weights"):
            kabsch_align(_POINTS, _POINTS, atom_indices=[0, 1, 2], weights=values)
