"""Numerical and workspace contracts for structural superposition and fluctuations."""

import mlx.core as mx
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mlx_atomistic import _admission, analysis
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


def _superpose(points, target, indices, weights=None):
    """Independent single-frame reference with SciPy's proper rotation."""
    selected = points[indices]
    origin = np.average(selected, axis=0, weights=weights)
    center = np.average(target, axis=0, weights=weights)
    rotation, _ = Rotation.align_vectors(target - center, selected - origin, weights=weights)
    return rotation.apply(points - origin) + center


def test_blocked_fits_agree_with_individual_weighted_rotations_and_two_pass_rmsf(monkeypatch):
    rng = np.random.default_rng(11)
    frames = rng.normal(size=(7, 9, 3))
    target = rng.normal(size=(4, 3))
    indices = [6, 1, 3, 0]
    weights = np.array([1, 2, 4, 3], dtype=np.float64)
    expected = np.stack([_superpose(frame, target, indices, weights) for frame in frames])
    sq = np.sum((expected[:, indices] - target) ** 2, axis=2)
    expected_rmsd = np.sqrt(np.average(sq, axis=1, weights=weights))

    calls = []
    fit = analysis._kabsch_rotation

    def record(mobile, *args):
        calls.append(mobile.shape)
        return fit(mobile, *args)

    monkeypatch.setattr(analysis, "_kabsch_rotation", record)
    monkeypatch.setattr(analysis, "_GEOMETRY_SCRATCH_CAP_BYTES", 4096)
    kw = dict(atom_indices=indices, weights=weights)
    aligned, rmsd, rotations, shifts = kabsch_align(frames, target, **kw)
    np.testing.assert_allclose(aligned, expected, atol=1e-13)
    np.testing.assert_allclose(rmsd, expected_rmsd, atol=1e-13)
    np.testing.assert_allclose(np.linalg.det(rotations), 1, atol=1e-13)
    np.testing.assert_allclose(frames @ rotations.swapaxes(1, 2) + shifts[:, None], aligned)
    assert len(calls) > 1 and any(shape[0] > 1 for shape in calls)
    assert sum(shape[0] for shape in calls) == len(frames)
    calls.clear()
    np.testing.assert_allclose(compute_rmsd(frames, target, **kw), expected_rmsd, atol=1e-13)
    assert all(shape[1:] == (4, 3) for shape in calls)
    assert sum(shape[0] for shape in calls) == len(frames)
    selected = frames[:, indices]
    centers = np.average(selected, axis=1, weights=weights)
    radii_sq = np.sum((selected - centers[:, None]) ** 2, axis=2)
    reference_rg = np.sqrt(np.average(radii_sq, axis=1, weights=weights))
    radii = compute_rg(frames, atom_indices=indices, masses=weights)
    np.testing.assert_allclose(radii, reference_rg)
    first = np.stack([_superpose(frame, selected[0], indices)[indices] for frame in frames])
    for reference in (None, target):
        center = first.mean(axis=0) if reference is None else reference
        fitted = np.stack([_superpose(frame, center, indices)[indices] for frame in frames])
        diff = fitted - (fitted.mean(axis=0) if reference is None else reference)
        expected = np.sqrt(np.mean(np.sum(diff**2, axis=2), axis=0))
        observed = compute_rmsf(frames, atom_indices=indices, reference=reference)
        np.testing.assert_allclose(observed, expected, atol=1e-13)


def test_one_preflight_before_staging_and_no_whole_solvent_cast(monkeypatch):
    frames = np.zeros((7, 37, 3), dtype=np.float32)
    frames[:, :4] = _POINTS
    indices = [0, 1, 2, 3]
    operations = (
        lambda x: kabsch_align(x, _POINTS, atom_indices=indices),
        lambda x: compute_rmsd(x, _POINTS, atom_indices=indices),
        lambda x: compute_rmsf(x, atom_indices=indices),
        lambda x: compute_rg(x, atom_indices=indices),
    )

    def deny(**kwargs):
        raise MemoryError("refused")

    def forbidden(*args, **kwargs):
        pytest.fail("storage was allocated before admission")

    with monkeypatch.context() as patch:
        patch.setattr(_admission, "admit", deny)
        patch.setattr(analysis, "_materialize_geometry_positions", forbidden)
        patch.setattr(analysis, "_resolve_atom_indices", forbidden)
        for run in operations:
            with pytest.raises(MemoryError, match="refused"):
                run(frames)

    calls = []
    admit = _admission.admit
    materialize = analysis._materialize_geometry_positions

    def reserve(*, additional_bytes):
        calls.append(additional_bytes)
        return admit(additional_bytes=additional_bytes)

    def inspect(source, **kwargs):
        raw, single = materialize(source, **kwargs)
        if source is frames:
            assert np.shares_memory(raw, source) and raw.dtype == np.float32
        return raw, single

    monkeypatch.setattr(_admission, "admit", reserve)
    monkeypatch.setattr(analysis, "_materialize_geometry_positions", inspect)
    for i, run in enumerate(operations):
        calls.clear()
        run(frames[:, :4])
        run(frames)
        assert len(calls) == 2
        if i == 0:
            assert calls[1] - calls[0] >= (frames.size - frames[:, :4].size) * 8
        else:
            assert calls[1] - calls[0] <= frames.size
        frames[-1, -1, 0] = np.nan
        with pytest.raises(ValueError, match="finite"):
            run(frames)
        frames[-1, -1, 0] = 0


def test_array_and_sequence_routes_preserve_unaligned_and_selected_values():
    frames = np.stack([_POINTS, _POINTS + 2, _POINTS - 1])
    selection = [3, 0, 1]
    for source in (frames.tolist(), mx.array(frames), frames.astype(np.float32)):
        values = compute_rmsd(source, _POINTS[selection], atom_indices=selection, align=False)
        np.testing.assert_allclose(values, np.sqrt([0, 12, 3]))
        np.testing.assert_allclose(compute_rmsf(source, align=False), np.sqrt(14 / 3))
    invalid = _POINTS.copy()
    invalid[2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        compute_rmsd(frames, invalid, atom_indices=selection)
