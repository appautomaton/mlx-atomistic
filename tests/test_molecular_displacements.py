"""Molecular motion from small, independently wrapped CPU trajectories."""

from collections.abc import Sequence

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission, displacement
from mlx_atomistic.core import Cell
from mlx_atomistic.displacement import (
    collective_charge_mean_squared_displacement,
    iter_molecular_displacements,
)

_CUBIC = np.eye(3) * 10
_SHEARED = np.array([[10.0, 0.0, 0.0], [48.0, 10.0, 0.0], [0.0, 2.0, 12.0]])


@pytest.mark.parametrize("matrix", [_CUBIC, _SHEARED], ids=["cubic", "sheared"])
def test_image_atoms_before_averaging_and_stream_directly_into_charge_msd(matrix):
    # Atom 0 repeatedly crosses a face as atom 2 moves the other way.
    # Their mass-weighted center is stationary. Atom 4 has no mass.
    ids = [10**15, -7, 10**15, -7, 10**15]
    masses = np.array([1.0, 2.0, 3.0, 6.0, 0.0])
    t = np.arange(9)[:, None]
    path = np.empty((len(t), 5, 3))
    path[:, 0] = [9.75, 0, 0] + (t % 2) * [0.75, 0, 0]
    path[:, 2] = [9, 0, 0] - (t % 2) * [0.25, 0, 0]
    path[:, 4] = [9.5, 0, 0] + t * [0.1, -0.4, 0.2]
    path[:, 1] = [2, 9, 1] + t * [0.5, 1.25, -0.75]
    path[:, 3] = [2.5, 8, 1] + t * [1, 1.5, 0.25]
    centers = np.stack(
        [np.average(path[:, idx], axis=1, weights=masses[idx]) for idx in ([1, 3], [0, 2, 4])],
        axis=1,
    )
    frac = path @ np.linalg.inv(matrix)
    wrapped = (frac - np.floor(frac)) @ matrix
    wrong = np.average(wrapped[:, [0, 2]], axis=1, weights=[1, 3])
    assert wrong[1, 0] - wrong[0, 0] == pytest.approx(-2.5)
    np.testing.assert_array_equal(centers[:, 1], np.broadcast_to(centers[0, 1], (len(t), 3)))

    cell = Cell(matrix)

    def motion():
        return iter_molecular_displacements(wrapped, molecule_ids=ids, masses=masses, cell=cell)

    np.testing.assert_allclose(list(motion()), centers - centers[0], atol=1e-12)
    images = np.random.default_rng(8).integers(-3, 4, size=wrapped.shape)
    wrapped += images @ matrix
    options = dict(charges=[1, -1], frame_interval=0.1, lags=[8, 0, 1, 3], cell=None)
    actual = collective_charge_mean_squared_displacement(motion(), **options)
    reference = collective_charge_mean_squared_displacement(centers, **options)
    for field in ("total_mean_squared", "self_mean_squared", "cross_mean_squared"):
        np.testing.assert_allclose(getattr(actual, field), getattr(reference, field), atol=1e-11)
    assert actual.cell_volume is None


def test_an_aliased_atom_step_can_reverse_a_slow_center_in_float64():
    frames = np.zeros((2, 2, 3))
    frames[1, 0, 0] = 5 + 1e-8
    options = dict(molecule_ids=[0, 0], masses=[1, 9])
    for cell, step in ((Cell(_CUBIC), -5 + 1e-8), (None, 5 + 1e-8)):
        _, last = iter_molecular_displacements(frames, cell=cell, **options)
        np.testing.assert_allclose(last, [[step / 10, 0, 0]], rtol=1e-14)


@pytest.mark.parametrize("unsigned", [False, True])
def test_sparse_ids_and_mass_scales_do_not_lose_molecules(unsigned):
    high = np.uint64(2**64 - 1)
    ids = [high, 0 if unsigned else -1, high, 2**64 - 2, 2**64 - 2]
    if unsigned:
        ids = np.array(ids, dtype=np.uint64)
    masses = np.array([1e308, 1.0, 1e308, 1e-310, 3e-310])
    before = masses.copy()
    frames = np.zeros((2, 5, 3))
    frames[1, :, 0] = [1, 2, 5, 3, 7]
    _, result = iter_molecular_displacements(frames, molecule_ids=ids, masses=masses, cell=None)
    np.testing.assert_allclose(result[:, 0], [2, 6, 3])
    np.testing.assert_array_equal(masses, before)


def test_python_labels_are_read_only_by_bounded_index():
    class Labels(Sequence):
        def __len__(self):
            return 2

        def __getitem__(self, index):
            assert 0 <= index < 2
            return 7 if index == 0 else -5

        def __iter__(self):
            pytest.fail("label iteration need not stop at the declared length")

        @property
        def shape(self):
            pytest.fail("only an array has a trusted shape")

    frames = np.zeros((2, 2, 3))
    frames[1, :, 0] = [1, 2]
    _, last = iter_molecular_displacements(frames, molecule_ids=Labels(), masses=[1, 1], cell=None)
    np.testing.assert_array_equal(last[:, 0], [2, 1])


def test_one_frame_at_a_time_with_reused_input_and_caller_owned_results(monkeypatch):
    requests = []
    monkeypatch.setattr(
        _admission, "admit", lambda *, additional_bytes: requests.append(additional_bytes)
    )
    ids, masses = np.array([7, -4, 7]), np.array([1, 1, 3])
    consumed = []

    def source():
        buffer = np.zeros((3, 3), dtype=np.float32)
        for i in range(5):
            consumed.append(i)
            buffer[:, 0] = [i, 2 * i, 3 * i]
            yield buffer

    reader = iter_molecular_displacements(source(), molecule_ids=ids, masses=masses, cell=None)
    assert consumed == []
    first = next(reader)
    assert consumed == [0] and first.dtype == np.float64 and not np.any(first)
    first[:] = 50
    ids[:] = masses[:] = 0
    second = next(reader)
    assert consumed == [0, 1]
    *_, last = reader
    np.testing.assert_array_equal(second[:, 0], [2, 2.5])
    np.testing.assert_array_equal(last[:, 0], [8, 10])
    assert len(requests) == 1 and requests[0] >= 128 << 10


def test_admission_before_materializing_labels_or_copying_a_frame(monkeypatch):
    calls = []

    def deny(*, additional_bytes):
        calls.append(additional_bytes)
        raise MemoryError("denied")

    def unexpected(*args, **kwargs):
        pytest.fail("allocated before admission")

    def frames():
        pytest.fail("consumed a frame before admission")
        yield

    cells = [None, Cell(_CUBIC), Cell(_SHEARED)]
    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(displacement, "_selected_coordinates", unexpected)
    monkeypatch.setattr(displacement, "_molecular_weights", unexpected)
    for cell in cells:
        with pytest.raises(MemoryError, match="denied"):
            reader = iter_molecular_displacements(
                frames(), molecule_ids=range(2048), masses=range(1, 2049), cell=cell
            )
            next(reader)
    assert len(calls) == 3 and 2048 * 48 < calls[0] < calls[1] < calls[2]


def test_invalid_metadata_frames_and_overflow():
    frame = np.zeros((2, 3))

    def run(frames, ids=(1, 1), masses=(1, 1), cell=None):
        motion = iter_molecular_displacements(frames, molecule_ids=ids, masses=masses, cell=cell)
        return list(motion)

    for ids in ([1.0, 2.0], [False, 0], [1, "2"], iter([1, 2])):
        with pytest.raises(TypeError, match="molecule_ids"):
            run([frame], ids=ids)
    for ids in ([1], np.ones((2, 1), dtype=int)):
        with pytest.raises(ValueError, match="molecule_ids"):
            run([frame], ids=ids)
    for masses in ([0, 1], [-1, 2], [1, np.nan], [np.inf, 1], [1]):
        with pytest.raises(ValueError, match="mass"):
            run([frame], ids=[1, 2], masses=masses)
    for masses in ([True, 0], [1j, 1], iter([1, 2])):
        with pytest.raises(TypeError, match="masses"):
            run([frame], masses=masses)
    with pytest.raises(TypeError, match="cell"):
        run([frame], cell=_CUBIC)
    with pytest.raises(TypeError, match="real"):
        run([frame.astype(complex)])
    with pytest.raises(ValueError, match="at least one frame"):
        run([])
    with pytest.raises(ValueError, match="frame 1.*shape"):
        run([frame, frame[:1]])
    with pytest.raises(ValueError, match="non-finite"):
        run([frame, np.full_like(frame, np.nan)])
    with pytest.raises(ValueError, match="too far"):
        run([frame, frame + 1e39], cell=Cell(_SHEARED))
    with pytest.raises(ValueError, match="overflow"):
        run([frame - 1e308, frame, frame + 1e308])
    np.testing.assert_array_equal(run([mx.array(frame), mx.array(frame + 1)])[1], [[1, 1, 1]])
