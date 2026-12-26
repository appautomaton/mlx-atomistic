"""Mean squared displacement of tracer particles in small analytic trajectories."""

from __future__ import annotations

import weakref

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.core import Cell
from mlx_atomistic.displacement import tracer_mean_squared_displacement

CUBIC = np.diag([10.0, 10.0, 10.0])
SKEWED = np.array([[10.0, 0.0, 0.0], [4.0, 9.0, 0.0], [-2.0, 3.0, 8.0]])


def _wrap(positions: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    fractional = positions @ np.linalg.inv(matrix)
    return (fractional - np.floor(fractional)) @ matrix


@pytest.mark.parametrize("matrix", [CUBIC, SKEWED], ids=["cubic", "skewed"])
@pytest.mark.parametrize("as_mlx", [False, True], ids=["numpy", "mlx"])
def test_constant_velocity_gives_the_exact_result_across_many_boundaries(matrix, as_mlx):
    # x(t) = x0 + v t, so the mean over two tracers is (|v1|^2 + |v2|^2) t^2 / 2.
    start = np.array([[9.5, 1.0, 2.0], [0.3, 8.8, 7.7], [5.0, 5.0, 5.0]])
    velocity = np.array([[1.5, -0.5, 0.25], [-1.0, 2.0, 1.0], [3.0, 3.0, 3.0]])
    times = np.arange(41)
    path = [start + velocity * t for t in times]
    assert np.ptp(np.floor(np.array(path) @ np.linalg.inv(matrix)), axis=0).max() >= 6
    frames = [_wrap(x, matrix) for x in path]
    if as_mlx:
        frames = [mx.array(x, dtype=mx.float32) for x in frames]

    result = tracer_mean_squared_displacement(frames, cell=Cell(matrix), particles=[0, 1])
    expected = 0.5 * float(np.sum(velocity[:2] ** 2)) * times**2
    np.testing.assert_allclose(result.mean_squared, expected, rtol=1e-6, atol=1e-6)
    assert result.largest_step == pytest.approx(np.sqrt(6.0), abs=1e-5)
    assert not result.mean_squared.flags.writeable

    unwrapped = tracer_mean_squared_displacement(path, cell=None, particles=np.array([1, 0]))
    np.testing.assert_allclose(unwrapped.mean_squared, expected, rtol=1e-12)


def test_recrossing_returns_to_zero_and_lattice_translations_change_nothing():
    cell = Cell(SKEWED)
    # The first tracer crosses the b face, returns, and crosses the opposite face.
    fractional = np.array([0.9, 1.1, 1.2, 0.9, 0.7, 0.9])
    path = np.stack([[0.5 * SKEWED[0] + s * SKEWED[1], [1.0, 2.0, 3.0]] for s in fractional])
    expected = 0.5 * ((fractional - 0.9) ** 2) * float(np.sum(SKEWED[1] ** 2))
    result = tracer_mean_squared_displacement([_wrap(x, SKEWED) for x in path], cell=cell)
    np.testing.assert_allclose(result.mean_squared, expected, atol=1e-10)

    # Each particle and frame may sit in any periodic image.
    images = np.random.default_rng(3).integers(-3, 4, size=(*path.shape[:2], 3))
    shifted = tracer_mean_squared_displacement(path + images @ SKEWED, cell=cell)
    np.testing.assert_allclose(shifted.mean_squared, expected, atol=1e-10)
    # A rigid translation of the whole trajectory has no effect either.
    moved = tracer_mean_squared_displacement(_wrap(path + [2.3, -1.7, 0.4], SKEWED), cell=cell)
    np.testing.assert_allclose(moved.mean_squared, expected, atol=1e-10)


def test_steps_beyond_half_a_cell_are_ambiguous_and_reported():
    frames = [np.array([[x, 0.0, 0.0]]) for x in (0.0, 6.0)]
    wrapped = tracer_mean_squared_displacement(frames, cell=Cell(CUBIC))
    np.testing.assert_allclose(wrapped.mean_squared, [0.0, 16.0])
    assert wrapped.largest_step == pytest.approx(4.0)
    # Almost a whole cell looks like a small step, so a small value proves nothing.
    almost = tracer_mean_squared_displacement([frames[0], frames[0] + 9.9], cell=Cell(CUBIC))
    assert almost.largest_step == pytest.approx(0.1 * np.sqrt(3.0))
    np.testing.assert_allclose(
        tracer_mean_squared_displacement(frames, cell=None).mean_squared, [0.0, 36.0]
    )


def test_a_generator_is_streamed_and_may_reuse_its_buffer():
    alive: list[weakref.ref] = []
    most_alive = 0

    def separate_frames():
        nonlocal most_alive
        alive.clear()
        for t in range(50):
            most_alive = max(most_alive, sum(ref() is not None for ref in alive))
            frame = np.full((4, 3), 0.1 * t)
            alive.append(weakref.ref(frame))
            yield frame

    def one_buffer():
        buffer = np.zeros((4, 3))
        for t in range(50):
            buffer[:] = 0.1 * t
            yield buffer

    expected = 3.0 * (0.1 * np.arange(50)) ** 2
    for source in (separate_frames, one_buffer):
        for particles in (None, [2]):
            result = tracer_mean_squared_displacement(source(), cell=None, particles=particles)
            np.testing.assert_allclose(result.mean_squared, expected, atol=1e-12)
    assert most_alive <= 2


def test_invalid_inputs_are_rejected():
    frame = np.zeros((2, 3))
    bad = frame.copy()
    bad[1, 0] = np.nan

    def run(frames, cell=None, particles=None):
        return tracer_mean_squared_displacement(frames, cell=cell, particles=particles)

    for frames, match in (
        ([], "at least one frame"),
        ([np.zeros((2, 2))], "shape"),
        ([np.zeros((0, 3))], "shape"),
        ([frame, np.zeros((3, 3))], "frame 1 has a different shape"),
        ([frame, bad], "frame 1 has a non-finite"),
    ):
        with pytest.raises(ValueError, match=match):
            run(frames)
    for particles in ([], [[0]], [-1], [0, 0], [2]):
        with pytest.raises(ValueError, match="particles"):
            run([frame], particles=particles)
    for particles in ([0.0], [True, False]):
        with pytest.raises(TypeError, match="integer"):
            run([frame], particles=particles)
    for values in (frame.astype(complex), frame.astype(str)):
        with pytest.raises(TypeError, match="real"):
            run([values])
    with pytest.raises(ValueError, match="frame 1 moved too far"):
        run([frame, frame + 1e39], cell=Cell(CUBIC))
    with pytest.raises(TypeError, match="cell"):
        run([frame], cell=[10.0, 10.0, 10.0])
    # Only selected particles must be finite.
    assert run([frame, bad], particles=[0]).mean_squared[1] == 0.0
