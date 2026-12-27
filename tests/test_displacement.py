"""Mean squared displacement of tracer particles in small analytic trajectories."""

from __future__ import annotations

import tracemalloc
import weakref
from collections.abc import Sequence
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.displacement as displacement_module
from mlx_atomistic import _admission
from mlx_atomistic.core import Cell
from mlx_atomistic.displacement import (
    CollectiveChargeDisplacement,
    MultiOriginTracerDisplacement,
    TracerWindowFit,
    collective_charge_mean_squared_displacement,
    fit_tracer_msd_window,
    msd_log_slope,
    multi_origin_tracer_mean_squared_displacement,
    tracer_mean_squared_displacement,
)

CUBIC = np.diag([10.0, 10.0, 10.0])
SKEWED = np.array([[10.0, 0.0, 0.0], [4.0, 9.0, 0.0], [-2.0, 3.0, 8.0]])
# Larger than any buffer that is allowed before the memory request, and harmless if one is made.
_LONG = 2_000


def _deny_memory(monkeypatch) -> list[int]:
    """Refuse every request, fail on earlier large arrays, and return the requested bytes."""

    requests: list[int] = []

    def deny(*, additional_bytes: int) -> int:
        requests.append(additional_bytes)
        raise MemoryError("budget exhausted")

    def guard(name: str, size_of) -> None:
        original = getattr(np, name)

        def guarded(value, *args, **kwargs):
            if size_of(value) > _LONG // 2:
                pytest.fail(f"np.{name} made a large array before the memory request")
            return original(value, *args, **kwargs)

        monkeypatch.setattr(np, name, guarded)

    monkeypatch.setattr(_admission, "admit", deny)
    guard("empty", np.prod)
    guard("array", np.size)
    guard("arange", int)
    return requests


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
    for particles in ([0.0], [True, False], [0, np.array(True)]):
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
    # A finite move can still have a length or a mean square beyond float64.
    with pytest.raises(ValueError, match="frame 1 step norm overflowed"):
        run([frame, frame + 1e160])
    far = [np.array([[1e154 * number, 0.0, 0.0]]) for number in range(3)]
    with pytest.raises(ValueError, match="frame 2 mean squared displacement overflowed"):
        run(far)


def _numbered_frames(n_frames: int, taken: list[int]):
    for number in range(n_frames):
        taken.append(number)
        yield np.full((4, 3), 0.5 * number)


def test_first_origin_requests_memory_before_it_copies_a_frame(monkeypatch):
    requests = _deny_memory(monkeypatch)

    def fail(*_args):
        pytest.fail("copied before the memory request")

    monkeypatch.setattr(displacement_module, "_selected_coordinates", fail)
    monkeypatch.setattr(displacement_module, "_materialize_range", fail)
    for particles in (None, range(2), [0, 1]):
        taken: list[int] = []
        with pytest.raises(MemoryError, match="budget exhausted"):
            tracer_mean_squared_displacement(
                _numbered_frames(3, taken), cell=None, particles=particles
            )
        assert taken == [0]
    assert len(requests) == 3
    # The shape of the first frame is enough to refuse a range, and no index list holds rows.
    with pytest.raises(ValueError, match="particles contains an index outside"):
        tracer_mean_squared_displacement([np.zeros((4, 3))], cell=None, particles=range(5))
    monkeypatch.setattr(np, "asarray", fail)
    for rows in ([np.arange(3)] * 2, [[0, 1]] * 2, [range(2)]):
        with pytest.raises(ValueError, match="particles must be a non-empty one-dimensional"):
            tracer_mean_squared_displacement([], cell=None, particles=rows)
    assert len(requests) == 3


class _WrongLength:
    def __init__(self, stated: int, n_frames: int) -> None:
        self.stated, self.n_frames = stated, n_frames

    def __len__(self) -> int:
        return self.stated

    def __iter__(self):
        return _numbered_frames(self.n_frames, [])


def test_first_origin_grows_its_results_only_after_another_request(monkeypatch):
    monkeypatch.setattr(displacement_module, "_STREAM_FRAMES", 4)
    requests: list[int] = []
    allowed = [10]

    def admit(*, additional_bytes: int) -> None:
        requests.append(additional_bytes)
        if len(requests) > allowed[0]:
            raise MemoryError("budget exhausted")

    monkeypatch.setattr(_admission, "admit", admit)
    # A list and an array know their length. A stream starts with 4 results and doubles them.
    for frames, n_requests in (
        (list(_numbered_frames(10, [])), 1),
        (np.stack(list(_numbered_frames(10, []))), 1),
        (_numbered_frames(4, []), 1),
        (_numbered_frames(10, []), 3),
        (_WrongLength(3, 10), 3),
        (_WrongLength(40, 10), 1),
        (_WrongLength(0, 10), 5),
    ):
        requests.clear()
        result = tracer_mean_squared_displacement(frames, cell=None)
        expected = 0.75 * np.arange(len(result.mean_squared)) ** 2
        np.testing.assert_allclose(result.mean_squared, expected, rtol=1e-14)
        assert len(requests) == n_requests
        # The result owns exactly its numbers.
        assert result.mean_squared.base is None and not result.mean_squared.flags.writeable

    requests.clear()
    allowed[0] = 1
    taken: list[int] = []
    with pytest.raises(MemoryError, match="budget exhausted"):
        tracer_mean_squared_displacement(_numbered_frames(10, taken), cell=None)
    # Four results fit. The fifth frame needs eight, next to the four and the work of one frame.
    assert taken == [0, 1, 2, 3, 4]
    assert requests[1] - requests[0] == 16 * (8 - 4)


def _direct_multi_origin_msd(
    unwrapped: np.ndarray,
    lags: list[int],
    *,
    particles: list[int] | None = None,
    drift_reference: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    tracers = unwrapped if particles is None else unwrapped[:, particles, :]
    if drift_reference is not None:
        tracers = tracers - np.mean(unwrapped[:, drift_reference, :], axis=1, keepdims=True)
    n_frames = unwrapped.shape[0]
    counts = np.array([n_frames - lag for lag in lags], dtype=np.int64)
    msd = np.empty(len(lags), dtype=np.float64)
    for idx, lag in enumerate(lags):
        if lag == 0:
            msd[idx] = 0.0
        else:
            diffs = tracers[lag:] - tracers[:-lag]
            msd[idx] = float(np.mean(np.sum(diffs * diffs, axis=-1)))
    return counts, msd


@pytest.mark.parametrize("matrix", [CUBIC, SKEWED], ids=["cubic", "skewed"])
@pytest.mark.parametrize("as_mlx", [False, True], ids=["numpy", "mlx"])
def test_multi_origin_msd_matches_direct_sum_across_periodic_crossings(matrix, as_mlx):
    rng = np.random.default_rng(11)
    # Biased random walk crosses multiple boundaries while staying well inside half a cell.
    steps = np.array([1.2, -0.7, 0.5]) + rng.uniform(-0.35, 0.35, size=(36, 4, 3))
    path = np.concatenate([np.zeros((1, 4, 3)), np.cumsum(steps, axis=0)], axis=0)
    path += np.array([9.2, 8.7, 7.6])
    assert np.ptp(np.floor(path @ np.linalg.inv(matrix)), axis=0).max() >= 3

    wrapped = [_wrap(frame, matrix) for frame in path]
    if as_mlx:
        wrapped = [mx.array(frame, dtype=mx.float32) for frame in wrapped]

    lags = [0, 1, 3, 7, 12, len(wrapped) - 1]
    result = multi_origin_tracer_mean_squared_displacement(
        wrapped,
        frame_interval=0.25,
        lags=lags,
        cell=Cell(matrix),
        particles=[2, 0],
    )
    assert isinstance(result, MultiOriginTracerDisplacement)
    expected_counts, expected_msd = _direct_multi_origin_msd(path, lags, particles=[2, 0])
    np.testing.assert_allclose(result.lag_times, np.array(lags) * 0.25, atol=0.0, rtol=0.0)
    np.testing.assert_array_equal(result.origin_counts, expected_counts)
    tol = 1e-4 if as_mlx else 1e-11
    np.testing.assert_allclose(result.mean_squared, expected_msd, rtol=tol, atol=tol)
    assert result.mean_squared[0] == 0.0
    first_origin = tracer_mean_squared_displacement(
        wrapped, cell=Cell(matrix), particles=[2, 0]
    )
    np.testing.assert_allclose(first_origin.mean_squared[-1], result.mean_squared[-1], rtol=1e-12)
    assert first_origin.largest_step == pytest.approx(result.largest_step, abs=1e-12)
    expected_step = float(np.max(np.linalg.norm(steps[:, [2, 0], :], axis=-1)))
    assert result.largest_step == pytest.approx(expected_step, abs=1e-4 if as_mlx else 1e-12)
    assert not result.lag_times.flags.writeable
    assert not result.origin_counts.flags.writeable
    assert not result.mean_squared.flags.writeable

    # Unwrapped input and non-monotonic lag order match the exact same direct sum.
    unordered = [7, 0, 2]
    unwrapped = multi_origin_tracer_mean_squared_displacement(
        path,
        frame_interval=2.0,
        lags=unordered,
        cell=None,
        particles=[0, 2],
    )
    u_counts, u_msd = _direct_multi_origin_msd(path, unordered, particles=[0, 2])
    np.testing.assert_allclose(unwrapped.lag_times, [14.0, 0.0, 4.0])
    np.testing.assert_array_equal(unwrapped.origin_counts, u_counts)
    np.testing.assert_allclose(unwrapped.mean_squared, u_msd, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("cell_matrix", "half_edge", "delta", "expected_lag2"),
    [
        (np.diag([8.0, 8.0, 8.0]), 4.0, 1e-8, (-3.0 + 1e-8) ** 2),
        (np.diag([8.0, 8.0, 8.0]), 4.0, -1e-8, (5.0 - 1e-8) ** 2),
        (SKEWED, 5.0, 1e-8, (-4.0 + 1e-8) ** 2),
        (SKEWED, 5.0, -1e-8, (6.0 - 1e-8) ** 2),
    ],
    ids=["cubic-above-half", "cubic-below-half", "skew-above-half", "skew-below-half"],
)
def test_multi_origin_unwrapping_preserves_float64_precision_across_bisector(
    cell_matrix, half_edge, delta, expected_lag2
):
    # FP32 collapses half_edge +/- 1e-8 onto the exact bisector and picks the wrong image.
    xs = (0.0, half_edge + delta, half_edge + 1.0 + delta)
    frames = [np.array([[x, 0.0, 0.0]], dtype=np.float64) for x in xs]
    result = multi_origin_tracer_mean_squared_displacement(
        frames,
        frame_interval=0.5,
        lags=[0, 1, 2],
        cell=Cell(cell_matrix),
    )
    np.testing.assert_allclose(result.mean_squared[2], expected_lag2, rtol=1e-12, atol=1e-12)
    assert result.largest_step == pytest.approx(half_edge - abs(delta), abs=1e-12)
    # First-origin MSD shares the same float64 unwrapping and matches lag N-1 exactly.
    first_origin = tracer_mean_squared_displacement(frames, cell=Cell(cell_matrix))
    np.testing.assert_allclose(first_origin.mean_squared[-1], result.mean_squared[2], rtol=1e-12)
    assert first_origin.largest_step == pytest.approx(result.largest_step, abs=1e-12)

    # The drift reference group uses the exact same float64 minimum-image unwrapping.
    ref_frames = [np.array([[0.0, 0.0, 0.0], [x, 0.0, 0.0]], dtype=np.float64) for x in xs]
    ref_result = multi_origin_tracer_mean_squared_displacement(
        ref_frames,
        frame_interval=0.5,
        lags=[0, 2],
        cell=Cell(cell_matrix),
        particles=[0],
        drift_reference=[1],
    )
    np.testing.assert_allclose(ref_result.mean_squared[1], expected_lag2, rtol=1e-12, atol=1e-12)


def _box_with_added_rows(multiple: int) -> np.ndarray:
    """Return a cubic cell whose second row also holds whole multiples of the first."""

    return np.array([[8.0, 0.0, 0.0], [8.0 * multiple, 8.0, 0.0], [0.0, 0.0, 8.0]])


@pytest.mark.parametrize("multiple", [0, 5, -5])
def test_displacements_do_not_depend_on_the_cell_vectors(multiple):
    matrix = _box_with_added_rows(multiple)
    cell = Cell(matrix)
    # Two mobile atoms and two reference atoms, each step below half of the edge.
    steps = np.array([[0.0, 3.2, 0.0], [0.5, 3.0, -1.0], [0.2, 0.4, 0.0], [-0.2, 1.2, 0.4]])
    start = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [4.0, 4.0, 4.0], [7.0, 6.0, 5.0]])
    # The same atoms may be stored in any periodic copy.
    copies = np.array([[0, 0, 0], [1, -2, 0], [0, 3, 1], [2, 0, -1]]) @ matrix
    frames = [start, start + steps + copies]
    run = {"frame_interval": 1.0, "lags": [0, 1], "cell": cell}

    first = tracer_mean_squared_displacement(frames, cell=cell, particles=[0])
    np.testing.assert_allclose(first.mean_squared, [0.0, 10.24], rtol=1e-12, atol=1e-12)
    assert first.largest_step == pytest.approx(3.2, abs=1e-12)
    single = multi_origin_tracer_mean_squared_displacement(frames, particles=[0], **run)
    np.testing.assert_allclose(single.mean_squared, [0.0, 10.24], rtol=1e-12, atol=1e-12)
    assert single.largest_step == pytest.approx(3.2, abs=1e-12)

    # Reference weights 1 and 3 give a drift of (-0.1, 1.0, 0.3).
    weighted = multi_origin_tracer_mean_squared_displacement(
        frames,
        particles=[0],
        drift_reference=[2, 3],
        drift_reference_weights=[1.0, 3.0],
        **run,
    )
    assert weighted.mean_squared[1] == pytest.approx(0.1**2 + 2.2**2 + 0.3**2, rel=1e-12)

    # Charges 1 and -2 give a cross term of -4 times the product of the two steps, 9.6.
    charged = collective_charge_mean_squared_displacement(
        frames, charges=[1.0, -2.0], particles=[0, 1], **run
    )
    own = 10.24 + 4.0 * (0.5**2 + 3.0**2 + 1.0**2)
    assert charged.self_mean_squared[1] == pytest.approx(own, rel=1e-12)
    assert charged.cross_mean_squared[1] == pytest.approx(-38.4, rel=1e-12)
    assert charged.total_mean_squared[1] == pytest.approx(own - 38.4, rel=1e-12)


ROTATION = np.array([[2.0, -1.0, 2.0], [2.0, 2.0, -1.0], [-1.0, 2.0, 2.0]]) / 3.0


@pytest.mark.parametrize(
    "matrix",
    [
        pytest.param(np.array([[1, 0, 0], [4, 1, 0], [0, 0, 1]]) @ SKEWED @ ROTATION, id="plus"),
        pytest.param(np.array([[1, 0, 0], [-4, 1, 0], [2, 3, 1]]) @ SKEWED @ ROTATION, id="minus"),
        pytest.param(np.array([[3.0, 0.0, 0.0], [1.5, 2.6, 0.0], [1.0, 1.0, 40.0]]), id="slab"),
    ],
)
def test_the_unwrapped_step_is_the_shortest_of_every_image_within_reach(matrix):
    cell = Cell(matrix)
    matrix = np.asarray(cell.matrix, dtype=np.float64)
    inverse = np.linalg.inv(matrix)
    n_beyond = 0
    for fraction in np.random.default_rng(5).uniform(-3.0, 3.0, (25, 3)):
        step = fraction @ matrix
        result = tracer_mean_squared_displacement([np.zeros((1, 3)), step[None]], cell=cell)
        # Every image up to this length lies within these shifts of the declared vectors.
        reach = result.largest_step * (1.0 + 1e-9)
        extent = reach * np.linalg.norm(inverse, axis=0)
        ranges = [
            np.arange(np.ceil(-extent[i] - fraction[i]), np.floor(extent[i] - fraction[i]) + 1)
            for i in range(3)
        ]
        shifts = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 3)
        lengths = np.linalg.norm(step + shifts @ matrix, axis=1)
        assert result.largest_step == pytest.approx(np.min(lengths), rel=1e-9)
        n_beyond += result.largest_step > 1.5 / np.max(np.linalg.norm(inverse, axis=0))
    # Several steps exceed the bound that the declared vectors alone could certify.
    assert n_beyond >= 5


def test_cells_and_steps_beyond_float64_are_refused():
    far = Cell([[8.0, 0.0, 0.0], [8.0e11, 8.0, 0.0], [0.0, 0.0, 8.0]])
    sheared = Cell(_box_with_added_rows(5))
    still = np.zeros((1, 3))
    runs = (
        lambda frames, cell: tracer_mean_squared_displacement(frames, cell=cell),
        lambda frames, cell: multi_origin_tracer_mean_squared_displacement(
            frames, frame_interval=1.0, lags=[0, 1], cell=cell
        ),
        lambda frames, cell: collective_charge_mean_squared_displacement(
            frames, charges=[1.0], frame_interval=1.0, lags=[0, 1], cell=cell
        ),
    )
    for run in runs:
        with pytest.raises(ValueError, match="too skewed"):
            run([still, still], far)
        with pytest.raises(ValueError, match="frame 1 moved too far to unwrap in float64"):
            run([still, still + 1e20], sheared)
        with pytest.raises(ValueError, match="non-finite"):
            run([still, still + np.nan], sheared)


def test_multi_origin_drift_is_kept_by_default_and_removed_only_with_reference():
    rng = np.random.default_rng(19)
    n_frames = 25
    # Two mobile tracers (0, 1), three host framework atoms (2, 3, 4), one NaN spectator (5).
    relative_steps = np.zeros((n_frames - 1, 5, 3), dtype=np.float64)
    relative_steps[:, :2, :] = np.array([0.35, -0.25, 0.15]) + rng.uniform(
        -0.2, 0.2, size=(n_frames - 1, 2, 3)
    )
    relative_steps[:, 2:5, :] = rng.uniform(-0.08, 0.08, size=(n_frames - 1, 3, 3))
    drift_steps = np.broadcast_to(np.array([1.2, -0.8, 0.6]), (n_frames - 1, 1, 3))
    total_steps = relative_steps + drift_steps
    path = np.concatenate([np.zeros((1, 5, 3)), np.cumsum(total_steps, axis=0)], axis=0)
    path += np.array(
        [[1.0, 2.0, 3.0], [8.5, 7.5, 6.5], [0.2, 8.8, 1.1], [9.7, 0.3, 7.8], [4.0, 4.0, 4.0]]
    )
    # Both tracers and reference atoms cross skewed cell boundaries multiple times.
    assert np.ptp(np.floor(path[:, 2:5, :] @ np.linalg.inv(SKEWED)), axis=0).max() >= 2

    frames = []
    for frame in path:
        full = np.empty((6, 3), dtype=np.float64)
        full[:5] = _wrap(frame, SKEWED)
        full[5] = np.nan
        frames.append(full)

    lags = [0, 1, 4, 9]
    raw = multi_origin_tracer_mean_squared_displacement(
        frames,
        frame_interval=0.1,
        lags=lags,
        cell=Cell(SKEWED),
        particles=[0, 1],
    )
    _, raw_expected = _direct_multi_origin_msd(path, lags, particles=[0, 1])
    np.testing.assert_allclose(raw.mean_squared, raw_expected, rtol=1e-11, atol=1e-11)

    corrected = multi_origin_tracer_mean_squared_displacement(
        frames,
        frame_interval=0.1,
        lags=lags,
        cell=Cell(SKEWED),
        particles=[0, 1],
        drift_reference=[2, 3, 4],
    )
    counts_expected, corr_expected = _direct_multi_origin_msd(
        path, lags, particles=[0, 1], drift_reference=[2, 3, 4]
    )
    np.testing.assert_array_equal(corrected.origin_counts, counts_expected)
    np.testing.assert_allclose(corrected.mean_squared, corr_expected, rtol=1e-11, atol=1e-11)
    # Default leaves drift in, so it differs sharply from reference-subtracted MSD.
    assert raw.mean_squared[-1] > 4.0 * corrected.mean_squared[-1]
    assert corrected.largest_step == pytest.approx(
        float(np.max(np.linalg.norm(total_steps, axis=-1))), abs=1e-12
    )

    # Explicit self-reference removes rigid collective motion cleanly when requested.
    base_pair = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    rigid = [_wrap(base_pair + t * np.array([1.5, 0.5, 0.0]), CUBIC) for t in range(10)]
    self_sub = multi_origin_tracer_mean_squared_displacement(
        rigid,
        frame_interval=1.0,
        lags=[0, 1, 5],
        cell=Cell(CUBIC),
        particles=[0, 1],
        drift_reference=[0, 1],
    )
    np.testing.assert_allclose(self_sub.mean_squared, [0.0, 0.0, 0.0], atol=1e-14)


def test_multi_origin_streams_generators_reused_buffers_and_lag_zero_only():
    alive: list[weakref.ref] = []
    most_alive = 0

    def separate_frames():
        nonlocal most_alive
        alive.clear()
        for t in range(60):
            most_alive = max(most_alive, sum(ref() is not None for ref in alive))
            frame = np.full((4, 3), 0.2 * t, dtype=np.float64)
            alive.append(weakref.ref(frame))
            yield frame

    def one_buffer():
        buffer = np.zeros((4, 3), dtype=np.float64)
        for t in range(60):
            buffer[:] = 0.2 * t
            buffer[3] = np.nan
            yield buffer

    lags = range(0, 11, 5)
    expected = 3.0 * (0.2 * np.array(list(lags), dtype=np.float64)) ** 2
    expected_counts = np.array([60 - lag for lag in lags], dtype=np.int64)
    for source in (separate_frames, one_buffer):
        result = multi_origin_tracer_mean_squared_displacement(
            source(),
            frame_interval=0.5,
            lags=lags,
            cell=None,
            particles=[0, 2],
        )
        np.testing.assert_array_equal(result.origin_counts, expected_counts)
        np.testing.assert_allclose(result.mean_squared, expected, atol=1e-12)
    assert most_alive <= 2

    # Lag 0 alone works even on a single-frame trajectory.
    single = multi_origin_tracer_mean_squared_displacement(
        [np.zeros((2, 3))],
        frame_interval=0.25,
        lags=[0],
        cell=None,
    )
    np.testing.assert_array_equal(single.origin_counts, [1])
    np.testing.assert_allclose(single.lag_times, [0.0])
    np.testing.assert_allclose(single.mean_squared, [0.0])
    assert single.largest_step == 0.0


def test_multi_origin_checks_admission_once_and_refuses_before_large_allocation(monkeypatch):
    calls: list[int] = []

    def record(*, additional_bytes: int) -> int:
        calls.append(additional_bytes)
        return additional_bytes

    monkeypatch.setattr(_admission, "admit", record)
    for n_frames in (12, 30):
        frames = [np.full((3, 3), 0.1 * t) for t in range(n_frames)]
        multi_origin_tracer_mean_squared_displacement(
            frames,
            frame_interval=1.0,
            lags=[0, 1, 4],
            cell=None,
            particles=[0, 1],
        )
    # Admission is checked once per call (never per frame) and depends on max_lag, not length.
    assert len(calls) == 2
    assert calls[0] == calls[1] > 0
    # Triclinic unwrapping and a reference group raise the simultaneous workspace estimate.
    multi_origin_tracer_mean_squared_displacement(
        [np.full((3, 3), 0.1 * t) for t in range(6)],
        frame_interval=1.0,
        lags=[0, 1, 4],
        cell=Cell(SKEWED),
        particles=[0, 1],
        drift_reference=[2],
    )
    assert len(calls) == 3
    assert calls[2] > calls[0]

    long_frame = np.broadcast_to(np.zeros(3, dtype=np.float64), (_LONG, 3))
    small_frame = np.zeros((2, 3), dtype=np.float64)
    requests = _deny_memory(monkeypatch)

    def stream(first: np.ndarray, counter: list[int]):
        for _ in range(3):
            counter[0] += 1
            yield first

    # Bytes that the retained displacements and the arrays over the lags need at the very least.
    for frame0, lags, particles, least in (
        (small_frame, [0, _LONG], [0, 1], 24 * 2 * (_LONG + 1)),
        (small_frame, range(_LONG), [0, 1], (24 * 2 + 5 * 8) * _LONG),
        (long_frame, [0, 1], None, 24 * (2 + 3) * _LONG),
    ):
        consumed = [0]
        with pytest.raises(MemoryError, match="budget exhausted"):
            multi_origin_tracer_mean_squared_displacement(
                stream(frame0, consumed),
                frame_interval=1.0,
                lags=lags,
                cell=None,
                particles=particles,
            )
        assert consumed == [1]
        assert least < requests[-1] < 3 * least


def _direct_tensors(moved: np.ndarray, lags: list[int], *, common: bool):
    """Return the counts, mean outer products and fourth powers from plain differences."""

    counts = [len(moved) - (max(lags) if common else lag) for lag in lags]
    differences = [
        moved[lag : lag + count] - moved[:count] for lag, count in zip(lags, counts, strict=True)
    ]
    outer = [np.einsum("fni,fnj->ij", d, d) / (d.shape[0] * d.shape[1]) for d in differences]
    return counts, np.stack(outer), [np.mean(np.sum(d * d, axis=-1) ** 2) for d in differences]


@pytest.mark.parametrize("matrix", [CUBIC, SKEWED], ids=["cubic", "skewed"])
def test_common_origins_and_tensor_match_plain_differences(matrix):
    # Two tracers on curved paths, two reference atoms that share the drift, and one unused atom.
    time = np.arange(14.0)[:, None]
    path = np.empty((14, 5, 3))
    path[:, 0] = [9.0, 1.0, 5.0] + np.hstack([0.06 * time**2, -0.4 * time, np.sin(time)])
    path[:, 1] = [2.0, 8.5, 0.5] + np.hstack([0.3 * time, 0.003 * time**3, -0.05 * time**2])
    path[:, 2] = [5.0, 5.0, 5.0] + 0.2 * np.sin(2.0 * time)
    path[:, 3] = [1.0, 9.0, 9.5] - 0.1 * np.cos(time)
    path[:, :4] += time[:, None] * [0.9, -0.6, 0.3]
    path[:, 4] = np.nan
    # Every step is below half of the shortest edge, so unwrapping is unique.
    assert np.nanmax(np.linalg.norm(np.diff(path, axis=0), axis=-1)) < 3.0
    assert np.ptp(np.floor(path[:, :4] @ np.linalg.inv(matrix)), axis=0).max() >= 1
    relative = path[:, [1, 0]] - np.mean(path[:, 2:4], axis=1, keepdims=True)

    def one_buffer(n_frames=14):
        buffer = np.empty((5, 3))
        for frame in path[:n_frames]:
            buffer[:] = _wrap(frame, matrix)
            yield buffer

    lags = [5, 0, 2, 9]
    run = {"frame_interval": 0.5, "cell": Cell(matrix), "particles": [1, 0]}
    run["drift_reference"] = [2, 3]
    results = {}
    for mode in ("all", "common"):
        result = multi_origin_tracer_mean_squared_displacement(
            one_buffer(),
            lags=lags,
            origin_mode=mode,
            return_tensor=True,
            return_fourth_moment=True,
            **run,
        )
        counts, tensors, fourth = _direct_tensors(relative, lags, common=mode == "common")
        np.testing.assert_array_equal(result.origin_counts, counts)
        np.testing.assert_allclose(result.displacement_tensor, tensors, rtol=1e-11, atol=1e-11)
        trace = np.trace(result.displacement_tensor, axis1=1, axis2=2)
        np.testing.assert_allclose(result.mean_squared, trace, rtol=1e-14)
        assert not np.any(result.displacement_tensor[1]) and result.mean_squared[1] == 0.0
        assert not result.displacement_tensor.flags.writeable
        np.testing.assert_allclose(result.mean_fourth_power, fourth, rtol=1e-11)
        squared = np.where(np.array(lags) > 0, trace, np.nan)
        expected = 3.0 * np.array(fourth) / (5.0 * squared**2) - 1.0
        np.testing.assert_allclose(result.non_gaussian_parameter, expected, rtol=1e-11)
        results[mode] = result
    assert results["common"].origin_counts.tolist() == [5] * 4
    # The longest lag has the same origins in both modes, and the shorter ones do not.
    ratio = results["common"].mean_squared[[0, 2, 3]] / results["all"].mean_squared[[0, 2, 3]]
    assert ratio[2] == 1.0 and np.all(np.abs(ratio[:2] - 1.0) > 0.05)

    default = multi_origin_tracer_mean_squared_displacement(one_buffer(), lags=lags, **run)
    np.testing.assert_array_equal(default.mean_squared, results["all"].mean_squared)
    np.testing.assert_array_equal(default.origin_counts, results["all"].origin_counts)
    assert default.displacement_tensor is None and default.origin_mode == "all"
    assert default.mean_fourth_power is None and default.non_gaussian_parameter is None
    assert results["common"].origin_mode == "common"

    # One common origin is enough, and lag 0 alone has every frame as its origin.
    first = multi_origin_tracer_mean_squared_displacement(
        one_buffer(10), lags=lags, origin_mode="common", **run
    )
    assert first.origin_counts.tolist() == [1] * 4
    moved = np.sum((relative[lags] - relative[0]) ** 2, axis=-1)
    np.testing.assert_allclose(first.mean_squared, np.mean(moved, axis=1), rtol=1e-11)
    with pytest.raises(ValueError, match="requires at least 10"):
        multi_origin_tracer_mean_squared_displacement(
            one_buffer(9), lags=lags, origin_mode="common", **run
        )
    still = multi_origin_tracer_mean_squared_displacement(
        one_buffer(), lags=[0], origin_mode="common", return_tensor=True, **run
    )
    assert still.origin_counts.tolist() == [14]
    np.testing.assert_array_equal(still.displacement_tensor, np.zeros((1, 3, 3)))


def test_tensor_separates_directions_with_the_same_scalar_displacement():
    distance = np.array([0.0, 1.0, 1.5, 3.5, 3.0, 5.0])
    oblique = np.array([2.0, -1.0, 2.0]) / 3.0
    directions = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], oblique])
    path = distance[:, None, None] * directions
    lags = [0, 1, 3]

    def moments(frames, particle):
        return multi_origin_tracer_mean_squared_displacement(
            frames,
            frame_interval=1.0,
            lags=lags,
            cell=None,
            particles=[particle],
            return_tensor=True,
        )

    squared = [np.mean((distance[lag:] - distance[: len(distance) - lag]) ** 2) for lag in lags]
    for particle, direction in enumerate(directions):
        result = moments(path, particle)
        np.testing.assert_allclose(result.mean_squared, squared, rtol=1e-14)
        expected = np.multiply.outer(squared, np.outer(direction, direction))
        np.testing.assert_allclose(result.displacement_tensor, expected, atol=1e-14)
        # A rotation of the coordinates turns the tensor and leaves its trace.
        turned = moments(path @ ROTATION.T, particle)
        np.testing.assert_allclose(
            turned.displacement_tensor, ROTATION @ expected @ ROTATION.T, atol=1e-13
        )
        np.testing.assert_allclose(turned.mean_squared, squared, rtol=1e-14)
    # The last path is oblique. Its negative cross terms carry the motion along its own direction.
    tensor = moments(path, 2).displacement_tensor
    assert tensor[1, 0, 1] < 0.0 < tensor[1, 0, 2]
    normal = np.einsum("i,kij,j->k", oblique, tensor, oblique)
    np.testing.assert_allclose(normal, squared, rtol=1e-14)
    in_plane = np.trace(tensor, axis1=1, axis2=2) - normal
    np.testing.assert_allclose(in_plane, 0.0, atol=1e-14)


def _fourth_moment(path, lags=(1,), **options):
    return multi_origin_tracer_mean_squared_displacement(
        np.asarray(path, dtype=np.float64),
        frame_interval=1.0,
        lags=lags,
        cell=None,
        return_fourth_moment=True,
        **options,
    )


def test_fourth_moment_tells_equal_moves_from_one_long_move():
    start = np.zeros((2, 3))
    equal = _fourth_moment([start, [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]])
    single = _fourth_moment([start, [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]]])
    assert equal.mean_squared[0] == single.mean_squared[0] == 1.0
    assert (equal.mean_fourth_power[0], single.mean_fourth_power[0]) == (1.0, 2.0)
    assert equal.non_gaussian_parameter[0] == pytest.approx(-0.4, abs=1e-15)
    assert single.non_gaussian_parameter[0] == pytest.approx(0.2, abs=1e-15)

    # Steps of 1 and 3 for one tracer and of 1 and 1 for the other. Averages over all four steps
    # give 3 and 21, so the parameter is 0.4. The mean over both origins would be -0.208.
    path = np.zeros((3, 2, 3))
    path[:, 0, 1], path[:, 1, 2] = [0.0, 1.0, 4.0], [0.0, 1.0, 2.0]
    every = _fourth_moment(path, [2, 0, 1])
    np.testing.assert_allclose(every.mean_squared, [10.0, 0.0, 3.0], rtol=1e-15)
    np.testing.assert_allclose(every.mean_fourth_power, [136.0, 0.0, 21.0], rtol=1e-15)
    np.testing.assert_allclose(every.non_gaussian_parameter, [-0.184, np.nan, 0.4], rtol=1e-14)
    first = _fourth_moment(path, [2, 0, 1], origin_mode="common")
    np.testing.assert_allclose(first.non_gaussian_parameter, [-0.184, np.nan, -0.4], rtol=1e-14)
    for array in (every.mean_fourth_power, every.non_gaussian_parameter):
        assert array.dtype == np.float64 and not array.flags.writeable


def test_fourth_moment_outside_float64_is_not_taken_for_rest():
    rest = _fourth_moment(np.ones((3, 2, 3)), [0, 1])
    assert not rest.mean_squared.any() and not rest.mean_fourth_power.any()
    assert np.isnan(rest.non_gaussian_parameter).all()

    def moves(*lengths):
        path = np.zeros((len(lengths) + 1, 1, 3))
        path[1:, 0, 0] = lengths
        return path

    with pytest.raises(ValueError, match="frame 1 fourth power .* overflowed"):
        _fourth_moment(moves(1e80))
    # The square is a number in the first case and zero in the second.
    for length in (1e-90, 1e-170):
        with pytest.raises(ValueError, match="underflowed"):
            _fourth_moment(moves(length))
        # Next to an ordinary step the lost part is far below the rounding of the average.
        mixed = _fourth_moment(moves(length, 1.0))
        assert mixed.mean_fourth_power[0] == 0.5
        assert mixed.non_gaussian_parameter[0] == pytest.approx(0.2, abs=1e-15)


def test_origin_and_tensor_options_are_checked_and_counted_in_one_request(monkeypatch):
    taken = [0]

    def stream(n_frames=3):
        for number in range(n_frames):
            taken[0] += 1
            yield np.full((2, 3), 0.1 * number)

    def run(lags, **options):
        return multi_origin_tracer_mean_squared_displacement(
            stream(), frame_interval=1.0, lags=lags, cell=None, **options
        )

    for options, error in (
        ({"origin_mode": "first"}, ValueError),
        ({"origin_mode": None}, TypeError),
        ({"return_tensor": 1}, TypeError),
        ({"return_tensor": None}, TypeError),
        ({"return_fourth_moment": 1}, TypeError),
    ):
        with pytest.raises(error, match=next(iter(options))):
            run([0, 1], **options)
    assert taken == [0]

    calls: list[int] = []
    with monkeypatch.context() as patch:
        patch.setattr(_admission, "admit", lambda **sizes: calls.append(sizes["additional_bytes"]))
        for options in (
            {},
            {"origin_mode": "common"},
            {"return_tensor": True},
            {"return_fourth_moment": True},
        ):
            run([0, 1], **options)
    # The origins cost nothing, and the tensor adds one matrix for each lag and one product.
    assert len(calls) == 4 and calls[1] == calls[0] and calls[2] - calls[0] == 72 * 3
    # The fourth moment needs one number for each of two tracers and 20 bytes for each lag.
    assert calls[3] - calls[0] == 8 * 2 + 20 * 2

    requests = _deny_memory(monkeypatch)
    taken[0] = 0
    for options in ({}, {"return_tensor": True}):
        with pytest.raises(MemoryError, match="budget exhausted"):
            run(range(_LONG), **options)
    assert taken == [2] and requests[1] - requests[0] == 72 * (_LONG + 1)


def test_multi_origin_estimate_grows_with_each_dimension_at_any_size():
    # Integers alone, so a size of a billion costs nothing.
    sizes = {"window": 5, "n_tracers": 7, "n_tracked": 7, "n_ref": 0, "n_lags": 3}
    flags = {"periodic": False, "triclinic": False}
    estimate = displacement_module._multi_origin_workspace_bytes
    small = estimate(**sizes, **flags)
    for name, bytes_each in (("window", 24 * 7), ("n_tracers", 24 * 5), ("n_lags", 5 * 8)):
        large = estimate(**(sizes | {name: 10**9}), **flags)
        assert large - small >= bytes_each * (10**9 - sizes[name])


def test_multi_origin_invalid_inputs_and_insufficient_sampling():
    frame = np.zeros((3, 3), dtype=np.float64)
    bad = frame.copy()
    bad[2, 0] = np.nan

    def run(
        frames,
        *,
        frame_interval=0.5,
        lags=(0, 1),
        cell=None,
        particles=None,
        drift_reference=None,
    ):
        return multi_origin_tracer_mean_squared_displacement(
            frames,
            frame_interval=frame_interval,
            lags=lags,
            cell=cell,
            particles=particles,
            drift_reference=drift_reference,
        )

    for interval in (0, 0.0, -0.5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="frame_interval"):
            run([frame, frame], frame_interval=interval)
    for interval in (True, False, "0.5", None):
        with pytest.raises(TypeError, match="frame_interval"):
            run([frame, frame], frame_interval=interval)
    with pytest.raises(ValueError, match="overflow"):
        run([frame, frame], frame_interval=1e308, lags=[0, 10])

    for bad_lags in (
        [],
        range(0),
        range(-1, 2),
        [[0, 1]],
        [-1, 0],
        [1, 1],
        np.array([0, 2**63], dtype=np.uint64),
    ):
        with pytest.raises(ValueError, match="lags"):
            run([frame, frame], lags=bad_lags)
    for bad_lags in ([0.0], [True], [0, True], "01"):
        with pytest.raises(TypeError, match="lags"):
            run([frame, frame], lags=bad_lags)

    # Insufficient frames for the requested maximum lag.
    with pytest.raises(ValueError, match="at least one frame"):
        run([], lags=[0])
    with pytest.raises(ValueError, match="requires at least 2"):
        run([frame], lags=[0, 1])
    with pytest.raises(ValueError, match="requires at least 5"):
        run([frame, frame, frame, frame], lags=[0, 2, 4])

    for bad_ref in ([], [-1], [0, 0], [3]):
        with pytest.raises(ValueError, match="drift_reference"):
            run([frame, frame], drift_reference=bad_ref)
    for bad_ref in ([0.0], [True], [0, True]):
        with pytest.raises(TypeError, match="drift_reference"):
            run([frame, frame], drift_reference=bad_ref)
    with pytest.raises(ValueError, match="non-finite"):
        run([frame, bad], particles=[0], drift_reference=[2])
    with pytest.raises(ValueError, match="frame 1 has a different shape"):
        run([frame, np.zeros((4, 3))])
    with pytest.raises(TypeError, match="real"):
        run([frame.astype(complex)], lags=[0])
    with pytest.raises(ValueError, match="frame 1 moved too far to unwrap in float64"):
        run([frame, frame + 1e20], cell=Cell(CUBIC))
    # Finite coordinates whose step norm or squared lag displacement overflows float64.
    with pytest.raises(ValueError, match="overflowed float64"):
        run([np.zeros((1, 3)), np.array([[1e200, 0.0, 0.0]])], lags=[0, 1], cell=None)
    with pytest.raises(ValueError, match="overflowed float64"):
        run(
            [
                np.zeros((1, 3)),
                np.array([[1e154, 0.0, 0.0]]),
                np.array([[2e154, 0.0, 0.0]]),
            ],
            lags=[0, 2],
            cell=None,
        )
    with pytest.raises(TypeError, match="cell"):
        run([frame, frame], cell=[10.0, 10.0, 10.0])


def _msd_curve(
    lag_times: list[float] | np.ndarray,
    mean_squared: list[float] | np.ndarray,
    origin_counts: list[int] | np.ndarray | None = None,
) -> MultiOriginTracerDisplacement:
    times = np.asarray(lag_times, dtype=np.float64)
    counts = (
        np.full(times.shape, 10, dtype=np.int64)
        if origin_counts is None
        else np.asarray(origin_counts, dtype=np.int64)
    )
    return MultiOriginTracerDisplacement(
        lag_times=times,
        origin_counts=counts,
        mean_squared=np.asarray(mean_squared, dtype=np.float64),
        largest_step=0.1,
    )


def test_fit_tracer_msd_window_units_intercept_and_unequal_origin_counts():
    # Unordered grid including t=0, with free intercept 4.5 and D=0.35 in caller units.
    times = np.array([4.0, 0.0, 2.0, 5.0, 1.0, 3.0])
    curve = _msd_curve(times, 4.5 + 6.0 * 0.35 * times)
    fit = fit_tracer_msd_window([curve], time_window=(1.0, 4.0))
    assert isinstance(fit, TracerWindowFit)
    np.testing.assert_array_equal(fit.lag_times, [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(fit.apparent_diffusivities, [0.35], rtol=1e-12)
    np.testing.assert_allclose(fit.intercepts, [4.5], rtol=1e-12)
    assert fit.mean_apparent_diffusivity == pytest.approx(0.35, rel=1e-12)
    assert fit.standard_error is None
    np.testing.assert_allclose(fit.early_apparent_diffusivities, [0.35], rtol=1e-12)
    np.testing.assert_allclose(fit.late_apparent_diffusivities, [0.35], rtol=1e-12)
    for arr in (
        fit.lag_times,
        fit.apparent_diffusivities,
        fit.intercepts,
        fit.early_apparent_diffusivities,
        fit.late_apparent_diffusivities,
    ):
        assert not arr.flags.writeable

    # Rescaling the caller's time unit scales apparent D inversely and leaves intercept fixed.
    scaled = _msd_curve(times * 1000.0, 4.5 + 6.0 * 0.35 * times)
    scaled_fit = fit_tracer_msd_window([scaled], time_window=(1000.0, 4000.0))
    assert scaled_fit.mean_apparent_diffusivity == pytest.approx(0.35e-3, rel=1e-12)
    np.testing.assert_allclose(scaled_fit.intercepts, [4.5], rtol=1e-12)

    # Unequal origin counts never weight points inside OLS or replicas in the mean.
    # For t=[1,2,3,4], y=[6,12,18,26], unweighted OLS slope is 6.6 (D=1.1), not ~1.0.
    t4 = np.array([1.0, 2.0, 3.0, 4.0])
    skewed_counts = _msd_curve(t4, [6.0, 12.0, 18.0, 26.0], [10_000, 10_000, 10_000, 1])
    flat_counts = _msd_curve(t4, [6.0, 12.0, 18.0, 26.0], [5, 5, 5, 5])
    for curve_i in (skewed_counts, flat_counts):
        res = fit_tracer_msd_window([curve_i], time_window=(1.0, 4.0))
        assert res.mean_apparent_diffusivity == pytest.approx(1.1, rel=1e-12)
    heavy = _msd_curve(t4, 6.0 * 1.0 * t4, [10_000, 10_000, 10_000, 10_000])
    light = _msd_curve(t4, 6.0 * 3.0 * t4, [2, 2, 2, 2])
    pair = fit_tracer_msd_window([heavy, light], time_window=(1.0, 4.0))
    assert pair.mean_apparent_diffusivity == pytest.approx(2.0, rel=1e-12)


def test_fit_tracer_msd_window_replicas_signed_slopes_and_ballistic_curvature():
    t5 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    replicas = [
        _msd_curve(t5, 1.0 + 6.0 * 1.0 * t5),
        _msd_curve(t5[::-1], 2.0 + 6.0 * 2.0 * t5[::-1]),
        _msd_curve(t5, 3.0 + 6.0 * 3.0 * t5),
    ]
    fit = fit_tracer_msd_window(replicas, time_window=(1.0, 5.0))
    np.testing.assert_allclose(fit.apparent_diffusivities, [1.0, 2.0, 3.0], rtol=1e-12)
    np.testing.assert_allclose(fit.intercepts, [1.0, 2.0, 3.0], rtol=1e-12)
    assert fit.mean_apparent_diffusivity == pytest.approx(2.0, rel=1e-12)
    assert fit.standard_error == pytest.approx(1.0 / np.sqrt(3.0), rel=1e-12)
    assert fit.mean_early_apparent_diffusivity == pytest.approx(2.0, rel=1e-12)
    assert fit.mean_late_apparent_diffusivity == pytest.approx(2.0, rel=1e-12)

    # Negative slope stays signed without silent censoring.
    neg = fit_tracer_msd_window(
        [_msd_curve(t5, 20.0 - 1.5 * t5)], time_window=(1.0, 5.0)
    )
    assert neg.mean_apparent_diffusivity == pytest.approx(-0.25, rel=1e-12)
    np.testing.assert_allclose(neg.intercepts, [20.0], rtol=1e-12)

    # Ballistic motion MSD(t) = 3 t^2 produces a much steeper late-half apparent slope.
    frames = [np.array([[float(t), float(t), float(t)]]) for t in range(10)]
    ballistic = multi_origin_tracer_mean_squared_displacement(
        frames, frame_interval=1.0, lags=[6, 0, 4, 2, 5, 1, 3], cell=None
    )
    bfit = fit_tracer_msd_window([ballistic], time_window=(1.0, 6.0))
    assert bfit.mean_early_apparent_diffusivity == pytest.approx(2.0, rel=1e-12)
    assert bfit.mean_apparent_diffusivity == pytest.approx(3.5, rel=1e-12)
    assert bfit.mean_late_apparent_diffusivity == pytest.approx(5.0, rel=1e-12)
    assert bfit.mean_late_apparent_diffusivity > bfit.mean_early_apparent_diffusivity


def test_fit_tracer_msd_window_invalid_inputs_and_windows():
    t5 = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    good = _msd_curve(t5, 6.0 * t5)

    with pytest.raises(ValueError, match="at least one"):
        fit_tracer_msd_window([], time_window=(1.0, 4.0))
    for bad_replicas in (good, "abc", [object()]):
        with pytest.raises(TypeError, match="MultiOriginTracerDisplacement"):
            fit_tracer_msd_window(bad_replicas, time_window=(1.0, 4.0))

    for bad_win in ((0.0, 4.0), (-1.0, 4.0), (4.0, 4.0), (4.0, 2.0), (1.0, float("inf")), (1.0,)):
        with pytest.raises(ValueError, match="time_window"):
            fit_tracer_msd_window([good], time_window=bad_win)
    for bad_win in ("14", 1.0, (True, 4.0), ("1.0", 4.0)):
        with pytest.raises(TypeError, match="time_window"):
            fit_tracer_msd_window([good], time_window=bad_win)

    # Fewer than 4 distinct lag times inside the window are rejected (at least 2 per half).
    for narrow in ((1.0, 3.0), (1.0, 2.0), (5.0, 9.0)):
        with pytest.raises(ValueError, match="at least 4"):
            fit_tracer_msd_window([good], time_window=narrow)

    # Mismatched grids, duplicate times, non-finite values, non-positive counts, and overflow.
    shifted = _msd_curve(t5 + 0.5, 6.0 * t5)
    with pytest.raises(ValueError, match="common lag_times"):
        fit_tracer_msd_window([good, shifted], time_window=(1.0, 4.0))
    with pytest.raises(ValueError, match="duplicate"):
        fit_tracer_msd_window(
            [_msd_curve([1.0, 1.0, 2.0, 3.0], [1, 2, 3, 4])], time_window=(1.0, 3.0)
        )
    with pytest.raises(ValueError, match="finite"):
        fit_tracer_msd_window(
            [_msd_curve(t5, [0.0, 1.0, np.nan, 3.0, 4.0])], time_window=(1.0, 4.0)
        )
    with pytest.raises(ValueError, match="nonnegative"):
        fit_tracer_msd_window(
            [_msd_curve(t5, [0.0, 1.0, -0.1, 3.0, 4.0])], time_window=(1.0, 4.0)
        )
    with pytest.raises(ValueError, match="origin_counts"):
        fit_tracer_msd_window(
            [_msd_curve(t5, 6.0 * t5, [5, 0, 5, 5, 5])], time_window=(1.0, 4.0)
        )
    with pytest.raises(ValueError, match="matching length"):
        fit_tracer_msd_window([_msd_curve(t5, [0.0, 1.0])], time_window=(1.0, 4.0))
    with pytest.raises(ValueError, match="overflowed float64"):
        fit_tracer_msd_window(
            [_msd_curve([1.0, 2.0, 3.0, 4.0], [0.0, 1e308, 2e307, 1e308])],
            time_window=(1.0, 4.0),
        )


def test_fit_tracer_msd_window_admits_once_and_avoids_stacking(monkeypatch):
    calls: list[int] = []

    def record(*, additional_bytes: int) -> int:
        calls.append(additional_bytes)
        return additional_bytes

    def forbid_stack(*args, **kwargs):
        pytest.fail("fit_tracer_msd_window should not 2D-stack replica curves")

    monkeypatch.setattr(_admission, "admit", record)
    monkeypatch.setattr(np, "stack", forbid_stack)
    t4 = np.array([1.0, 2.0, 3.0, 4.0])
    fit = fit_tracer_msd_window(
        [_msd_curve(t4, 6.0 * d * t4) for d in (1.0, 2.0, 3.0)],
        time_window=(1.0, 4.0),
    )
    assert len(calls) == 1 and calls[0] > 0
    assert fit.mean_apparent_diffusivity == pytest.approx(2.0, rel=1e-12)

    def forbid_sort(*args, **kwargs):
        pytest.fail("sorted curve before admission")

    monkeypatch.setattr(np, "argsort", forbid_sort)
    requests = _deny_memory(monkeypatch)
    for n_times, n_replicas in ((_LONG, 1), (2 * _LONG, 1), (_LONG, 3)):
        curve = MultiOriginTracerDisplacement(
            lag_times=np.broadcast_to(np.float32(1.0), (n_times,)),
            origin_counts=np.broadcast_to(np.int64(1), (n_times,)),
            mean_squared=np.broadcast_to(np.float32(1.0), (n_times,)),
            largest_step=0.1,
        )
        with pytest.raises(MemoryError, match="budget exhausted"):
            fit_tracer_msd_window([curve] * n_replicas, time_window=(1.0, 4.0))
    # One curve needs at least its times, values, order and the common grid in float64.
    assert requests[0] >= 4 * 8 * _LONG
    assert requests[1] - requests[0] >= 4 * 8 * _LONG
    assert requests[2] > requests[0]


def test_fit_tracer_msd_window_checks_drift_correction_frames(monkeypatch):
    def frames():
        for step in range(5):
            yield np.array(
                [[3.0 * step, 0.0, 0.0], [1.0 * step, 0.0, 0.0], [2.0 * step, 0.0, 0.0]],
                dtype=np.float64,
            )

    def run(*, drift_reference=None, drift_reference_weights=None):
        return multi_origin_tracer_mean_squared_displacement(
            frames(),
            frame_interval=1.0,
            lags=[1, 2, 3, 4],
            cell=None,
            particles=[0, 1],
            drift_reference=drift_reference,
            drift_reference_weights=drift_reference_weights,
        )

    subtracted = run(drift_reference=[2])
    raw = run()
    weighted = run(drift_reference=[2], drift_reference_weights=[7.0])
    two_ref = run(drift_reference=[0, 2])
    legacy = MultiOriginTracerDisplacement(
        subtracted.lag_times,
        subtracted.origin_counts,
        subtracted.mean_squared,
        subtracted.largest_step,
    )

    np.testing.assert_allclose(subtracted.mean_squared, [1.0, 4.0, 9.0, 16.0], rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(raw.mean_squared, [5.0, 20.0, 45.0, 80.0], rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(weighted.mean_squared, [1.0, 4.0, 9.0, 16.0], rtol=0.0, atol=1e-15)
    assert subtracted.drift_correction == "mean of 1 particles"
    assert raw.drift_correction == "none"
    assert weighted.drift_correction == "weighted mean of 1 particles"
    assert two_ref.drift_correction == "mean of 2 particles"
    assert legacy.drift_correction is None

    for weighting in ("uniform", "inverse_time"):
        expected_sub = fit_tracer_msd_window(
            [subtracted], time_window=(1.0, 4.0), weighting=weighting
        ).mean_apparent_diffusivity
        expected_raw = fit_tracer_msd_window(
            [raw], time_window=(1.0, 4.0), weighting=weighting
        ).mean_apparent_diffusivity
        if weighting == "uniform":
            assert expected_sub == pytest.approx(5.0 / 6.0, rel=1e-14)
            assert expected_raw == pytest.approx(25.0 / 6.0, rel=1e-14)
        for group, expected in (
            ([subtracted, subtracted], expected_sub),
            ([raw, raw], expected_raw),
            ([weighted, weighted], expected_sub),
            ([legacy, legacy], expected_sub),
            ([legacy, subtracted], expected_sub),
            ([subtracted, legacy], expected_sub),
        ):
            fit = fit_tracer_msd_window(group, time_window=(1.0, 4.0), weighting=weighting)
            assert fit.mean_apparent_diffusivity == pytest.approx(expected, rel=1e-14)

    def forbid_admit(*args, **kwargs):
        pytest.fail("fit_tracer_msd_window admitted before checking drift_correction")

    def forbid_sort(*args, **kwargs):
        pytest.fail("fit_tracer_msd_window sorted before checking drift_correction")

    monkeypatch.setattr(_admission, "admit", forbid_admit)
    monkeypatch.setattr(np, "argsort", forbid_sort)
    for conflicting in (
        [subtracted, raw],
        [subtracted, legacy, raw],
        [subtracted, weighted],
        [subtracted, two_ref],
    ):
        for weighting in ("uniform", "inverse_time"):
            with pytest.raises(ValueError, match="reference frame"):
                fit_tracer_msd_window(conflicting, time_window=(1.0, 4.0), weighting=weighting)

    for bad, exc in ((123, TypeError), ("", ValueError), ("   ", ValueError)):
        broken = MultiOriginTracerDisplacement(
            subtracted.lag_times,
            subtracted.origin_counts,
            subtracted.mean_squared,
            subtracted.largest_step,
            drift_correction=bad,  # type: ignore[arg-type]
        )
        with pytest.raises(exc, match="drift_correction"):
            fit_tracer_msd_window([broken], time_window=(1.0, 4.0))


def test_fit_tracer_msd_window_keeps_origins_apart_and_uses_stored_ends():
    path = np.cumsum(np.sin(np.arange(80.0))[:, None, None] * np.ones((1, 1, 3)), axis=0)

    def curve(mode):
        return multi_origin_tracer_mean_squared_displacement(
            path, frame_interval=0.2, lags=range(76), cell=None, origin_mode=mode
        )

    every, common = curve("all"), curve("common")
    unknown = replace(every, origin_mode=None)
    window = tuple(common.lag_times[[19, 56]])
    for replicas in ([every, common], [common, unknown, every]):
        with pytest.raises(ValueError, match="same time origins"):
            fit_tracer_msd_window(replicas, time_window=window)
    for replicas in ([common, unknown, common], [unknown, every], [unknown, unknown]):
        fit_tracer_msd_window(replicas, time_window=window)
    with pytest.raises(ValueError, match="origin_mode must be"):
        fit_tracer_msd_window([replace(every, origin_mode="first")], time_window=window)
    with pytest.raises(TypeError, match="origin_mode must be"):
        fit_tracer_msd_window([replace(every, origin_mode=1)], time_window=window)

    # 56 * 0.2 is just above 11.2 in float64. The stored ends select every index from 19 to 56.
    stored = fit_tracer_msd_window([common], time_window=window)
    np.testing.assert_array_equal(stored.lag_times, common.lag_times[19:57])
    rounded = fit_tracer_msd_window([common], time_window=(3.8, 11.2))
    np.testing.assert_array_equal(rounded.lag_times, common.lag_times[19:56])


def _weighted_line(times: np.ndarray, values: np.ndarray, power: float) -> np.ndarray:
    """Solve for intercept and slope with every row multiplied by the root of ``t**-power``."""

    root = times ** (-0.5 * power)
    rows = np.column_stack([root, root * times])
    return np.linalg.lstsq(rows, root * values, rcond=None)[0]


def test_window_fit_weights_lag_times_as_stated():
    # An irregular grid and two curves that are not straight lines.
    times = np.array([1.0, 1.5, 2.5, 4.0, 7.0, 11.0, 16.0])
    curves = [2.0 + 0.3 * times**1.6, 40.0 / (1.0 + times)]
    order = np.array([3, 0, 6, 1, 5, 2, 4])
    replicas = [_msd_curve(times, curves[0]), _msd_curve(times[order], curves[1][order])]
    for weighting, power in (("uniform", 0.0), ("inverse_time", 1.0)):
        fit = fit_tracer_msd_window(replicas, time_window=(1.0, 16.0), weighting=weighting)
        assert fit.weighting == weighting
        for idx, curve in enumerate(curves):
            intercept, slope = _weighted_line(times, curve, power)
            assert fit.apparent_diffusivities[idx] == pytest.approx(slope / 6.0, rel=1e-12)
            assert fit.intercepts[idx] == pytest.approx(intercept, rel=1e-12)
            for half, found in (
                (slice(0, 3), fit.early_apparent_diffusivities),
                (slice(3, 7), fit.late_apparent_diffusivities),
            ):
                slope = _weighted_line(times[half], curve[half], power)[1]
                assert found[idx] == pytest.approx(slope / 6.0, rel=1e-12)
            # Another power of the time would be clearly different.
            for other in {0.0, 1.0, 2.0} - {power}:
                changed = _weighted_line(times, curve, other)[1] / 6.0
                assert abs(fit.apparent_diffusivities[idx] / changed - 1.0) > 0.02
        # Replicas count equally, and one of them alone has no standard error.
        assert fit.mean_apparent_diffusivity == pytest.approx(np.mean(fit.apparent_diffusivities))
        single = fit_tracer_msd_window(replicas[:1], time_window=(1.0, 16.0), weighting=weighting)
        assert single.standard_error is None
        assert single.mean_apparent_diffusivity == fit.apparent_diffusivities[0]
        # Units of time and length only convert the result.
        converted = fit_tracer_msd_window(
            [_msd_curve(1000.0 * times, 100.0 * curves[0])],
            time_window=(1000.0, 16000.0),
            weighting=weighting,
        )
        assert converted.mean_apparent_diffusivity == pytest.approx(
            0.1 * fit.apparent_diffusivities[0], rel=1e-12
        )
    # Without the keyword the fit is the unweighted one.
    default = fit_tracer_msd_window(replicas, time_window=(1.0, 16.0))
    plain = fit_tracer_msd_window(replicas, time_window=(1.0, 16.0), weighting="uniform")
    assert default.weighting == "uniform"
    np.testing.assert_array_equal(default.apparent_diffusivities, plain.apparent_diffusivities)


def test_window_fit_weights_do_not_change_a_line_and_are_checked(monkeypatch):
    times = np.array([0.5, 1.0, 3.0, 8.0, 20.0])
    line = [_msd_curve(times, 25.0 - 1.2 * times)]
    fit = fit_tracer_msd_window(line, time_window=(0.5, 20.0), weighting="inverse_time")
    np.testing.assert_allclose(fit.apparent_diffusivities, [-0.2], rtol=1e-12)
    np.testing.assert_allclose(fit.intercepts, [25.0], rtol=1e-12)

    for weighting in ("uniform", "inverse_time"):
        with pytest.raises(ValueError, match="finite slope"):
            fit_tracer_msd_window(
                [_msd_curve(1e-200 * times, times)],
                time_window=(5e-201, 2e-199),
                weighting=weighting,
            )
    # The last point sets the slope here although its weight is the smallest one.
    wide = np.array([1e-150, 1.0, 1e50, 1e100, 1e180])
    steep = [_msd_curve(wide, wide * [1.0, 1.0, 1.0, 1.0, 9.0])]
    with pytest.raises(ValueError, match="too wide for inverse_time"):
        fit_tracer_msd_window(steep, time_window=(1e-150, 1e180), weighting="inverse_time")
    narrow = fit_tracer_msd_window(steep, time_window=(1.0, 1e180), weighting="inverse_time")
    assert 6.0 * narrow.mean_apparent_diffusivity == pytest.approx(9.0, rel=1e-12)
    for weighting, error in (("1/t", ValueError), ("", ValueError), (None, TypeError)):
        with pytest.raises(error, match="weighting"):
            fit_tracer_msd_window(line, time_window=(0.5, 20.0), weighting=weighting)

    requests: list[int] = []
    monkeypatch.setattr(
        _admission, "admit", lambda *, additional_bytes: requests.append(additional_bytes)
    )
    grid = np.arange(1.0, 2001.0)
    curve = [_msd_curve(grid[::-1], np.sqrt(grid[::-1]))]
    for weighting in ("uniform", "inverse_time"):
        tracemalloc.start()
        fit_tracer_msd_window(curve, time_window=(1.0, 2000.0), weighting=weighting)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak <= requests[-1] + 8_192
    # The weights of the window and of its halves.
    assert len(requests) == 2 and requests[1] - requests[0] == 16 * grid.size


def test_log_slope_is_the_exponent_of_a_power_law():
    times = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 9.0, 20.0])
    for exponent in (0.0, 1.0, 2.0, 0.6):
        values = np.where(times > 0.0, 3.7 * times**exponent, 0.0)
        found = msd_log_slope(times, values, time_window=(0.5, 9.0))
        assert found == pytest.approx(exponent, abs=1e-14)
    assert msd_log_slope(times, np.full(7, 0.3), time_window=(1.0, 20.0)) == 0.0
    # An offset lowers the exponent of a diffusive curve, most of all at short times.
    offset = 4.0 + 2.0 * times
    early, late = (
        msd_log_slope(times, offset, time_window=window) for window in ((0.5, 2.0), (5.0, 20.0))
    )
    assert 0.2 < early < 0.5 < 0.7 < late < 0.9


def test_log_slope_matches_a_regression_in_any_order_and_unit():
    times = np.array([0.0, 0.4, 1.0, 1.7, 3.0, 8.0, 12.0, 30.0])
    values = np.array([0.0, 0.9, 1.2, 2.5, 2.4, 9.0, 11.0, 80.0])
    inside = slice(2, 7)
    rows = np.column_stack([np.ones(5), np.log(times[inside])])
    expected = np.linalg.lstsq(rows, np.log(values[inside]), rcond=None)[0][1]
    found = msd_log_slope(times, values, time_window=(1.0, 12.0))
    assert isinstance(found, float)
    assert found == pytest.approx(expected, rel=1e-13)
    order = np.array([6, 0, 3, 7, 1, 5, 2, 4])
    assert msd_log_slope(times[order], values[order], time_window=(1.0, 12.0)) == found
    assert msd_log_slope(times.tolist(), values.tolist(), time_window=(1.0, 12.0)) == found
    for time_unit, area_unit in ((1e-12, 1e-16), (1e9, 1e200)):
        converted = msd_log_slope(
            time_unit * times, area_unit * values, time_window=(0.9 * time_unit, 13.0 * time_unit)
        )
        assert converted == pytest.approx(found, rel=1e-12)
    # Close times keep the digits of their differences.
    close = 1.0 + np.arange(4.0) * 2.0**-40
    assert msd_log_slope(close, close**2, time_window=(1.0, 2.0)) == pytest.approx(2.0, rel=1e-10)


@pytest.mark.parametrize(
    ("times", "values", "error", "message"),
    [
        ([1.0, 2.0], [1.0, 2.0], ValueError, "at least 3"),
        ([1.0, 2.0, 2.0, 3.0], [1.0, 2.0, 2.0, 3.0], ValueError, "distinct"),
        ([1.0, 2.0, 3.0], [1.0, 0.0, 3.0], ValueError, "positive throughout"),
        ([0.5, 1.0, 2.0, 3.0], [-0.1, 1.0, 2.0, 3.0], ValueError, "nonnegative"),
        ([-1.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0], ValueError, "nonnegative"),
        ([1.0, 2.0, np.inf], [1.0, 2.0, 3.0], ValueError, "finite"),
        ([1.0, 2.0, 3.0], [1.0, np.nan, 3.0], ValueError, "finite"),
        ([1.0, 2.0, 3.0], [1.0, 2.0], ValueError, "same length"),
        ([[1.0, 2.0, 3.0]], [[1.0, 2.0, 3.0]], ValueError, "one-dimensional"),
        ([1.0, 2.0, 3.0], [True, 2.0, 3.0], TypeError, "real numbers"),
        ([1.0, 2.0, 3.0], [1e-320, 1.0, 1e300], ValueError, "float64"),
    ],
)
def test_log_slope_refuses_unsuitable_curves(times, values, error, message):
    with pytest.raises(error, match=message):
        msd_log_slope(times, values, time_window=(1.0, 3.0))


def test_log_slope_requests_memory_once_and_first(monkeypatch):
    requests: list[int] = []
    monkeypatch.setattr(
        _admission, "admit", lambda *, additional_bytes: requests.append(additional_bytes)
    )
    grid = np.arange(4000.0)[::-1]
    tracemalloc.start()
    msd_log_slope(grid, grid, time_window=(1.0, 4000.0))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(requests) == 1
    assert 48 * grid.size < peak <= requests[0]
    requests = _deny_memory(monkeypatch)
    for size in (_LONG, 2 * _LONG):
        curve = np.broadcast_to(np.float32(1.0), (size,))
        with pytest.raises(MemoryError, match="budget exhausted"):
            msd_log_slope(curve, curve, time_window=(1.0, 4.0))
    assert requests[1] - requests[0] == 80 * _LONG


def _direct_collective_charge_msd(
    unwrapped: np.ndarray,
    charges: Sequence[float] | np.ndarray,
    lags: list[int],
    *,
    particles: list[int] | None = None,
    drift_reference: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    selected = unwrapped if particles is None else unwrapped[:, particles, :]
    if drift_reference is not None:
        selected = selected - np.mean(unwrapped[:, drift_reference, :], axis=1, keepdims=True)
    q = np.asarray(charges, dtype=np.float64)
    q_sq = q * q
    n_frames = unwrapped.shape[0]
    counts = np.array([n_frames - lag for lag in lags], dtype=np.int64)
    total = np.empty(len(lags), dtype=np.float64)
    self_term = np.empty(len(lags), dtype=np.float64)
    cross = np.empty(len(lags), dtype=np.float64)
    for idx, lag in enumerate(lags):
        if lag == 0:
            total[idx] = 0.0
            self_term[idx] = 0.0
            cross[idx] = 0.0
        else:
            diffs = selected[lag:] - selected[:-lag]
            collective = np.einsum("i,tik->tk", q, diffs)
            total[idx] = float(np.mean(np.sum(collective * collective, axis=-1)))
            self_term[idx] = float(
                np.mean(np.sum(q_sq[None, :] * np.sum(diffs * diffs, axis=-1), axis=-1))
            )
            cross[idx] = total[idx] - self_term[idx]
    return counts, total, self_term, cross


def test_collective_charge_msd_distinguishes_comotion_and_countermotion():
    v = np.array([0.4, -0.3, 0.2], dtype=np.float64)
    v_sq = float(np.dot(v, v))
    n_frames = 12
    lags = [0, 1, 3, 6]
    lag_arr = np.array(lags, dtype=np.float64)
    expected_self = 2.0 * v_sq * lag_arr**2
    expected_counts = np.array([n_frames - lag for lag in lags], dtype=np.int64)

    co_frames = [np.stack([v * t, v * t]) for t in range(n_frames)]
    counter_frames = [np.stack([v * t, -v * t]) for t in range(n_frames)]

    tracer_co = multi_origin_tracer_mean_squared_displacement(
        co_frames, frame_interval=0.5, lags=lags, cell=None
    )
    tracer_counter = multi_origin_tracer_mean_squared_displacement(
        counter_frames, frame_interval=0.5, lags=lags, cell=None
    )
    np.testing.assert_allclose(tracer_co.mean_squared, tracer_counter.mean_squared, rtol=1e-12)

    cases = (
        (co_frames, [1.0, 1.0], 2.0, 4.0 * v_sq * lag_arr**2, 2.0 * v_sq * lag_arr**2),
        (counter_frames, [1.0, 1.0], 2.0, np.zeros_like(lag_arr), -2.0 * v_sq * lag_arr**2),
        (co_frames, [1.0, -1.0], 0.0, np.zeros_like(lag_arr), -2.0 * v_sq * lag_arr**2),
        (counter_frames, [1.0, -1.0], 0.0, 4.0 * v_sq * lag_arr**2, 2.0 * v_sq * lag_arr**2),
    )
    for frames, charges, expected_net, expected_total, expected_cross in cases:
        result = collective_charge_mean_squared_displacement(
            frames,
            charges=charges,
            frame_interval=0.5,
            lags=lags,
            cell=None,
        )
        assert isinstance(result, CollectiveChargeDisplacement)
        np.testing.assert_allclose(result.lag_times, lag_arr * 0.5, rtol=0.0, atol=0.0)
        np.testing.assert_array_equal(result.origin_counts, expected_counts)
        assert result.net_charge == pytest.approx(expected_net, abs=0.0)
        assert isinstance(result.net_charge, float)
        np.testing.assert_allclose(result.self_mean_squared, expected_self, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(
            result.self_mean_squared, 2.0 * tracer_co.mean_squared, rtol=1e-12, atol=1e-13
        )
        np.testing.assert_allclose(
            result.total_mean_squared, expected_total, rtol=1e-12, atol=1e-13
        )
        np.testing.assert_allclose(
            result.cross_mean_squared, expected_cross, rtol=1e-12, atol=1e-13
        )
        np.testing.assert_allclose(
            result.total_mean_squared,
            result.self_mean_squared + result.cross_mean_squared,
            rtol=1e-12,
            atol=1e-13,
        )
        assert result.total_mean_squared[0] == 0.0
        assert result.self_mean_squared[0] == 0.0
        assert result.cross_mean_squared[0] == 0.0
        for arr in (
            result.lag_times,
            result.origin_counts,
            result.total_mean_squared,
            result.self_mean_squared,
            result.cross_mean_squared,
        ):
            assert not arr.flags.writeable


@pytest.mark.parametrize("as_mlx", [False, True], ids=["numpy", "mlx"])
def test_collective_charge_msd_skewed_periodic_parity_and_drift_behavior(as_mlx):
    rng = np.random.default_rng(23)
    n_frames = 28
    # Atoms 0, 1, 2 are ions with charges [+2, -1, -1]. Atoms 3, 4 are host. Atom 5 is NaN.
    rel_steps = np.zeros((n_frames - 1, 5, 3), dtype=np.float64)
    rel_steps[:, :3, :] = np.array([0.25, -0.15, 0.1]) + rng.uniform(
        -0.25, 0.25, size=(n_frames - 1, 3, 3)
    )
    rel_steps[:, 3:5, :] = rng.uniform(-0.06, 0.06, size=(n_frames - 1, 2, 3))
    drift_steps = np.broadcast_to(np.array([1.1, -0.7, 0.5]), (n_frames - 1, 1, 3))
    total_steps = rel_steps + drift_steps

    base = np.array(
        [[1.0, 2.0, 3.0], [8.5, 7.5, 6.5], [0.2, 8.8, 1.1], [9.7, 0.3, 7.8], [4.0, 4.0, 4.0]]
    )
    undrifted_path = base + np.concatenate([np.zeros((1, 5, 3)), np.cumsum(rel_steps, axis=0)])
    drifted_path = base + np.concatenate([np.zeros((1, 5, 3)), np.cumsum(total_steps, axis=0)])
    assert np.ptp(np.floor(drifted_path[:, :3, :] @ np.linalg.inv(SKEWED)), axis=0).max() >= 3
    assert np.ptp(np.floor(drifted_path[:, 3:5, :] @ np.linalg.inv(SKEWED)), axis=0).max() >= 2

    def pack(path: np.ndarray) -> list[mx.array | np.ndarray]:
        out: list[mx.array | np.ndarray] = []
        for frame in path:
            full = np.empty((6, 3), dtype=np.float64)
            full[:5] = _wrap(frame, SKEWED)
            full[5] = np.nan
            out.append(mx.array(full, dtype=mx.float32) if as_mlx else full)
        return out

    drifted_frames = pack(drifted_path)
    undrifted_frames = pack(undrifted_path)
    lags = [9, 0, 4, 1]
    tol = 1e-3 if as_mlx else 1e-11

    # Neutral group [+2, -1, -1] in non-sorted particle order matches direct sum.
    neutral_drifted = collective_charge_mean_squared_displacement(
        drifted_frames,
        charges=[-1.0, 2.0, -1.0],
        frame_interval=0.25,
        lags=lags,
        cell=Cell(SKEWED),
        particles=[2, 0, 1],
    )
    neutral_undrifted = collective_charge_mean_squared_displacement(
        undrifted_frames,
        charges=[2.0, -1.0, -1.0],
        frame_interval=0.25,
        lags=lags,
        cell=Cell(SKEWED),
        particles=[0, 1, 2],
    )
    exp_counts, exp_total, exp_self, exp_cross = _direct_collective_charge_msd(
        drifted_path, [-1.0, 2.0, -1.0], lags, particles=[2, 0, 1]
    )
    assert neutral_drifted.net_charge == 0.0
    np.testing.assert_array_equal(neutral_drifted.origin_counts, exp_counts)
    np.testing.assert_allclose(neutral_drifted.total_mean_squared, exp_total, rtol=tol, atol=tol)
    np.testing.assert_allclose(neutral_drifted.self_mean_squared, exp_self, rtol=tol, atol=tol)
    np.testing.assert_allclose(neutral_drifted.cross_mean_squared, exp_cross, rtol=tol, atol=tol)

    # Neutral group total MSD is invariant to uniform drift, while self and cross shift.
    np.testing.assert_allclose(
        neutral_drifted.total_mean_squared,
        neutral_undrifted.total_mean_squared,
        rtol=tol,
        atol=tol,
    )
    assert neutral_drifted.self_mean_squared[0] > 4.0 * neutral_undrifted.self_mean_squared[0]

    # Explicit drift reference removes uniform drift from total, self, and cross terms.
    neutral_ref = collective_charge_mean_squared_displacement(
        drifted_frames,
        charges=[-1.0, 2.0, -1.0],
        frame_interval=0.25,
        lags=lags,
        cell=Cell(SKEWED),
        particles=[2, 0, 1],
        drift_reference=[3, 4],
    )
    _, ref_total, ref_self, ref_cross = _direct_collective_charge_msd(
        drifted_path, [-1.0, 2.0, -1.0], lags, particles=[2, 0, 1], drift_reference=[3, 4]
    )
    np.testing.assert_allclose(neutral_ref.total_mean_squared, ref_total, rtol=tol, atol=tol)
    np.testing.assert_allclose(neutral_ref.self_mean_squared, ref_self, rtol=tol, atol=tol)
    np.testing.assert_allclose(neutral_ref.cross_mean_squared, ref_cross, rtol=tol, atol=tol)
    assert neutral_ref.largest_step == pytest.approx(
        float(np.max(np.linalg.norm(total_steps, axis=-1))), abs=1e-4 if as_mlx else 1e-12
    )

    # Non-neutral selection (+2, -1 -> net +1) is drift-sensitive until drift_reference is given.
    charged_raw = collective_charge_mean_squared_displacement(
        drifted_frames,
        charges=[2.0, -1.0],
        frame_interval=0.25,
        lags=lags,
        cell=Cell(SKEWED),
        particles=[0, 1],
    )
    charged_ref = collective_charge_mean_squared_displacement(
        drifted_frames,
        charges=[2.0, -1.0],
        frame_interval=0.25,
        lags=lags,
        cell=Cell(SKEWED),
        particles=[0, 1],
        drift_reference=[3, 4],
    )
    assert charged_raw.net_charge == pytest.approx(1.0, abs=0.0)
    assert charged_raw.total_mean_squared[0] > 2.5 * charged_ref.total_mean_squared[0]
    _, c_total, c_self, c_cross = _direct_collective_charge_msd(
        drifted_path, [2.0, -1.0], lags, particles=[0, 1], drift_reference=[3, 4]
    )
    np.testing.assert_allclose(charged_ref.total_mean_squared, c_total, rtol=tol, atol=tol)
    np.testing.assert_allclose(charged_ref.self_mean_squared, c_self, rtol=tol, atol=tol)
    np.testing.assert_allclose(charged_ref.cross_mean_squared, c_cross, rtol=tol, atol=tol)

    # Single-particle selection has zero cross term.
    single = collective_charge_mean_squared_displacement(
        drifted_frames,
        charges=[2.0],
        frame_interval=0.25,
        lags=lags,
        cell=Cell(SKEWED),
        particles=[0],
        drift_reference=[3, 4],
    )
    assert single.net_charge == pytest.approx(2.0, abs=0.0)
    np.testing.assert_allclose(single.cross_mean_squared, 0.0, atol=1e-11)


def test_collective_charge_msd_streams_generators_reused_buffers_and_lag_zero_only():
    alive: list[weakref.ref] = []
    most_alive = 0

    def separate_frames():
        nonlocal most_alive
        alive.clear()
        for t in range(50):
            most_alive = max(most_alive, sum(ref() is not None for ref in alive))
            frame = np.full((4, 3), 0.2 * t, dtype=np.float64)
            alive.append(weakref.ref(frame))
            yield frame

    def one_buffer():
        buffer = np.zeros((4, 3), dtype=np.float64)
        for t in range(50):
            buffer[:] = 0.2 * t
            buffer[3] = np.nan
            yield buffer

    lags = range(0, 11, 5)
    charges = range(-1, 2, 2)  # [-1, +1], neutral pair moving together -> total = 0
    lag_arr = np.array(list(lags), dtype=np.float64)
    expected_self = 2.0 * 3.0 * (0.2 * lag_arr) ** 2
    expected_counts = np.array([50 - lag for lag in lags], dtype=np.int64)
    for source in (separate_frames, one_buffer):
        result = collective_charge_mean_squared_displacement(
            source(),
            charges=charges,
            frame_interval=0.5,
            lags=lags,
            cell=None,
            particles=[0, 2],
        )
        assert result.net_charge == 0.0
        np.testing.assert_array_equal(result.origin_counts, expected_counts)
        np.testing.assert_allclose(result.total_mean_squared, 0.0, atol=1e-12)
        np.testing.assert_allclose(result.self_mean_squared, expected_self, atol=1e-12)
        np.testing.assert_allclose(result.cross_mean_squared, -expected_self, atol=1e-12)
    assert most_alive <= 2

    # Lag 0 alone works on a single-frame trajectory, and zero charges stay exact zero.
    single = collective_charge_mean_squared_displacement(
        [np.zeros((2, 3))],
        charges=[1.0, -1.0],
        frame_interval=0.25,
        lags=[0],
        cell=None,
    )
    np.testing.assert_array_equal(single.origin_counts, [1])
    np.testing.assert_allclose(single.lag_times, [0.0])
    np.testing.assert_allclose(single.total_mean_squared, [0.0])
    np.testing.assert_allclose(single.self_mean_squared, [0.0])
    np.testing.assert_allclose(single.cross_mean_squared, [0.0])
    assert single.net_charge == 0.0
    assert single.largest_step == 0.0

    zero_q = collective_charge_mean_squared_displacement(
        [np.zeros((2, 3)), np.ones((2, 3))],
        charges=[0.0, 0.0],
        frame_interval=1.0,
        lags=[0, 1],
        cell=None,
    )
    np.testing.assert_allclose(zero_q.total_mean_squared, [0.0, 0.0])
    np.testing.assert_allclose(zero_q.self_mean_squared, [0.0, 0.0])
    np.testing.assert_allclose(zero_q.cross_mean_squared, [0.0, 0.0])


def test_collective_charge_msd_admits_once_and_refuses_before_large_allocation(monkeypatch):
    calls: list[int] = []

    def record(*, additional_bytes: int) -> int:
        calls.append(additional_bytes)
        return additional_bytes

    monkeypatch.setattr(_admission, "admit", record)
    for n_frames in (12, 30):
        frames = [np.full((3, 3), 0.1 * t) for t in range(n_frames)]
        collective_charge_mean_squared_displacement(
            frames,
            charges=[1.0, -1.0],
            frame_interval=1.0,
            lags=[0, 1, 4],
            cell=None,
            particles=[0, 1],
        )
    # Admission is checked once per call and depends on lag window, not trajectory length.
    assert len(calls) == 2
    assert calls[0] == calls[1] > 0

    multi_origin_tracer_mean_squared_displacement(
        [np.full((3, 3), 0.1 * t) for t in range(12)],
        frame_interval=1.0,
        lags=[0, 1, 4],
        cell=None,
        particles=[0, 1],
    )
    assert calls[0] > calls[2]

    class _UnreadCharges(Sequence):
        def __len__(self) -> int:
            return _LONG

        def __getitem__(self, index):
            pytest.fail(f"read charge {index} before the memory request")

    long_frame = np.broadcast_to(np.zeros(3, dtype=np.float64), (_LONG, 3))
    small_frame = np.zeros((2, 3), dtype=np.float64)
    requests = _deny_memory(monkeypatch)

    def stream(first: np.ndarray, counter: list[int]):
        for _ in range(3):
            counter[0] += 1
            yield first

    # Charges with a wrong length fail before the memory request and are not read.
    lazy_charges = (
        range(_LONG),
        np.broadcast_to(np.float32(1.0), (_LONG,)),
        _UnreadCharges(),
    )
    for wrong_length in lazy_charges:
        for particles in (None, [0, 1]):
            with pytest.raises(ValueError, match="charges"):
                collective_charge_mean_squared_displacement(
                    [small_frame],
                    charges=wrong_length,
                    frame_interval=1.0,
                    lags=[0],
                    cell=None,
                    particles=particles,
                )

    assert not requests

    # Beyond the retained displacements, charges and their squares are kept for each particle.
    for frame0, charges, lags, particles, least in (
        (small_frame, [1.0, -1.0], [0, _LONG], [0, 1], 24 * 2 * (_LONG + 1)),
        (small_frame, [1.0, -1.0], range(_LONG), [0, 1], (24 * 2 + 7 * 8) * _LONG),
        *(
            (long_frame, charges, [0, 1], None, (24 * (2 + 3) + 2 * 8) * _LONG)
            for charges in lazy_charges
        ),
    ):
        consumed = [0]
        with pytest.raises(MemoryError, match="budget exhausted"):
            collective_charge_mean_squared_displacement(
                stream(frame0, consumed),
                charges=charges,
                frame_interval=1.0,
                lags=lags,
                cell=None,
                particles=particles,
            )
        assert consumed == [1]
        assert least < requests[-1] < 3 * least


def test_collective_charge_msd_invalid_inputs_and_overflow():
    frame = np.zeros((3, 3), dtype=np.float64)
    bad = frame.copy()
    bad[2, 0] = np.nan

    def run(
        frames,
        *,
        charges=(1.0, -1.0, 0.0),
        frame_interval=0.5,
        lags=(0, 1),
        cell=None,
        particles=None,
        drift_reference=None,
    ):
        return collective_charge_mean_squared_displacement(
            frames,
            charges=charges,
            frame_interval=frame_interval,
            lags=lags,
            cell=cell,
            particles=particles,
            drift_reference=drift_reference,
        )

    for bad_type in (
        None,
        1.0,
        "123",
        b"123",
        {0: 1.0},
        (1.0 for _ in range(3)),
        [True, False, True],
        [1.0, True, -1.0],
        np.array([True, False, True]),
        mx.array([True, False, True]),
        [1.0 + 0j, -1.0, 0.0],
        np.array([1.0 + 0j, -1.0, 0.0]),
        ["1.0", "-1.0", "0.0"],
        np.array([1.0, -1.0, 0.0], dtype=object),
    ):
        with pytest.raises(TypeError, match="charges"):
            run([frame, frame], charges=bad_type)

    for bad_value in (
        [],
        range(0),
        np.array([], dtype=np.float64),
        [[1.0, -1.0, 0.0]],
        np.zeros((3, 1)),
        np.array(1.0),
        [1.0, float("nan"), 0.0],
        [1.0, float("inf"), 0.0],
        [1.0, float("-inf"), 0.0],
        np.array([1.0, np.nan, 0.0]),
        mx.array([1.0, float("nan"), 0.0]),
        [10**400, -1.0, 0.0],
        range(10**400, 10**400 + 3),
        [1.0, -1.0],
        [1.0, -1.0, 0.0, 0.0],
    ):
        with pytest.raises(ValueError, match="charges"):
            run([frame, frame], charges=bad_value)

    # When particles is provided, charges must match len(particles), not n_atoms.
    with pytest.raises(ValueError, match="charges"):
        run([frame, frame], charges=[1.0, -1.0, 0.0], particles=[0, 1])

    # Overflow in charges, collective vector M(t), total/self squared, and sum across origins.
    for frames, charges in (
        ([frame], [1e200, -1e200, 0.0]),
        ([frame], [1e308, 1e308, 0.0]),
        ([np.zeros((2, 3))], range(-(10**308), 10**308 + 1, 2 * 10**308)),
        (
            [np.zeros((2, 3)), np.array([[1e160, 0.0, 0.0], [0.0, 0.0, 0.0]])],
            [1e150, -1e150],
        ),
        (
            [np.zeros((2, 3)), np.array([[1e60, 0.0, 0.0], [0.0, 0.0, 0.0]])],
            [1e100, -1e100],
        ),
        (
            [np.zeros((2, 3)), np.array([[1e60, 0.0, 0.0], [1e60, 0.0, 0.0]])],
            [1e100, -1e100],
        ),
        (
            [
                np.zeros((1, 3)),
                np.array([[1e154, 0.0, 0.0]]),
                np.zeros((1, 3)),
                np.array([[1e154, 0.0, 0.0]]),
                np.zeros((1, 3)),
            ],
            [1.0],
        ),
    ):
        with pytest.raises(ValueError, match="overflowed float64"):
            run(frames, charges=charges, lags=[0] if len(frames) == 1 else [0, 1])

    with pytest.raises(ValueError, match="overflow"):
        run([frame, frame], frame_interval=1e308, lags=[0, 10])
    with pytest.raises(ValueError, match="requires at least 3"):
        run([frame, frame], lags=[0, 2])
    with pytest.raises(ValueError, match="non-finite"):
        run([frame, bad], charges=[1.0], particles=[0], drift_reference=[2])
    with pytest.raises(ValueError, match="frame 1 has a different shape"):
        run([frame, np.zeros((4, 3))])
    with pytest.raises(TypeError, match="cell"):
        run([frame, frame], cell=[10.0, 10.0, 10.0])
