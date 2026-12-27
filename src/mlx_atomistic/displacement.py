"""Tracer and collective charge mean squared displacement from in-memory frames."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.core import _TRICLINIC_IMAGE_OFFSETS_NP, Cell

_TRICLINIC_OFFSETS: np.ndarray = _TRICLINIC_IMAGE_OFFSETS_NP[1:].astype(np.float64)
_CERT_HEIGHT_FACTOR = 1.5 * (1.0 - 1e-12)
_LAZY_SEQ_PRECHECK = 1_048_576
_CHARGES_EAGER_LIMIT = 1024
_UNSET = object()


@dataclass(frozen=True)
class CollectiveChargeDisplacement:
    """Multi-time-origin collective charge displacement with self and cross terms.

    Attributes:
        lag_times: Read-only float64 lag times with shape ``(n_lags,)``, equal
            to each requested lag index multiplied by ``frame_interval`` in the
            caller's time unit.
        origin_counts: Read-only int64 number of time origins averaged at each
            requested lag, with shape ``(n_lags,)``. Entry ``k`` equals
            ``n_frames - lags[k]``.
        total_mean_squared: Read-only float64 mean squared norm of the
            collective charge displacement vector
            ``M(t) = sum_i q_i * d_i(t)``, averaged over every available time
            origin at each requested lag, with shape ``(n_lags,)``. The unit is
            the caller's ``(charge * length)^2``, and lag 0 is exact zero.
        self_mean_squared: Read-only float64 self (uncorrelated) contribution
            ``< sum_i q_i^2 * |d_i(t + k) - d_i(t)|^2 >``, averaged over every
            available time origin at each requested lag, with shape
            ``(n_lags,)``. The unit is the caller's ``(charge * length)^2``,
            and lag 0 is exact zero.
        cross_mean_squared: Read-only float64 signed distinct (cross)
            correlation term ``total_mean_squared - self_mean_squared``, equal
            to the time-origin average of
            ``sum_{i != j} q_i * q_j * (d_i(t + k) - d_i(t)) . (d_j(t + k) - d_j(t))``,
            with shape ``(n_lags,)``. The unit is the caller's
            ``(charge * length)^2``, and lag 0 is exact zero.
        net_charge: Arithmetic sum ``sum_i q_i`` of the selected particle
            charges in the caller's charge unit. A nonzero value indicates that
            uniform translational drift of the selected group contributes to
            ``total_mean_squared``.
        largest_step: Largest unwrapped distance any tracked particle (selected
            charged particles and any ``drift_reference`` particles) moved
            between two adjacent frames before drift subtraction, in the input
            length unit.
    """

    lag_times: np.ndarray
    origin_counts: np.ndarray
    total_mean_squared: np.ndarray
    self_mean_squared: np.ndarray
    cross_mean_squared: np.ndarray
    net_charge: float
    largest_step: float


@dataclass(frozen=True)
class MultiOriginTracerDisplacement:
    """Multi-time-origin mean squared displacement of tracer particles.

    Attributes:
        lag_times: Read-only float64 lag times with shape ``(n_lags,)``, equal
            to each requested lag index multiplied by ``frame_interval`` in the
            caller's time unit.
        origin_counts: Read-only int64 number of time origins averaged at each
            requested lag, with shape ``(n_lags,)``. Entry ``k`` equals
            ``n_frames - lags[k]``.
        mean_squared: Read-only float64 mean squared displacement averaged over
            every available time origin and selected tracer at each requested
            lag, with shape ``(n_lags,)``. The unit is the squared length unit
            of the input, and lag 0 is exact zero.
        largest_step: Largest unwrapped distance any tracked particle (tracers
            and any ``drift_reference`` particles) moved between two adjacent
            frames before drift subtraction, in the input length unit.
    """

    lag_times: np.ndarray
    origin_counts: np.ndarray
    mean_squared: np.ndarray
    largest_step: float


@dataclass(frozen=True)
class TracerWindowFit:
    """Linear-window fit summary of 3D multi-origin tracer MSD curves.

    Attributes:
        lag_times: Read-only float64 sorted lag times selected in the window,
            shape ``(n_points,)``, in the caller's time unit.
        apparent_diffusivities: Read-only float64 signed ``slope / 6`` fit per
            replica, shape ``(n_replicas,)``, in ``length^2 / time``.
        intercepts: Read-only float64 free OLS intercepts per replica, shape
            ``(n_replicas,)``, in the squared length unit.
        mean_apparent_diffusivity: Signed arithmetic mean of
            ``apparent_diffusivities`` across replicas.
        standard_error: Between-replica standard error of the mean
            (``std(ddof=1) / sqrt(n_replicas)``), or ``None`` for one replica.
        early_apparent_diffusivities: Read-only float64 signed ``slope / 6``
            from the early half of the window per replica.
        late_apparent_diffusivities: Read-only float64 signed ``slope / 6``
            from the late half of the window per replica.
        mean_early_apparent_diffusivity: Arithmetic mean of
            ``early_apparent_diffusivities``.
        mean_late_apparent_diffusivity: Arithmetic mean of
            ``late_apparent_diffusivities``.
    """

    lag_times: np.ndarray
    apparent_diffusivities: np.ndarray
    intercepts: np.ndarray
    mean_apparent_diffusivity: float
    standard_error: float | None
    early_apparent_diffusivities: np.ndarray
    late_apparent_diffusivities: np.ndarray
    mean_early_apparent_diffusivity: float
    mean_late_apparent_diffusivity: float


@dataclass(frozen=True)
class TracerDisplacement:
    """Displacement of selected particles from the first frame.

    Attributes:
        mean_squared: Read-only float64 mean over the particles of the squared
            distance from the first frame, with shape ``(n_frames,)``. The unit
            is the squared length unit of the input. Entry 0 is zero.
        largest_step: Largest distance one particle moved between two adjacent
            frames, in the length unit of the input. In a periodic cell this is
            the minimum-image distance. See
            `tracer_mean_squared_displacement` for what it can and cannot show.
    """

    mean_squared: np.ndarray
    largest_step: float


def tracer_mean_squared_displacement(
    frames: Iterable[mx.array | np.ndarray],
    *,
    cell: Cell | None,
    particles: Sequence[int] | np.ndarray | None = None,
) -> TracerDisplacement:
    """Average the squared displacement of particles from the first frame.

    The first frame is the only time origin. Frames are consumed one at a time,
    so a generator works. Memory holds the previous coordinates and the summed
    displacement of the selected particles plus one number per frame.

    A periodic step is taken as the shortest one. A particle that really moves
    half a cell or more between two frames is therefore counted as a shorter
    move, and wrapped coordinates cannot reveal it. A ``largest_step`` near half
    the smallest entry of ``cell.perpendicular_heights`` warns that frames are
    too sparse. A small value does not prove that they are dense enough, because
    a move of almost a whole cell also looks small. Choose the interval from the
    fastest expected motion.

    Collective drift is included, because no center of mass is removed. One
    origin gives strongly correlated values. The result is a displacement
    only. Diffusion coefficients and conductivities need a linear regime,
    several origins and an uncertainty estimate.

    Args:
        frames: Coordinates with shape ``(n_atoms, 3)`` in one length unit and
            a fixed particle order. At least one frame is required.
        cell: Fixed periodic cell in the same length unit for wrapped frames.
            Pass ``None`` when the frames are already unwrapped. Trajectories
            with a changing cell must be unwrapped first.
        particles: Distinct nonnegative indices of the particles to average.
            ``None`` selects all of them.

    Returns:
        Mean squared displacement per frame and the largest single step.

    Raises:
        TypeError: If ``cell`` is neither a `Cell` nor ``None``, if
            ``particles`` does not hold integers, or if a frame is not real.
        ValueError: If there is no frame, a shape or particle index is invalid,
            a selected coordinate is not finite, or a periodic step cannot be
            unwrapped or certified in float64.
    """

    if cell is not None and not isinstance(cell, Cell):
        raise TypeError("cell must be a Cell, or None for unwrapped frames")
    selected = None if particles is None else _particle_indices(particles)
    matrix: np.ndarray | None = None
    inverse: np.ndarray | None = None
    ortho_lengths: np.ndarray | None = None
    shifts: np.ndarray | None = None
    cert_limit_sq = 0.0
    if cell is not None:
        matrix, inverse, ortho_lengths, shifts, cert_limit_sq = _prepare_periodic_cell(cell)

    shape: tuple[int, ...] | None = None
    previous: np.ndarray | None = None
    values: list[float] = []
    largest_step = 0.0
    for number, frame in enumerate(frames):
        if shape is None:
            shape = tuple(np.shape(frame))
            if len(shape) != 2 or shape[1] != 3 or shape[0] == 0:
                raise ValueError("frames must have shape (n_atoms, 3) with at least one atom")
            if selected is not None and int(selected.max()) >= shape[0]:
                raise ValueError("particles contains an index outside the frames")
        elif tuple(np.shape(frame)) != shape:
            raise ValueError(f"frame {number} has a different shape")
        current = _selected_coordinates(frame, selected)
        if not np.isfinite(current).all():
            raise ValueError(f"frame {number} has a non-finite selected coordinate")

        if previous is None:
            displacement = np.zeros_like(current)
        else:
            step = current - previous
            if matrix is not None:
                step = _minimum_image_f64(
                    step, matrix, inverse, ortho_lengths, shifts, cert_limit_sq, number
                )
            elif not np.isfinite(step).all():
                raise ValueError(f"frame {number} moved too far in float64")
            displacement += step
            largest_step = max(largest_step, float(np.max(np.linalg.norm(step, axis=1))))
        previous = current
        values.append(float(np.mean(np.sum(displacement * displacement, axis=1))))

    if not values:
        raise ValueError("frames must contain at least one frame")
    mean_squared = np.array(values, dtype=np.float64)
    mean_squared.setflags(write=False)
    return TracerDisplacement(mean_squared=mean_squared, largest_step=largest_step)


def multi_origin_tracer_mean_squared_displacement(
    frames: Iterable[mx.array | np.ndarray],
    *,
    frame_interval: float,
    lags: Sequence[int] | np.ndarray,
    cell: Cell | None,
    particles: Sequence[int] | np.ndarray | None = None,
    drift_reference: Sequence[int] | np.ndarray | None = None,
) -> MultiOriginTracerDisplacement:
    """Average squared tracer displacement over every available time origin.

    Frames must be uniformly spaced by ``frame_interval`` and are consumed in
    one pass on the CPU in float64, so generators and reused frame buffers are
    supported. Memory is bounded by ``max(lags) + 1`` and the tracked particle
    count rather than the trajectory length. Shared compute admission is checked
    once before copying coordinates or allocating the lag ring buffer.

    In a fixed periodic cell, adjacent frames are unwrapped in float64 by
    choosing the shortest periodic image of each single-frame step. Minimum
    image is never applied directly across a multi-frame lag. Each triclinic
    step is certified against ``1.5`` times the smallest perpendicular height of
    the cell, because any periodic image outside the 27-image neighborhood of
    the nearest fractional shift has at least one fractional offset of magnitude
    ``>= 1.5``. If a step on a skewed basis cannot be certified as the shortest
    periodic image, this function fails closed rather than silently returning a
    wrong image. Unwrap the trajectory first and pass ``cell=None`` in that
    case. A particle that truly moves half a cell or more between adjacent
    frames aliases to a shorter step, and wrapped coordinates cannot detect it.
    A ``largest_step`` near half the smallest entry of
    ``cell.perpendicular_heights`` warns that frames are too sparse, while a
    small value still does not prove dense sampling because a move near a whole
    lattice vector also wraps to a small step.

    No translational drift is subtracted by default. When ``drift_reference`` is
    provided, each reference particle is unwrapped with the same adjacent-frame
    convention and the arithmetic mean displacement (reference centroid) of that
    group is subtracted at every step. Do not pass the tracers themselves unless
    you specifically intend to remove collective tracer motion, because
    equal-weight centroid drift of the tracers biases self-diffusion and differs
    from mass-weighted center-of-mass drift for unequal masses.

    Overlapping time origins are correlated across origins and across lags. This
    function reports displacement only, not a fitted diffusion coefficient or
    ionic conductivity.

    Args:
        frames: Uniformly sampled coordinates with shape ``(n_atoms, 3)`` in
            one length unit and a fixed particle order. At least
            ``max(lags) + 1`` frames are required.
        frame_interval: Finite positive time spacing between adjacent frames in
            the caller's time unit.
        lags: Non-empty sequence of distinct nonnegative integer lag indices.
        cell: Fixed periodic cell in the same length unit for wrapped frames, or
            ``None`` when frames are already unwrapped. Trajectories with a
            changing cell must be unwrapped first.
        particles: Distinct nonnegative indices of the tracer particles to
            average. ``None`` selects all particles.
        drift_reference: Optional distinct nonnegative indices of a reference
            group whose unwrapped arithmetic mean displacement is subtracted
            from every tracer step. ``None`` leaves collective drift intact.

    Returns:
        Lag times, origin counts, mean squared displacement at each requested
        lag, and the largest adjacent-frame step across all tracked particles.

    Raises:
        TypeError: If ``cell`` is neither a `Cell` nor ``None``, if
            ``frame_interval`` is not a real number, if ``lags``, ``particles``,
            or ``drift_reference`` does not hold integers, or if a frame is not
            real.
        ValueError: If ``frame_interval`` is not finite and positive, if
            ``lags``, ``particles``, or ``drift_reference`` is invalid, if
            ``frames`` has too few frames for ``max(lags)``, if a shape or
            index is invalid, if a tracked coordinate is not finite, if a
            periodic step cannot be unwrapped or certified in float64, or if a
            step, norm, or mean squared displacement overflows float64.
        MemoryError: If shared compute admission refuses the lag workspace.
    """

    setup = _prepare_multi_origin_run(
        frames,
        frame_interval=frame_interval,
        lags=lags,
        cell=cell,
        particles=particles,
        drift_reference=drift_reference,
    )
    history = np.empty((setup.window, setup.n_selected, 3), dtype=np.float64)
    displacement = np.zeros((setup.n_selected, 3), dtype=np.float64)
    diff = np.empty((setup.n_selected, 3), dtype=np.float64)
    diff_flat = diff.ravel()
    history[0] = 0.0

    msd_sums = np.zeros(setup.lag_indices.size, dtype=np.float64)
    origin_counts = np.zeros(setup.lag_indices.size, dtype=np.int64)
    largest_step = 0.0
    n_frames = 1

    for number, frame in enumerate(setup.iterator, start=1):
        step_max = _advance_unwrapped_displacement(
            frame, number=number, setup=setup, displacement=displacement
        )
        largest_step = max(largest_step, step_max)
        if setup.max_lag > 0:
            with np.errstate(over="ignore"):
                for slot in range(setup.lag_indices.size):
                    lag = int(setup.lag_indices[slot])
                    if 0 < lag <= number:
                        np.subtract(
                            displacement, history[(number - lag) % setup.window], out=diff
                        )
                        sq_sum = float(np.dot(diff_flat, diff_flat))
                        if not np.isfinite(sq_sum):
                            raise ValueError(
                                f"frame {number} squared displacement overflowed float64"
                            )
                        msd_sums[slot] += sq_sum
                        origin_counts[slot] += 1
        history[number % setup.window] = displacement
        n_frames = number + 1

    if n_frames <= setup.max_lag:
        raise ValueError(
            f"frames has {n_frames} frame(s), but lag {setup.max_lag} requires at least "
            f"{setup.max_lag + 1}"
        )
    if setup.zero_slot is not None:
        origin_counts[setup.zero_slot] = n_frames
    with np.errstate(over="ignore"):
        mean_squared = np.divide(
            msd_sums, origin_counts.astype(np.float64) * setup.n_selected, dtype=np.float64
        )
    if setup.zero_slot is not None:
        mean_squared[setup.zero_slot] = 0.0
    if not np.isfinite(largest_step) or not np.isfinite(mean_squared).all():
        raise ValueError("mean squared displacement overflowed float64")
    setup.lag_times.setflags(write=False)
    origin_counts.setflags(write=False)
    mean_squared.setflags(write=False)
    return MultiOriginTracerDisplacement(
        lag_times=setup.lag_times,
        origin_counts=origin_counts,
        mean_squared=mean_squared,
        largest_step=largest_step,
    )


def collective_charge_mean_squared_displacement(
    frames: Iterable[mx.array | np.ndarray],
    *,
    charges: Sequence[float] | np.ndarray,
    frame_interval: float,
    lags: Sequence[int] | np.ndarray,
    cell: Cell | None,
    particles: Sequence[int] | np.ndarray | None = None,
    drift_reference: Sequence[int] | np.ndarray | None = None,
) -> CollectiveChargeDisplacement:
    """Compute multi-origin collective charge displacement with self and cross terms.

    Frames must be uniformly spaced by ``frame_interval`` and are consumed in
    one pass on the CPU in float64, so generators and reused frame buffers are
    supported. Memory is bounded by ``max(lags) + 1`` and the tracked particle
    count rather than the trajectory length, storing a ``(max(lags) + 1, M, 3)``
    displacement ring buffer to evaluate both the collective charge
    displacement ``delta M(t, k) = sum_i q_i * (d_i(t + k) - d_i(t))`` and the
    self term from the same lag differences. Shared compute admission is
    checked once before copying frame 0 coordinates or materializing compact
    range inputs.

    In a fixed periodic cell, adjacent frames are unwrapped in float64 using
    the same shortest-image convention and triclinic certification as
    `multi_origin_tracer_mean_squared_displacement`. If a step on a skewed
    basis cannot be certified, this function fails closed rather than silently
    returning a wrong image. Unwrap the trajectory first and pass ``cell=None``
    in that case.

    No translational drift is subtracted by default. For a charge-neutral group
    (``net_charge == 0``), uniform rigid drift cancels in ``total_mean_squared``
    while shifting ``self_mean_squared`` and ``cross_mean_squared`` by equal
    and opposite amounts. For a group with nonzero ``net_charge``, uniform
    drift contributes directly to ``total_mean_squared``. Pass
    ``drift_reference`` to subtract the unwrapped arithmetic mean displacement
    of an explicit reference group (such as a host framework) at every step. Do
    not pass the mobile ions themselves unless you intend to remove their
    collective motion.

    Overlapping time origins are correlated across origins and across lags.
    This function reports collective charge displacement (total, self, and
    cross terms) in the caller's ``(charge * length)^2`` units only, not ionic
    conductivity. Estimating ionic conductivity additionally requires fixed
    volume, temperature, an explicit charge convention (such as formal or
    effective charges), a drift reference frame, a verified linear diffusive
    regime, and uncertainty across independent replicas.

    Args:
        frames: Uniformly sampled coordinates with shape ``(n_atoms, 3)`` in
            one length unit and a fixed particle order. At least
            ``max(lags) + 1`` frames are required.
        charges: One-dimensional sequence or array of finite real charges with
            one entry per selected particle, matching ``n_atoms`` when
            ``particles`` is ``None`` and ``len(particles)`` (in the same
            order) when ``particles`` is provided.
        frame_interval: Finite positive time spacing between adjacent frames in
            the caller's time unit.
        lags: Non-empty sequence of distinct nonnegative integer lag indices.
        cell: Fixed periodic cell in the same length unit for wrapped frames,
            or ``None`` when frames are already unwrapped. Trajectories with a
            changing cell must be unwrapped first.
        particles: Distinct nonnegative indices of the charged particles to
            include. ``None`` selects all particles.
        drift_reference: Optional distinct nonnegative indices of a reference
            group whose unwrapped arithmetic mean displacement is subtracted
            from every selected particle step. ``None`` leaves collective drift
            intact.

    Returns:
        Lag times, origin counts, total, self, and cross collective charge
        mean squared displacements, net charge of the selection, and the
        largest adjacent-frame step across all tracked particles.

    Raises:
        TypeError: If ``cell`` is neither a `Cell` nor ``None``, if
            ``frame_interval`` is not a real number, if ``charges`` is not a
            sequence or array of real numbers, if ``lags``, ``particles``, or
            ``drift_reference`` does not hold integers, or if a frame is not
            real.
        ValueError: If ``frame_interval`` is not finite and positive, if
            ``charges``, ``lags``, ``particles``, or ``drift_reference`` is
            invalid, if ``charges`` length does not match the selected particle
            count, if ``frames`` has too few frames for ``max(lags)``, if a
            shape or index is invalid, if a tracked coordinate is not finite,
            if a periodic step cannot be unwrapped or certified in float64, or
            if charges, steps, norms, or charge displacements overflow float64.
        MemoryError: If shared compute admission refuses the lag workspace.
    """

    setup = _prepare_multi_origin_run(
        frames,
        frame_interval=frame_interval,
        lags=lags,
        cell=cell,
        particles=particles,
        drift_reference=drift_reference,
        charges=charges,
    )
    assert setup.charge_values is not None and setup.charges_sq is not None
    charge_values = setup.charge_values
    charges_sq = setup.charges_sq

    history = np.empty((setup.window, setup.n_selected, 3), dtype=np.float64)
    displacement = np.zeros((setup.n_selected, 3), dtype=np.float64)
    diff = np.empty((setup.n_selected, 3), dtype=np.float64)
    sq_norms = np.empty(setup.n_selected, dtype=np.float64)
    history[0] = 0.0

    total_sums = np.zeros(setup.lag_indices.size, dtype=np.float64)
    self_sums = np.zeros(setup.lag_indices.size, dtype=np.float64)
    origin_counts = np.zeros(setup.lag_indices.size, dtype=np.int64)
    largest_step = 0.0
    n_frames = 1

    for number, frame in enumerate(setup.iterator, start=1):
        step_max = _advance_unwrapped_displacement(
            frame, number=number, setup=setup, displacement=displacement
        )
        largest_step = max(largest_step, step_max)
        if setup.max_lag > 0:
            with np.errstate(over="ignore", invalid="ignore"):
                for slot in range(setup.lag_indices.size):
                    lag = int(setup.lag_indices[slot])
                    if 0 < lag <= number:
                        prev_slot = (number - lag) % setup.window
                        np.subtract(displacement, history[prev_slot], out=diff)
                        delta_m = charge_values @ diff
                        total_sq = float(np.dot(delta_m, delta_m))
                        np.multiply(diff, diff, out=diff)
                        np.sum(diff, axis=1, out=sq_norms)
                        self_sq = float(np.dot(charges_sq, sq_norms))
                        if (
                            not np.isfinite(delta_m).all()
                            or not np.isfinite(total_sq)
                            or not np.isfinite(self_sq)
                        ):
                            raise ValueError(
                                f"frame {number} collective charge displacement overflowed float64"
                            )
                        total_sums[slot] += total_sq
                        self_sums[slot] += self_sq
                        origin_counts[slot] += 1
        history[number % setup.window] = displacement
        n_frames = number + 1

    if n_frames <= setup.max_lag:
        raise ValueError(
            f"frames has {n_frames} frame(s), but lag {setup.max_lag} requires at least "
            f"{setup.max_lag + 1}"
        )
    if setup.zero_slot is not None:
        origin_counts[setup.zero_slot] = n_frames
    with np.errstate(over="ignore", invalid="ignore"):
        counts_f = origin_counts.astype(np.float64)
        total_mean_squared = np.divide(total_sums, counts_f, dtype=np.float64)
        self_mean_squared = np.divide(self_sums, counts_f, dtype=np.float64)
        if setup.zero_slot is not None:
            total_mean_squared[setup.zero_slot] = 0.0
            self_mean_squared[setup.zero_slot] = 0.0
        cross_mean_squared = total_mean_squared - self_mean_squared
        if setup.zero_slot is not None:
            cross_mean_squared[setup.zero_slot] = 0.0
    if (
        not np.isfinite(largest_step)
        or not np.isfinite(total_mean_squared).all()
        or not np.isfinite(self_mean_squared).all()
        or not np.isfinite(cross_mean_squared).all()
    ):
        raise ValueError("collective charge displacement overflowed float64")
    for arr in (
        setup.lag_times,
        origin_counts,
        total_mean_squared,
        self_mean_squared,
        cross_mean_squared,
    ):
        arr.setflags(write=False)
    return CollectiveChargeDisplacement(
        lag_times=setup.lag_times,
        origin_counts=origin_counts,
        total_mean_squared=total_mean_squared,
        self_mean_squared=self_mean_squared,
        cross_mean_squared=cross_mean_squared,
        net_charge=setup.net_charge,
        largest_step=largest_step,
    )


def fit_tracer_msd_window(
    replicas: Sequence[MultiOriginTracerDisplacement],
    *,
    time_window: tuple[float, float],
) -> TracerWindowFit:
    """Fit ``y = intercept + slope * t`` on an explicit 3D MSD time window.

    Replicas are processed one at a time on the CPU in float64, retaining only
    the common lag-time grid and per-replica fit outputs, with shared compute
    admission checked once before sorting or casting curves. Each replica is
    fit separately by unweighted ordinary least squares with a free intercept
    and without weighting by ``origin_counts``. Overlapping origins inside a
    replica are correlated, so uncertainty is reported only as the
    between-replica standard error of the arithmetic mean for two or more
    replicas. Negative raw ``mean_squared`` values are rejected, while negative
    fitted slopes on decreasing nonnegative curves stay signed.

    To expose curvature, the sorted window points are split into disjoint early
    and late halves (at least two distinct times each) and fit the same way.
    The caller is responsible for unaliased sampling, statistical independence
    of replicas, matching drift-reference choices, 3D coordinates in consistent
    units (slopes are divided by 6), and verifying a linear diffusive regime
    before claiming a physical diffusion coefficient. Conductivity needs
    separate validation.

    Args:
        replicas: Non-empty sequence of `MultiOriginTracerDisplacement` results
            sharing a common lag-time grid (lag order may differ).
        time_window: Caller-chosen finite positive ``(start_time, end_time)``
            interval with ``0 < start_time < end_time`` selecting at least 4
            distinct lag times.

    Returns:
        Signed apparent diffusivities, free intercepts, between-replica mean
        and standard error, and early/late half-window apparent diffusivities.

    Raises:
        TypeError: If ``replicas`` or ``time_window`` has an invalid type.
        ValueError: If ``replicas`` is empty, grids are invalid, negative, or
            mismatched, ``time_window`` is invalid or selects fewer than 4
            distinct times, or the fit overflows float64.
        MemoryError: If shared compute admission refuses the scratch workspace.
    """

    if isinstance(
        replicas, (str, bytes, bytearray, MultiOriginTracerDisplacement)
    ) or not isinstance(replicas, Sequence):
        raise TypeError("replicas must be a sequence of MultiOriginTracerDisplacement objects")
    n_replicas = len(replicas)
    if n_replicas == 0:
        raise ValueError("replicas must contain at least one MultiOriginTracerDisplacement")
    start, end = _parse_time_window(time_window)

    grid_len: int | None = None
    for idx, replica in enumerate(replicas):
        if not isinstance(replica, MultiOriginTracerDisplacement):
            raise TypeError(f"replica {idx} must be a MultiOriginTracerDisplacement")
        raw_times, raw_msd = np.asarray(replica.lag_times), np.asarray(replica.mean_squared)
        counts = np.asarray(replica.origin_counts)
        if raw_times.dtype.kind not in "iuf" or raw_msd.dtype.kind not in "iuf":
            raise TypeError(f"replica {idx} lag_times and mean_squared must contain real numbers")
        if (
            raw_times.ndim != 1
            or raw_times.size == 0
            or raw_msd.shape != raw_times.shape
            or counts.shape != raw_times.shape
        ):
            raise ValueError(f"replica {idx} arrays must be non-empty 1D arrays of matching length")
        if not np.issubdtype(counts.dtype, np.integer):
            raise ValueError(f"replica {idx} origin_counts must contain positive integers")
        if grid_len is None:
            grid_len = int(raw_times.size)
        elif int(raw_times.size) != grid_len:
            raise ValueError("replicas must share a common lag_times grid")

    assert grid_len is not None
    # Single-curve sorting/casting scratch, common grid, window basis, and per-replica outputs.
    _admission.admit(additional_bytes=104 * grid_len + 48 * n_replicas)

    common_times: np.ndarray | None = None
    mask: np.ndarray | None = None
    window_times: np.ndarray | None = None
    full_basis: tuple[float, np.ndarray, float] | None = None
    early_basis: tuple[float, np.ndarray, float] | None = None
    late_basis: tuple[float, np.ndarray, float] | None = None
    mid = 0
    apparent = np.empty(n_replicas, dtype=np.float64)
    intercepts = np.empty(n_replicas, dtype=np.float64)
    early_apparent = np.empty(n_replicas, dtype=np.float64)
    late_apparent = np.empty(n_replicas, dtype=np.float64)

    for idx, replica in enumerate(replicas):
        counts = np.asarray(replica.origin_counts)
        if int(counts.min()) <= 0:
            raise ValueError(f"replica {idx} origin_counts must contain positive integers")
        times = np.asarray(replica.lag_times, dtype=np.float64)
        msd = np.asarray(replica.mean_squared, dtype=np.float64)
        if not np.isfinite(times).all() or float(times.min()) < 0.0:
            raise ValueError(f"replica {idx} lag_times must be finite and nonnegative")
        if not np.isfinite(msd).all() or float(msd.min()) < 0.0:
            raise ValueError(f"replica {idx} mean_squared must be finite and nonnegative")
        order = np.argsort(times, kind="mergesort")
        ordered_times = times[order]
        if common_times is None:
            if ordered_times.size > 1 and np.any(np.diff(ordered_times) <= 0.0):
                raise ValueError(f"replica {idx} has duplicate lag times")
            common_times = ordered_times
            mask = (common_times >= start) & (common_times <= end)
            window_times = np.array(common_times[mask], dtype=np.float64, copy=True)
            if window_times.size < 4:
                raise ValueError("time_window must select at least 4 distinct lag times")
            mid = window_times.size // 2
            full_basis = _ols_basis(window_times)
            early_basis = _ols_basis(window_times[:mid])
            late_basis = _ols_basis(window_times[mid:])
        elif not np.array_equal(ordered_times, common_times):
            raise ValueError("replicas must share a common lag_times grid")

        assert mask is not None and full_basis is not None
        assert early_basis is not None and late_basis is not None
        window_y = msd[order[mask]]
        intercept, slope = _ols_1d(window_y, full_basis)
        intercepts[idx] = intercept
        apparent[idx] = slope / 6.0
        early_apparent[idx] = _ols_1d(window_y[:mid], early_basis)[1] / 6.0
        late_apparent[idx] = _ols_1d(window_y[mid:], late_basis)[1] / 6.0

    assert window_times is not None
    with np.errstate(over="ignore"):
        mean_apparent = float(np.mean(apparent))
        mean_early = float(np.mean(early_apparent))
        mean_late = float(np.mean(late_apparent))
        standard_error = (
            float(np.std(apparent, ddof=1)) / float(np.sqrt(n_replicas))
            if n_replicas >= 2
            else None
        )
    if any(not np.isfinite(v) for v in (mean_apparent, mean_early, mean_late)) or (
        standard_error is not None and not np.isfinite(standard_error)
    ):
        raise ValueError("linear window fit summary overflowed float64")

    for arr in (window_times, apparent, intercepts, early_apparent, late_apparent):
        arr.setflags(write=False)
    return TracerWindowFit(
        lag_times=window_times,
        apparent_diffusivities=apparent,
        intercepts=intercepts,
        mean_apparent_diffusivity=mean_apparent,
        standard_error=standard_error,
        early_apparent_diffusivities=early_apparent,
        late_apparent_diffusivities=late_apparent,
        mean_early_apparent_diffusivity=mean_early,
        mean_late_apparent_diffusivity=mean_late,
    )


def _positive_finite_float(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _unique_nonnegative_ints(values: Sequence[int] | np.ndarray, name: str) -> np.ndarray:
    if not isinstance(values, (np.ndarray, range)) and isinstance(values, Sequence):
        if isinstance(values, (str, bytes, bytearray)):
            raise TypeError(f"{name} must contain integer indices")
        if any(isinstance(item, (bool, np.bool_)) for item in values):
            raise TypeError(f"{name} must contain integer indices")
    indices = np.asarray(values)
    if indices.ndim != 1 or indices.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError(f"{name} must contain integer indices")
    if int(indices.min()) < 0 or np.unique(indices).size != indices.size:
        raise ValueError(f"{name} must be distinct and nonnegative")
    if int(indices.max()) > np.iinfo(np.int64).max:
        raise ValueError(f"{name} exceeds int64 range")
    return indices.astype(np.int64)


def _validate_range(values: range, name: str) -> tuple[int, int]:
    n = len(values)
    if n == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
    first, last = values[0], values[-1]
    low, high = (first, last) if first <= last else (last, first)
    if low < 0:
        raise ValueError(f"{name} must be distinct and nonnegative")
    if high > np.iinfo(np.int64).max:
        raise ValueError(f"{name} exceeds int64 range")
    return n, high


def _materialize_range(values: range) -> np.ndarray:
    n = len(values)
    if n == 1:
        return np.array([values[0]], dtype=np.int64)
    return np.int64(values.start) + np.arange(n, dtype=np.int64) * np.int64(values.step)


def _parse_index_input(
    values: Sequence[int] | np.ndarray, name: str
) -> tuple[np.ndarray | None, int, int]:
    if isinstance(values, range):
        n, high = _validate_range(values, name)
        return None, n, high
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must contain integer indices")
    if isinstance(values, np.ndarray):
        if values.ndim == 1 and values.size > _LAZY_SEQ_PRECHECK:
            _admission.admit(additional_bytes=56 * values.size)
    elif isinstance(values, Sequence) and len(values) > _LAZY_SEQ_PRECHECK:
        _admission.admit(additional_bytes=56 * len(values))
    indices = _unique_nonnegative_ints(values, name)
    return indices, int(indices.size), int(indices.max())


def _particle_indices(particles: Sequence[int] | np.ndarray) -> np.ndarray:
    return _unique_nonnegative_ints(particles, "particles")


def _resolve_tracked_groups(
    tracers: np.ndarray | None,
    reference: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    if reference is None:
        return tracers, None, None
    if tracers is None:
        return None, None, reference
    tracked = np.union1d(tracers, reference)
    tracer_slots = np.searchsorted(tracked, tracers)
    ref_slots = np.searchsorted(tracked, reference)
    return tracked, tracer_slots, ref_slots


@dataclass
class _MultiOriginSetup:
    iterator: Iterator[mx.array | np.ndarray]
    shape: tuple[int, int]
    n_selected: int
    window: int
    max_lag: int
    lag_indices: np.ndarray
    lag_times: np.ndarray
    zero_slot: int | None
    tracked_indices: np.ndarray | None
    tracer_slots: np.ndarray | None
    ref_slots: np.ndarray | None
    matrix: np.ndarray | None
    inverse: np.ndarray | None
    ortho_lengths: np.ndarray | None
    shifts: np.ndarray | None
    cert_limit_sq: float
    previous: np.ndarray
    charge_values: np.ndarray | None
    charges_sq: np.ndarray | None
    net_charge: float


def _validate_charge_sequence_items(charges: Sequence[float]) -> None:
    for item in charges:
        if isinstance(item, (bool, np.bool_)):
            raise TypeError("charges must contain real numbers")
        if isinstance(item, (int, float, np.integer, np.floating)):
            try:
                value = float(item)
            except OverflowError:
                raise ValueError("charges must contain finite real numbers") from None
            if not np.isfinite(value):
                raise ValueError("charges must contain finite real numbers")
        elif isinstance(item, (Sequence, np.ndarray, mx.array)) and not isinstance(
            item, (str, bytes, bytearray)
        ):
            raise ValueError("charges must be a non-empty one-dimensional sequence")
        else:
            raise TypeError("charges must contain real numbers")


def _inspect_charges(charges: Sequence[float] | np.ndarray) -> int:
    if isinstance(charges, (str, bytes, bytearray)):
        raise TypeError("charges must contain real numbers")
    if isinstance(charges, range):
        n_charges = len(charges)
        if n_charges == 0:
            raise ValueError("charges must be a non-empty one-dimensional sequence")
        try:
            low_f = float(charges[0])
            high_f = float(charges[-1])
        except OverflowError:
            raise ValueError("charges must contain finite real numbers") from None
        if not (np.isfinite(low_f) and np.isfinite(high_f)):
            raise ValueError("charges must contain finite real numbers")
        return n_charges
    if isinstance(charges, np.ndarray):
        if charges.ndim != 1 or charges.size == 0:
            raise ValueError("charges must be a non-empty one-dimensional sequence")
        if charges.dtype.kind not in "iuf":
            raise TypeError("charges must contain real numbers")
        if charges.size <= _CHARGES_EAGER_LIMIT and not np.isfinite(charges).all():
            raise ValueError("charges must contain finite real numbers")
        return int(charges.size)
    if isinstance(charges, mx.array):
        if charges.ndim != 1 or charges.size == 0:
            raise ValueError("charges must be a non-empty one-dimensional sequence")
        if charges.dtype == mx.bool_ or not (
            mx.issubdtype(charges.dtype, mx.integer)
            or mx.issubdtype(charges.dtype, mx.floating)
        ):
            raise TypeError("charges must contain real numbers")
        if charges.size <= _CHARGES_EAGER_LIMIT:
            arr = np.array(charges, copy=True)
            if not np.isfinite(arr).all():
                raise ValueError("charges must contain finite real numbers")
        return int(charges.size)
    if isinstance(charges, Sequence):
        n_charges = len(charges)
        if n_charges == 0:
            raise ValueError("charges must be a non-empty one-dimensional sequence")
        if n_charges <= _CHARGES_EAGER_LIMIT:
            _validate_charge_sequence_items(charges)
        return n_charges
    raise TypeError("charges must be a sequence or array of real numbers")


def _materialize_charges(
    charges: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    if isinstance(charges, range):
        n_charges = len(charges)
        info = np.iinfo(np.int64)
        if (
            info.min <= charges[0] <= info.max
            and info.min <= charges[-1] <= info.max
            and info.min <= charges.step <= info.max
        ):
            values = _materialize_range(charges).astype(np.float64)
        elif n_charges == 1:
            values = np.array([float(charges[0])], dtype=np.float64)
        else:
            try:
                step_f = float(charges.step)
            except OverflowError:
                raise ValueError("charges overflowed float64") from None
            with np.errstate(over="ignore", invalid="ignore"):
                values = float(charges.start) + np.arange(n_charges, dtype=np.float64) * step_f
    elif isinstance(charges, np.ndarray):
        values = np.array(charges, dtype=np.float64, copy=True)
    elif isinstance(charges, mx.array):
        values = np.array(charges, copy=True).astype(np.float64, copy=False)
    else:
        assert isinstance(charges, Sequence)
        if len(charges) > _CHARGES_EAGER_LIMIT:
            _validate_charge_sequence_items(charges)
        values = np.fromiter(
            (float(item) for item in charges), dtype=np.float64, count=len(charges)
        )

    if not np.isfinite(values).all():
        raise ValueError("charges must contain finite real numbers")
    with np.errstate(over="ignore", invalid="ignore"):
        charges_sq = values * values
        net_charge = float(np.sum(values))
    if not np.isfinite(charges_sq).all() or not np.isfinite(net_charge):
        raise ValueError("charges overflowed float64")
    return values, charges_sq, net_charge


def _prepare_multi_origin_run(
    frames: Iterable[mx.array | np.ndarray],
    *,
    frame_interval: float,
    lags: Sequence[int] | np.ndarray,
    cell: Cell | None,
    particles: Sequence[int] | np.ndarray | None,
    drift_reference: Sequence[int] | np.ndarray | None,
    charges: Sequence[float] | np.ndarray | object = _UNSET,
) -> _MultiOriginSetup:
    if cell is not None and not isinstance(cell, Cell):
        raise TypeError("cell must be a Cell, or None for unwrapped frames")
    interval = _positive_finite_float(frame_interval, "frame_interval")
    lag_arr, n_lags, max_lag = _parse_index_input(lags, "lags")
    if not np.isfinite(float(max_lag) * interval):
        raise ValueError("lag times overflow float64")
    tracer_arr: np.ndarray | None = None
    n_tracers_sel = 0
    max_tracer = -1
    if particles is not None:
        tracer_arr, n_tracers_sel, max_tracer = _parse_index_input(particles, "particles")
    ref_arr: np.ndarray | None = None
    n_ref = 0
    max_ref = -1
    if drift_reference is not None:
        ref_arr, n_ref, max_ref = _parse_index_input(drift_reference, "drift_reference")

    has_charges = charges is not _UNSET
    n_charges = 0
    if has_charges:
        n_charges = _inspect_charges(charges)  # type: ignore[arg-type]
        if particles is not None and n_charges != n_tracers_sel:
            raise ValueError(
                f"charges has length {n_charges}, expected {n_tracers_sel} to match particles"
            )

    matrix: np.ndarray | None = None
    inverse: np.ndarray | None = None
    ortho_lengths: np.ndarray | None = None
    shifts: np.ndarray | None = None
    cert_limit_sq = 0.0
    if cell is not None:
        matrix, inverse, ortho_lengths, shifts, cert_limit_sq = _prepare_periodic_cell(cell)

    iterator = iter(frames)
    try:
        first_frame = next(iterator)
    except StopIteration:
        raise ValueError("frames must contain at least one frame") from None

    shape = tuple(np.shape(first_frame))
    if len(shape) != 2 or shape[1] != 3 or shape[0] == 0:
        raise ValueError("frames must have shape (n_atoms, 3) with at least one atom")
    n_atoms = shape[0]
    if particles is not None and max_tracer >= n_atoms:
        raise ValueError("particles contains an index outside the frames")
    if drift_reference is not None and max_ref >= n_atoms:
        raise ValueError("drift_reference contains an index outside the frames")

    n_selected = n_atoms if particles is None else n_tracers_sel
    if has_charges and n_charges != n_selected:
        raise ValueError(
            f"charges has length {n_charges}, expected {n_selected} to match selected particles"
        )
    if particles is None or drift_reference is None:
        n_tracked = n_selected
    else:
        n_tracked = min(n_atoms, n_selected + n_ref)
    window = max_lag + 1
    workspace_bytes = _multi_origin_workspace_bytes(
        window=window,
        n_tracers=n_selected,
        n_tracked=n_tracked,
        n_ref=n_ref,
        n_lags=n_lags,
        periodic=matrix is not None,
        triclinic=inverse is not None,
        collective_charge=has_charges,
    )
    _admission.admit(additional_bytes=workspace_bytes)

    lag_indices = _materialize_range(lags) if lag_arr is None else lag_arr
    lag_times = lag_indices.astype(np.float64) * interval
    selected_tracers = (
        None
        if particles is None
        else (_materialize_range(particles) if tracer_arr is None else tracer_arr)
    )
    selected_ref = (
        None
        if drift_reference is None
        else (_materialize_range(drift_reference) if ref_arr is None else ref_arr)
    )
    charge_values: np.ndarray | None = None
    charges_sq: np.ndarray | None = None
    net_charge = 0.0
    if has_charges:
        charge_values, charges_sq, net_charge = _materialize_charges(charges)  # type: ignore[arg-type]
    tracked_indices, tracer_slots, ref_slots = _resolve_tracked_groups(
        selected_tracers, selected_ref
    )
    previous = _selected_coordinates(first_frame, tracked_indices)
    del first_frame
    if not np.isfinite(previous).all():
        raise ValueError("frame 0 has a non-finite selected coordinate")

    zero_matches = np.flatnonzero(lag_indices == 0)
    zero_slot = int(zero_matches[0]) if zero_matches.size else None
    return _MultiOriginSetup(
        iterator=iterator,
        shape=(shape[0], shape[1]),
        n_selected=n_selected,
        window=window,
        max_lag=max_lag,
        lag_indices=lag_indices,
        lag_times=lag_times,
        zero_slot=zero_slot,
        tracked_indices=tracked_indices,
        tracer_slots=tracer_slots,
        ref_slots=ref_slots,
        matrix=matrix,
        inverse=inverse,
        ortho_lengths=ortho_lengths,
        shifts=shifts,
        cert_limit_sq=cert_limit_sq,
        previous=previous,
        charge_values=charge_values,
        charges_sq=charges_sq,
        net_charge=net_charge,
    )


def _advance_unwrapped_displacement(
    frame: mx.array | np.ndarray,
    *,
    number: int,
    setup: _MultiOriginSetup,
    displacement: np.ndarray,
) -> float:
    if tuple(np.shape(frame)) != setup.shape:
        raise ValueError(f"frame {number} has a different shape")
    current = _selected_coordinates(frame, setup.tracked_indices)
    if not np.isfinite(current).all():
        raise ValueError(f"frame {number} has a non-finite selected coordinate")
    with np.errstate(over="ignore"):
        step = current - setup.previous
        setup.previous = current
        del current
        if setup.matrix is not None:
            step = _minimum_image_f64(
                step,
                setup.matrix,
                setup.inverse,
                setup.ortho_lengths,
                setup.shifts,
                setup.cert_limit_sq,
                number,
            )
        elif not np.isfinite(step).all():
            raise ValueError(f"frame {number} moved too far in float64")
        step_max = float(np.max(np.linalg.norm(step, axis=1)))
    if not np.isfinite(step_max):
        raise ValueError(f"frame {number} step norm overflowed float64")
    tracer_step = step if setup.tracer_slots is None else step[setup.tracer_slots]
    with np.errstate(over="ignore"):
        if setup.ref_slots is not None:
            displacement += tracer_step - np.mean(step[setup.ref_slots], axis=0)
        else:
            displacement += tracer_step
    if not np.isfinite(displacement).all():
        raise ValueError(f"frame {number} displacement overflowed float64")
    return step_max


def _multi_origin_workspace_bytes(
    *,
    window: int,
    n_tracers: int,
    n_tracked: int,
    n_ref: int,
    n_lags: int,
    periodic: bool,
    triclinic: bool,
    collective_charge: bool = False,
) -> int:
    # Ring buffer, accumulated displacement, diff scratch, and tracer gather/drift temps.
    tracer_buffers = window + 4
    # Retained previous/current coordinates, adjacent step, norm scratch, and unwrapping temps.
    if triclinic:
        tracked_buffers = 10
    elif periodic:
        tracked_buffers = 5
    else:
        tracked_buffers = 4
    ref_bytes = 24 * n_ref + 8 * (n_tracked + n_tracers + n_ref)
    # Lag indices, lag times, accumulators, origin counts, output MSD, and division scratch.
    lag_bytes = 56 * n_lags
    total = 24 * (tracer_buffers * n_tracers + tracked_buffers * n_tracked) + ref_bytes + lag_bytes
    if collective_charge:
        # Charge, squared-charge, per-particle norm vectors, and extra lag arrays.
        total += 32 * n_tracers + 24 * n_lags
    return total


def _parse_time_window(time_window: tuple[float, float]) -> tuple[float, float]:
    if isinstance(time_window, (str, bytes, bytearray)) or not isinstance(time_window, Sequence):
        raise TypeError("time_window must be a two-element (start_time, end_time) sequence")
    if len(time_window) != 2:
        raise ValueError("time_window must contain exactly two endpoints")
    start = _positive_finite_float(time_window[0], "time_window[0]")
    end = _positive_finite_float(time_window[1], "time_window[1]")
    if end <= start:
        raise ValueError("time_window end must be greater than start")
    return start, end


def _ols_basis(t: np.ndarray) -> tuple[float, np.ndarray, float]:
    with np.errstate(over="ignore", invalid="ignore"):
        t_mean = float(np.mean(t))
        dt = t - t_mean
        denom = float(np.dot(dt, dt))
    if not np.isfinite(denom) or denom <= 0.0:
        raise ValueError("time_window points cannot fit a finite slope in float64")
    return t_mean, dt, denom


def _ols_1d(y: np.ndarray, basis: tuple[float, np.ndarray, float]) -> tuple[float, float]:
    """Fit y = intercept + slope * t on one replica in centered float64 OLS."""

    t_mean, dt, denom = basis
    with np.errstate(over="ignore", invalid="ignore"):
        y_mean = float(np.mean(y))
        slope = float(np.dot(y - y_mean, dt)) / denom
        intercept = y_mean - slope * t_mean
    if not np.isfinite(slope) or not np.isfinite(intercept):
        raise ValueError("linear window fit overflowed float64")
    return intercept, slope


def _prepare_periodic_cell(
    cell: Cell,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, float]:
    matrix = np.asarray(cell.matrix, dtype=np.float64)
    diagonal = np.diag(matrix)
    if np.all(matrix == np.diag(diagonal)) and np.all(diagonal > 0.0):
        return matrix, None, diagonal.copy(), None, 0.0
    inverse = np.linalg.inv(matrix)
    shifts = _TRICLINIC_OFFSETS @ matrix
    h_min = float(np.min(1.0 / np.linalg.norm(inverse, axis=0)))
    return matrix, inverse, None, shifts, (_CERT_HEIGHT_FACTOR * h_min) ** 2


def _minimum_image_f64(
    step: np.ndarray,
    matrix: np.ndarray,
    inverse: np.ndarray | None,
    ortho_lengths: np.ndarray | None,
    shifts: np.ndarray | None,
    cert_limit_sq: float,
    frame_number: int,
) -> np.ndarray:
    if ortho_lengths is not None:
        fractional = step / ortho_lengths
        if not np.isfinite(fractional).all() or float(np.max(np.abs(fractional))) >= 2**52:
            raise ValueError(f"frame {frame_number} moved too far to unwrap in float64")
        result = step - np.round(fractional) * ortho_lengths
        if not np.isfinite(result).all():
            raise ValueError(f"frame {frame_number} moved too far to unwrap in float64")
        return result

    assert inverse is not None and shifts is not None
    fractional = step @ inverse
    if not np.isfinite(fractional).all() or float(np.max(np.abs(fractional))) >= 2**52:
        raise ValueError(f"frame {frame_number} moved too far to unwrap in float64")
    base_offset = np.round(fractional)
    del fractional
    reduced = step - base_offset @ matrix
    best_sq = np.sum(reduced * reduced, axis=-1)
    chosen = np.zeros_like(reduced)
    for offset_vec, shift_vec in zip(_TRICLINIC_OFFSETS, shifts, strict=True):
        cand = reduced + shift_vec
        cand_sq = np.sum(cand * cand, axis=-1)
        better = cand_sq < best_sq
        if np.any(better):
            best_sq = np.where(better, cand_sq, best_sq)
            chosen = np.where(better[:, None], offset_vec, chosen)
    result = step + (chosen - base_offset) @ matrix
    result_sq = np.sum(result * result, axis=-1)
    if not np.isfinite(result).all() or not np.isfinite(result_sq).all():
        raise ValueError(f"frame {frame_number} moved too far to unwrap in float64")
    if float(np.max(result_sq)) >= cert_limit_sq:
        raise ValueError(
            f"frame {frame_number} shortest periodic image cannot be certified for this skewed "
            "cell. Unwrap the trajectory first and pass cell=None"
        )
    return result


def _selected_coordinates(frame: mx.array | np.ndarray, selected: np.ndarray | None) -> np.ndarray:
    """Copy only the selected particles, because a source may reuse its buffer."""

    if isinstance(frame, mx.array):
        if selected is not None:
            frame = frame[mx.array(selected)]
        values = np.array(frame, copy=True)
        if values.dtype.kind not in "iuf":
            raise TypeError("frames must contain real numbers")
        return values.astype(np.float64, copy=False)
    arr = np.asarray(frame)
    if arr.dtype.kind not in "iuf":
        raise TypeError("frames must contain real numbers")
    if selected is not None:
        return arr[selected].astype(np.float64, copy=False)
    return np.array(arr, dtype=np.float64, copy=True)


__all__ = [
    "CollectiveChargeDisplacement",
    "MultiOriginTracerDisplacement",
    "TracerDisplacement",
    "TracerWindowFit",
    "collective_charge_mean_squared_displacement",
    "fit_tracer_msd_window",
    "multi_origin_tracer_mean_squared_displacement",
    "tracer_mean_squared_displacement",
]
