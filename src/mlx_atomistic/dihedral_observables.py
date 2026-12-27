"""CPU float64 Karplus couplings and periodic basin observables from torsion angles."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mlx_atomistic import _admission

__all__ = [
    "BasinSummary",
    "KarplusAverage",
    "KarplusParameters",
    "average_karplus_coupling",
    "karplus_coupling_hz",
    "periodic_basin_mask",
    "summarize_basin",
]

_TWO_PI = 2.0 * math.pi
_CHUNK_FRAMES = 65_536


def _validate_finite_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite")
    return 0.0 if scalar == 0.0 else scalar


def _sequence_has_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            return True
        if value.dtype == object:
            return any(_sequence_has_bool(item) for item in value.flat)
        return False
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return any(_sequence_has_bool(item) for item in value)
    return False


def _inspect_real_array(
    value: object,
    *,
    name: str,
    allowed_ndims: tuple[int, ...],
) -> np.ndarray:
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a real numeric array")
    if not isinstance(value, np.ndarray) and _sequence_has_bool(value):
        raise TypeError(f"{name} must contain real numbers, not booleans")
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        raise TypeError(f"{name} must contain real numbers")
    if np.issubdtype(raw.dtype, np.complexfloating):
        raise TypeError(f"{name} must contain real numbers, not complex values")
    if raw.ndim not in allowed_ndims:
        expected = " or ".join(f"{dim}D" for dim in allowed_ndims)
        raise ValueError(f"{name} must be {expected}, got shape {raw.shape}")
    if raw.size == 0:
        raise ValueError(f"{name} must be non-empty")
    return raw


def _view_2d(raw: np.ndarray) -> tuple[np.ndarray, bool]:
    if raw.ndim == 1:
        return raw[:, None], True
    return raw, False


def _inspect_log_weights(log_weights: object, *, n_frames: int) -> np.ndarray | None:
    if log_weights is None:
        return None
    raw = _inspect_real_array(log_weights, name="log_weights", allowed_ndims=(1,))
    if raw.shape != (n_frames,):
        raise ValueError(f"log_weights must have shape ({n_frames},), got {raw.shape}")
    return raw


def _validate_and_find_max_log_weight(
    raw_lw: np.ndarray,
    lw_buf: np.ndarray,
    bool_buf: np.ndarray,
) -> float:
    """Validate 1D log weights in bounded chunks and return max finite value."""
    n_frames = int(raw_lw.shape[0])
    chunk = int(lw_buf.shape[0])
    max_finite = -math.inf

    for start in range(0, n_frames, chunk):
        stop = min(start + chunk, n_frames)
        n_cur = stop - start
        v_view = lw_buf[:n_cur]
        b_view = bool_buf[:n_cur]
        v_view[:] = raw_lw[start:stop]
        np.isnan(v_view, out=b_view)
        if np.any(b_view):
            raise ValueError("log_weights must not contain NaN or +inf")
        np.isposinf(v_view, out=b_view)
        if np.any(b_view):
            raise ValueError("log_weights must not contain NaN or +inf")
        np.isfinite(v_view, out=b_view)
        if np.any(b_view):
            chunk_max = float(np.max(v_view, where=b_view, initial=-math.inf))
            if chunk_max > max_finite:
                max_finite = chunk_max

    if not math.isfinite(max_finite):
        raise ValueError("log_weights must contain at least one finite entry with positive mass")
    return max_finite


def _normalize_weights_in_place(
    raw_lw: np.ndarray,
    lw_buf: np.ndarray,
    bool_buf: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Normalize log weights into one owned float64 buffer and return Kish N_eff."""
    shift = _validate_and_find_max_log_weight(raw_lw, lw_buf, bool_buf)
    n_frames = int(raw_lw.shape[0])
    weights = np.empty(n_frames, dtype=np.float64)
    chunk = int(lw_buf.shape[0])
    # Copy in chunks into the owned buffer, then subtract/exp/divide strictly in place.
    for start in range(0, n_frames, chunk):
        stop = min(start + chunk, n_frames)
        weights[start:stop] = raw_lw[start:stop]
    np.subtract(weights, shift, out=weights)
    np.exp(weights, out=weights)
    total = float(np.sum(weights))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("log_weights normalization overflowed or produced zero mass")
    np.divide(weights, total, out=weights)
    sum_w2 = float(np.dot(weights, weights))
    if not math.isfinite(sum_w2) or sum_w2 <= 0.0:
        raise ValueError("effective sample count overflowed float64")
    return weights, 1.0 / sum_w2


def _parse_bound_pair(pair: object, *, label: str) -> tuple[float, float, float]:
    if (
        isinstance(pair, (str, bytes, bytearray))
        or not isinstance(pair, Sequence)
        or len(pair) != 2
    ):
        raise TypeError(f"{label} must be a (low_rad, high_rad) pair")
    low_rad = _validate_finite_real(pair[0], f"{label}[0]")
    high_rad = _validate_finite_real(pair[1], f"{label}[1]")
    diff = high_rad - low_rad
    if not math.isfinite(diff):
        raise ValueError(f"{label} span overflowed float64")
    rem = math.remainder(diff, _TWO_PI)
    if rem == 0.0:
        raise ValueError(
            f"{label} endpoints are equivalent modulo 2*pi, got ({low_rad}, {high_rad})"
        )
    width = rem if rem > 0.0 else rem + _TWO_PI
    if width <= 0.0 or width >= _TWO_PI:
        raise ValueError(
            f"{label} must define a proper arc in (0, 2*pi), got ({low_rad}, {high_rad})"
        )
    return low_rad, high_rad, width


def _parse_bounds(
    bounds_rad: object,
    *,
    is_1d: bool,
    n_torsions: int,
) -> tuple[tuple[float, float, float], ...]:
    if is_1d:
        return (_parse_bound_pair(bounds_rad, label="bounds_rad"),)
    if isinstance(bounds_rad, (str, bytes, bytearray)) or not isinstance(bounds_rad, Sequence):
        raise TypeError("bounds_rad must be a sequence of (low_rad, high_rad) pairs")
    if len(bounds_rad) != n_torsions:
        raise ValueError(
            f"bounds_rad must have one (low_rad, high_rad) pair per torsion "
            f"({n_torsions}), got {len(bounds_rad)}"
        )
    return tuple(
        _parse_bound_pair(pair, label=f"bounds_rad[{index}]")
        for index, pair in enumerate(bounds_rad)
    )


def _validate_bool_mask(mask: object) -> np.ndarray:
    if isinstance(mask, (str, bytes, bytearray)):
        raise TypeError("mask must be a 1D boolean array")
    if isinstance(mask, np.ndarray):
        if mask.dtype != np.bool_:
            raise TypeError("mask must be a 1D boolean array")
        arr = mask
    else:
        if not isinstance(mask, Sequence) or any(
            not isinstance(item, (bool, np.bool_)) for item in mask
        ):
            raise TypeError("mask must be a 1D boolean array")
        arr = np.asarray(mask, dtype=np.bool_)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("mask must be a non-empty 1D boolean array")
    return arr


def _eval_karplus_chunk(
    src: np.ndarray,
    params: KarplusParameters,
    cos_view: np.ndarray,
    val_view: np.ndarray,
    bool_view: np.ndarray,
) -> None:
    cos_view[:] = src
    np.isfinite(cos_view, out=bool_view)
    if not np.all(bool_view):
        raise ValueError("angles_rad must contain only finite radian values")
    np.add(cos_view, params.phase_rad, out=cos_view)
    np.cos(cos_view, out=cos_view)
    np.multiply(cos_view, params.a_hz, out=val_view)
    np.add(val_view, params.b_hz, out=val_view)
    np.multiply(val_view, cos_view, out=val_view)
    np.add(val_view, params.c_hz, out=val_view)
    np.isfinite(val_view, out=bool_view)
    if not np.all(bool_view):
        raise ValueError("Karplus coupling evaluation overflowed float64")


@dataclass(frozen=True)
class KarplusParameters:
    """Explicit Karplus scalar-coupling coefficients in Hz and phase in radians.

    Evaluates ``J(theta) = a_hz * cos(theta + phase_rad)**2 + b_hz * cos(theta + phase_rad) + c_hz``
    for signed torsion angles ``theta`` in radians. The phase convention is
    additive on ``theta`` (for example, ``phase_rad = -math.pi / 3.0``
    evaluates ``cos(theta - 60 deg)``).

    Attributes:
        a_hz: Coefficient of ``cos(theta + phase_rad)**2`` in Hz.
        b_hz: Coefficient of ``cos(theta + phase_rad)`` in Hz.
        c_hz: Constant offset term in Hz.
        phase_rad: Additive phase offset in radians applied to ``theta``.
            Defaults to ``0.0``.
    """

    a_hz: float
    b_hz: float
    c_hz: float
    phase_rad: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "a_hz", _validate_finite_real(self.a_hz, "a_hz"))
        object.__setattr__(self, "b_hz", _validate_finite_real(self.b_hz, "b_hz"))
        object.__setattr__(self, "c_hz", _validate_finite_real(self.c_hz, "c_hz"))
        object.__setattr__(self, "phase_rad", _validate_finite_real(self.phase_rad, "phase_rad"))


@dataclass(frozen=True)
class KarplusAverage:
    """Ensemble-averaged Karplus scalar couplings in Hz and weighting Kish count.

    ``kish_neff`` measures sample-weight dispersion only and does not quantify
    time correlation, independent-replica uncertainty, or Karplus model error.

    Attributes:
        mean_hz: Read-only 1D float64 array of ensemble-mean couplings in Hz
            with shape ``(n_torsions,)`` (length 1 for single-torsion input).
        kish_neff: Kish effective sample count ``1 / sum(w_i**2)`` for the
            normalized frame weights.
        n_frames: Total number of frames included in the ensemble.
    """

    mean_hz: np.ndarray
    kish_neff: float
    n_frames: int


@dataclass(frozen=True)
class BasinSummary:
    """Population and conditional Kish effective count for one boolean basin mask.

    ``conditional_kish_neff`` reflects only weight dispersion among frames in
    the basin and does not quantify serial correlation or convergence.

    Attributes:
        raw_count: Unweighted number of frames inside the basin.
        population: Normalized ensemble weight inside the basin in ``[0, 1]``.
            Zero when the basin is empty or carries zero weight mass.
        conditional_kish_neff: Kish effective sample count of the conditional
            weight distribution within the basin. Zero when the basin is empty
            or carries zero weight mass.
    """

    raw_count: int
    population: float
    conditional_kish_neff: float


def karplus_coupling_hz(
    angles_rad: np.ndarray | Sequence[float] | Sequence[Sequence[float]],
    parameters: KarplusParameters,
) -> np.ndarray:
    """Evaluate a Karplus relation per signed torsion angle on the CPU in float64.

    Computes ``J(theta) = a_hz * cos(theta + phase_rad)**2 + b_hz * cos(theta + phase_rad) + c_hz``
    for each frame and torsion angle in radians. Shared compute admission is
    checked once before allocating output or bounded chunk scratch.

    Args:
        angles_rad: Finite signed torsion angles in radians with shape
            ``(n_frames,)`` for one torsion or ``(n_frames, n_torsions)`` for
            multiple torsions.
        parameters: `KarplusParameters` specifying ``a_hz``, ``b_hz``,
            ``c_hz``, and additive ``phase_rad``.

    Returns:
        Read-only float64 array of scalar couplings in Hz matching the input
        shape.

    Raises:
        TypeError: If ``parameters`` is not a `KarplusParameters` or if
            ``angles_rad`` contains booleans, complex numbers, or non-numeric
            values.
        ValueError: If ``angles_rad`` is empty, has wrong dimensionality,
            contains non-finite values, or overflows float64.
        MemoryError: If shared compute admission refuses the output or scratch
            allocation.
    """
    if not isinstance(parameters, KarplusParameters):
        raise TypeError("parameters must be a KarplusParameters instance")
    raw = _inspect_real_array(angles_rad, name="angles_rad", allowed_ndims=(1, 2))
    angles_2d, is_1d = _view_2d(raw)
    n_frames, n_torsions = int(angles_2d.shape[0]), int(angles_2d.shape[1])
    chunk = min(n_frames, _CHUNK_FRAMES)
    # Output array plus 2 float64, 1 bool, and ufunc chunk scratch buffers.
    _admission.admit(additional_bytes=8 * n_frames * n_torsions + 18 * chunk)

    out_2d = np.empty((n_frames, n_torsions), dtype=np.float64)
    cos_buf = np.empty(chunk, dtype=np.float64)
    val_buf = np.empty(chunk, dtype=np.float64)
    bool_buf = np.empty(chunk, dtype=np.bool_)

    with np.errstate(over="ignore", invalid="ignore"):
        for col_idx in range(n_torsions):
            col = angles_2d[:, col_idx]
            dst = out_2d[:, col_idx]
            for start in range(0, n_frames, chunk):
                stop = min(start + chunk, n_frames)
                n_cur = stop - start
                _eval_karplus_chunk(
                    col[start:stop],
                    parameters,
                    cos_buf[:n_cur],
                    val_buf[:n_cur],
                    bool_buf[:n_cur],
                )
                dst[start:stop] = val_buf[:n_cur]

    result = out_2d[:, 0] if is_1d else out_2d
    result.flags.writeable = False
    return result


def average_karplus_coupling(
    angles_rad: np.ndarray | Sequence[float] | Sequence[Sequence[float]],
    parameters: KarplusParameters,
    *,
    log_weights: np.ndarray | Sequence[float] | None = None,
) -> KarplusAverage:
    """Compute ensemble-averaged Karplus couplings in Hz and weighting Kish count.

    Evaluates the Karplus relation per frame before averaging over the ensemble
    (never evaluating at a mean torsion angle). Accepts uniform samples
    (``log_weights=None``) or explicit 1D log weights (including
    ``mbar.log_weights`` from a validated MBAR solve), normalized once in an
    owned 1D float64 buffer and invariant to a common additive shift, with
    ``-inf`` representing explicit zero weight. Shared compute admission is
    checked once before allocating weights or bounded chunk scratch, without
    copying the angle array.

    The returned ``kish_neff`` quantifies weighting dispersion only. Keep time
    correlation (statistical inefficiency), between-replica uncertainty, and
    Karplus parameterization error separate when assessing an ensemble.

    Args:
        angles_rad: Finite signed torsion angles in radians with shape
            ``(n_frames,)`` or ``(n_frames, n_torsions)``.
        parameters: `KarplusParameters` specifying ``a_hz``, ``b_hz``,
            ``c_hz``, and additive ``phase_rad``.
        log_weights: Optional 1D per-frame log weights of shape
            ``(n_frames,)``, or ``None`` for uniform sampling.

    Returns:
        A `KarplusAverage` holding one float64 mean in Hz per torsion, the
        weighting Kish effective sample count, and ``n_frames``.

    Raises:
        TypeError: If arguments have invalid types or contain booleans or
            complex numbers.
        ValueError: If arrays are empty, mismatched in frame count, contain
            non-finite angles, contain ``NaN`` or ``+inf`` log weights, carry
            zero total weight mass, or overflow float64.
        MemoryError: If shared compute admission refuses the scratch workspace.
    """
    if not isinstance(parameters, KarplusParameters):
        raise TypeError("parameters must be a KarplusParameters instance")
    raw_angles = _inspect_real_array(angles_rad, name="angles_rad", allowed_ndims=(1, 2))
    angles_2d, _ = _view_2d(raw_angles)
    n_frames, n_torsions = int(angles_2d.shape[0]), int(angles_2d.shape[1])
    raw_lw = _inspect_log_weights(log_weights, n_frames=n_frames)

    chunk = min(n_frames, _CHUNK_FRAMES)
    weight_bytes = 0 if raw_lw is None else 8 * n_frames
    # Owned weights (if any), 2 float64 + 1 bool + ufunc chunk buffers, and 1D means output.
    _admission.admit(additional_bytes=weight_bytes + 18 * chunk + 8 * n_torsions)

    cos_buf = np.empty(chunk, dtype=np.float64)
    val_buf = np.empty(chunk, dtype=np.float64)
    bool_buf = np.empty(chunk, dtype=np.bool_)

    if raw_lw is None:
        weights: np.ndarray | None = None
        kish_neff = float(n_frames)
    else:
        weights, kish_neff = _normalize_weights_in_place(raw_lw, val_buf, bool_buf)

    means = np.empty(n_torsions, dtype=np.float64)

    with np.errstate(over="ignore", invalid="ignore"):
        for col_idx in range(n_torsions):
            col = angles_2d[:, col_idx]
            acc = 0.0
            for start in range(0, n_frames, chunk):
                stop = min(start + chunk, n_frames)
                n_cur = stop - start
                _eval_karplus_chunk(
                    col[start:stop],
                    parameters,
                    cos_buf[:n_cur],
                    val_buf[:n_cur],
                    bool_buf[:n_cur],
                )
                if weights is None:
                    acc += float(np.sum(val_buf[:n_cur]))
                else:
                    acc += float(np.dot(weights[start:stop], val_buf[:n_cur]))
            mean_val = acc / n_frames if weights is None else acc
            if not math.isfinite(mean_val):
                raise ValueError("Karplus mean overflowed float64")
            means[col_idx] = 0.0 if mean_val == 0.0 else mean_val

    means.flags.writeable = False
    return KarplusAverage(mean_hz=means, kish_neff=kish_neff, n_frames=n_frames)


def periodic_basin_mask(
    angles_rad: np.ndarray | Sequence[float] | Sequence[Sequence[float]],
    bounds_rad: tuple[float, float] | Sequence[tuple[float, float]],
) -> np.ndarray:
    """Build a 1D boolean basin membership mask for half-open periodic arcs.

    Each pair ``(low_rad, high_rad)`` defines the directed proper arc of width
    ``width = (high_rad - low_rad) mod 2*pi`` in ``(0, 2*pi)``. Endpoints
    equivalent modulo ``2*pi`` are rejected. Membership uses the half-open
    lower-relative interval ``[low_rad, high_rad)`` modulo ``2*pi``: an angle
    ``theta`` is included when its lower-relative remainder
    ``(theta - low_rad) mod 2*pi`` is strictly less than ``width`` and
    ``(theta - high_rad) mod 2*pi`` is nonzero, so full-turn equivalents of
    ``low_rad`` are included, full-turn equivalents of ``high_rad`` are
    excluded, and arcs crossing ``+/-pi`` work without a seam discontinuity.

    For 2D ``(n_frames, n_torsions)`` inputs, a frame belongs to the basin when
    every torsion lies in its corresponding periodic arc. The returned boolean
    mask can be passed directly to `summarize_basin` or
    `basin_free_energy_difference`.

    Args:
        angles_rad: Finite torsion angles in radians with shape ``(n_frames,)``
            or ``(n_frames, n_torsions)``.
        bounds_rad: Single ``(low_rad, high_rad)`` pair in radians for 1D input,
            or a sequence of ``n_torsions`` pairs for 2D input.

    Returns:
        Read-only 1D boolean mask of shape ``(n_frames,)``.

    Raises:
        TypeError: If ``angles_rad`` or ``bounds_rad`` has invalid types.
        ValueError: If ``angles_rad`` is empty, has wrong dimensionality,
            contains non-finite values, or if any interval is non-finite,
            mismatched in length, or has endpoints equivalent modulo ``2*pi``.
        MemoryError: If shared compute admission refuses the scratch workspace.
    """
    raw = _inspect_real_array(angles_rad, name="angles_rad", allowed_ndims=(1, 2))
    angles_2d, is_1d = _view_2d(raw)
    n_frames, n_torsions = int(angles_2d.shape[0]), int(angles_2d.shape[1])
    parsed_bounds = _parse_bounds(bounds_rad, is_1d=is_1d, n_torsions=n_torsions)

    chunk = min(n_frames, _CHUNK_FRAMES)
    # Output bool mask plus 2 float64, 2 bool, and ufunc chunk scratch buffers.
    _admission.admit(additional_bytes=n_frames + 19 * chunk)

    mask = np.ones(n_frames, dtype=np.bool_)
    rel_buf = np.empty(chunk, dtype=np.float64)
    upper_buf = np.empty(chunk, dtype=np.float64)
    bool_a = np.empty(chunk, dtype=np.bool_)
    bool_b = np.empty(chunk, dtype=np.bool_)

    with np.errstate(over="ignore", invalid="ignore"):
        for col_idx, (low_rad, high_rad, width) in enumerate(parsed_bounds):
            col = angles_2d[:, col_idx]
            for start in range(0, n_frames, chunk):
                stop = min(start + chunk, n_frames)
                n_cur = stop - start
                r_view = rel_buf[:n_cur]
                u_view = upper_buf[:n_cur]
                ba = bool_a[:n_cur]
                bb = bool_b[:n_cur]
                r_view[:] = col[start:stop]
                np.isfinite(r_view, out=ba)
                if not np.all(ba):
                    raise ValueError("angles_rad must contain only finite radian values")
                np.subtract(r_view, high_rad, out=u_view)
                np.subtract(r_view, low_rad, out=r_view)
                np.isfinite(r_view, out=ba)
                np.isfinite(u_view, out=bb)
                if not (np.all(ba) and np.all(bb)):
                    raise ValueError("periodic angle offset overflowed float64")
                np.remainder(r_view, _TWO_PI, out=r_view)
                np.remainder(u_view, _TWO_PI, out=u_view)
                np.greater_equal(r_view, _TWO_PI, out=ba)
                np.putmask(r_view, ba, 0.0)
                np.greater_equal(u_view, _TWO_PI, out=bb)
                np.putmask(u_view, bb, 0.0)
                np.less(r_view, width, out=ba)
                np.not_equal(u_view, 0.0, out=bb)
                np.bitwise_and(ba, bb, out=ba)
                mask[start:stop] &= ba

    mask.flags.writeable = False
    return mask


def summarize_basin(
    mask: np.ndarray | Sequence[bool],
    *,
    log_weights: np.ndarray | Sequence[float] | None = None,
) -> BasinSummary:
    """Compute raw count, population, and conditional Kish count for one basin.

    Evaluates conditional weights strictly in log space in bounded chunks so
    rare-basin conditional Kish counts remain accurate without underflow or
    full-trajectory temporaries. An empty basin (``raw_count == 0``) or a basin
    whose frames all carry ``-inf`` weight returns zero population and zero
    conditional effective sample count without producing fictitious values.

    Args:
        mask: Non-empty 1D boolean membership mask of shape ``(n_frames,)``,
            for example from `periodic_basin_mask`.
        log_weights: Optional 1D per-frame log weights of shape
            ``(n_frames,)`` (for example ``mbar.log_weights`` from a validated
            MBAR solve), or ``None`` for uniform sampling.

    Returns:
        A `BasinSummary` with ``raw_count``, ``population``, and
        ``conditional_kish_neff``.

    Raises:
        TypeError: If ``mask`` is not boolean or ``log_weights`` has an invalid
            type.
        ValueError: If ``mask`` is empty or not 1D, if ``log_weights`` is
            mismatched, contains ``NaN`` or ``+inf``, or has zero total weight
            mass.
        MemoryError: If shared compute admission refuses the scratch workspace.
    """
    bool_mask = _validate_bool_mask(mask)
    n_frames = int(bool_mask.shape[0])
    raw_lw = _inspect_log_weights(log_weights, n_frames=n_frames)
    raw_count = int(np.count_nonzero(bool_mask))

    if raw_lw is None:
        if raw_count == 0:
            return BasinSummary(raw_count=0, population=0.0, conditional_kish_neff=0.0)
        return BasinSummary(
            raw_count=raw_count,
            population=raw_count / n_frames,
            conditional_kish_neff=float(raw_count),
        )

    chunk = min(n_frames, _CHUNK_FRAMES)
    # Two float64 chunk buffers, two bool chunk buffers, and reduction scratch (zero full-N temps).
    _admission.admit(additional_bytes=22 * chunk)

    lw_buf = np.empty(chunk, dtype=np.float64)
    exp_buf = np.empty(chunk, dtype=np.float64)
    bool_a = np.empty(chunk, dtype=np.bool_)
    bool_b = np.empty(chunk, dtype=np.bool_)

    global_shift = -math.inf
    in_shift = -math.inf
    for start in range(0, n_frames, chunk):
        stop = min(start + chunk, n_frames)
        n_cur = stop - start
        v_view = lw_buf[:n_cur]
        ba = bool_a[:n_cur]
        bb = bool_b[:n_cur]
        v_view[:] = raw_lw[start:stop]
        np.isnan(v_view, out=ba)
        if np.any(ba):
            raise ValueError("log_weights must not contain NaN or +inf")
        np.isposinf(v_view, out=ba)
        if np.any(ba):
            raise ValueError("log_weights must not contain NaN or +inf")
        np.isfinite(v_view, out=ba)
        if np.any(ba):
            c_max = float(np.max(v_view, where=ba, initial=-math.inf))
            if c_max > global_shift:
                global_shift = c_max
            np.bitwise_and(ba, bool_mask[start:stop], out=bb)
            if np.any(bb):
                in_max = float(np.max(v_view, where=bb, initial=-math.inf))
                if in_max > in_shift:
                    in_shift = in_max

    if not math.isfinite(global_shift):
        raise ValueError("log_weights must contain at least one finite entry with positive mass")
    if raw_count == 0 or not math.isfinite(in_shift):
        return BasinSummary(raw_count=raw_count, population=0.0, conditional_kish_neff=0.0)

    global_sum = 0.0
    in_sum = 0.0
    in_sum_sq = 0.0
    for start in range(0, n_frames, chunk):
        stop = min(start + chunk, n_frames)
        n_cur = stop - start
        v_view = lw_buf[:n_cur]
        e_view = exp_buf[:n_cur]
        v_view[:] = raw_lw[start:stop]
        np.subtract(v_view, global_shift, out=e_view)
        np.exp(e_view, out=e_view)
        global_sum += float(np.sum(e_view))

        m_slice = bool_mask[start:stop]
        if np.any(m_slice):
            np.subtract(v_view, in_shift, out=e_view)
            np.exp(e_view, out=e_view)
            np.logical_not(m_slice, out=bool_a[:n_cur])
            np.putmask(e_view, bool_a[:n_cur], 0.0)
            in_sum += float(np.sum(e_view))
            in_sum_sq += float(np.dot(e_view, e_view))

    if not math.isfinite(global_sum) or global_sum <= 0.0:
        raise ValueError("log_weights normalization overflowed or produced zero mass")
    if (
        not math.isfinite(in_sum)
        or in_sum <= 0.0
        or not math.isfinite(in_sum_sq)
        or in_sum_sq <= 0.0
    ):
        raise ValueError("basin weight normalization overflowed or produced zero mass")

    log_pop = (in_shift - global_shift) + (math.log(in_sum) - math.log(global_sum))
    population = min(1.0, max(0.0, math.exp(log_pop)))
    return BasinSummary(
        raw_count=raw_count,
        population=population,
        conditional_kish_neff=(in_sum * in_sum) / in_sum_sq,
    )
