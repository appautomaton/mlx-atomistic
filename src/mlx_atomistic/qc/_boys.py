"""Arbitrary-order vectorized float64 Boys function for Gaussian integrals."""

from __future__ import annotations

import math

import numpy as np
import scipy.special

_TAYLOR_ORDER = 20
_SQRT_PI_HALF = 0.5 * math.sqrt(math.pi)
_SMALL_T_CUTOFF = 1.0
_ASYMPTOTIC_ERF_CUTOFF = 36.0


def _require_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be a nonnegative integer, got {value!r}"
        raise ValueError(msg)
    out = int(value)
    if out < 0:
        msg = f"{name} must be nonnegative, got {out}"
        raise ValueError(msg)
    return out


def _boys_confluent_series(m_top: int, ts: np.ndarray) -> np.ndarray:
    """Evaluate ``F_{m_top}(t)`` via strictly positive confluent series without overflow."""

    denom = 2.0 * m_top + 1.0
    two_t = 2.0 * ts
    term = np.ones_like(ts)
    series = np.ones_like(ts)
    k = 1
    while True:
        term = term * (two_t / (denom + 2.0 * k))
        series = series + term
        if not bool(np.any(term > 1e-16 * series)):
            break
        k += 1
    with np.errstate(under="ignore"):
        return (np.exp(-ts) / denom) * series


def boys_f(m_max: int, t: np.ndarray | float) -> np.ndarray:
    """Evaluate Boys functions ``F_0(t) .. F_{m_max}(t)`` in float64.

    Uses a four-regime cancellation-free scheme: exact values at ``t == 0``,
    20-term Horner Taylor series with downward recurrence on ``(0, 1)``,
    incomplete gamma with downward recurrence on ``[1, t_up)``, and
    ``erf`` / asymptotic ``F_0`` with upward recurrence on ``[t_up, inf)``.

    Args:
        m_max: Maximum Boys order ``>= 0``.
        t: Scalar or array-like of finite nonnegative arguments.

    Returns:
        Float64 array of shape ``(m_max + 1, *np.shape(t))``.

    Raises:
        ValueError: If ``m_max`` is invalid or ``t`` is complex, boolean,
            non-numeric, non-finite, or negative.
    """

    m_top = _require_nonneg_int(m_max, "m_max")
    if np.iscomplexobj(t):
        msg = "t must be real-valued"
        raise ValueError(msg)
    raw = np.asarray(t)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        msg = f"t must contain real numeric values, got dtype {raw.dtype}"
        raise ValueError(msg)
    t_arr = np.asarray(raw, dtype=np.float64)
    out_shape = (m_top + 1, *t_arr.shape)
    if t_arr.size == 0:
        return np.empty(out_shape, dtype=np.float64)
    if not np.all(np.isfinite(t_arr)):
        msg = "t must contain only finite values"
        raise ValueError(msg)
    if bool(np.any(t_arr < 0.0)):
        msg = "t must be nonnegative"
        raise ValueError(msg)

    t_flat = t_arr.ravel()
    out = np.empty((m_top + 1, t_flat.size), dtype=np.float64)

    # Keep upward recurrence strictly inside its stable regime for arbitrary m_max.
    # Setting t_up = max(12.0, m_top + 2.0) keeps (2m-1)/(2T) bounded without amplification.
    t_up = max(12.0, float(m_top) + 2.0)

    mask_zero = t_flat == 0.0
    mask_small = (t_flat > 0.0) & (t_flat < _SMALL_T_CUTOFF)
    mask_mid = (t_flat >= _SMALL_T_CUTOFF) & (t_flat < t_up)
    mask_erf = (t_flat >= t_up) & (t_flat < _ASYMPTOTIC_ERF_CUTOFF)
    mask_asym = t_flat >= max(t_up, _ASYMPTOTIC_ERF_CUTOFF)

    if np.any(mask_zero):
        for m in range(m_top + 1):
            out[m, mask_zero] = 1.0 / (2 * m + 1)

    if np.any(mask_small):
        ts = t_flat[mask_small]
        acc = np.full_like(ts, 1.0 / (2 * m_top + 2 * _TAYLOR_ORDER + 1))
        for k in range(_TAYLOR_ORDER - 1, -1, -1):
            acc = (1.0 / (2 * m_top + 2 * k + 1)) - (ts / (k + 1)) * acc
        out[m_top, mask_small] = acc
        if m_top > 0:
            exp_neg = np.exp(-ts)
            two_t = 2.0 * ts
            for m in range(m_top, 0, -1):
                out[m - 1, mask_small] = (two_t * out[m, mask_small] + exp_neg) / (2 * m - 1)

    if np.any(mask_mid):
        ts = t_flat[mask_mid]
        a = m_top + 0.5
        log_pref = scipy.special.gammaln(a) - a * np.log(ts)
        safe_gamma = (ts >= a - 30.0) & (log_pref > -600.0) & (log_pref < 600.0)
        top_vals = np.empty_like(ts)
        if np.any(safe_gamma):
            ts_g = ts[safe_gamma]
            top_vals[safe_gamma] = (
                0.5 * np.exp(log_pref[safe_gamma]) * scipy.special.gammainc(a, ts_g)
            )
        if np.any(~safe_gamma):
            top_vals[~safe_gamma] = _boys_confluent_series(m_top, ts[~safe_gamma])
        out[m_top, mask_mid] = top_vals
        if m_top > 0:
            with np.errstate(under="ignore"):
                exp_neg = np.exp(-ts)
            two_t = 2.0 * ts
            for m in range(m_top, 0, -1):
                out[m - 1, mask_mid] = (two_t * out[m, mask_mid] + exp_neg) / (2 * m - 1)

    if np.any(mask_erf):
        ts = t_flat[mask_erf]
        sqrt_t = np.sqrt(ts)
        out[0, mask_erf] = (_SQRT_PI_HALF / sqrt_t) * scipy.special.erf(sqrt_t)
        if m_top > 0:
            exp_neg = np.exp(-ts)
            inv_two_t = 0.5 / ts
            for m in range(m_top):
                out[m + 1, mask_erf] = ((2 * m + 1) * out[m, mask_erf] - exp_neg) * inv_two_t

    if np.any(mask_asym):
        ts = t_flat[mask_asym]
        out[0, mask_asym] = _SQRT_PI_HALF / np.sqrt(ts)
        if m_top > 0:
            with np.errstate(under="ignore"):
                exp_neg = np.exp(-ts)
            inv_two_t = 0.5 / ts
            for m in range(m_top):
                out[m + 1, mask_asym] = ((2 * m + 1) * out[m, mask_asym] - exp_neg) * inv_two_t

    return out.reshape(out_shape)
