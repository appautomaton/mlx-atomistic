"""Cartesian monomial indexing and real solid harmonics matching PySCF."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

_COMMON_FAC_S = 1.0 / math.sqrt(4.0 * math.pi)
_COMMON_FAC_P = math.sqrt(3.0 / (4.0 * math.pi))
_MAX_ANGULAR_MOMENTUM = 15


def _require_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be a nonnegative integer, got {value!r}"
        raise ValueError(msg)
    out = int(value)
    if out < 0 or out > _MAX_ANGULAR_MOMENTUM:
        msg = f"{name} must lie in [0, {_MAX_ANGULAR_MOMENTUM}], got {out}"
        raise ValueError(msg)
    return out


def common_fac_sp(ang: int) -> float:
    """Return the angular prefactor applied to s and p shells in PySCF convention."""

    l_val = _require_nonneg_int(ang, "ang")
    if l_val == 0:
        return _COMMON_FAC_S
    if l_val == 1:
        return _COMMON_FAC_P
    return 1.0


def gto_radial_norm(ang: int, exponents: np.ndarray) -> np.ndarray:
    """Return radial normalization ``sqrt(2 * (2*alpha)^(l + 3/2) / Gamma(l + 3/2))``."""

    l_val = _require_nonneg_int(ang, "ang")
    alpha = np.asarray(exponents, dtype=np.float64)
    if alpha.ndim != 1 or alpha.shape[0] < 1:
        msg = f"exponents must be a nonempty 1D array, got shape {alpha.shape}"
        raise ValueError(msg)
    if np.any(alpha <= 0.0) or not np.all(np.isfinite(alpha)):
        msg = "exponents must be finite and strictly positive"
        raise ValueError(msg)
    power = l_val + 1.5
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        norm = np.sqrt(2.0 * np.power(2.0 * alpha, power) / math.gamma(power))
    if not np.all(np.isfinite(norm)) or bool(np.any(norm <= 0.0)):
        msg = "radial normalization overflowed or underflowed for given exponents"
        raise ValueError(msg)
    return norm


def normalize_contracted_coefficients(
    ang: int,
    exponents: np.ndarray,
    raw_coefficients: np.ndarray,
) -> np.ndarray:
    """Apply radial primitive and contracted self-overlap normalization matching PySCF.

    Each contraction column ``k`` is scaled by ``gto_radial_norm(ang, exponents)``
    and normalized so its radial self-overlap equals unity. For spherical shells
    this produces exact unit diagonal overlap ``S_ii == 1.0``. For Cartesian
    shells with ``ang >= 2`` this reproduces PySCF ``mol.cart=True`` scaling.
    """

    l_val = _require_nonneg_int(ang, "ang")
    alpha = np.asarray(exponents, dtype=np.float64)
    if alpha.ndim != 1 or alpha.shape[0] < 1:
        msg = f"exponents must be a nonempty 1D array, got shape {alpha.shape}"
        raise ValueError(msg)
    raw = np.asarray(raw_coefficients, dtype=np.float64)
    if raw.ndim == 1:
        raw = raw[:, None]
    if raw.ndim != 2 or raw.shape[0] != alpha.shape[0] or raw.shape[1] < 1:
        msg = f"coefficients must have shape ({alpha.shape[0]}, n_contr), got {raw.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(raw)):
        msg = "coefficients must contain only finite values"
        raise ValueError(msg)
    radial = gto_radial_norm(l_val, alpha)
    power = l_val + 1.5
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        scaled = raw * radial[:, None]
        a_sum = alpha[:, None] + alpha[None, :]
        s_rr = math.gamma(power) / (2.0 * np.power(a_sum, power))
        if not np.all(np.isfinite(scaled)) or not np.all(np.isfinite(s_rr)):
            msg = "contracted shell normalization produced non-finite intermediate values"
            raise ValueError(msg)
        out = np.empty_like(scaled, dtype=np.float64)
        for col in range(scaled.shape[1]):
            vec = scaled[:, col]
            self_ovlp = float(vec @ s_rr @ vec)
            if not np.isfinite(self_ovlp) or self_ovlp <= 0.0:
                msg = f"contraction column {col} has nonpositive radial self-overlap"
                raise ValueError(msg)
            out[:, col] = vec / math.sqrt(self_ovlp)
    if not np.all(np.isfinite(out)):
        msg = "contracted shell normalization produced non-finite coefficients"
        raise ValueError(msg)
    return out


@lru_cache(maxsize=32)
def cart_exponents(ang: int) -> tuple[tuple[int, int, int], ...]:
    """Return Cartesian exponent tuples ``(lx, ly, lz)`` in lexicographic order."""

    l_val = _require_nonneg_int(ang, "ang")
    return tuple(
        (lx, ly, l_val - lx - ly)
        for lx in range(l_val, -1, -1)
        for ly in range(l_val - lx, -1, -1)
    )


def n_cart(ang: int) -> int:
    """Return the number of Cartesian components ``(l + 1) * (l + 2) // 2``."""

    l_val = _require_nonneg_int(ang, "ang")
    return (l_val + 1) * (l_val + 2) // 2


def n_sph(ang: int) -> int:
    """Return the number of real spherical harmonic components ``2 * l + 1``."""

    l_val = _require_nonneg_int(ang, "ang")
    return 2 * l_val + 1


@lru_cache(maxsize=32)
def cart_to_sph_matrix(ang: int) -> np.ndarray:
    """Return the real solid harmonic matrix of shape ``(2*l + 1, n_cart(l))``.

    Matches PySCF ``CINTc2s_ket_sph`` (``gto.cart2sph(l, normalized="sp").T``):
    ``l = 0`` is ``[[1.0]]``, ``l = 1`` is ``I_3`` in ``[px, py, pz]`` order,
    and ``l >= 2`` uses real solid harmonics ordered ``m = -l, ..., 0, ..., +l``
    without the Condon-Shortley ``(-1)^m`` phase factor.
    """

    l_val = _require_nonneg_int(ang, "ang")
    if l_val == 0:
        mat = np.ones((1, 1), dtype=np.float64)
        mat.setflags(write=False)
        return mat
    if l_val == 1:
        mat = np.eye(3, dtype=np.float64)
        mat.setflags(write=False)
        return mat

    exps = cart_exponents(l_val)
    index_of = {exp: idx for idx, exp in enumerate(exps)}
    out = np.zeros((2 * l_val + 1, len(exps)), dtype=np.float64)
    two_pow_l = float(1 << l_val)

    for row, m in enumerate(range(-l_val, l_val + 1)):
        am = abs(m)
        pref = (
            math.sqrt(
                (2 * l_val + 1)
                / (4.0 * math.pi)
                * (1.0 if am == 0 else 2.0)
                * math.factorial(l_val - am)
                / math.factorial(l_val + am)
            )
            / two_pow_l
        )
        az_terms: list[tuple[int, int, int]] = []
        if m >= 0:
            for p in range(am // 2 + 1):
                coeff = ((-1) ** p) * math.comb(am, 2 * p)
                az_terms.append((coeff, am - 2 * p, 2 * p))
        else:
            for p in range((am - 1) // 2 + 1):
                coeff = ((-1) ** p) * math.comb(am, 2 * p + 1)
                az_terms.append((coeff, am - 2 * p - 1, 2 * p + 1))

        for k in range((l_val - am) // 2 + 1):
            ck = (
                ((-1) ** k)
                * math.factorial(2 * l_val - 2 * k)
                / (
                    math.factorial(k)
                    * math.factorial(l_val - k)
                    * math.factorial(l_val - am - 2 * k)
                )
            )
            pz0 = l_val - am - 2 * k
            fact_k = math.factorial(k)
            for a in range(k + 1):
                fact_a = math.factorial(a)
                for b in range(k - a + 1):
                    c_tri = k - a - b
                    tri = fact_k / (fact_a * math.factorial(b) * math.factorial(c_tri))
                    weight = pref * ck * tri
                    for c_az, px, py in az_terms:
                        exp_key = (px + 2 * a, py + 2 * b, pz0 + 2 * c_tri)
                        out[row, index_of[exp_key]] += weight * c_az

    out.setflags(write=False)
    return out
