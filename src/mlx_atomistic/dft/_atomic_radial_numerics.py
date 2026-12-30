"""Pure FP64 numerical kernels for the 1D radial atomic Kohn-Sham solver."""

from __future__ import annotations

from math import log, pi, sqrt
from typing import Literal

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh, eigh_tridiagonal, solveh_banded
from scipy.special import gamma as sp_gamma

from mlx_atomistic.dft.pseudopotentials import (
    PseudopotentialData,
    PseudopotentialFormat,
)

XCName = Literal["lda", "lda_vwn", "lda_pz81", "lda_pw92", "pbe", "none"]

# PBE (Perdew-Burke-Ernzerhof 1996) gradient constants.
_PBE_KAPPA = 0.804
_PBE_MU = 0.2195149727645171
_PBE_BETA = 0.06672455060314922
_PBE_GAMMA = (1.0 - log(2.0)) / (pi * pi)

_DENSITY_FLOOR = 1.0e-30
_PBE_GRADIENT_TAPER_DENSITY = 1.0e-13


def normalize_xc_name(xc: str) -> XCName:
    """Normalize a radial exchange-correlation identifier."""

    if not isinstance(xc, str):
        msg = "xc must be a string"
        raise TypeError(msg)
    normalized = xc.strip().lower().replace("-", "_")
    aliases: dict[str, XCName] = {
        "lda": "lda_vwn",
        "vwn": "lda_vwn",
        "vwn5": "lda_vwn",
        "lda_vwn": "lda_vwn",
        "pz": "lda_pz81",
        "pz81": "lda_pz81",
        "lda_pz": "lda_pz81",
        "lda_pz81": "lda_pz81",
        "pw": "lda_pw92",
        "pw92": "lda_pw92",
        "lda_pw": "lda_pw92",
        "lda_pw92": "lda_pw92",
        "pbe": "pbe",
        "none": "none",
    }
    if normalized not in aliases:
        choices = ", ".join(sorted({"lda", "lda_vwn", "lda_pz81", "lda_pw92", "pbe", "none"}))
        msg = f"unsupported radial xc functional {xc!r}, expected one of: {choices}"
        raise ValueError(msg)
    return aliases[normalized]


def make_shifted_log_grid(
    *,
    grid_scale: float,
    r_max: float,
    n_grid: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Construct a shifted logarithmic radial grid ``r_i = a * (exp(i * h) - 1)``.

    The origin ``i = 0`` (``r = 0``) is omitted from the returned interior array
    because every regular radial wavefunction satisfies ``u(0) = 0`` exactly.
    """

    scale = float(grid_scale)
    rmax = float(r_max)
    count = int(n_grid)
    x_max = log(rmax / scale + 1.0)
    step = x_max / float(count + 1)
    x = np.arange(1, count + 1, dtype=np.float64) * step
    r = scale * np.expm1(x)
    rp = scale * np.exp(x)
    return r, rp, step


def integrate_shifted_log(
    values: np.ndarray,
    rp: np.ndarray,
    step: float,
    *,
    zero_value: float = 0.0,
) -> float:
    """Integrate ``values(r)`` from ``0`` to ``r_max`` via cubic spline in ``x``."""

    n = int(values.size)
    x = np.arange(n + 1, dtype=np.float64) * step
    integrand = np.empty(n + 1, dtype=np.float64)
    integrand[0] = float(zero_value)
    integrand[1:] = values * rp
    antiderivative = CubicSpline(x, integrand).antiderivative()
    return float(antiderivative(x[-1]) - antiderivative(0.0))


def radial_hartree_potential(
    r: np.ndarray,
    rp: np.ndarray,
    step: float,
    q_rad: np.ndarray,
) -> np.ndarray:
    """Solve the spherical Poisson equation for radial charge ``q_rad = 4 pi r^2 n``.

    Evaluates
    ``V_H(r) = (1 / r) int_0^r q_rad(r') dr' + int_r^inf (q_rad(r') / r') dr'``
    using 4th-order cubic-spline antiderivatives in the uniform log coordinate.
    """

    n = int(r.size)
    x = np.arange(n + 1, dtype=np.float64) * step

    inner_integrand = np.empty(n + 1, dtype=np.float64)
    inner_integrand[0] = 0.0
    inner_integrand[1:] = q_rad * rp
    anti_inner = CubicSpline(x, inner_integrand).antiderivative()
    inner = anti_inner(x[1:]) - anti_inner(0.0)

    outer_integrand = np.empty(n + 1, dtype=np.float64)
    outer_integrand[0] = 0.0
    outer_integrand[1:] = (q_rad / r) * rp
    anti_outer = CubicSpline(x, outer_integrand).antiderivative()
    outer_cumulative = anti_outer(x[1:]) - anti_outer(0.0)
    outer = outer_cumulative[-1] - outer_cumulative
    return inner / r + outer


def _dirac_exchange(density: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_safe = np.maximum(density, _DENSITY_FLOOR)
    cx = (3.0 / pi) ** (1.0 / 3.0)
    cbrt_n = np.cbrt(n_safe)
    eps_x = -0.75 * cx * cbrt_n
    v_x = -cx * cbrt_n
    return eps_x, v_x


def _vwn_correlation(density: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Paramagnetic Vosko-Wilk-Nusair (1980) LDA correlation in Hartree."""

    n_safe = np.maximum(density, _DENSITY_FLOOR)
    rs = np.cbrt(3.0 / (4.0 * pi * n_safe))
    x = np.sqrt(rs)
    a_param = 0.0310907
    x0 = -0.10498
    b_param = 3.72744
    c_param = 12.9352
    q_param = sqrt(4.0 * c_param - b_param * b_param)
    x_poly = x * x + b_param * x + c_param
    x0_poly = x0 * x0 + b_param * x0 + c_param
    atan_q = np.arctan(q_param / (2.0 * x + b_param))
    eps_c = a_param * (
        np.log((x * x) / x_poly)
        + (2.0 * b_param / q_param) * atan_q
        - (b_param * x0 / x0_poly)
        * (
            np.log(((x - x0) ** 2) / x_poly)
            + (2.0 * (b_param + 2.0 * x0) / q_param) * atan_q
        )
    )
    dec_dx = (2.0 * a_param / x_poly) * (c_param / x - b_param * x0 / (x - x0))
    v_c = eps_c - (x / 6.0) * dec_dx
    return eps_c, v_c


def _pz81_correlation(density: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Perdew-Zunger (1981) unpolarized LDA correlation in Hartree."""

    n_safe = np.maximum(density, _DENSITY_FLOOR)
    rs = np.cbrt(3.0 / (4.0 * pi * n_safe))
    sqrt_rs = np.sqrt(rs)
    log_rs = np.log(rs)

    high_eps = 0.0311 * log_rs - 0.048 + 0.0020 * rs * log_rs - 0.0116 * rs
    high_deriv = 0.0311 / rs + 0.0020 * log_rs + 0.0020 - 0.0116

    denom = 1.0 + 1.0529 * sqrt_rs + 0.3334 * rs
    low_eps = -0.1423 / denom
    low_deriv = 0.1423 * (0.5 * 1.0529 / sqrt_rs + 0.3334) / (denom * denom)

    eps_c = np.where(rs < 1.0, high_eps, low_eps)
    dec_drs = np.where(rs < 1.0, high_deriv, low_deriv)
    v_c = eps_c - (rs / 3.0) * dec_drs
    return eps_c, v_c


def _pw92_correlation(density: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perdew-Wang (1992) unpolarized LDA correlation and ``d(eps_c)/dn``."""

    n_safe = np.maximum(density, _DENSITY_FLOOR)
    rs = np.cbrt(3.0 / (4.0 * pi * n_safe))
    sqrt_rs = np.sqrt(rs)
    a_param = 0.0310907
    alpha1 = 0.21370
    b1, b2, b3, b4 = 7.5957, 3.5876, 1.6382, 0.49294
    q0 = -2.0 * a_param * (1.0 + alpha1 * rs)
    q1 = 2.0 * a_param * (b1 * sqrt_rs + b2 * rs + b3 * rs * sqrt_rs + b4 * rs * rs)
    q1_prime = a_param * (b1 / sqrt_rs + 2.0 * b2 + 3.0 * b3 * sqrt_rs + 4.0 * b4 * rs)
    log_term = np.log1p(1.0 / q1)
    eps_c = q0 * log_term
    dec_drs = -2.0 * a_param * alpha1 * log_term - q0 * q1_prime / (q1 * (q1 + 1.0))
    v_c = eps_c - (rs / 3.0) * dec_drs
    dec_dn = dec_drs * (-rs / (3.0 * n_safe))
    return eps_c, v_c, dec_dn


def _pbe_radial(
    density: np.ndarray,
    r: np.ndarray,
    rp: np.ndarray,
    step: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate spherical radial PBE (PW92 baseline) ``eps_xc`` and ``V_xc``."""

    n_safe = np.maximum(density, _DENSITY_FLOOR)
    x = np.arange(1, int(r.size) + 1, dtype=np.float64) * step
    # Differentiate the raw unclamped density so exponential tails never develop
    # a C0 spline kink at the density floor.
    dn_dr = CubicSpline(x, density)(x, 1) / rp
    sigma_raw = dn_dr * dn_dr

    # Smoothly damp gradient terms in the deep exponential tail using
    # g(n) = n^4 / (n^4 + n0^4), preserving exact variational consistency.
    n0 = _PBE_GRADIENT_TAPER_DENSITY
    high = n_safe >= n0
    ratio = np.where(high, n0 / np.where(high, n_safe, n0), n_safe / n0)
    r4 = ratio * ratio * ratio * ratio
    g_taper = np.where(high, 1.0 / (1.0 + r4), r4 / (1.0 + r4))
    one_minus_g = np.where(high, r4 / (1.0 + r4), 1.0 / (1.0 + r4))
    dg_dn = (4.0 / n_safe) * g_taper * one_minus_g
    sigma = g_taper * sigma_raw

    eps_x_unif, v_x_unif = _dirac_exchange(n_safe)
    kf = np.cbrt(3.0 * pi * pi * n_safe)
    denom_s = 2.0 * kf * n_safe
    s2 = sigma / (denom_s * denom_s)
    u_x = 1.0 + (_PBE_MU / _PBE_KAPPA) * s2
    f_x = 1.0 + _PBE_KAPPA - _PBE_KAPPA / u_x
    dfx_ds2 = _PBE_MU / (u_x * u_x)
    eps_x = eps_x_unif * f_x
    dex_dn = v_x_unif * f_x + eps_x_unif * dfx_ds2 * (-(8.0 / 3.0) * s2)
    dex_dsigma_eff = n_safe * eps_x_unif * dfx_ds2 / (denom_s * denom_s)

    eps_c_unif, v_c_unif, dec_dn = _pw92_correlation(n_safe)
    ks = np.sqrt(4.0 * kf / pi)
    denom_t = 2.0 * ks * n_safe
    t2 = sigma / (denom_t * denom_t)
    exp_arg = np.clip(-eps_c_unif / _PBE_GAMMA, 0.0, 500.0)
    expm = np.expm1(exp_arg)
    safe_expm = np.where(expm > 1.0e-30, expm, 1.0)
    a_pbe = np.where(expm > 1.0e-30, (_PBE_BETA / _PBE_GAMMA) / safe_expm, 0.0)
    at2 = a_pbe * t2
    z = np.where(at2 > 0.0, at2 / (1.0 + at2), 0.0)
    denom_z = 1.0 - z + z * z
    # Express t2 * y = t2 * (1 + at2) / (1 + at2 + at2^2) without squaring at2.
    y_over_one_plus = (1.0 - z) / denom_z
    t2_y = t2 * y_over_one_plus
    arg = (_PBE_BETA / _PBE_GAMMA) * t2_y
    h_pbe = _PBE_GAMMA * np.log1p(arg)
    eps_c = eps_c_unif + h_pbe

    one_minus_z = 1.0 - z
    dh_dt2 = (
        _PBE_BETA
        * (1.0 + z)
        * (one_minus_z * one_minus_z * one_minus_z)
        / (denom_z * denom_z * (1.0 + arg))
    )
    dh_dec_u = np.where(
        expm > 1.0e-30,
        -(z * z * z) * (2.0 - z) * np.exp(exp_arg) / (denom_z * denom_z * (1.0 + arg)),
        0.0,
    )
    dh_dn = dh_dec_u * dec_dn + dh_dt2 * (-(7.0 / 3.0) * t2 / n_safe)
    dec_tot_dn = v_c_unif + h_pbe + n_safe * dh_dn
    dec_tot_dsigma_eff = n_safe * dh_dt2 / (denom_t * denom_t)

    eps_xc = eps_x + eps_c
    de_dsigma_eff = dex_dsigma_eff + dec_tot_dsigma_eff
    de_dn = dex_dn + dec_tot_dn + de_dsigma_eff * dg_dn * sigma_raw
    de_dsigma = de_dsigma_eff * g_taper

    flux = 2.0 * (r * r) * de_dsigma * dn_dr
    dflux_dr = CubicSpline(x, flux)(x, 1) / rp
    v_xc = de_dn - dflux_dr / (r * r)
    return eps_xc, v_xc


def evaluate_radial_xc(
    xc_name: XCName,
    density: np.ndarray,
    r: np.ndarray,
    rp: np.ndarray,
    step: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate radial exchange-correlation energy per electron and potential."""

    if xc_name == "none":
        zeros = np.zeros_like(density, dtype=np.float64)
        return zeros, zeros
    if xc_name == "pbe":
        return _pbe_radial(density, r, rp, step)
    eps_x, v_x = _dirac_exchange(density)
    if xc_name == "lda_vwn":
        eps_c, v_c = _vwn_correlation(density)
    elif xc_name == "lda_pz81":
        eps_c, v_c = _pz81_correlation(density)
    elif xc_name == "lda_pw92":
        eps_c, v_c, _ = _pw92_correlation(density)
    else:
        msg = f"unsupported radial xc functional {xc_name!r}"
        raise ValueError(msg)
    return eps_x + eps_c, v_x + v_c


def build_gth_radial_projectors(
    pseudo: PseudopotentialData,
    r: np.ndarray,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Build real-space 1D radial GTH projectors ``beta(r) = r * p_i^l(r)``."""

    projectors_by_l: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for channel in pseudo.gth_channels:
        l_val = int(channel.angular_momentum)
        rl = float(channel.radius)
        betas = []
        for idx in range(1, channel.projector_count + 1):
            exponent = l_val + 0.5 * (4 * idx - 1)
            norm = (rl**exponent) * sqrt(float(sp_gamma(exponent)))
            radial = sqrt(2.0) * (r ** (l_val + 2 * (idx - 1))) * np.exp(-0.5 * (r / rl) ** 2)
            betas.append(r * radial / norm)
        projectors_by_l[l_val] = (
            np.asarray(betas, dtype=np.float64),
            np.asarray(channel.coupling_matrix, dtype=np.float64),
        )
    return projectors_by_l


def build_upf_radial_projectors(
    pseudo: PseudopotentialData,
    r: np.ndarray,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Interpolate UPF ``r * beta(r)`` projectors and ``D_ij`` onto ``r``."""

    if not pseudo.nonlocal_projectors:
        return {}
    coupling = np.asarray(pseudo.nonlocal_coupling_matrix, dtype=np.float64)
    count = len(pseudo.nonlocal_projectors)
    if coupling.shape != (count, count):
        msg = "UPF nonlocal coupling matrix shape must match projector count"
        raise ValueError(msg)
    angular = np.asarray(
        [proj.angular_momentum for proj in pseudo.nonlocal_projectors],
        dtype=np.int64,
    )
    if np.any(angular < 0):
        msg = "UPF nonlocal projector angular momentum must be non-negative"
        raise ValueError(msg)
    cross_angular = angular[:, None] != angular[None, :]
    if np.any(np.abs(coupling[cross_angular]) > 1.0e-12):
        msg = "scalar UPF PP_DIJ cannot couple different angular momentum channels"
        raise ValueError(msg)

    projectors_by_l: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for l_val in sorted({int(value) for value in angular}):
        indices = [idx for idx, value in enumerate(angular) if int(value) == l_val]
        betas = []
        for idx in indices:
            proj = pseudo.nonlocal_projectors[idx]
            if proj.radial_grid is None:
                msg = "UPF nonlocal projector is missing a radial grid"
                raise ValueError(msg)
            radii = proj.radial_grid.radii
            vals = np.asarray(proj.values, dtype=np.float64)
            spline = CubicSpline(radii, vals, extrapolate=False)
            r_clamped = np.clip(r, radii[0], radii[-1])
            interpolated = np.where(
                (r >= radii[0]) & (r <= radii[-1]),
                spline(r_clamped),
                0.0,
            )
            betas.append(np.nan_to_num(interpolated, nan=0.0))
        sub_coupling = coupling[np.ix_(indices, indices)]
        projectors_by_l[l_val] = (
            np.asarray(betas, dtype=np.float64),
            np.asarray(sub_coupling, dtype=np.float64),
        )
    return projectors_by_l


def evaluate_pseudopotential_local(
    pseudo: PseudopotentialData,
    r: np.ndarray,
) -> np.ndarray:
    """Evaluate the local pseudopotential in Hartree with high-order accuracy.

    Uses the analytic formula for GTH and a 4th-order cubic spline with exact
    ``-Z_ion / r`` Coulomb tail for numerical UPF grids.
    """

    if pseudo.format == PseudopotentialFormat.UPF and pseudo.local_grid is not None:
        radii = pseudo.local_grid.radii
        values = pseudo.local_grid.values
        if radii.size >= 4:
            spline = CubicSpline(radii, values)
            r_clamped = np.clip(r, radii[0], radii[-1])
            interpolated = np.where(
                r > radii[-1],
                -float(pseudo.valence_charge) / np.maximum(r, 1.0e-12),
                np.where(r < radii[0], values[0], spline(r_clamped)),
            )
            return np.asarray(interpolated, dtype=np.float64)
    return np.asarray(pseudo.local_potential(r), dtype=np.float64)


def build_pseudopotential_projectors(
    pseudo: PseudopotentialData,
    r: np.ndarray,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return per-channel radial projectors and coupling matrices in Hartree."""

    if pseudo.format == PseudopotentialFormat.GTH:
        return build_gth_radial_projectors(pseudo, r)
    if pseudo.format == PseudopotentialFormat.UPF:
        return build_upf_radial_projectors(pseudo, r)
    msg = f"unsupported pseudopotential format {pseudo.format!r}"
    raise ValueError(msg)


def canonicalize_radial_sign(u: np.ndarray) -> np.ndarray:
    """Fix the orbital sign so the outer valence tail is positive."""

    peak = float(np.max(np.abs(u)))
    if peak == 0.0:
        return u
    significant = np.flatnonzero(np.abs(u) >= 0.1 * peak)
    ref_index = int(significant[-1]) if significant.size else int(np.argmax(np.abs(u)))
    return -u if u[ref_index] < 0.0 else u


def solve_radial_channel(
    r: np.ndarray,
    rp: np.ndarray,
    step: float,
    v_eff: np.ndarray,
    *,
    angular_momentum: int,
    n_states: int,
    nonlocal_channel: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Solve the lowest ``n_states`` radial eigenstates for one angular channel.

    Uses the symmetric tridiagonal shifted-log discretization in
    ``phi_i = sqrt(h * r'(x_i)) * u(r_i)`` so both local and separable nonlocal
    pseudopotential Hamiltonians remain strictly symmetric standard
    eigenproblems.
    """

    n_grid = int(r.size)
    if isinstance(n_states, bool) or not isinstance(n_states, (int, np.integer)):
        msg = f"requested n_states must be an integer in [1, {n_grid}]"
        raise ValueError(msg)
    requested_states = int(n_states)
    if requested_states < 1 or requested_states > n_grid:
        msg = f"requested n_states ({requested_states}) must lie in [1, n_grid={n_grid}]"
        raise ValueError(msg)

    inv_h2 = 1.0 / (step * step)
    diag = (
        (inv_h2 + 0.125) / (rp * rp)
        + v_eff
        + 0.5 * float(angular_momentum * (angular_momentum + 1)) / (r * r)
    )
    off = -0.5 * inv_h2 / (rp[:-1] * rp[1:])

    if nonlocal_channel is None:
        # The shortest radial spacing dominates the matrix norm. Use the
        # absolute tolerance recommended by LAPACK DSTEBZ for low levels.
        evals, evecs = eigh_tridiagonal(
            diag,
            off,
            select="i",
            select_range=(0, requested_states - 1),
            lapack_driver="stebz",
            tol=2.0 * np.finfo(np.float64).tiny,
        )
        # PBE differentiates the density twice. A tiny local error in an
        # otherwise accurate eigenvector can dominate the SCF residual.
        # One inverse step below the spectrum uses a positive definite
        # tridiagonal factorization without pivoting for all states.
        # Cover the requested spectral span so the step scales any two
        # selected modes by factors whose ratio is at most two.
        shift = evals[0] - max(abs(evals[0]), evals[-1] - evals[0], 1.0)
        band = np.zeros((2, n_grid))
        np.subtract(diag, shift, out=band[0])
        band[1, :-1] = off
        evecs = solveh_banded(band, evecs, lower=True, overwrite_ab=True, overwrite_b=True)
        del band
    else:
        betas, coupling = nonlocal_channel
        proj = betas * np.sqrt(step * rp)[None, :]
        ham = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1) + proj.T @ coupling @ proj
        ham = 0.5 * (ham + ham.T)
        evals, evecs = eigh(ham, subset_by_index=[0, requested_states - 1])

    inv_weight = 1.0 / np.sqrt(step * rp)
    wavefunctions: list[np.ndarray] = []
    for state_idx in range(requested_states):
        u = evecs[:, state_idx] * inv_weight
        norm = sqrt(max(integrate_shifted_log(u * u, rp, step), 1.0e-300))
        u = canonicalize_radial_sign(u / norm)
        wavefunctions.append(u)
    return np.asarray(evals, dtype=np.float64), wavefunctions


def anderson_mix(
    v_history: list[np.ndarray],
    r_history: list[np.ndarray],
    *,
    beta: float,
    weight: np.ndarray,
) -> np.ndarray:
    """Perform weighted Pulay/Anderson DIIS mixing on the effective potential."""

    m = len(r_history)
    if m == 1:
        return v_history[-1] + beta * r_history[-1]
    r_last = r_history[-1]
    v_last = v_history[-1]
    delta_r = np.column_stack([(r_history[i] - r_last) * weight for i in range(m - 1)])
    delta_v = np.column_stack([v_history[i] - v_last for i in range(m - 1)])
    coeffs, *_ = np.linalg.lstsq(delta_r, -(r_last * weight), rcond=1.0e-12)
    v_opt = v_last + delta_v @ coeffs
    r_opt = r_last + np.column_stack([r_history[i] - r_last for i in range(m - 1)]) @ coeffs
    return v_opt + beta * r_opt


def _detect_grid_type(
    r_grid: np.ndarray,
) -> tuple[str, float, np.ndarray]:
    """Identify shifted-log, pure-log, linear, or general radial grids."""

    diffs = np.diff(r_grid)
    if r_grid.size >= 4:
        if np.allclose(diffs, diffs[0], rtol=1.0e-7, atol=1.0e-12):
            return "linear", float(diffs[0]), np.ones_like(r_grid)
        diff_ratios = diffs[1:] / diffs[:-1]
        if np.allclose(diff_ratios, diff_ratios[0], rtol=1.0e-7, atol=1.0e-12):
            step = float(log(diff_ratios[0]))
            if step > 0.0 and r_grid[0] > 0.0:
                r_ratios = r_grid[1:] / r_grid[:-1]
                if np.allclose(r_ratios, r_ratios[0], rtol=1.0e-7, atol=1.0e-12):
                    return "pure_log", float(log(r_ratios[0])), r_grid.copy()
                a_from_r0 = float(r_grid[0] / np.expm1(step))
                expected = a_from_r0 * np.expm1(
                    np.arange(1, int(r_grid.size) + 1, dtype=np.float64) * step
                )
                if np.allclose(r_grid, expected, rtol=1.0e-6, atol=1.0e-12):
                    rp = a_from_r0 * np.exp(
                        np.arange(1, int(r_grid.size) + 1, dtype=np.float64) * step
                    )
                    return "shifted_log", step, rp
    return "general", 0.0, np.ones_like(r_grid)


def _numerov_outward_uniform_coord(
    r: np.ndarray,
    rp: np.ndarray,
    step: float,
    v_eff: np.ndarray,
    *,
    angular_momentum: int,
    energy: float,
    coord_kind: str,
    z_eff: float,
    source_u: np.ndarray | None = None,
) -> np.ndarray:
    """Integrate ``(-0.5 u'' + (V + l(l+1)/(2r^2) - E) u) = source_u`` outward."""

    m = int(r.size)
    l_val = angular_momentum
    if coord_kind == "linear":
        g = 2.0 * (v_eff + 0.5 * float(l_val * (l_val + 1)) / (r * r) - energy)
        s = np.zeros(m, dtype=np.float64) if source_u is None else -2.0 * source_u
        y = np.zeros(m, dtype=np.float64)
        if source_u is None:
            for k in (0, 1):
                y[k] = (r[k] ** (l_val + 1)) * (1.0 - (z_eff / float(l_val + 1)) * r[k])
        else:
            for k in (0, 1):
                y[k] = -(r[k] * r[k]) * source_u[k] / float(2 * l_val + 3)
        h2_12 = (step * step) / 12.0
        for idx in range(1, m - 1):
            num = (2.0 + 10.0 * h2_12 * g[idx]) * y[idx] - (
                1.0 - h2_12 * g[idx - 1]
            ) * y[idx - 1]
            if source_u is not None:
                num += h2_12 * (s[idx - 1] + 10.0 * s[idx] + s[idx + 1])
            y[idx + 1] = num / (1.0 - h2_12 * g[idx + 1])
        return y

    g = 2.0 * (rp * rp) * (v_eff + 0.5 * float(l_val * (l_val + 1)) / (r * r) - energy) + 0.25
    s = (
        np.zeros(m, dtype=np.float64)
        if source_u is None
        else -2.0 * (rp**1.5) * source_u
    )
    y = np.zeros(m, dtype=np.float64)
    if source_u is None:
        for k in (0, 1):
            uk = (r[k] ** (l_val + 1)) * (1.0 - (z_eff / float(l_val + 1)) * r[k])
            y[k] = uk / sqrt(float(rp[k]))
    else:
        for k in (0, 1):
            uk = -(r[k] * r[k]) * source_u[k] / float(2 * l_val + 3)
            y[k] = uk / sqrt(float(rp[k]))
    h2_12 = (step * step) / 12.0
    for idx in range(1, m - 1):
        num = (2.0 + 10.0 * h2_12 * g[idx]) * y[idx] - (
            1.0 - h2_12 * g[idx - 1]
        ) * y[idx - 1]
        if source_u is not None:
            num += h2_12 * (s[idx - 1] + 10.0 * s[idx] + s[idx + 1])
        y[idx + 1] = num / (1.0 - h2_12 * g[idx + 1])
    return y * np.sqrt(rp)


def _integrate_on_grid(
    values: np.ndarray,
    r: np.ndarray,
    rp: np.ndarray,
    step: float,
    coord_kind: str,
) -> float:
    if coord_kind == "shifted_log":
        return integrate_shifted_log(values, rp, step)
    if coord_kind == "pure_log":
        x = np.arange(int(r.size), dtype=np.float64) * step
        anti = CubicSpline(x, values * rp).antiderivative()
        return float(anti(x[-1]) - anti(0.0))
    anti = CubicSpline(r, values).antiderivative()
    return float(anti(r[-1]) - anti(r[0]))


def compute_radial_logarithmic_derivatives(
    r_grid: np.ndarray,
    v_eff: np.ndarray,
    *,
    angular_momentum: int,
    r_match: float,
    energies_hartree: np.ndarray,
    nonlocal_channel: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Compute ``r_match * u'_l(r_match, E) / u_l(r_match, E)`` via Numerov."""

    coord_kind, step, rp = _detect_grid_type(r_grid)
    r_work = r_grid
    v_work = v_eff
    nl_work = nonlocal_channel

    if coord_kind == "general" or (coord_kind == "linear" and r_grid[0] == 0.0):
        r_end = float(r_grid[-1])
        if nonlocal_channel is None:
            r_end = min(r_end, max(r_match * 1.25, r_match + 0.5))
        r_work, rp, step = make_shifted_log_grid(
            grid_scale=max(1.0e-4, float(r_grid[1] - r_grid[0]) * 0.25),
            r_max=r_end,
            n_grid=max(800, int(r_grid.size)),
        )
        # Interpolate r * V(r) so Coulomb singularities stay smooth near r = 0.
        rv_spline = CubicSpline(r_grid, r_grid * v_eff)
        v_work = rv_spline(r_work) / r_work
        if nonlocal_channel is not None:
            betas_in, coupling = nonlocal_channel
            betas_interp = np.asarray(
                [CubicSpline(r_grid, row)(r_work) for row in betas_in],
                dtype=np.float64,
            )
            nl_work = (betas_interp, coupling)
        coord_kind = "shifted_log"

    idx_stop = int(np.searchsorted(r_work, r_match)) + 8
    if nl_work is not None:
        betas_all, _coupling = nl_work
        support = np.flatnonzero(np.max(np.abs(betas_all), axis=0) > 1.0e-14)
        if support.size:
            idx_stop = max(idx_stop, int(support[-1]) + 4)
    idx_stop = min(idx_stop, int(r_work.size))

    r_sub = r_work[:idx_stop]
    rp_sub = rp[:idx_stop]
    v_sub = v_work[:idx_stop]
    z_eff = max(0.0, float(-r_sub[0] * v_sub[0]))
    if z_eff < 0.25:
        z_eff = 0.0

    results = np.empty(energies_hartree.size, dtype=np.float64)
    for e_idx, energy in enumerate(energies_hartree):
        e_val = float(energy)
        u0 = _numerov_outward_uniform_coord(
            r_sub,
            rp_sub,
            step,
            v_sub,
            angular_momentum=angular_momentum,
            energy=e_val,
            coord_kind=coord_kind,
            z_eff=z_eff,
        )
        if nl_work is not None:
            betas_all, coupling = nl_work
            betas_sub = betas_all[:, :idx_stop]
            proj_count = int(betas_sub.shape[0])
            particular = [
                _numerov_outward_uniform_coord(
                    r_sub,
                    rp_sub,
                    step,
                    v_sub,
                    angular_momentum=angular_momentum,
                    energy=e_val,
                    coord_kind=coord_kind,
                    z_eff=0.0,
                    source_u=-betas_sub[p_idx],
                )
                for p_idx in range(proj_count)
            ]
            b_vec = np.array(
                [
                    _integrate_on_grid(
                        betas_sub[q_idx] * u0,
                        r_sub,
                        rp_sub,
                        step,
                        coord_kind,
                    )
                    for q_idx in range(proj_count)
                ],
                dtype=np.float64,
            )
            m_mat = np.array(
                [
                    [
                        _integrate_on_grid(
                            betas_sub[q_idx] * particular[m_idx],
                            r_sub,
                            rp_sub,
                            step,
                            coord_kind,
                        )
                        for m_idx in range(proj_count)
                    ]
                    for q_idx in range(proj_count)
                ],
                dtype=np.float64,
            )
            system_mat = np.eye(proj_count, dtype=np.float64) - coupling @ m_mat
            rhs_vec = coupling @ b_vec
            if not np.isfinite(system_mat).all() or not np.isfinite(rhs_vec).all():
                msg = (
                    "non-finite nonlocal scattering system for "
                    f"l={angular_momentum} at energy={e_val:.12g} Ha"
                )
                raise ValueError(msg)
            singular_values = np.linalg.svd(system_mat, compute_uv=False)
            max_sv = float(singular_values[0]) if singular_values.size else 0.0
            min_sv = float(singular_values[-1]) if singular_values.size else 0.0
            if max_sv == 0.0 or min_sv <= 1.0e-12 * max(1.0, max_sv):
                msg = (
                    "singular nonlocal scattering system for "
                    f"l={angular_momentum} at energy={e_val:.12g} Ha"
                )
                raise ValueError(msg)
            try:
                coeffs = np.linalg.solve(system_mat, rhs_vec)
            except np.linalg.LinAlgError as err:
                msg = (
                    "singular nonlocal scattering system for "
                    f"l={angular_momentum} at energy={e_val:.12g} Ha"
                )
                raise ValueError(msg) from err
            if not np.isfinite(coeffs).all():
                msg = (
                    "singular nonlocal scattering system for "
                    f"l={angular_momentum} at energy={e_val:.12g} Ha"
                )
                raise ValueError(msg)
            u_total = u0 + sum(
                coeffs[p_idx] * particular[p_idx] for p_idx in range(proj_count)
            )
        else:
            u_total = u0

        spline = CubicSpline(r_sub, u_total)
        u_val = float(spline(r_match))
        du_val = float(spline(r_match, 1))
        if abs(u_val) == 0.0:
            results[e_idx] = float(np.copysign(np.inf, du_val))
        else:
            results[e_idx] = float(r_match * du_val / u_val)
    return results
