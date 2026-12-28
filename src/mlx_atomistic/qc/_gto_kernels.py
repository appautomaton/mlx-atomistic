"""Vectorized float64 McMurchie-Davidson GTO integral kernels for arbitrary l."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.qc._boys import boys_f
from mlx_atomistic.qc._spherical import (
    cart_exponents,
    cart_to_sph_matrix,
    common_fac_sp,
    n_cart,
)
from mlx_atomistic.qc.basis import BasisSet, BasisShell

_TWO_PI_5_2 = 2.0 * (math.pi**2.5)
_ERI3C_SCRATCH_CAP_BYTES = 64 << 20
_ERI2C_SCRATCH_CAP_BYTES = 32 << 20
_NUC_SCRATCH_CAP_BYTES = 32 << 20
_IGNORE_FP: dict[str, str] = {
    "over": "ignore",
    "under": "ignore",
    "divide": "ignore",
    "invalid": "ignore",
}


@dataclass(frozen=True)
class _ContractedSubShell:
    """Single-contraction shell view with AO offset and PySCF effective coefficients."""

    ang: int
    center: np.ndarray
    exponents: np.ndarray
    eff_coeffs: np.ndarray
    ao_start: int
    ao_stop: int
    spherical: bool


def _contraction_primitives(shell: BasisShell, col: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the exponents and effective coefficients that one contraction column uses.

    General contractions list every primitive in every column, often with a coefficient of
    exactly zero. Such a primitive adds nothing to an integral or a derivative. The stored
    coefficient decides, not its scaled value, so no column that `BasisShell` accepts
    becomes empty.
    """

    stored = shell.coefficients[:, col]
    sp_fac = common_fac_sp(shell.angular_momentum)
    effective = np.ascontiguousarray(stored * sp_fac, dtype=np.float64)
    used = stored != 0.0
    if np.all(used):
        return shell.exponents, effective
    return shell.exponents[used], effective[used]


def _expand_basis(basis: BasisSet) -> list[_ContractedSubShell]:
    """Split any general-contraction shells into single-contraction subshells."""

    subshells: list[_ContractedSubShell] = []
    offset = 0
    for sh in basis.shells:
        ang = sh.angular_momentum
        n_func = sh.n_functions_per_contraction
        for col in range(sh.n_contractions):
            exponents, eff_c = _contraction_primitives(sh, col)
            subshells.append(
                _ContractedSubShell(
                    ang=ang,
                    center=sh.center_bohr,
                    exponents=exponents,
                    eff_coeffs=eff_c,
                    ao_start=offset,
                    ao_stop=offset + n_func,
                    spherical=sh.spherical,
                )
            )
            offset += n_func
    return subshells


@lru_cache(maxsize=64)
def _tuv_list(l_max: int) -> tuple[tuple[int, int, int], ...]:
    """Return all nonnegative ``(t, u, v)`` triples with ``t + u + v <= l_max``."""

    out: list[tuple[int, int, int]] = []
    for deg in range(l_max + 1):
        for t in range(deg, -1, -1):
            for u in range(deg - t, -1, -1):
                out.append((t, u, deg - t - u))
    return tuple(out)


@lru_cache(maxsize=64)
def _tuv_index_map(l_max: int) -> dict[tuple[int, int, int], int]:
    return {triple: idx for idx, triple in enumerate(_tuv_list(l_max))}


@lru_cache(maxsize=64)
def _tuv_count(l_max: int) -> int:
    return (l_max + 1) * (l_max + 2) * (l_max + 3) // 6


@lru_cache(maxsize=64)
def _r_recurrence_plan(
    deg_max: int,
) -> tuple[tuple[int, int, int, int, int], ...]:
    """Return recurrence steps ``(dst_idx, axis, idx_m1, mult, idx_m2)`` for ``1..deg_max``."""

    idx_map = _tuv_index_map(deg_max)
    steps: list[tuple[int, int, int, int, int]] = []
    for dst_idx, (t, u, v) in enumerate(_tuv_list(deg_max)):
        if t + u + v == 0:
            continue
        if t > 0:
            idx_m1 = idx_map[(t - 1, u, v)]
            idx_m2 = idx_map[(t - 2, u, v)] if t >= 2 else -1
            steps.append((dst_idx, 0, idx_m1, t - 1, idx_m2))
        elif u > 0:
            idx_m1 = idx_map[(t, u - 1, v)]
            idx_m2 = idx_map[(t, u - 2, v)] if u >= 2 else -1
            steps.append((dst_idx, 1, idx_m1, u - 1, idx_m2))
        else:
            idx_m1 = idx_map[(t, u, v - 1)]
            idx_m2 = idx_map[(t, u, v - 2)] if v >= 2 else -1
            steps.append((dst_idx, 2, idx_m1, v - 1, idx_m2))
    return tuple(steps)


@lru_cache(maxsize=128)
def _tuv_add_table(l_bra: int, l_ket: int, *, ket_exact_deg: bool) -> np.ndarray:
    """Return index table mapping ``(tuv_bra, tuv_ket) -> tuv_total``."""

    bra_triples = _tuv_list(l_bra)
    ket_triples = cart_exponents(l_ket) if ket_exact_deg else _tuv_list(l_ket)
    tot_map = _tuv_index_map(l_bra + l_ket)
    table = np.empty((len(bra_triples), len(ket_triples)), dtype=np.intp)
    for ib, (tb, ub, vb) in enumerate(bra_triples):
        for ik, (tk, uk, vk) in enumerate(ket_triples):
            table[ib, ik] = tot_map[(tb + tk, ub + uk, vb + vk)]
    table.setflags(write=False)
    return table


@lru_cache(maxsize=64)
def _tuv_parity_signs(l_max: int) -> np.ndarray:
    """Return ``(-1)^(t + u + v)`` for each triple in ``_tuv_list(l_max)``."""

    signs = np.array(
        [-1.0 if ((t + u + v) & 1) else 1.0 for t, u, v in _tuv_list(l_max)],
        dtype=np.float64,
    )
    signs.setflags(write=False)
    return signs


def _hermite_e_1d(
    i_max: int,
    j_max: int,
    p: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
) -> np.ndarray:
    """Build 1D McMurchie-Davidson Hermite coefficients ``E[i, j, t, :]``.

    Args:
        i_max: Maximum bra Cartesian exponent.
        j_max: Maximum ket Cartesian exponent.
        p: Combined primitive exponents ``alpha + beta`` of shape ``(n,)``.
        pa: Displacement ``P - A`` along one Cartesian axis of shape ``(n,)``.
        pb: Displacement ``P - B`` along one Cartesian axis of shape ``(n,)``.

    Returns:
        Array of shape ``(i_max + 1, j_max + 1, i_max + j_max + 1, n)``.
    """

    n = p.shape[0]
    t_max = i_max + j_max
    e = np.zeros((i_max + 1, j_max + 1, t_max + 1, n), dtype=np.float64)
    e[0, 0, 0] = 1.0
    if t_max == 0:
        return e
    inv_2p = 0.5 / p
    for i in range(i_max):
        e[i + 1, 0, 0] = pa * e[i, 0, 0] + e[i, 0, 1]
        for t in range(1, i + 2):
            val = inv_2p * e[i, 0, t - 1] + pa * e[i, 0, t]
            if t + 1 <= i:
                val = val + (t + 1) * e[i, 0, t + 1]
            e[i + 1, 0, t] = val
    for j in range(j_max):
        for i in range(i_max + 1):
            lim = i + j + 1
            e[i, j + 1, 0] = pb * e[i, j, 0] + e[i, j, 1]
            for t in range(1, lim + 1):
                val = inv_2p * e[i, j, t - 1] + pb * e[i, j, t]
                if t + 1 <= i + j:
                    val = val + (t + 1) * e[i, j, t + 1]
                e[i, j + 1, t] = val
    return e


def _hermite_e_single_1d(l_max: int, gamma: np.ndarray) -> np.ndarray:
    """Build single-center 1D Hermite coefficients ``E[i, t, :]`` for ``PA == 0``."""

    n = gamma.shape[0]
    e = np.zeros((l_max + 1, l_max + 1, n), dtype=np.float64)
    e[0, 0] = 1.0
    if l_max == 0:
        return e
    inv_2g = 0.5 / gamma
    for i in range(l_max):
        e[i + 1, 0] = e[i, 1]
        for t in range(1, i + 2):
            val = inv_2g * e[i, t - 1]
            if t + 1 <= i:
                val = val + (t + 1) * e[i, t + 1]
            e[i + 1, t] = val
    return e


def _build_single_center_cart_h(
    ang: int,
    gamma: np.ndarray,
    eff_coeffs: np.ndarray,
    *,
    apply_ket_sign: bool,
) -> np.ndarray:
    """Build 3D Cartesian Hermite tensor ``(n_prim, n_cart(ang), n_tuv(ang))``."""

    n_p = gamma.shape[0]
    e1 = _hermite_e_single_1d(ang, gamma)
    exps = cart_exponents(ang)
    tuvs = _tuv_list(ang)
    signs = _tuv_parity_signs(ang) if apply_ket_sign else None
    out = np.zeros((n_p, len(exps), len(tuvs)), dtype=np.float64)
    for ia, (lx, ly, lz) in enumerate(exps):
        for it, (tx, ty, tz) in enumerate(tuvs):
            if tx > lx or ty > ly or tz > lz:
                continue
            if ((lx - tx) | (ly - ty) | (lz - tz)) & 1:
                continue
            val = e1[lx, tx] * e1[ly, ty] * e1[lz, tz] * eff_coeffs
            if signs is not None:
                val = val * signs[it]
            out[:, ia, it] = val
    return out


def _build_pair_e3d(
    l_a: int,
    l_b: int,
    p: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    *,
    spherical_a: bool,
    spherical_b: bool,
) -> np.ndarray:
    """Build 3D Hermite expansion ``(n_pairs, n_func_a * n_func_b, n_tuv(l_a + l_b))``."""

    n_pairs = p.shape[0]
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        ex = _hermite_e_1d(l_a, l_b, p, pa[:, 0], pb[:, 0])
        ey = _hermite_e_1d(l_a, l_b, p, pa[:, 1], pb[:, 1])
        ez = _hermite_e_1d(l_a, l_b, p, pa[:, 2], pb[:, 2])

        exps_a = cart_exponents(l_a)
        exps_b = cart_exponents(l_b)
        na_c = len(exps_a)
        nb_c = len(exps_b)
        tuvs = _tuv_list(l_a + l_b)
        n_tuv = len(tuvs)

        e_cart = np.zeros((na_c, nb_c, n_tuv, n_pairs), dtype=np.float64)
        for ia, (ax, ay, az) in enumerate(exps_a):
            for ib, (bx, by, bz) in enumerate(exps_b):
                mx, my, mz = ax + bx, ay + by, az + bz
                for it, (tx, ty, tz) in enumerate(tuvs):
                    if tx <= mx and ty <= my and tz <= mz:
                        e_cart[ia, ib, it] = ex[ax, bx, tx] * ey[ay, by, ty] * ez[az, bz, tz]

        # Transform Cartesian pair axes to spherical harmonics when requested.
        e_cur = e_cart
        if spherical_a and l_a >= 2:
            ca = cart_to_sph_matrix(l_a)
            e_cur = np.tensordot(ca, e_cur, axes=([1], [0]))
        if spherical_b and l_b >= 2:
            cb = cart_to_sph_matrix(l_b)
            e_cur = np.tensordot(cb, e_cur, axes=([1], [1])).transpose(1, 0, 2, 3)

        n_fa, n_fb = e_cur.shape[0], e_cur.shape[1]
        out = np.ascontiguousarray(e_cur.reshape(n_fa * n_fb, n_tuv, n_pairs).transpose(2, 0, 1))
    _check_finite_array(out, "hermite_e3d")
    return out


def _check_finite_array(arr: np.ndarray, name: str, *, chunk: int = 64) -> None:
    """Raise ``ValueError`` if ``arr`` contains any NaN or Inf values."""

    if arr.ndim == 3:
        for p0 in range(0, arr.shape[0], chunk):
            if not np.all(np.isfinite(arr[p0 : p0 + chunk])):
                msg = f"{name} evaluation produced non-finite values"
                raise ValueError(msg)
        return
    if not np.all(np.isfinite(arr)):
        msg = f"{name} evaluation produced non-finite values"
        raise ValueError(msg)


def _gaussian_pair_decay(
    alpha_f: np.ndarray,
    beta_f: np.ndarray,
    p: np.ndarray,
    r_norm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(mu * r^2, exp(-mu * r^2))`` without overflow or ``inf * 0 = nan``."""

    if r_norm == 0.0:
        return np.zeros_like(p), np.ones_like(p)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        mu = (alpha_f / p) * beta_f
        r2 = r_norm * r_norm
        if math.isfinite(r2):
            mu_r2 = mu * r2
        else:
            log_mu_r2 = (
                np.log(alpha_f) + np.log(beta_f) - np.log(p) + 2.0 * math.log(r_norm)
            )
            mu_r2 = np.where(log_mu_r2 > 709.0, np.inf, np.exp(np.minimum(log_mu_r2, 709.0)))
        k_ab = np.exp(-mu_r2)
    return mu_r2, k_ab


def _aux_screening_log_scale(aux_subs: list[_ContractedSubShell]) -> float:
    """Return an upper-bound log scale accounting for auxiliary exponents and coefficients."""

    max_log = 0.0
    log_two_pi_5_2 = math.log(_TWO_PI_5_2)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        for sh in aux_subs:
            abs_c = np.abs(sh.eff_coeffs)
            nz = abs_c > 0.0
            if not np.any(nz):
                continue
            q = sh.exponents[nz]
            log_q_term = log_two_pi_5_2 + np.log(abs_c[nz]) - 1.5 * np.log(q)
            if sh.ang > 0:
                log_q_term = log_q_term + sh.ang * np.maximum(0.0, -np.log(2.0 * q))
            local_max = float(np.max(log_q_term))
            if not math.isfinite(local_max):
                return math.inf
            if local_max > max_log:
                max_log = local_max
    return max_log


def _coulomb_r_tensor(l_max: int, rho: np.ndarray, disp: np.ndarray) -> np.ndarray:
    """Compute 3D Coulomb auxiliary integrals ``R^0_{tuv}(rho, disp)``.

    Args:
        l_max: Maximum total Hermite degree ``t + u + v``.
        rho: Reduced exponents of shape ``(n,)``.
        disp: Displacement vectors ``P - C`` of shape ``(n, 3)``.

    Returns:
        Array of shape ``(n_tuv(l_max), n)`` in float64.

    Raises:
        ValueError: If intermediate powers or recurrences overflow to non-finite
            values for extreme exponents or angular momentum.
    """

    n = rho.shape[0]
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        r2 = np.sum(disp * disp, axis=1)
        t_arg = np.where(r2 == 0.0, 0.0, np.maximum(0.0, rho * r2))
        if not np.all(np.isfinite(rho)) or not np.all(np.isfinite(t_arg)):
            msg = "Coulomb auxiliary argument rho * R^2 overflowed to non-finite values"
            raise ValueError(msg)
        f_vals = boys_f(l_max, t_arg)
        if l_max == 0:
            return f_vals.reshape(1, n)

        neg_two_rho = -2.0 * rho
        powers = np.empty((l_max + 1, n), dtype=np.float64)
        powers[0] = 1.0
        for k in range(1, l_max + 1):
            powers[k] = powers[k - 1] * neg_two_rho
        if not np.all(np.isfinite(powers)):
            msg = "Coulomb auxiliary powers (-2*rho)^k overflowed to non-finite values"
            raise ValueError(msg)

        r_cur = (powers[l_max] * f_vals[l_max]).reshape(1, n)
        dx = disp[:, 0]
        dy = disp[:, 1]
        dz = disp[:, 2]
        axes = (dx, dy, dz)

        for order in range(l_max - 1, -1, -1):
            deg_max = l_max - order
            n_tuv = _tuv_count(deg_max)
            r_new = np.empty((n_tuv, n), dtype=np.float64)
            r_new[0] = powers[order] * f_vals[order]
            for dst_idx, axis, idx_m1, mult, idx_m2 in _r_recurrence_plan(deg_max):
                val = axes[axis] * r_cur[idx_m1]
                if mult > 0:
                    val = val + mult * r_cur[idx_m2]
                r_new[dst_idx] = val
            r_cur = r_new
    if not np.all(np.isfinite(r_cur)):
        msg = "Coulomb auxiliary recurrence R^0_{tuv} produced non-finite values"
        raise ValueError(msg)
    return r_cur


def _transform_2d_block(
    block: np.ndarray,
    l_a: int,
    l_b: int,
    *,
    spherical_a: bool,
    spherical_b: bool,
) -> np.ndarray:
    """Apply Cartesian-to-spherical transforms along the last two axes of ``block``."""

    out = block
    if spherical_a and l_a >= 2:
        ca = cart_to_sph_matrix(l_a)
        out = np.einsum("ma,...ab->...mb", ca, out)
    if spherical_b and l_b >= 2:
        cb = cart_to_sph_matrix(l_b)
        out = np.einsum("...mb,nb->...mn", out, cb)
    return out


def _collect_ao_pair_batch(
    subs: list[_ContractedSubShell],
    pairs: list[tuple[int, int]],
    l_a: int,
    l_b: int,
    *,
    screen_tol: float,
    log_aux_scale: float = 0.0,
) -> tuple[
    list[tuple[int, int]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Flatten unscreened primitive pairs across a list of shell pairs of type ``(l_a, l_b)``."""

    kept_pairs: list[tuple[int, int]] = []
    starts: list[int] = []
    p_chunks: list[np.ndarray] = []
    p_pos_chunks: list[np.ndarray] = []
    pa_chunks: list[np.ndarray] = []
    pb_chunks: list[np.ndarray] = []
    k_chunks: list[np.ndarray] = []
    c_chunks: list[np.ndarray] = []

    cursor = 0
    l_sum = l_a + l_b
    do_screen = screen_tol > 0.0 and math.isfinite(log_aux_scale)
    log_tol = math.log(screen_tol) if do_screen else -math.inf
    for idx_a, idx_b in pairs:
        sa = subs[idx_a]
        sb = subs[idx_b]
        alpha = sa.exponents[:, None]
        beta = sb.exponents[None, :]
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            p = (alpha + beta).ravel()
        if not np.all(np.isfinite(p)) or bool(np.any(p <= 0.0)):
            msg = "combined primitive exponents overflowed to non-finite values"
            raise ValueError(msg)
        alpha_f = np.broadcast_to(alpha, (sa.exponents.size, sb.exponents.size)).ravel()
        beta_f = np.broadcast_to(beta, (sa.exponents.size, sb.exponents.size)).ravel()
        ab = sa.center - sb.center
        r_norm = math.hypot(float(ab[0]), float(ab[1]), float(ab[2]))
        mu_r2, k_ab = _gaussian_pair_decay(alpha_f, beta_f, p, r_norm)
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            c_ab = (sa.eff_coeffs[:, None] * sb.eff_coeffs[None, :]).ravel()

        if do_screen:
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                log_env = (
                    -mu_r2
                    + np.log(np.maximum(1.0, np.abs(c_ab)))
                    + np.log(np.maximum(1.0, 2.0 * math.pi / p))
                    + log_aux_scale
                )
                if l_sum > 0:
                    log_env = (
                        log_env
                        + l_sum * math.log(max(1.0, r_norm))
                        + l_sum * np.maximum(0.0, -np.log(2.0 * p))
                    )
            mask = (log_env >= log_tol) | np.isnan(log_env)
            if not np.any(mask):
                continue
            p = p[mask]
            k_ab = k_ab[mask]
            c_ab = c_ab[mask]
            alpha_f = alpha_f[mask]
            beta_f = beta_f[mask]

        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            p_pos = (
                (alpha_f / p)[:, None] * sa.center[None, :]
                + (beta_f / p)[:, None] * sb.center[None, :]
            )
        pa = p_pos - sa.center[None, :]
        pb = p_pos - sb.center[None, :]

        kept_pairs.append((idx_a, idx_b))
        starts.append(cursor)
        cursor += p.shape[0]
        p_chunks.append(p)
        p_pos_chunks.append(p_pos)
        pa_chunks.append(pa)
        pb_chunks.append(pb)
        k_chunks.append(k_ab)
        c_chunks.append(c_ab)

    if not kept_pairs:
        empty = np.empty(0, dtype=np.float64)
        empty3 = np.empty((0, 3), dtype=np.float64)
        return [], np.empty(0, dtype=np.intp), empty, empty3, empty3, empty3, empty, empty

    return (
        kept_pairs,
        np.asarray(starts, dtype=np.intp),
        np.concatenate(p_chunks),
        np.concatenate(p_pos_chunks, axis=0),
        np.concatenate(pa_chunks, axis=0),
        np.concatenate(pb_chunks, axis=0),
        np.concatenate(k_chunks),
        np.concatenate(c_chunks),
    )


def _group_shell_pairs_by_l(
    subs: list[_ContractedSubShell],
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Group upper-triangular shell pairs canonicalized so ``l_left <= l_right``."""

    buckets: dict[tuple[int, int], list[tuple[int, int]]] = {}
    n_sub = len(subs)
    for i in range(n_sub):
        li = subs[i].ang
        for j in range(i, n_sub):
            lj = subs[j].ang
            if li <= lj:
                buckets.setdefault((li, lj), []).append((i, j))
            else:
                buckets.setdefault((lj, li), []).append((j, i))
    return buckets


def compute_overlap_matrix(basis: BasisSet) -> np.ndarray:
    """Compute the symmetric AO overlap matrix ``S`` in float64."""

    subs = _expand_basis(basis)
    n_ao = basis.n_ao
    out = np.zeros((n_ao, n_ao), dtype=np.float64)
    buckets = _group_shell_pairs_by_l(subs)

    for (l_a, l_b), pairs in buckets.items():
        kept, starts, p, _, pa, pb, k_ab, c_ab = _collect_ao_pair_batch(
            subs,
            pairs,
            l_a,
            l_b,
            screen_tol=0.0,
        )
        if not kept:
            continue
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            ex = _hermite_e_1d(l_a, l_b, p, pa[:, 0], pb[:, 0])[:, :, 0, :]
            ey = _hermite_e_1d(l_a, l_b, p, pa[:, 1], pb[:, 1])[:, :, 0, :]
            ez = _hermite_e_1d(l_a, l_b, p, pa[:, 2], pb[:, 2])[:, :, 0, :]
            pref = c_ab * k_ab * np.power(math.pi / p, 1.5)

            exps_a = cart_exponents(l_a)
            exps_b = cart_exponents(l_b)
            na_c, nb_c = len(exps_a), len(exps_b)
            s_prim = np.empty((p.shape[0], na_c, nb_c), dtype=np.float64)
            for ia, (ax, ay, az) in enumerate(exps_a):
                for ib, (bx, by, bz) in enumerate(exps_b):
                    s_prim[:, ia, ib] = pref * ex[ax, bx] * ey[ay, by] * ez[az, bz]

            s_shell = np.add.reduceat(s_prim, starts, axis=0)
            s_shell = _transform_2d_block(
                s_shell,
                l_a,
                l_b,
                spherical_a=basis.spherical,
                spherical_b=basis.spherical,
            )
        for k_sp, (ia_sh, ib_sh) in enumerate(kept):
            sa, sb = subs[ia_sh], subs[ib_sh]
            blk = s_shell[k_sp]
            out[sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] = blk
            if ia_sh != ib_sh:
                out[sb.ao_start : sb.ao_stop, sa.ao_start : sa.ao_stop] = blk.T

    res = np.ascontiguousarray(0.5 * out + 0.5 * out.T, dtype=np.float64)
    _check_finite_array(res, "overlap")
    return res


def compute_kinetic_matrix(basis: BasisSet) -> np.ndarray:
    """Compute the symmetric AO kinetic energy matrix ``T`` in float64."""

    subs = _expand_basis(basis)
    n_ao = basis.n_ao
    out = np.zeros((n_ao, n_ao), dtype=np.float64)
    buckets = _group_shell_pairs_by_l(subs)

    for (l_a, l_b), pairs in buckets.items():
        kept_pairs: list[tuple[int, int]] = []
        starts: list[int] = []
        p_chunks: list[np.ndarray] = []
        alpha_chunks: list[np.ndarray] = []
        beta_chunks: list[np.ndarray] = []
        pa_chunks: list[np.ndarray] = []
        pb_chunks: list[np.ndarray] = []
        k_chunks: list[np.ndarray] = []
        c_chunks: list[np.ndarray] = []
        cursor = 0
        for idx_a, idx_b in pairs:
            sa, sb = subs[idx_a], subs[idx_b]
            alpha = sa.exponents[:, None]
            beta = sb.exponents[None, :]
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                p = (alpha + beta).ravel()
            if not np.all(np.isfinite(p)) or bool(np.any(p <= 0.0)):
                msg = "combined primitive exponents overflowed to non-finite values"
                raise ValueError(msg)
            alpha_f = np.broadcast_to(alpha, (sa.exponents.size, sb.exponents.size)).ravel()
            beta_f = np.broadcast_to(beta, (sa.exponents.size, sb.exponents.size)).ravel()
            ab = sa.center - sb.center
            r_norm = math.hypot(float(ab[0]), float(ab[1]), float(ab[2]))
            _, k_ab = _gaussian_pair_decay(alpha_f, beta_f, p, r_norm)
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                c_ab = (sa.eff_coeffs[:, None] * sb.eff_coeffs[None, :]).ravel()
                p_pos = (
                    (alpha_f / p)[:, None] * sa.center[None, :]
                    + (beta_f / p)[:, None] * sb.center[None, :]
                )
            kept_pairs.append((idx_a, idx_b))
            starts.append(cursor)
            cursor += p.shape[0]
            p_chunks.append(p)
            alpha_chunks.append(alpha_f)
            beta_chunks.append(beta_f)
            pa_chunks.append(p_pos - sa.center[None, :])
            pb_chunks.append(p_pos - sb.center[None, :])
            k_chunks.append(k_ab)
            c_chunks.append(c_ab)

        p = np.concatenate(p_chunks)
        alpha_all = np.concatenate(alpha_chunks)
        beta_all = np.concatenate(beta_chunks)
        pa = np.concatenate(pa_chunks, axis=0)
        pb = np.concatenate(pb_chunks, axis=0)
        k_ab = np.concatenate(k_chunks)
        c_ab = np.concatenate(c_chunks)
        starts_arr = np.asarray(starts, dtype=np.intp)

        exps_a = cart_exponents(l_a)
        exps_b = cart_exponents(l_b)
        na_c, nb_c = len(exps_a), len(exps_b)
        t_prim = np.empty((p.shape[0], na_c, nb_c), dtype=np.float64)

        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            pref = c_ab * k_ab * np.power(math.pi / p, 1.5)
            # Differentiate whichever side carries the smaller exponent so alpha << beta
            # and alpha >> beta never suffer catastrophic cancellation.
            mask_ket = alpha_all >= beta_all
            if np.any(mask_ket):
                p_k = p[mask_ket]
                beta_k = beta_all[mask_ket]
                pa_k = pa[mask_ket]
                pb_k = pb[mask_ket]
                pref_k = pref[mask_ket]
                ex_k = _hermite_e_1d(l_a, l_b + 2, p_k, pa_k[:, 0], pb_k[:, 0])[:, :, 0, :]
                ey_k = _hermite_e_1d(l_a, l_b + 2, p_k, pa_k[:, 1], pb_k[:, 1])[:, :, 0, :]
                ez_k = _hermite_e_1d(l_a, l_b + 2, p_k, pa_k[:, 2], pb_k[:, 2])[:, :, 0, :]
                two_beta_sq = 2.0 * beta_k * beta_k
                for ia, (ax, ay, az) in enumerate(exps_a):
                    for ib, (bx, by, bz) in enumerate(exps_b):
                        ix, iy, iz = ex_k[ax, bx], ey_k[ay, by], ez_k[az, bz]
                        dx = beta_k * (2 * bx + 1) * ix - two_beta_sq * ex_k[ax, bx + 2]
                        if bx >= 2:
                            dx = dx - (0.5 * bx * (bx - 1)) * ex_k[ax, bx - 2]
                        dy = beta_k * (2 * by + 1) * iy - two_beta_sq * ey_k[ay, by + 2]
                        if by >= 2:
                            dy = dy - (0.5 * by * (by - 1)) * ey_k[ay, by - 2]
                        dz = beta_k * (2 * bz + 1) * iz - two_beta_sq * ez_k[az, bz + 2]
                        if bz >= 2:
                            dz = dz - (0.5 * bz * (bz - 1)) * ez_k[az, bz - 2]
                        t_prim[mask_ket, ia, ib] = pref_k * (
                            dx * iy * iz + ix * dy * iz + ix * iy * dz
                        )

            mask_bra = ~mask_ket
            if np.any(mask_bra):
                p_b = p[mask_bra]
                alpha_b = alpha_all[mask_bra]
                pa_b = pa[mask_bra]
                pb_b = pb[mask_bra]
                pref_b = pref[mask_bra]
                ex_b = _hermite_e_1d(l_a + 2, l_b, p_b, pa_b[:, 0], pb_b[:, 0])[:, :, 0, :]
                ey_b = _hermite_e_1d(l_a + 2, l_b, p_b, pa_b[:, 1], pb_b[:, 1])[:, :, 0, :]
                ez_b = _hermite_e_1d(l_a + 2, l_b, p_b, pa_b[:, 2], pb_b[:, 2])[:, :, 0, :]
                two_alpha_sq = 2.0 * alpha_b * alpha_b
                for ia, (ax, ay, az) in enumerate(exps_a):
                    for ib, (bx, by, bz) in enumerate(exps_b):
                        ix, iy, iz = ex_b[ax, bx], ey_b[ay, by], ez_b[az, bz]
                        dx = alpha_b * (2 * ax + 1) * ix - two_alpha_sq * ex_b[ax + 2, bx]
                        if ax >= 2:
                            dx = dx - (0.5 * ax * (ax - 1)) * ex_b[ax - 2, bx]
                        dy = alpha_b * (2 * ay + 1) * iy - two_alpha_sq * ey_b[ay + 2, by]
                        if ay >= 2:
                            dy = dy - (0.5 * ay * (ay - 1)) * ey_b[ay - 2, by]
                        dz = alpha_b * (2 * az + 1) * iz - two_alpha_sq * ez_b[az + 2, bz]
                        if az >= 2:
                            dz = dz - (0.5 * az * (az - 1)) * ez_b[az - 2, bz]
                        t_prim[mask_bra, ia, ib] = pref_b * (
                            dx * iy * iz + ix * dy * iz + ix * iy * dz
                        )

            t_shell = np.add.reduceat(t_prim, starts_arr, axis=0)
            t_shell = _transform_2d_block(
                t_shell,
                l_a,
                l_b,
                spherical_a=basis.spherical,
                spherical_b=basis.spherical,
            )
        for k_sp, (ia_sh, ib_sh) in enumerate(kept_pairs):
            sa, sb = subs[ia_sh], subs[ib_sh]
            blk = t_shell[k_sp]
            out[sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] = blk
            if ia_sh != ib_sh:
                out[sb.ao_start : sb.ao_stop, sa.ao_start : sa.ao_stop] = blk.T

    res = np.ascontiguousarray(0.5 * out + 0.5 * out.T, dtype=np.float64)
    _check_finite_array(res, "kinetic")
    return res


def compute_nuclear_matrix(
    atomic_numbers: tuple[int, ...],
    positions_bohr: np.ndarray,
    basis: BasisSet,
) -> np.ndarray:
    """Compute the symmetric AO nuclear attraction matrix ``V`` in float64."""

    subs = _expand_basis(basis)
    n_ao = basis.n_ao
    out = np.zeros((n_ao, n_ao), dtype=np.float64)
    z_arr = np.asarray(atomic_numbers, dtype=np.float64)
    n_atoms = z_arr.shape[0]
    buckets = _group_shell_pairs_by_l(subs)

    for (l_a, l_b), pairs in buckets.items():
        l_ab = l_a + l_b
        n_tuv = _tuv_count(l_ab)
        n_fa = (2 * l_a + 1) if basis.spherical else n_cart(l_a)
        n_fb = (2 * l_b + 1) if basis.spherical else n_cart(l_b)

        # Bound per-chunk memory across primitive pairs x nuclei and Cartesian E_3d scratch.
        n_ca = n_cart(l_a)
        n_cb = n_cart(l_b)
        bytes_per_pp = max(
            1,
            24 * n_tuv * min(max(1, n_atoms), 64) + 16 * n_ca * n_cb * n_tuv,
        )
        max_pp = max(1, _NUC_SCRATCH_CAP_BYTES // bytes_per_pp)
        sp_idx = 0
        while sp_idx < len(pairs):
            chunk_pairs: list[tuple[int, int]] = []
            pp_est = 0
            while sp_idx < len(pairs):
                ia_sh, ib_sh = pairs[sp_idx]
                n_pp = subs[ia_sh].exponents.size * subs[ib_sh].exponents.size
                if chunk_pairs and pp_est + n_pp > max_pp:
                    break
                chunk_pairs.append((ia_sh, ib_sh))
                pp_est += n_pp
                sp_idx += 1

            kept, starts, p, p_pos, pa, pb, k_ab, c_ab = _collect_ao_pair_batch(
                subs,
                chunk_pairs,
                l_a,
                l_b,
                screen_tol=0.0,
            )
            if not kept:
                continue
            n_p = p.shape[0]
            e_3d = _build_pair_e3d(
                l_a,
                l_b,
                p,
                pa,
                pb,
                spherical_a=basis.spherical,
                spherical_b=basis.spherical,
            )

            # Sum -Z_C * R^0_{tuv}(p, P - C) across all nuclei into shape (n_p, n_tuv).
            r_nuc = np.zeros((n_tuv, n_p), dtype=np.float64)
            atom_chunk = max(1, _NUC_SCRATCH_CAP_BYTES // max(1, 24 * n_tuv * n_p))
            for a0 in range(0, n_atoms, atom_chunk):
                a1 = min(n_atoms, a0 + atom_chunk)
                ba = a1 - a0
                disp = (p_pos[:, None, :] - positions_bohr[None, a0:a1, :]).reshape(n_p * ba, 3)
                rho = np.repeat(p, ba)
                r_blk = _coulomb_r_tensor(l_ab, rho, disp).reshape(n_tuv, n_p, ba)
                r_nuc -= np.tensordot(r_blk, z_arr[a0:a1], axes=([2], [0]))

            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                pref = (2.0 * math.pi / p) * k_ab * c_ab
                r_nuc *= pref[None, :]
                # Contract e_3d (n_p, n_fa*n_fb, n_tuv) with r_nuc.T (n_p, n_tuv).
                v_prim = np.einsum("pmt,pt->pm", e_3d, r_nuc.T).reshape(n_p, n_fa, n_fb)
                v_shell = np.add.reduceat(v_prim, starts, axis=0)
            for k_sp, (ia_sh, ib_sh) in enumerate(kept):
                sa, sb = subs[ia_sh], subs[ib_sh]
                blk = v_shell[k_sp]
                out[sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] = blk
                if ia_sh != ib_sh:
                    out[sb.ao_start : sb.ao_stop, sa.ao_start : sa.ao_stop] = blk.T

    res = np.ascontiguousarray(0.5 * out + 0.5 * out.T, dtype=np.float64)
    _check_finite_array(res, "nuclear")
    return res


@dataclass(frozen=True)
class _AuxLGroup:
    """Flattened auxiliary primitives for all subshells sharing angular momentum ``ang``."""

    ang: int
    spherical: bool
    n_func: int
    subshells: tuple[_ContractedSubShell, ...]
    prim_starts: np.ndarray
    ao_starts: np.ndarray
    exponents: np.ndarray
    centers: np.ndarray
    eff_coeffs: np.ndarray
    sph_scale_bra: np.ndarray | None
    sph_scale_ket: np.ndarray | None
    cart_h_bra: np.ndarray | None
    cart_h_ket: np.ndarray | None


def _group_aux_by_l(subs: list[_ContractedSubShell], *, spherical: bool) -> list[_AuxLGroup]:
    by_l: dict[int, list[_ContractedSubShell]] = {}
    for sh in subs:
        by_l.setdefault(sh.ang, []).append(sh)

    groups: list[_AuxLGroup] = []
    for ang in sorted(by_l):
        shells = tuple(by_l[ang])
        n_func = (2 * ang + 1) if spherical else n_cart(ang)
        starts: list[int] = []
        ao_starts: list[int] = []
        exp_list: list[np.ndarray] = []
        cen_list: list[np.ndarray] = []
        coef_list: list[np.ndarray] = []
        cursor = 0
        for sh in shells:
            starts.append(cursor)
            ao_starts.append(sh.ao_start)
            n_p = sh.exponents.size
            cursor += n_p
            exp_list.append(sh.exponents)
            cen_list.append(np.broadcast_to(sh.center, (n_p, 3)))
            coef_list.append(sh.eff_coeffs)

        exps = np.concatenate(exp_list)
        centers = np.ascontiguousarray(np.concatenate(cen_list, axis=0), dtype=np.float64)
        eff_c = np.concatenate(coef_list)
        if spherical:
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                scale_bra = eff_c * np.power(2.0 * exps, -ang)
            if not np.all(np.isfinite(scale_bra)):
                msg = "auxiliary spherical shell scaling overflowed to non-finite values"
                raise ValueError(msg)
            sign_ket = -1.0 if (ang & 1) else 1.0
            scale_ket = scale_bra * sign_ket
            cart_h_bra = None
            cart_h_ket = None
        else:
            scale_bra = None
            scale_ket = None
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                cart_h_bra = _build_single_center_cart_h(ang, exps, eff_c, apply_ket_sign=False)
                cart_h_ket = _build_single_center_cart_h(ang, exps, eff_c, apply_ket_sign=True)
            if not np.all(np.isfinite(cart_h_bra)) or not np.all(np.isfinite(cart_h_ket)):
                msg = "auxiliary Cartesian Hermite table overflowed to non-finite values"
                raise ValueError(msg)

        groups.append(
            _AuxLGroup(
                ang=ang,
                spherical=spherical,
                n_func=n_func,
                subshells=shells,
                prim_starts=np.asarray(starts, dtype=np.intp),
                ao_starts=np.asarray(ao_starts, dtype=np.intp),
                exponents=exps,
                centers=centers,
                eff_coeffs=eff_c,
                sph_scale_bra=scale_bra,
                sph_scale_ket=scale_ket,
                cart_h_bra=cart_h_bra,
                cart_h_ket=cart_h_ket,
            )
        )
    return groups


def _shell_slice_chunks(
    prim_starts: np.ndarray,
    total_prims: int,
    max_prims: int,
) -> list[tuple[int, int, int, int]]:
    """Partition shells into chunks of ``(sh0, sh1, prim0, prim1)`` bounded by ``max_prims``."""

    n_shells = prim_starts.shape[0]
    chunks: list[tuple[int, int, int, int]] = []
    sh0 = 0
    while sh0 < n_shells:
        p0 = int(prim_starts[sh0])
        sh1 = sh0 + 1
        while sh1 < n_shells:
            p_next = int(prim_starts[sh1 + 1]) if sh1 + 1 < n_shells else total_prims
            if p_next - p0 > max_prims:
                break
            sh1 += 1
        p1 = int(prim_starts[sh1]) if sh1 < n_shells else total_prims
        chunks.append((sh0, sh1, p0, p1))
        sh0 = sh1
    return chunks


def _ao_indices_for_shell_chunk(ao_starts: np.ndarray, n_func: int) -> np.ndarray:
    return (ao_starts[:, None] + np.arange(n_func, dtype=np.intp)[None, :]).ravel()


def compute_eri_2c_matrix(aux_basis: BasisSet) -> np.ndarray:
    """Compute the symmetric two-center Coulomb metric ``J_{PQ} = (P|Q)`` in float64."""

    subs = _expand_basis(aux_basis)
    n_aux = aux_basis.n_ao
    out = np.zeros((n_aux, n_aux), dtype=np.float64)
    groups = _group_aux_by_l(subs, spherical=aux_basis.spherical)

    for gi_idx, gp in enumerate(groups):
        lp = gp.ang
        n_fp = gp.n_func
        for gj_idx in range(gi_idx, len(groups)):
            gq = groups[gj_idx]
            lq = gq.ang
            n_fq = gq.n_func
            l_tot = lp + lq
            n_tuv_tot = _tuv_count(l_tot)

            # Choose chunk sizes keeping R and gathered r_g scratch <= _ERI2C_SCRATCH_CAP_BYTES.
            if aux_basis.spherical:
                r_g_elems = n_cart(lp) * n_cart(lq)
            else:
                r_g_elems = _tuv_count(lp) * _tuv_count(lq) + n_fp * _tuv_count(lq)
            bytes_per_pair = max(1, 24 * n_tuv_tot + 16 * r_g_elems)
            max_pairs = max(1, _ERI2C_SCRATCH_CAP_BYTES // bytes_per_pair)
            side = max(1, int(math.sqrt(max_pairs)))
            p_chunks = _shell_slice_chunks(gp.prim_starts, gp.exponents.size, side)
            q_chunks = _shell_slice_chunks(gq.prim_starts, gq.exponents.size, side)

            if aux_basis.spherical:
                c_p = cart_to_sph_matrix(lp)
                c_q = cart_to_sph_matrix(lq)
                # Both bra and ket only have exact-degree Hermite indices.
                p_exps = cart_exponents(lp)
                q_exps = cart_exponents(lq)
                tot_map = _tuv_index_map(l_tot)
                add_idx = np.empty((len(p_exps), len(q_exps)), dtype=np.intp)
                for ip, (tp, up, vp) in enumerate(p_exps):
                    for iq, (tq, uq, vq) in enumerate(q_exps):
                        add_idx[ip, iq] = tot_map[(tp + tq, up + uq, vp + vq)]
                assert gp.sph_scale_bra is not None and gq.sph_scale_ket is not None
            else:
                add_idx = _tuv_add_table(lp, lq, ket_exact_deg=False)
                assert gp.cart_h_bra is not None and gq.cart_h_ket is not None

            for p_sh0, p_sh1, pp0, pp1 in p_chunks:
                n_pp = pp1 - pp0
                n_psh = p_sh1 - p_sh0
                p_rel_starts = gp.prim_starts[p_sh0:p_sh1] - pp0
                p_ao_idx = _ao_indices_for_shell_chunk(gp.ao_starts[p_sh0:p_sh1], n_fp)
                exp_p = gp.exponents[pp0:pp1]
                cen_p = gp.centers[pp0:pp1]

                for q_sh0, q_sh1, qp0, qp1 in q_chunks:
                    if gi_idx == gj_idx and q_sh1 <= p_sh0:
                        continue
                    n_qp = qp1 - qp0
                    n_qsh = q_sh1 - q_sh0
                    q_rel_starts = gq.prim_starts[q_sh0:q_sh1] - qp0
                    q_ao_idx = _ao_indices_for_shell_chunk(gq.ao_starts[q_sh0:q_sh1], n_fq)
                    exp_q = gq.exponents[qp0:qp1]
                    cen_q = gq.centers[qp0:qp1]

                    alpha = exp_p[:, None]
                    beta = exp_q[None, :]
                    with np.errstate(**_IGNORE_FP):
                        p_sum = alpha + beta
                        rho = (alpha / p_sum) * beta
                        pref = _TWO_PI_5_2 / (alpha * beta * np.sqrt(p_sum))
                    if (
                        not np.all(np.isfinite(p_sum))
                        or not np.all(np.isfinite(rho))
                        or not np.all(np.isfinite(pref))
                    ):
                        msg = "two-center ERI exponent prefactor overflowed to non-finite values"
                        raise ValueError(msg)
                    disp = (cen_p[:, None, :] - cen_q[None, :, :]).reshape(n_pp * n_qp, 3)
                    r_tot = _coulomb_r_tensor(l_tot, rho.ravel(), disp).reshape(
                        n_tuv_tot, n_pp, n_qp
                    )

                    with np.errstate(**_IGNORE_FP):
                        if aux_basis.spherical:
                            assert gp.sph_scale_bra is not None and gq.sph_scale_ket is not None
                            scale = (
                                pref
                                * gp.sph_scale_bra[pp0:pp1, None]
                                * gq.sph_scale_ket[None, qp0:qp1]
                            )
                            r_tot *= scale[None, :, :]
                            r_g = r_tot[add_idx]  # (n_cp, n_cq, n_pp, n_qp)
                            if lp >= 2:
                                r_g = np.tensordot(c_p, r_g, axes=([1], [0]))
                            if lq >= 2:
                                r_g = np.tensordot(c_q, r_g, axes=([1], [1])).transpose(1, 0, 2, 3)
                            # r_g has shape (n_fp, n_fq, n_pp, n_qp)
                            j_blk = np.add.reduceat(r_g, p_rel_starts, axis=2)
                            j_blk = np.add.reduceat(j_blk, q_rel_starts, axis=3)
                        else:
                            assert gp.cart_h_bra is not None and gq.cart_h_ket is not None
                            r_tot *= pref[None, :, :]
                            r_g = r_tot[add_idx]  # (n_tuv_p, n_tuv_q, n_pp, n_qp)
                            hp = gp.cart_h_bra[pp0:pp1]  # (n_pp, n_fp, n_tuv_p)
                            hq = gq.cart_h_ket[qp0:qp1]  # (n_qp, n_fq, n_tuv_q)
                            tmp = np.einsum("pmk,klpq->mlpq", hp, r_g)
                            j_prim = np.einsum("qnl,mlpq->mnpq", hq, tmp)
                            j_blk = np.add.reduceat(j_prim, p_rel_starts, axis=2)
                            j_blk = np.add.reduceat(j_blk, q_rel_starts, axis=3)

                    # j_blk: (n_fp, n_fq, n_psh, n_qsh) -> (n_psh * n_fp, n_qsh * n_fq)
                    mat = j_blk.transpose(2, 0, 3, 1).reshape(n_psh * n_fp, n_qsh * n_fq)
                    out[np.ix_(p_ao_idx, q_ao_idx)] = mat
                    if gi_idx != gj_idx or p_sh0 != q_sh0:
                        out[np.ix_(q_ao_idx, p_ao_idx)] = mat.T

    res = np.ascontiguousarray(0.5 * out + 0.5 * out.T, dtype=np.float64)
    _check_finite_array(res, "eri_2c")
    return res


def compute_eri_3c_tensor(
    basis: BasisSet,
    aux_basis: BasisSet,
    *,
    pair_screen_tol: float = 1e-15,
) -> np.ndarray:
    """Compute the three-center ERI tensor ``(P | mu nu)`` of shape ``(n_aux, n_ao, n_ao)``."""

    if isinstance(pair_screen_tol, bool) or not isinstance(
        pair_screen_tol, (int, float, np.number)
    ):
        msg = f"pair_screen_tol must be a nonnegative finite real number, got {pair_screen_tol!r}"
        raise ValueError(msg)
    if isinstance(pair_screen_tol, (complex, np.complexfloating)):
        msg = "pair_screen_tol must be real-valued"
        raise ValueError(msg)
    screen_tol = float(pair_screen_tol)
    if not np.isfinite(screen_tol) or screen_tol < 0.0:
        msg = f"pair_screen_tol must be finite and nonnegative, got {screen_tol!r}"
        raise ValueError(msg)

    ao_subs = _expand_basis(basis)
    aux_subs = _expand_basis(aux_basis)
    n_ao = basis.n_ao
    n_aux = aux_basis.n_ao
    _admission.ensure_workspace(8 * n_aux * n_ao**2)
    out = np.zeros((n_aux, n_ao, n_ao), dtype=np.float64)

    ao_buckets = _group_shell_pairs_by_l(ao_subs)
    aux_groups = _group_aux_by_l(aux_subs, spherical=aux_basis.spherical)
    log_aux_scale = _aux_screening_log_scale(aux_subs) if screen_tol > 0.0 else 0.0

    for (l_a, l_b), pairs in ao_buckets.items():
        l_ab = l_a + l_b
        n_tuv_ab = _tuv_count(l_ab)
        n_fa = (2 * l_a + 1) if basis.spherical else n_cart(l_a)
        n_fb = (2 * l_b + 1) if basis.spherical else n_cart(l_b)
        n_ab = n_fa * n_fb

        kept_all, starts_all, p_all, p_pos_all, pa_all, pb_all, k_all, c_all = (
            _collect_ao_pair_batch(
                ao_subs,
                pairs,
                l_a,
                l_b,
                screen_tol=screen_tol,
                log_aux_scale=log_aux_scale,
            )
        )
        if not kept_all:
            continue

        n_pp_total = p_all.shape[0]
        # Bound per-chunk AO primitive pairs so e_cart and E_3d stay compact.
        n_ca = n_cart(l_a)
        n_cb = n_cart(l_b)
        max_pp_e = max(
            1,
            _ERI3C_SCRATCH_CAP_BYTES // max(1, 16 * (n_ca * n_cb + n_ab) * n_tuv_ab),
        )
        ao_chunks = _shell_slice_chunks(starts_all, n_pp_total, min(max_pp_e, 512))

        for sp0, sp1, pp0, pp1 in ao_chunks:
            n_pp = pp1 - pp0
            sp_starts = starts_all[sp0:sp1] - pp0
            chunk_kept = kept_all[sp0:sp1]
            p_c = p_all[pp0:pp1]
            p_pos_c = p_pos_all[pp0:pp1]
            pa_c = pa_all[pp0:pp1]
            pb_c = pb_all[pp0:pp1]
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                kc_ab = k_all[pp0:pp1] * c_all[pp0:pp1]

            # Build E_3d once for this AO shell-pair chunk and reuse across all aux l_P groups.
            e_3d = _build_pair_e3d(
                l_a,
                l_b,
                p_c,
                pa_c,
                pb_c,
                spherical_a=basis.spherical,
                spherical_b=basis.spherical,
            )

            for gq in aux_groups:
                lq = gq.ang
                n_fq = gq.n_func
                l_tot = l_ab + lq
                n_tuv_tot = _tuv_count(l_tot)

                # Bound aux primitive chunk so R, gathered r_g, and contraction scratch fit cap.
                r_g_per_q = (
                    16 * n_tuv_ab * n_cart(lq)
                    if aux_basis.spherical
                    else 8 * n_tuv_ab * _tuv_count(lq)
                )
                bytes_per_q = max(
                    1,
                    (24 * n_tuv_tot + r_g_per_q + 8 * (n_tuv_ab + n_ab) * n_fq) * n_pp,
                )
                max_q = max(1, _ERI3C_SCRATCH_CAP_BYTES // bytes_per_q)
                q_chunks = _shell_slice_chunks(gq.prim_starts, gq.exponents.size, max_q)

                if aux_basis.spherical:
                    add_idx = _tuv_add_table(l_ab, lq, ket_exact_deg=True)
                    c_q = cart_to_sph_matrix(lq)
                    n_cq = c_q.shape[1]
                    assert gq.sph_scale_ket is not None
                else:
                    add_idx = _tuv_add_table(l_ab, lq, ket_exact_deg=False)
                    assert gq.cart_h_ket is not None

                for q_sh0, q_sh1, qp0, qp1 in q_chunks:
                    n_qp = qp1 - qp0
                    n_qsh = q_sh1 - q_sh0
                    q_rel_starts = gq.prim_starts[q_sh0:q_sh1] - qp0
                    q_ao_idx = _ao_indices_for_shell_chunk(gq.ao_starts[q_sh0:q_sh1], n_fq)
                    exp_q = gq.exponents[qp0:qp1]
                    cen_q = gq.centers[qp0:qp1]

                    with np.errstate(**_IGNORE_FP):
                        pq_sum = p_c[:, None] + exp_q[None, :]
                        rho = (p_c[:, None] / pq_sum) * exp_q[None, :]
                        pref = (
                            (_TWO_PI_5_2 * kc_ab[:, None])
                            / (p_c[:, None] * exp_q[None, :] * np.sqrt(pq_sum))
                        )
                    if (
                        not np.all(np.isfinite(pq_sum))
                        or not np.all(np.isfinite(rho))
                        or not np.all(np.isfinite(pref))
                    ):
                        msg = "three-center ERI exponent prefactor overflowed to non-finite values"
                        raise ValueError(msg)
                    disp = (p_pos_c[:, None, :] - cen_q[None, :, :]).reshape(n_pp * n_qp, 3)
                    r_tot = _coulomb_r_tensor(l_tot, rho.ravel(), disp).reshape(
                        n_tuv_tot, n_pp, n_qp
                    )

                    with np.errstate(**_IGNORE_FP):
                        if aux_basis.spherical:
                            assert gq.sph_scale_ket is not None
                            r_tot *= (pref * gq.sph_scale_ket[None, qp0:qp1])[None, :, :]
                            # Gather (n_tuv_ab, n_cq, n_pp, n_qp) and contract ket solid harmonics.
                            r_g = r_tot[add_idx]
                            if lq >= 2:
                                # One BLAS DGEMM: c_q (n_fq, n_cq) @ (n_cq, n_tuv_ab * n_pp * n_qp)
                                r_g_2d = np.ascontiguousarray(r_g.transpose(1, 0, 2, 3)).reshape(
                                    n_cq, n_tuv_ab * n_pp * n_qp
                                )
                                r_sph = (c_q @ r_g_2d).reshape(n_fq, n_tuv_ab, n_pp, n_qp)
                                r_for_ab = np.ascontiguousarray(
                                    r_sph.transpose(2, 1, 0, 3)
                                ).reshape(n_pp, n_tuv_ab, n_fq * n_qp)
                            else:
                                r_for_ab = np.ascontiguousarray(
                                    r_g.transpose(2, 0, 1, 3)
                                ).reshape(n_pp, n_tuv_ab, n_fq * n_qp)
                        else:
                            assert gq.cart_h_ket is not None
                            r_tot *= pref[None, :, :]
                            r_g = r_tot[add_idx]  # (n_tuv_ab, n_tuv_q, n_pp, n_qp)
                            hq = gq.cart_h_ket[qp0:qp1]  # (n_qp, n_fq, n_tuv_q)
                            r_sph = np.einsum("qmk,tkpq->ptmq", hq, r_g)
                            r_for_ab = np.ascontiguousarray(r_sph).reshape(
                                n_pp, n_tuv_ab, n_fq * n_qp
                            )

                        # Batched BLAS contraction: e_3d (n_pp, n_ab, n_tuv_ab) @ r_for_ab
                        eri_pp = np.matmul(e_3d, r_for_ab).reshape(n_pp, n_fa, n_fb, n_fq, n_qp)
                        # Reduce over AO primitive pairs, then over aux primitives.
                        eri_sp = np.add.reduceat(eri_pp, sp_starts, axis=0)
                        if n_qsh < n_qp:
                            eri_sp = np.add.reduceat(eri_sp, q_rel_starts, axis=4)
                        # Rearrange to (n_sp, n_qsh * n_fq, n_fa, n_fb).
                        eri_chunk = np.ascontiguousarray(
                            eri_sp.transpose(0, 4, 3, 1, 2).reshape(
                                len(chunk_kept), n_qsh * n_fq, n_fa, n_fb
                            )
                        )

                    for s_i, (ia_sh, ib_sh) in enumerate(chunk_kept):
                        sa = ao_subs[ia_sh]
                        sb = ao_subs[ib_sh]
                        blk = eri_chunk[s_i]
                        if ia_sh == ib_sh:
                            blk = 0.5 * (blk + blk.transpose(0, 2, 1))
                            out[q_ao_idx, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] = blk
                        else:
                            out[q_ao_idx, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] = blk
                            out[
                                q_ao_idx,
                                sb.ao_start : sb.ao_stop,
                                sa.ao_start : sa.ao_stop,
                            ] = blk.transpose(0, 2, 1)

    _check_finite_array(out, "eri_3c")
    return out
