"""Vectorized float64 McMurchie-Davidson GTO integral kernels for arbitrary l."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from mlx_atomistic.qc._boys import boys_f
from mlx_atomistic.qc._spherical import (
    cart_exponents,
    cart_to_sph_matrix,
    common_fac_sp,
    n_cart,
)
from mlx_atomistic.qc.basis import BasisSet

_TWO_PI_5_2 = 2.0 * (math.pi**2.5)
_ERI3C_SCRATCH_CAP_BYTES = 64 << 20
_ERI2C_SCRATCH_CAP_BYTES = 32 << 20
_NUC_SCRATCH_CAP_BYTES = 32 << 20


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


def _expand_basis(basis: BasisSet) -> list[_ContractedSubShell]:
    """Split any general-contraction shells into single-contraction subshells."""

    subshells: list[_ContractedSubShell] = []
    offset = 0
    for sh in basis.shells:
        ang = sh.angular_momentum
        n_func = sh.n_functions_per_contraction
        sp_fac = common_fac_sp(ang)
        for col in range(sh.n_contractions):
            eff_c = np.ascontiguousarray(sh.coefficients[:, col] * sp_fac, dtype=np.float64)
            subshells.append(
                _ContractedSubShell(
                    ang=ang,
                    center=sh.center_bohr,
                    exponents=sh.exponents,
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
    return np.ascontiguousarray(e_cur.reshape(n_fa * n_fb, n_tuv, n_pairs).transpose(2, 0, 1))


def _coulomb_r_tensor(l_max: int, rho: np.ndarray, disp: np.ndarray) -> np.ndarray:
    """Compute 3D Coulomb auxiliary integrals ``R^0_{tuv}(rho, disp)``.

    Args:
        l_max: Maximum total Hermite degree ``t + u + v``.
        rho: Reduced exponents of shape ``(n,)``.
        disp: Displacement vectors ``P - C`` of shape ``(n, 3)``.

    Returns:
        Array of shape ``(n_tuv(l_max), n)`` in float64.
    """

    n = rho.shape[0]
    r2 = np.sum(disp * disp, axis=1)
    t_arg = np.maximum(0.0, rho * r2)
    f_vals = boys_f(l_max, t_arg)
    neg_two_rho = -2.0 * rho

    if l_max == 0:
        return f_vals.reshape(1, n)

    # Precompute (-2*rho)^k for k = 0..l_max.
    powers = np.empty((l_max + 1, n), dtype=np.float64)
    powers[0] = 1.0
    for k in range(1, l_max + 1):
        powers[k] = powers[k - 1] * neg_two_rho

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
    for idx_a, idx_b in pairs:
        sa = subs[idx_a]
        sb = subs[idx_b]
        alpha = sa.exponents[:, None]
        beta = sb.exponents[None, :]
        p = (alpha + beta).ravel()
        mu = (alpha * beta).ravel() / p
        ab = sa.center - sb.center
        r2 = float(np.dot(ab, ab))
        k_ab = np.exp(-mu * r2)
        c_ab = (sa.eff_coeffs[:, None] * sb.eff_coeffs[None, :]).ravel()

        if screen_tol > 0.0:
            r_scale = max(1.0, math.sqrt(r2)) ** l_sum if l_sum > 0 else 1.0
            env = (
                k_ab
                * np.maximum(1.0, np.abs(c_ab))
                * np.maximum(1.0, 2.0 * math.pi / p)
                * r_scale
            )
            mask = env >= screen_tol
            if not np.any(mask):
                continue
            p = p[mask]
            k_ab = k_ab[mask]
            c_ab = c_ab[mask]
            alpha_f = np.broadcast_to(alpha, (sa.exponents.size, sb.exponents.size)).ravel()[mask]
            beta_f = np.broadcast_to(beta, (sa.exponents.size, sb.exponents.size)).ravel()[mask]
        else:
            alpha_f = np.broadcast_to(alpha, (sa.exponents.size, sb.exponents.size)).ravel()
            beta_f = np.broadcast_to(beta, (sa.exponents.size, sb.exponents.size)).ravel()

        inv_p = 1.0 / p
        p_pos = (
            alpha_f[:, None] * sa.center[None, :] + beta_f[:, None] * sb.center[None, :]
        ) * inv_p[:, None]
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

    return np.ascontiguousarray(0.5 * out + 0.5 * out.T, dtype=np.float64)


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
            p = (alpha + beta).ravel()
            alpha_f = np.broadcast_to(alpha, (sa.exponents.size, sb.exponents.size)).ravel()
            beta_f = np.broadcast_to(beta, (sa.exponents.size, sb.exponents.size)).ravel()
            mu = (alpha_f * beta_f) / p
            ab = sa.center - sb.center
            r2 = float(np.dot(ab, ab))
            k_ab = np.exp(-mu * r2)
            c_ab = (sa.eff_coeffs[:, None] * sb.eff_coeffs[None, :]).ravel()
            inv_p = 1.0 / p
            p_pos = (
                alpha_f[:, None] * sa.center[None, :] + beta_f[:, None] * sb.center[None, :]
            ) * inv_p[:, None]
            kept_pairs.append((idx_a, idx_b))
            starts.append(cursor)
            cursor += p.shape[0]
            p_chunks.append(p)
            beta_chunks.append(beta_f)
            pa_chunks.append(p_pos - sa.center[None, :])
            pb_chunks.append(p_pos - sb.center[None, :])
            k_chunks.append(k_ab)
            c_chunks.append(c_ab)

        p = np.concatenate(p_chunks)
        beta_all = np.concatenate(beta_chunks)
        pa = np.concatenate(pa_chunks, axis=0)
        pb = np.concatenate(pb_chunks, axis=0)
        k_ab = np.concatenate(k_chunks)
        c_ab = np.concatenate(c_chunks)
        starts_arr = np.asarray(starts, dtype=np.intp)

        ex = _hermite_e_1d(l_a, l_b + 2, p, pa[:, 0], pb[:, 0])[:, :, 0, :]
        ey = _hermite_e_1d(l_a, l_b + 2, p, pa[:, 1], pb[:, 1])[:, :, 0, :]
        ez = _hermite_e_1d(l_a, l_b + 2, p, pa[:, 2], pb[:, 2])[:, :, 0, :]
        pref = c_ab * k_ab * np.power(math.pi / p, 1.5)
        two_beta_sq = 2.0 * beta_all * beta_all

        exps_a = cart_exponents(l_a)
        exps_b = cart_exponents(l_b)
        na_c, nb_c = len(exps_a), len(exps_b)
        t_prim = np.empty((p.shape[0], na_c, nb_c), dtype=np.float64)
        for ia, (ax, ay, az) in enumerate(exps_a):
            for ib, (bx, by, bz) in enumerate(exps_b):
                ix, iy, iz = ex[ax, bx], ey[ay, by], ez[az, bz]
                dx = beta_all * (2 * bx + 1) * ix - two_beta_sq * ex[ax, bx + 2]
                if bx >= 2:
                    dx = dx - (0.5 * bx * (bx - 1)) * ex[ax, bx - 2]
                dy = beta_all * (2 * by + 1) * iy - two_beta_sq * ey[ay, by + 2]
                if by >= 2:
                    dy = dy - (0.5 * by * (by - 1)) * ey[ay, by - 2]
                dz = beta_all * (2 * bz + 1) * iz - two_beta_sq * ez[az, bz + 2]
                if bz >= 2:
                    dz = dz - (0.5 * bz * (bz - 1)) * ez[az, bz - 2]
                t_prim[:, ia, ib] = pref * (dx * iy * iz + ix * dy * iz + ix * iy * dz)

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

    return np.ascontiguousarray(0.5 * out + 0.5 * out.T, dtype=np.float64)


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

        # Bound per-chunk memory across primitive pairs x nuclei.
        max_pp = max(
            1,
            _NUC_SCRATCH_CAP_BYTES // max(1, 24 * n_tuv * max(1, n_atoms)),
        )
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

    return np.ascontiguousarray(0.5 * out + 0.5 * out.T, dtype=np.float64)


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
            scale_bra = eff_c * np.power(2.0 * exps, -ang)
            sign_ket = -1.0 if (ang & 1) else 1.0
            scale_ket = scale_bra * sign_ket
            cart_h_bra = None
            cart_h_ket = None
        else:
            scale_bra = None
            scale_ket = None
            cart_h_bra = _build_single_center_cart_h(ang, exps, eff_c, apply_ket_sign=False)
            cart_h_ket = _build_single_center_cart_h(ang, exps, eff_c, apply_ket_sign=True)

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

            # Choose chunk sizes keeping R scratch <= _ERI2C_SCRATCH_CAP_BYTES.
            max_pairs = max(1, _ERI2C_SCRATCH_CAP_BYTES // max(1, 24 * n_tuv_tot))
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

                q_start_chunk = 0
                for q_chunk_i, (q_sh0, q_sh1, qp0, qp1) in enumerate(q_chunks):
                    if gi_idx == gj_idx and q_sh1 <= p_sh0:
                        continue
                    q_start_chunk = q_chunk_i
                    _ = q_start_chunk
                    n_qp = qp1 - qp0
                    n_qsh = q_sh1 - q_sh0
                    q_rel_starts = gq.prim_starts[q_sh0:q_sh1] - qp0
                    q_ao_idx = _ao_indices_for_shell_chunk(gq.ao_starts[q_sh0:q_sh1], n_fq)
                    exp_q = gq.exponents[qp0:qp1]
                    cen_q = gq.centers[qp0:qp1]

                    alpha = exp_p[:, None]
                    beta = exp_q[None, :]
                    p_sum = alpha + beta
                    rho = (alpha * beta) / p_sum
                    pref = _TWO_PI_5_2 / (alpha * beta * np.sqrt(p_sum))
                    disp = (cen_p[:, None, :] - cen_q[None, :, :]).reshape(n_pp * n_qp, 3)
                    r_tot = _coulomb_r_tensor(l_tot, rho.ravel(), disp).reshape(
                        n_tuv_tot, n_pp, n_qp
                    )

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

    return np.ascontiguousarray(0.5 * out + 0.5 * out.T, dtype=np.float64)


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
    out = np.zeros((n_aux, n_ao, n_ao), dtype=np.float64)

    ao_buckets = _group_shell_pairs_by_l(ao_subs)
    aux_groups = _group_aux_by_l(aux_subs, spherical=aux_basis.spherical)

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
            )
        )
        if not kept_all:
            continue

        n_pp_total = p_all.shape[0]
        # Bound per-chunk AO primitive pairs so E_3d stays compact.
        max_pp_e = max(1, _ERI3C_SCRATCH_CAP_BYTES // max(1, 16 * n_ab * n_tuv_ab))
        ao_chunks = _shell_slice_chunks(starts_all, n_pp_total, min(max_pp_e, 512))

        for sp0, sp1, pp0, pp1 in ao_chunks:
            n_pp = pp1 - pp0
            sp_starts = starts_all[sp0:sp1] - pp0
            chunk_kept = kept_all[sp0:sp1]
            p_c = p_all[pp0:pp1]
            p_pos_c = p_pos_all[pp0:pp1]
            pa_c = pa_all[pp0:pp1]
            pb_c = pb_all[pp0:pp1]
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

                # Bound aux primitive chunk so R scratch stays within _ERI3C_SCRATCH_CAP_BYTES.
                bytes_per_q = max(
                    1,
                    24 * n_tuv_tot * n_pp + 8 * n_ab * n_fq * n_pp,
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

                    pq_sum = p_c[:, None] + exp_q[None, :]
                    rho = (p_c[:, None] * exp_q[None, :]) / pq_sum
                    pref = (
                        (_TWO_PI_5_2 * kc_ab[:, None])
                        / (p_c[:, None] * exp_q[None, :] * np.sqrt(pq_sum))
                    )
                    disp = (p_pos_c[:, None, :] - cen_q[None, :, :]).reshape(n_pp * n_qp, 3)
                    r_tot = _coulomb_r_tensor(l_tot, rho.ravel(), disp).reshape(
                        n_tuv_tot, n_pp, n_qp
                    )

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
                            r_for_ab = np.ascontiguousarray(r_sph.transpose(2, 1, 0, 3)).reshape(
                                n_pp, n_tuv_ab, n_fq * n_qp
                            )
                        else:
                            r_for_ab = np.ascontiguousarray(r_g.transpose(2, 0, 1, 3)).reshape(
                                n_pp, n_tuv_ab, n_fq * n_qp
                            )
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
                        out[q_ao_idx, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] = blk
                        if ia_sh != ib_sh:
                            out[
                                q_ao_idx,
                                sb.ao_start : sb.ao_stop,
                                sa.ao_start : sa.ao_stop,
                            ] = blk.transpose(0, 2, 1)

    return out
