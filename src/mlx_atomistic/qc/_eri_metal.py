"""Metal GPU three-center RI integral engine and exact Schwarz screening."""

from __future__ import annotations

import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache, lru_cache
from typing import Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.qc._backend import bounded_qc_allocator, bounded_qc_cache
from mlx_atomistic.qc._boys import boys_f
from mlx_atomistic.qc._gto_kernels import (
    _IGNORE_FP,
    _TWO_PI_5_2,
    _ao_indices_for_shell_chunk,
    _aux_screening_log_scale,
    _build_pair_e3d,
    _check_finite_array,
    _collect_ao_pair_batch,
    _ContractedSubShell,
    _expand_basis,
    _gaussian_pair_decay,
    _group_aux_by_l,
    _group_shell_pairs_by_l,
    _r_recurrence_plan,
    _shell_slice_chunks,
    _tuv_add_table,
    _tuv_count,
    _tuv_index_map,
    _tuv_list,
    compute_eri_3c_tensor,
)
from mlx_atomistic.qc._spherical import cart_exponents, cart_to_sph_matrix, n_cart
from mlx_atomistic.qc.basis import BasisSet

MAX_METAL_L_TOT: int = 10

_SCHWARZ_SCRATCH_CAP_BYTES = 32 << 20
_DEFAULT_CHUNK_BYTES = 64 << 20
_METAL_CACHE_CAP_BYTES = 256 << 20
_FP32_SAFE_COEFF_MAX = 1.0e15
_FP32_SAFE_EXP_MIN = 1.0e-20
_FP32_SAFE_EXP_MAX = 1.0e15
_FP32_SAFE_COORD_MAX = 1.0e9
_SQRT_PI_HALF = 0.5 * math.sqrt(math.pi)
_BOYS_ASYMP_T_FLOOR = 110.0

_ERI3C_COMMON_HEADER = r"""
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

constant int ERI3C_MAX_BOYS_ORDER = 10;

inline float2 df_two_sum(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return float2(s, e);
}

inline float2 df_two_prod(float a, float b) {
    float p = a * b;
    float e = metal::precise::fma(a, b, -p);
    return float2(p, e);
}

inline float2 df_add(float2 a, float2 b) {
    float2 s = df_two_sum(a.x, b.x);
    float2 t = df_two_sum(a.y, b.y);
    s.y += t.x;
    s = df_two_sum(s.x, s.y);
    s.y += t.y;
    return df_two_sum(s.x, s.y);
}

inline float2 df_add_f(float2 a, float b) {
    float2 s = df_two_sum(a.x, b);
    s.y += a.y;
    return df_two_sum(s.x, s.y);
}

inline float2 df_sub(float2 a, float2 b) {
    return df_add(a, float2(-b.x, -b.y));
}

inline float2 df_mul(float2 a, float2 b) {
    float2 p = df_two_prod(a.x, b.x);
    p.y = metal::precise::fma(a.x, b.y, p.y);
    p.y = metal::precise::fma(a.y, b.x, p.y);
    return df_two_sum(p.x, p.y);
}

inline float2 df_div_f(float2 a, float b) {
    float q1 = a.x / b;
    float2 p1 = df_two_prod(q1, b);
    float2 r = df_sub(a, p1);
    float q2 = r.x / b;
    return df_two_sum(q1, q2);
}

inline float2 df_div(float2 a, float2 b) {
    float q1 = a.x / b.x;
    float2 r = df_sub(a, df_mul(b, float2(q1, 0.0f)));
    float q2 = r.x / b.x;
    r = df_sub(r, df_mul(b, float2(q2, 0.0f)));
    float q3 = r.x / b.x;
    float2 q = df_two_sum(q1, q2);
    return df_add(q, float2(q3, 0.0f));
}

template <typename FloatPtr>
inline float3 eri_load3(FloatPtr coords, int idx) {
    const size_t base = size_t(idx) * 3u;
    return float3(coords[base + 0u], coords[base + 1u], coords[base + 2u]);
}

inline void eri_boys_hat_df(int m_max, float t, float lam2, thread float* out_f) {
    if (t == 0.0f) {
        for (int m = 0; m <= m_max; ++m) {
            out_f[m] = 1.0f / float(2 * m + 1);
        }
        return;
    }

    if (t < 22.0f) {
        const float denom = float(2 * m_max + 1);
        const float two_t = 2.0f * t;
        const float2 two_t_df = float2(two_t, 0.0f);
        float2 term = float2(1.0f, 0.0f);
        float2 series = float2(1.0f, 0.0f);
        for (int k = 1; k < 96; ++k) {
            term = df_mul(term, two_t_df);
            term = df_div_f(term, denom + float(2 * k));
            series = df_add(series, term);
            if (term.x <= series.x * 1.0e-9f) {
                break;
            }
        }
        const float exp_neg = exp(-t);
        const float2 exp_df = float2(exp_neg, 0.0f);
        float2 f_loc[ERI3C_MAX_BOYS_ORDER + 1];
        f_loc[m_max] = df_div_f(df_mul(series, exp_df), denom);
        for (int m = m_max; m > 0; --m) {
            float2 num = df_add(df_mul(f_loc[m], two_t_df), exp_df);
            f_loc[m - 1] = df_div_f(num, float(2 * m - 1));
        }
        if (lam2 > 1.0f) {
            float2 pow_l = float2(1.0f, 0.0f);
            const float2 l2_df = float2(lam2, 0.0f);
            for (int m = 0; m <= m_max; ++m) {
                out_f[m] = df_mul(f_loc[m], pow_l).x;
                pow_l = df_mul(pow_l, l2_df);
            }
        } else {
            for (int m = 0; m <= m_max; ++m) {
                out_f[m] = f_loc[m].x;
            }
        }
        return;
    }

    // Asymptotic regime t >= 22.0 where erfc(sqrt(t)) < 3.4e-11 and lam2 == 2*t.
    const float rt0 = sqrt(t);
    const float2 sq = df_two_prod(rt0, rt0);
    const float2 rem = df_sub(float2(t, 0.0f), sq);
    const float2 rt = df_two_sum(rt0, rem.x / (2.0f * rt0));
    const float2 sp_half = float2(8.862269521e-01f, -2.662319964e-08f);
    float2 fhat = df_div(sp_half, rt);
    out_f[0] = fhat.x;
    const float log_2t = (t < 110.0f) ? log(lam2) : 0.0f;
    for (int m = 0; m < m_max; ++m) {
        fhat = df_mul(fhat, float2(float(2 * m + 1), 0.0f));
        if (t < 110.0f) {
            const float arg = float(m) * log_2t - t;
            if (arg > -88.0f) {
                const float corr = exp(arg);
                fhat = df_sub(fhat, float2(corr, 0.0f));
            }
        }
        out_f[m + 1] = fhat.x;
    }
}

template <typename PlanPtr>
inline void eri_hermite_r_hat(
    int l_tot,
    float wh_x,
    float wh_y,
    float wh_z,
    thread const float* f_hat,
    PlanPtr rec_plan,
    thread float* r_buf
) {
    r_buf[0] = f_hat[l_tot];
    for (int order = l_tot - 1; order >= 0; --order) {
        const int d = l_tot - order;
        const int n_steps = ((d + 1) * (d + 2) * (d + 3)) / 6 - 1;
        for (int step = n_steps - 1; step >= 0; --step) {
            const int off = 4 * step;
            const int axis = int(rec_plan[off + 0]);
            const int idx_m1 = int(rec_plan[off + 1]);
            const int mult = int(rec_plan[off + 2]);
            const int idx_m2 = int(rec_plan[off + 3]);
            const float w_axis = (axis == 0) ? wh_x : ((axis == 1) ? wh_y : wh_z);
            float val = -w_axis * r_buf[idx_m1];
            if (mult > 0) {
                val = metal::precise::fma(-float(mult), r_buf[idx_m2], val);
            }
            r_buf[step + 1] = val;
        }
        r_buf[0] = f_hat[order];
    }
}
"""

_ERI3C_REDUCE_HEADER = r"""
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

inline float2 df_two_sum(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return float2(s, e);
}

inline float2 df_add_f(float2 a, float b) {
    float2 s = df_two_sum(a.x, b);
    s.y += a.y;
    return df_two_sum(s.x, s.y);
}
"""

_ERI3C_REDUCE_SOURCE = r"""
    const uint n_sp = uint(dims[0]);
    const uint n_qsh = uint(dims[1]);
    const uint n_ab = uint(dims[2]);
    const uint n_fq = uint(dims[3]);
    const uint n_qp = uint(dims[4]);
    const size_t total = size_t(n_sp) * size_t(n_qsh) * size_t(n_fq) * size_t(n_ab);
    const size_t idx = size_t(thread_position_in_grid.x);
    if (idx >= total) {
        return;
    }

    size_t rem = idx;
    const uint ab = uint(rem % size_t(n_ab));
    rem /= size_t(n_ab);
    const uint fq = uint(rem % size_t(n_fq));
    rem /= size_t(n_fq);
    const uint qsh = uint(rem % size_t(n_qsh));
    const uint sp = uint(rem / size_t(n_qsh));

    const int pp0 = sp_starts[sp];
    const int pp1 = sp_starts[sp + 1u];
    const int qp0 = q_starts[qsh];
    const int qp1 = q_starts[qsh + 1u];
    const size_t fq_qp_stride = size_t(n_fq) * size_t(n_qp);
    const size_t fq_off = size_t(fq) * size_t(n_qp);

    float2 acc = float2(0.0f, 0.0f);
    for (int pp = pp0; pp < pp1; ++pp) {
        const size_t base =
            (size_t(pp) * size_t(n_ab) + size_t(ab)) * fq_qp_stride + fq_off;
        for (int qp = qp0; qp < qp1; ++qp) {
            acc = df_add_f(acc, eri_pp[base + size_t(qp)]);
        }
    }
    out[idx] = acc.x;
"""


def _validate_basis(value: object, name: str) -> BasisSet:
    if not isinstance(value, BasisSet):
        msg = f"{name} must be a BasisSet, got {type(value).__name__}"
        raise ValueError(msg)
    return value


def _validate_nonneg_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        msg = f"{name} must be a finite nonnegative real number, got {value!r}"
        raise ValueError(msg)
    if isinstance(value, (complex, np.complexfloating)):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        msg = f"{name} must be finite and nonnegative, got {value!r}"
        raise ValueError(msg)
    return out


def _validate_chunk_bytes(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"chunk_bytes must be a positive integer, got {value!r}"
        raise ValueError(msg)
    out = int(value)
    if out < 1:
        msg = f"chunk_bytes must be at least 1, got {out}"
        raise ValueError(msg)
    return out


def _validate_precision(value: object) -> Literal["fp32", "fp64"]:
    if value not in ("fp32", "fp64"):
        msg = f"precision must be 'fp32' or 'fp64', got {value!r}"
        raise ValueError(msg)
    return value


@lru_cache(maxsize=32)
def _tuv_degrees(l_max: int) -> np.ndarray:
    degs = np.array([t + u + v for t, u, v in _tuv_list(l_max)], dtype=np.int32)
    degs.setflags(write=False)
    return degs


def _boys_hat_f64(l_tot: int, t_arg: np.ndarray, lam2: np.ndarray) -> np.ndarray:
    """Evaluate scaled Boys values ``lam2^m * F_m(T)`` without overflow or underflow."""

    n = t_arg.shape[0]
    out = np.empty((l_tot + 1, n), dtype=np.float64)
    if n == 0:
        return out

    t_asymp = max(_BOYS_ASYMP_T_FLOOR, 4.0 * float(l_tot) + 50.0)
    mask_asym = t_arg >= t_asymp
    mask_std = ~mask_asym

    if np.any(mask_std):
        ts = t_arg[mask_std]
        l2s = lam2[mask_std]
        f_std = boys_f(l_tot, ts)
        pows = np.empty((l_tot + 1, ts.shape[0]), dtype=np.float64)
        pows[0] = 1.0
        for m in range(1, l_tot + 1):
            pows[m] = pows[m - 1] * l2s
        out[:, mask_std] = f_std * pows

    if np.any(mask_asym):
        ts = t_arg[mask_asym]
        fhat = _SQRT_PI_HALF / np.sqrt(ts)
        out[0, mask_asym] = fhat
        for m in range(l_tot):
            fhat = float(2 * m + 1) * fhat
            out[m + 1, mask_asym] = fhat

    return out


def _scaled_coulomb_r_hat_f64(
    l_tot: int,
    rho: np.ndarray,
    disp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute dimensionless scaled Hermite integrals ``R_hat^0_{tuv}`` in float64.

    Satisfies ``R^0_{tuv}(rho, disp) = (sqrt(2 * rho) / lam)^(t + u + v) * R_hat^0_{tuv}``
    where ``lam = max(1, sqrt(2 * rho) * |disp|)``.

    Args:
        l_tot: Maximum total Hermite degree ``t + u + v``.
        rho: Positive reduced exponents of shape ``(n,)``.
        disp: Displacement vectors of shape ``(n, 3)``.

    Returns:
        Tuple ``(r_hat, lam)`` where ``r_hat`` has shape ``(n_tuv(l_tot), n)``
        and ``lam`` has shape ``(n,)``.
    """

    n = rho.shape[0]
    with np.errstate(**_IGNORE_FP):
        r2 = np.sum(disp * disp, axis=1)
        t_arg = np.where(r2 == 0.0, 0.0, np.maximum(0.0, rho * r2))
        s = np.sqrt(2.0 * rho)
        w2 = 2.0 * t_arg
        lam2 = np.maximum(1.0, w2)
        lam = np.sqrt(lam2)
        w_hat = (s / lam)[:, None] * disp
        f_hat = _boys_hat_f64(l_tot, t_arg, lam2)

        n_tuv = _tuv_count(l_tot)
        r_buf = np.zeros((n_tuv, n), dtype=np.float64)
        r_buf[0] = f_hat[l_tot]
        if l_tot > 0:
            axes = (w_hat[:, 0], w_hat[:, 1], w_hat[:, 2])
            for order in range(l_tot - 1, -1, -1):
                deg_max = l_tot - order
                for dst_idx, axis, idx_m1, mult, idx_m2 in reversed(_r_recurrence_plan(deg_max)):
                    val = -axes[axis] * r_buf[idx_m1]
                    if mult > 0:
                        val = val - float(mult) * r_buf[idx_m2]
                    r_buf[dst_idx] = val
                r_buf[0] = f_hat[order]

    if not np.all(np.isfinite(r_buf)) or not np.all(np.isfinite(lam)):
        msg = "scaled Coulomb Hermite recurrence produced non-finite values"
        raise ValueError(msg)
    return r_buf, lam


@lru_cache(maxsize=32)
def _zero_disp_r_hat(l_tot: int) -> np.ndarray:
    """Return ``R_hat^0_{tuv}`` evaluated at zero displacement."""

    r_hat, _ = _scaled_coulomb_r_hat_f64(
        l_tot,
        np.array([0.5], dtype=np.float64),
        np.zeros((1, 3), dtype=np.float64),
    )
    out = np.ascontiguousarray(r_hat[:, 0], dtype=np.float64)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=16)
def _uncontracted_schwarz_kernel(l_ab: int) -> np.ndarray:
    """Return constant ``(n_tuv, n_tuv)`` metric for ``n_i == 1`` diagonal 4c ERIs."""

    l_tot = 2 * l_ab
    r_z = _zero_disp_r_hat(l_tot)
    add_idx = _tuv_add_table(l_ab, l_ab, ket_exact_deg=False)
    degs = _tuv_degrees(l_ab)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    b_i = np.power(inv_sqrt2, degs)
    b_j = np.power(-inv_sqrt2, degs)
    mat = np.ascontiguousarray(r_z[add_idx] * b_i[:, None] * b_j[None, :], dtype=np.float64)
    mat.setflags(write=False)
    return mat


def _compute_aux_subshell_schwarz_bounds(
    aux_subs: list[_ContractedSubShell],
    *,
    spherical: bool,
) -> np.ndarray:
    """Compute exact ``Q_P = sqrt(max_{p in P} (p | p))`` per auxiliary subshell."""

    groups = _group_aux_by_l(aux_subs, spherical=spherical)
    sub_idx_map = {id(sh): idx for idx, sh in enumerate(aux_subs)}
    q_sub = np.zeros(len(aux_subs), dtype=np.float64)

    for gq in groups:
        lq = gq.ang
        l_tot = 2 * lq
        r_z = _zero_disp_r_hat(l_tot)
        sign_ket = -1.0 if (lq & 1) else 1.0

        if spherical:
            c_q = cart_to_sph_matrix(lq)
            q_exps = cart_exponents(lq)
            tot_map = _tuv_index_map(l_tot)
            add_idx = np.empty((len(q_exps), len(q_exps)), dtype=np.intp)
            for ip, (tp, up, vp) in enumerate(q_exps):
                for iq, (tq, uq, vq) in enumerate(q_exps):
                    add_idx[ip, iq] = tot_map[(tp + tq, up + uq, vp + vq)]
            r_mat_base = r_z[add_idx]
            with np.errstate(**_IGNORE_FP):
                q_eff = (
                    gq.eff_coeffs
                    * np.power(2.0 * gq.exponents, -0.5 * lq)
                    / (gq.exponents * np.sqrt(gq.exponents))
                )
            for s_i, sh in enumerate(gq.subshells):
                p0 = int(gq.prim_starts[s_i])
                p1 = (
                    int(gq.prim_starts[s_i + 1])
                    if s_i + 1 < len(gq.subshells)
                    else gq.exponents.size
                )
                exps = gq.exponents[p0:p1]
                qe = q_eff[p0:p1]
                with np.errstate(**_IGNORE_FP):
                    a = exps[:, None]
                    b = exps[None, :]
                    ab = a + b
                    rho = (a / ab) * b
                    ratio_pow = np.power(rho / ab, 0.5 * lq) if lq > 0 else 1.0
                    sc = (
                        _TWO_PI_5_2
                        * sign_ket
                        * np.sqrt(rho)
                        * qe[:, None]
                        * qe[None, :]
                        * ratio_pow
                    )
                    w_sum = float(np.sum(sc))
                mat = r_mat_base * w_sum
                diag = np.einsum("mc,cd,md->m", c_q, mat, c_q) if lq >= 2 else np.diag(mat)
                q_sub[sub_idx_map[id(sh)]] = math.sqrt(max(0.0, float(np.max(diag))))
        else:
            assert gq.cart_h_bra is not None and gq.cart_h_ket is not None
            add_idx = _tuv_add_table(lq, lq, ket_exact_deg=False)
            degs_q = _tuv_degrees(lq)
            r_mat_base = r_z[add_idx]
            with np.errstate(**_IGNORE_FP):
                scale_q = (
                    np.power(2.0 * gq.exponents[:, None], 0.5 * degs_q[None, :])
                    / (gq.exponents * np.sqrt(gq.exponents))[:, None]
                )
                hp_all = gq.cart_h_bra * scale_q[:, None, :]
                hq_all = gq.cart_h_ket * scale_q[:, None, :]
            for s_i, sh in enumerate(gq.subshells):
                p0 = int(gq.prim_starts[s_i])
                p1 = (
                    int(gq.prim_starts[s_i + 1])
                    if s_i + 1 < len(gq.subshells)
                    else gq.exponents.size
                )
                exps = gq.exponents[p0:p1]
                hp = hp_all[p0:p1]
                hq = hq_all[p0:p1]
                with np.errstate(**_IGNORE_FP):
                    a = exps[:, None]
                    b = exps[None, :]
                    ab = a + b
                    rho = (a / ab) * b
                    pref = _TWO_PI_5_2 * np.sqrt(rho)
                    b_p = np.power(np.sqrt(b / ab)[:, :, None], degs_q[None, None, :])
                    b_q = np.power(np.sqrt(a / ab)[:, :, None], degs_q[None, None, :])
                    hp_b = hp[:, None, :, :] * b_p[:, :, None, :]
                    hq_b = hq[None, :, :, :] * b_q[:, :, None, :]
                    tmp = np.einsum("ijmk,kl->ijml", hp_b, r_mat_base)
                    diag = np.einsum("ijml,ijml,ij->m", tmp, hq_b, pref)
                q_sub[sub_idx_map[id(sh)]] = math.sqrt(max(0.0, float(np.max(diag))))

    _check_finite_array(q_sub, "aux_schwarz_bounds")
    return q_sub


def _compute_subshell_schwarz_bounds(
    ao_subs: list[_ContractedSubShell],
    *,
    spherical: bool,
) -> np.ndarray:
    """Compute exact ``Q_ab = sqrt(max_{mu in a, nu in b} (mu nu | mu nu))`` per subshell pair."""

    n_sub = len(ao_subs)
    q_mat = np.zeros((n_sub, n_sub), dtype=np.float64)
    buckets = _group_shell_pairs_by_l(ao_subs)

    for (l_a, l_b), pairs in buckets.items():
        l_ab = l_a + l_b
        l_tot = 2 * l_ab
        degs = _tuv_degrees(l_ab)
        n_tuv_ab = _tuv_count(l_ab)
        n_tuv_tot = _tuv_count(l_tot)
        add_idx = _tuv_add_table(l_ab, l_ab, ket_exact_deg=False)

        # Group active shell pairs by primitive-pair count for vectorized batching.
        by_n_prim: dict[int, list[tuple[int, int]]] = {}
        for ia, ib in pairs:
            sa, sb = ao_subs[ia], ao_subs[ib]
            n_i = sa.exponents.size * sb.exponents.size
            by_n_prim.setdefault(n_i, []).append((ia, ib))

        for n_i, grp_pairs in by_n_prim.items():
            if n_i == 1:
                m0 = _uncontracted_schwarz_kernel(l_ab)
                max_sp = max(
                    1,
                    _SCHWARZ_SCRATCH_CAP_BYTES
                    // max(1, 32 * n_cart(l_a) * n_cart(l_b) * n_tuv_ab),
                )
                for s0 in range(0, len(grp_pairs), max_sp):
                    batch = grp_pairs[s0 : s0 + max_sp]
                    n_b = len(batch)
                    alpha_v = np.empty(n_b, dtype=np.float64)
                    beta_v = np.empty(n_b, dtype=np.float64)
                    c_v = np.empty(n_b, dtype=np.float64)
                    cen_a = np.empty((n_b, 3), dtype=np.float64)
                    cen_b = np.empty((n_b, 3), dtype=np.float64)
                    for idx, (ia, ib) in enumerate(batch):
                        sa, sb = ao_subs[ia], ao_subs[ib]
                        alpha_v[idx] = sa.exponents[0]
                        beta_v[idx] = sb.exponents[0]
                        c_v[idx] = sa.eff_coeffs[0] * sb.eff_coeffs[0]
                        cen_a[idx] = sa.center
                        cen_b[idx] = sb.center
                    with np.errstate(**_IGNORE_FP):
                        p = alpha_v + beta_v
                        ab_vec = cen_a - cen_b
                        r2 = np.sum(ab_vec * ab_vec, axis=1)
                        mu = (alpha_v / p) * beta_v
                        k_ab = np.exp(-mu * r2)
                        kc = k_ab * c_v
                    nz = np.abs(kc) > 0.0
                    if not np.any(nz):
                        continue
                    idx_nz = np.flatnonzero(nz)
                    p_nz = p[nz]
                    alpha_nz = alpha_v[nz]
                    beta_nz = beta_v[nz]
                    kc_nz = kc[nz]
                    with np.errstate(**_IGNORE_FP):
                        p_pos = (
                            (alpha_nz / p_nz)[:, None] * cen_a[nz]
                            + (beta_nz / p_nz)[:, None] * cen_b[nz]
                        )
                        pa = p_pos - cen_a[nz]
                        pb = p_pos - cen_b[nz]
                    e_3d = _build_pair_e3d(
                        l_a,
                        l_b,
                        p_nz,
                        pa,
                        pb,
                        spherical_a=spherical,
                        spherical_b=spherical,
                    )
                    with np.errstate(**_IGNORE_FP):
                        scale = (
                            (kc_nz / (p_nz * np.sqrt(p_nz)))[:, None]
                            * np.power(2.0 * p_nz[:, None], 0.5 * degs[None, :])
                        )
                        e_eff = e_3d * scale[:, None, :]
                        tmp = np.matmul(e_eff, m0)
                        diag = np.sum(tmp * e_eff, axis=2)
                        pref = _TWO_PI_5_2 * np.sqrt(0.5 * p_nz)
                        vals = np.sqrt(np.maximum(0.0, pref * np.max(diag, axis=1)))
                    for k_i, b_idx in enumerate(idx_nz):
                        ia, ib = batch[int(b_idx)]
                        val = float(vals[k_i])
                        q_mat[ia, ib] = val
                        q_mat[ib, ia] = val
                continue

            # Contracted shell pairs (n_i > 1): batch R_hat and contractions per chunk.
            n_ab = ((2 * l_a + 1) if spherical else n_cart(l_a)) * (
                (2 * l_b + 1) if spherical else n_cart(l_b)
            )
            bytes_per_sp = max(
                1,
                (24 * n_tuv_tot + 16 * n_ab * n_tuv_ab + 16 * n_tuv_ab * n_tuv_ab)
                * n_i
                * n_i,
            )
            max_sp = max(1, _SCHWARZ_SCRATCH_CAP_BYTES // bytes_per_sp)

            for s0 in range(0, len(grp_pairs), max_sp):
                batch = grp_pairs[s0 : s0 + max_sp]
                active_pairs: list[tuple[int, int]] = []
                p_list: list[np.ndarray] = []
                p_pos_list: list[np.ndarray] = []
                pa_list: list[np.ndarray] = []
                pb_list: list[np.ndarray] = []
                kc_list: list[np.ndarray] = []

                for ia, ib in batch:
                    sa, sb = ao_subs[ia], ao_subs[ib]
                    alpha = sa.exponents[:, None]
                    beta = sb.exponents[None, :]
                    with np.errstate(**_IGNORE_FP):
                        p = (alpha + beta).ravel()
                    alpha_f = np.broadcast_to(
                        alpha, (sa.exponents.size, sb.exponents.size)
                    ).ravel()
                    beta_f = np.broadcast_to(
                        beta, (sa.exponents.size, sb.exponents.size)
                    ).ravel()
                    ab_vec = sa.center - sb.center
                    r_norm = math.hypot(float(ab_vec[0]), float(ab_vec[1]), float(ab_vec[2]))
                    _, k_ab = _gaussian_pair_decay(alpha_f, beta_f, p, r_norm)
                    with np.errstate(**_IGNORE_FP):
                        c_ab = (sa.eff_coeffs[:, None] * sb.eff_coeffs[None, :]).ravel()
                        kc = k_ab * c_ab
                    if not np.any(kc != 0.0):
                        continue
                    with np.errstate(**_IGNORE_FP):
                        p_pos = (
                            (alpha_f / p)[:, None] * sa.center[None, :]
                            + (beta_f / p)[:, None] * sb.center[None, :]
                        )
                    active_pairs.append((ia, ib))
                    p_list.append(p)
                    p_pos_list.append(p_pos)
                    pa_list.append(p_pos - sa.center[None, :])
                    pb_list.append(p_pos - sb.center[None, :])
                    kc_list.append(kc)

                if not active_pairs:
                    continue

                n_b = len(active_pairs)
                p_flat = np.concatenate(p_list)
                p_pos_flat = np.concatenate(p_pos_list, axis=0)
                pa_flat = np.concatenate(pa_list, axis=0)
                pb_flat = np.concatenate(pb_list, axis=0)
                kc_flat = np.concatenate(kc_list)

                e_3d = _build_pair_e3d(
                    l_a,
                    l_b,
                    p_flat,
                    pa_flat,
                    pb_flat,
                    spherical_a=spherical,
                    spherical_b=spherical,
                )
                with np.errstate(**_IGNORE_FP):
                    scale = (
                        (kc_flat / (p_flat * np.sqrt(p_flat)))[:, None]
                        * np.power(2.0 * p_flat[:, None], 0.5 * degs[None, :])
                    )
                    e_eff = (e_3d * scale[:, None, :]).reshape(n_b, n_i, n_ab, n_tuv_ab)
                    p_b = p_flat.reshape(n_b, n_i)
                    p_pos_b = p_pos_flat.reshape(n_b, n_i, 3)

                    p_sum = p_b[:, :, None] + p_b[:, None, :]
                    rho = (p_b[:, :, None] / p_sum) * p_b[:, None, :]
                    disp = (p_pos_b[:, :, None, :] - p_pos_b[:, None, :, :]).reshape(
                        n_b * n_i * n_i, 3
                    )

                r_hat, lam = _scaled_coulomb_r_hat_f64(l_tot, rho.ravel(), disp)
                r_hat = r_hat.reshape(n_tuv_tot, n_b, n_i, n_i)
                lam = lam.reshape(n_b, n_i, n_i)

                with np.errstate(**_IGNORE_FP):
                    pref = _TWO_PI_5_2 * np.sqrt(rho)
                    b_i = np.sqrt(p_b[:, None, :] / p_sum) / lam
                    b_j = -np.sqrt(p_b[:, :, None] / p_sum) / lam
                    bi_p = np.power(b_i[:, :, :, None], degs[None, None, None, :])
                    bj_p = np.power(b_j[:, :, :, None], degs[None, None, None, :])
                    eb_i = e_eff[:, :, None, :, :] * bi_p[:, :, :, None, :]
                    eb_j = e_eff[:, None, :, :, :] * bj_p[:, :, :, None, :]
                    r_g = r_hat[add_idx] * pref[None, None, :, :, :]
                    tmp = np.einsum("bijmt,tqbij->bijmq", eb_i, r_g)
                    diag = np.einsum("bijmq,bijmq->bm", tmp, eb_j)
                    vals = np.sqrt(np.maximum(0.0, np.max(diag, axis=1)))

                for b_idx, (ia, ib) in enumerate(active_pairs):
                    val = float(vals[b_idx])
                    q_mat[ia, ib] = val
                    q_mat[ib, ia] = val

    _check_finite_array(q_mat, "schwarz_shell_pair_bounds")
    return q_mat


def compute_aux_schwarz_bounds(aux_basis: BasisSet) -> np.ndarray:
    """Compute exact Cauchy-Schwarz bounds ``Q_P = sqrt(max_{p in P} (p | p))`` per shell.

    Each entry equals the square root of the maximum diagonal element of the
    two-center Coulomb metric ``(P | P)`` within that auxiliary shell.

    Args:
        aux_basis: Auxiliary `BasisSet` instance.

    Returns:
        Contiguous nonnegative float64 array of shape ``(aux_basis.n_shells,)``.

    Raises:
        ValueError: If ``aux_basis`` is not a `BasisSet` or produces non-finite
            intermediate values.
    """

    basis = _validate_basis(aux_basis, "aux_basis")
    aux_subs = _expand_basis(basis)
    q_sub = _compute_aux_subshell_schwarz_bounds(aux_subs, spherical=basis.spherical)
    if len(aux_subs) == basis.n_shells:
        return np.ascontiguousarray(q_sub, dtype=np.float64)

    out = np.zeros(basis.n_shells, dtype=np.float64)
    cursor = 0
    for sh_idx, sh in enumerate(basis.shells):
        n_c = sh.n_contractions
        out[sh_idx] = float(np.max(q_sub[cursor : cursor + n_c]))
        cursor += n_c
    return out


def compute_schwarz_shell_pair_bounds(basis: BasisSet) -> np.ndarray:
    """Compute exact Cauchy-Schwarz shell-pair bounds ``Q_ab`` in float64.

    Each entry ``Q[a, b]`` equals ``sqrt(max_{mu in a, nu in b} (mu nu | mu nu))``
    computed from exact four-center diagonal integrals so that
    ``|(mu nu | P)| <= Q[a, b] * Q_P[P]`` holds for every function triple.

    Args:
        basis: Orbital `BasisSet` instance.

    Returns:
        Contiguous symmetric nonnegative float64 matrix of shape
        ``(basis.n_shells, basis.n_shells)``.

    Raises:
        ValueError: If ``basis`` is not a `BasisSet` or produces non-finite
            intermediate values.
    """

    orb_basis = _validate_basis(basis, "basis")
    ao_subs = _expand_basis(orb_basis)
    q_sub = _compute_subshell_schwarz_bounds(ao_subs, spherical=orb_basis.spherical)
    if len(ao_subs) == orb_basis.n_shells:
        return np.ascontiguousarray(q_sub, dtype=np.float64)

    n_sh = orb_basis.n_shells
    out = np.zeros((n_sh, n_sh), dtype=np.float64)
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for sh in orb_basis.shells:
        ranges.append((cursor, cursor + sh.n_contractions))
        cursor += sh.n_contractions
    for i, (i0, i1) in enumerate(ranges):
        for j in range(i, n_sh):
            j0, j1 = ranges[j]
            val = float(np.max(q_sub[i0:i1, j0:j1]))
            out[i, j] = val
            out[j, i] = val
    return out


def _build_rec_plan_metal_table(l_tot: int) -> str:
    """Emit a file-scope Metal ``constant short`` table encoding ``_r_recurrence_plan``."""

    if l_tot <= 0:
        return ""
    plan = _r_recurrence_plan(l_tot)
    flat_vals: list[int] = []
    for _, axis, idx_m1, mult, idx_m2 in plan:
        flat_vals.extend((axis, idx_m1, mult, idx_m2))
    rows: list[str] = []
    for i in range(0, len(flat_vals), 16):
        chunk = ", ".join(str(v) for v in flat_vals[i : i + 16])
        rows.append(f"    {chunk}")
    body = ",\n".join(rows)
    return (
        f"\nconstant short k_rec_plan_l{l_tot}[{len(flat_vals)}] = {{\n"
        f"{body}\n"
        "};\n"
    )


def _build_sph_kernel_sources(l_tot: int) -> tuple[str, str]:
    """Return ``(header, source)`` for the spherical-aux Metal ERI-3C kernel."""

    n_tuv_tot = _tuv_count(l_tot)
    header = _ERI3C_COMMON_HEADER + _build_rec_plan_metal_table(l_tot)

    if l_tot > 0:
        recurrence_block = f"""
    const float s = sqrt(2.0f * rho);
    const float3 w = s * disp;
    const float wh_x = w.x * inv_lam;
    const float wh_y = w.y * inv_lam;
    const float wh_z = w.z * inv_lam;
    eri_hermite_r_hat({l_tot}, wh_x, wh_y, wh_z, f_hat, k_rec_plan_l{l_tot}, r_buf);
"""
    else:
        recurrence_block = """
    r_buf[0] = f_hat[0];
"""

    source = f"""
    const uint n_pp = uint(dims[0]);
    const uint n_qp = uint(dims[1]);
    const uint total = n_pp * n_qp;
    const uint idx = thread_position_in_grid.x;
    if (idx >= total) {{
        return;
    }}
    const uint pp = idx / n_qp;
    const uint qp = idx - pp * n_qp;

    const int l_ab = dims[2];
    const int l_q = dims[3];
    const int n_tuv_ab = dims[4];
    const int n_fq = dims[5];
    const int n_cq = ((l_q + 1) * (l_q + 2)) / 2;

    const float p_val = p_arr[pp];
    const float aq = exp_q[qp];
    const float pq_sum = p_val + aq;
    const float rho = (p_val / pq_sum) * aq;

    const float3 p_xyz = eri_load3(p_pos, int(pp));
    const float3 q_xyz = eri_load3(cen_q, int(qp));
    const float3 disp = p_xyz - q_xyz;
    const float r2 = dot(disp, disp);
    const float t_arg = (r2 == 0.0f) ? 0.0f : max(0.0f, rho * r2);
    const float w2 = 2.0f * t_arg;
    const float lam2 = (w2 > 1.0f) ? w2 : 1.0f;
    const float lam = (w2 > 1.0f) ? sqrt(w2) : 1.0f;
    const float inv_lam = 1.0f / lam;

    float f_hat[{l_tot + 1}];
    eri_boys_hat_df({l_tot}, t_arg, lam2, f_hat);

    float r_buf[{n_tuv_tot}];
{recurrence_block}
    const float pref_k = sqrt(rho);
    const float b_ab = sqrt(aq / pq_sum) * inv_lam;
    const float b_q = sqrt(p_val / pq_sum) * inv_lam;

    float b_q_lq = 1.0f;
    for (int k = 0; k < l_q; ++k) {{
        b_q_lq *= b_q;
    }}
    const float q_fac = (pref_k * q_scale_eff[qp]) * b_q_lq;

    float b_ab_pow[{l_tot + 1}];
    b_ab_pow[0] = 1.0f;
    for (int d = 1; d <= l_ab; ++d) {{
        b_ab_pow[d] = b_ab_pow[d - 1] * b_ab;
    }}

    const size_t pp_base = size_t(pp) * size_t(n_tuv_ab);
    const size_t fq_qp_stride = size_t(n_fq) * size_t(n_qp);
    for (int t = 0; t < n_tuv_ab; ++t) {{
        const float ab_scale = b_ab_pow[degs_ab[t]];
        const int add_row = t * n_cq;
        const size_t out_t_base = (pp_base + size_t(t)) * fq_qp_stride + size_t(qp);
        if (l_q <= 1) {{
            for (int m = 0; m < n_fq; ++m) {{
                const int r_idx = add_idx[add_row + m];
                out[out_t_base + size_t(m) * size_t(n_qp)] = (r_buf[r_idx] * q_fac) * ab_scale;
            }}
        }} else {{
            for (int m = 0; m < n_fq; ++m) {{
                const int cq_row = m * n_cq;
                float acc = 0.0f;
                for (int c = 0; c < n_cq; ++c) {{
                    const float coeff = c_q[cq_row + c];
                    if (coeff != 0.0f) {{
                        acc = metal::precise::fma(coeff, r_buf[add_idx[add_row + c]], acc);
                    }}
                }}
                out[out_t_base + size_t(m) * size_t(n_qp)] = (acc * q_fac) * ab_scale;
            }}
        }}
    }}
"""
    return header, source


def _build_cart_kernel_sources(l_tot: int) -> tuple[str, str]:
    """Return ``(header, source)`` for the Cartesian-aux Metal ERI-3C kernel."""

    n_tuv_tot = _tuv_count(l_tot)
    header = _ERI3C_COMMON_HEADER + _build_rec_plan_metal_table(l_tot)

    if l_tot > 0:
        recurrence_block = f"""
    const float s = sqrt(2.0f * rho);
    const float3 w = s * disp;
    const float wh_x = w.x * inv_lam;
    const float wh_y = w.y * inv_lam;
    const float wh_z = w.z * inv_lam;
    eri_hermite_r_hat({l_tot}, wh_x, wh_y, wh_z, f_hat, k_rec_plan_l{l_tot}, r_buf);
"""
    else:
        recurrence_block = """
    r_buf[0] = f_hat[0];
"""

    source = f"""
    const uint n_pp = uint(dims[0]);
    const uint n_qp = uint(dims[1]);
    const uint total = n_pp * n_qp;
    const uint idx = thread_position_in_grid.x;
    if (idx >= total) {{
        return;
    }}
    const uint pp = idx / n_qp;
    const uint qp = idx - pp * n_qp;

    const int l_ab = dims[2];
    const int l_q = dims[3];
    const int n_tuv_ab = dims[4];
    const int n_fq = dims[5];
    const int n_tuv_q = dims[6];

    const float p_val = p_arr[pp];
    const float aq = exp_q[qp];
    const float pq_sum = p_val + aq;
    const float rho = (p_val / pq_sum) * aq;

    const float3 p_xyz = eri_load3(p_pos, int(pp));
    const float3 q_xyz = eri_load3(cen_q, int(qp));
    const float3 disp = p_xyz - q_xyz;
    const float r2 = dot(disp, disp);
    const float t_arg = (r2 == 0.0f) ? 0.0f : max(0.0f, rho * r2);
    const float w2 = 2.0f * t_arg;
    const float lam2 = (w2 > 1.0f) ? w2 : 1.0f;
    const float lam = (w2 > 1.0f) ? sqrt(w2) : 1.0f;
    const float inv_lam = 1.0f / lam;

    float f_hat[{l_tot + 1}];
    eri_boys_hat_df({l_tot}, t_arg, lam2, f_hat);

    float r_buf[{n_tuv_tot}];
{recurrence_block}
    const float pref_k = sqrt(rho);
    const float b_ab = sqrt(aq / pq_sum) * inv_lam;
    const float b_q = sqrt(p_val / pq_sum) * inv_lam;

    float b_q_pow[{l_tot + 1}];
    b_q_pow[0] = pref_k;
    for (int d = 1; d <= l_q; ++d) {{
        b_q_pow[d] = b_q_pow[d - 1] * b_q;
    }}

    float b_ab_pow[{l_tot + 1}];
    b_ab_pow[0] = 1.0f;
    for (int d = 1; d <= l_ab; ++d) {{
        b_ab_pow[d] = b_ab_pow[d - 1] * b_ab;
    }}

    const size_t pp_base = size_t(pp) * size_t(n_tuv_ab);
    const size_t fq_qp_stride = size_t(n_fq) * size_t(n_qp);
    const size_t hq_q_base = size_t(qp) * size_t(n_fq) * size_t(n_tuv_q);
    for (int t = 0; t < n_tuv_ab; ++t) {{
        const float ab_scale = b_ab_pow[degs_ab[t]];
        const int add_row = t * n_tuv_q;
        const size_t out_t_base = (pp_base + size_t(t)) * fq_qp_stride + size_t(qp);
        for (int m = 0; m < n_fq; ++m) {{
            const size_t hq_row = hq_q_base + size_t(m) * size_t(n_tuv_q);
            float acc = 0.0f;
            for (int k = 0; k < n_tuv_q; ++k) {{
                const float h_val = cart_h_eff[hq_row + size_t(k)];
                if (h_val != 0.0f) {{
                    const float rq = r_buf[add_idx[add_row + k]] * b_q_pow[degs_q[k]];
                    acc = metal::precise::fma(h_val, rq, acc);
                }}
            }}
            out[out_t_base + size_t(m) * size_t(n_qp)] = acc * ab_scale;
        }}
    }}
"""
    return header, source


def _build_reduce_kernel_sources() -> tuple[str, str]:
    """Return ``(header, source)`` for the double-float segmented reduction kernel."""

    return _ERI3C_REDUCE_HEADER, _ERI3C_REDUCE_SOURCE


@cache
def _eri3c_r_sph_kernel(l_tot: int):
    header, source = _build_sph_kernel_sources(l_tot)
    return mx.fast.metal_kernel(
        name=f"qc_eri3c_r_sph_l{l_tot}",
        input_names=[
            "p_arr",
            "p_pos",
            "exp_q",
            "cen_q",
            "q_scale_eff",
            "add_idx",
            "degs_ab",
            "c_q",
            "dims",
        ],
        output_names=["out"],
        header=header,
        source=source,
    )


@cache
def _eri3c_r_cart_kernel(l_tot: int):
    header, source = _build_cart_kernel_sources(l_tot)
    return mx.fast.metal_kernel(
        name=f"qc_eri3c_r_cart_l{l_tot}",
        input_names=[
            "p_arr",
            "p_pos",
            "exp_q",
            "cen_q",
            "cart_h_eff",
            "add_idx",
            "degs_ab",
            "degs_q",
            "dims",
        ],
        output_names=["out"],
        header=header,
        source=source,
    )


@cache
def _eri3c_reduce_kernel():
    header, source = _build_reduce_kernel_sources()
    return mx.fast.metal_kernel(
        name="qc_eri3c_reduce_df",
        input_names=["eri_pp", "sp_starts", "q_starts", "dims"],
        output_names=["out"],
        header=header,
        source=source,
    )


@contextmanager
def _bounded_eri_metal_allocator(chunk_bytes: int) -> Iterator[None]:
    """Bound Metal allocator memory and cache across multi-shape ERI buckets."""

    with bounded_qc_allocator():
        if not mx.metal.is_available():
            yield
            return
        try:
            mx.get_active_memory()
        except RuntimeError:
            yield
            return
        target_cache = min(_METAL_CACHE_CAP_BYTES, max(64 << 20, 4 * chunk_bytes))
        with bounded_qc_cache(target_cache):
            yield


def _eval_eri3c_bucket_cpu_f64(
    *,
    e_3d_eff: np.ndarray,
    p_c: np.ndarray,
    p_pos_c: np.ndarray,
    sp_starts: np.ndarray,
    n_sp: int,
    n_fa: int,
    n_fb: int,
    l_ab: int,
    lq: int,
    n_fq: int,
    spherical_aux: bool,
    exp_q: np.ndarray,
    cen_q: np.ndarray,
    q_starts: np.ndarray,
    n_qsh: int,
    q_scale_eff: np.ndarray | None,
    cart_h_eff: np.ndarray | None,
    chunk_bytes: int,
) -> np.ndarray:
    """Evaluate one ``(ao_chunk, aux_group)`` ERI-3C block in overflow-free float64 on CPU."""

    n_pp = p_c.shape[0]
    n_qp_total = exp_q.shape[0]
    n_tuv_ab = _tuv_count(l_ab)
    l_tot = l_ab + lq
    n_tuv_tot = _tuv_count(l_tot)
    degs_ab = _tuv_degrees(l_ab)
    n_ab = n_fa * n_fb

    out_blk = np.empty((n_sp, n_qsh * n_fq, n_fa, n_fb), dtype=np.float64)
    r_g_per_q = (
        16 * n_tuv_ab * n_cart(lq) if spherical_aux else 8 * n_tuv_ab * _tuv_count(lq)
    )
    bytes_per_q = max(
        1,
        (24 * n_tuv_tot + r_g_per_q + 8 * (n_tuv_ab + n_ab) * n_fq) * n_pp,
    )
    max_q = max(1, chunk_bytes // bytes_per_q)
    q_chunks = _shell_slice_chunks(q_starts, n_qp_total, max_q)

    if spherical_aux:
        add_idx = _tuv_add_table(l_ab, lq, ket_exact_deg=True)
        c_q = cart_to_sph_matrix(lq)
        n_cq = c_q.shape[1]
        assert q_scale_eff is not None
    else:
        add_idx = _tuv_add_table(l_ab, lq, ket_exact_deg=False)
        degs_q = _tuv_degrees(lq)
        assert cart_h_eff is not None

    for q_sh0, q_sh1, qp0, qp1 in q_chunks:
        n_qp = qp1 - qp0
        n_qsh_c = q_sh1 - q_sh0
        q_rel_starts = q_starts[q_sh0:q_sh1] - qp0
        exp_qc = exp_q[qp0:qp1]
        cen_qc = cen_q[qp0:qp1]

        with np.errstate(**_IGNORE_FP):
            pq_sum = p_c[:, None] + exp_qc[None, :]
            rho = (p_c[:, None] / pq_sum) * exp_qc[None, :]
            pref_k = np.sqrt(rho)
            disp = (p_pos_c[:, None, :] - cen_qc[None, :, :]).reshape(n_pp * n_qp, 3)

        r_hat, lam = _scaled_coulomb_r_hat_f64(l_tot, rho.ravel(), disp)
        r_hat = r_hat.reshape(n_tuv_tot, n_pp, n_qp)
        lam = lam.reshape(n_pp, n_qp)

        with np.errstate(**_IGNORE_FP):
            b_ab = np.sqrt(exp_qc[None, :] / pq_sum) / lam
            b_q = np.sqrt(p_c[:, None] / pq_sum) / lam
            b_ab_pows = np.empty((l_ab + 1, n_pp, n_qp), dtype=np.float64)
            b_ab_pows[0] = 1.0
            for d in range(1, l_ab + 1):
                b_ab_pows[d] = b_ab_pows[d - 1] * b_ab

            if spherical_aux:
                assert q_scale_eff is not None
                b_q_lq = np.power(b_q, lq) if lq > 0 else np.ones((n_pp, n_qp), dtype=np.float64)
                q_fac = (pref_k * q_scale_eff[None, qp0:qp1]) * b_q_lq
                r_g = (r_hat[add_idx] * q_fac[None, None, :, :]) * b_ab_pows[degs_ab, None, :, :]
                if lq >= 2:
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
                assert cart_h_eff is not None
                b_q_pows = np.empty((lq + 1, n_pp, n_qp), dtype=np.float64)
                b_q_pows[0] = pref_k
                for d in range(1, lq + 1):
                    b_q_pows[d] = b_q_pows[d - 1] * b_q
                r_g = (
                    r_hat[add_idx] * b_q_pows[None, degs_q, :, :]
                ) * b_ab_pows[degs_ab, None, :, :]
                hq = cart_h_eff[qp0:qp1]
                r_sph = np.einsum("qmk,tkpq->ptmq", hq, r_g)
                r_for_ab = np.ascontiguousarray(r_sph).reshape(n_pp, n_tuv_ab, n_fq * n_qp)

            eri_pp = np.matmul(e_3d_eff, r_for_ab).reshape(n_pp, n_fa, n_fb, n_fq, n_qp)
            eri_sp = np.add.reduceat(eri_pp, sp_starts, axis=0)
            if n_qsh_c < n_qp:
                eri_sp = np.add.reduceat(eri_sp, q_rel_starts, axis=4)
            eri_chunk = np.ascontiguousarray(
                eri_sp.transpose(0, 4, 3, 1, 2).reshape(n_sp, n_qsh_c * n_fq, n_fa, n_fb)
            )

        out_blk[:, q_sh0 * n_fq : q_sh1 * n_fq, :, :] = eri_chunk

    return out_blk


def _fp32_safe_array(arr: np.ndarray, *, max_limit: float = _FP32_SAFE_COEFF_MAX) -> bool:
    if arr.size == 0:
        return True
    max_abs = float(np.max(np.abs(arr)))
    return math.isfinite(max_abs) and max_abs <= max_limit


def _fp32_safe_exponents(arr: np.ndarray) -> bool:
    if arr.size == 0:
        return True
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    return (
        math.isfinite(min_val)
        and math.isfinite(max_val)
        and min_val >= _FP32_SAFE_EXP_MIN
        and max_val <= _FP32_SAFE_EXP_MAX
    )


def _build_aux_func_schwarz_bounds(
    aux_subs: list[_ContractedSubShell],
    q_aux_sub: np.ndarray,
    n_aux: int,
) -> np.ndarray:
    """Expand per-subshell auxiliary Schwarz bounds to a per-function array."""

    q_aux_func = np.empty(n_aux, dtype=np.float64)
    for iq, sq in enumerate(aux_subs):
        q_aux_func[sq.ao_start : sq.ao_stop] = q_aux_sub[iq]
    return q_aux_func


def apply_eri_3c_schwarz_mask(
    tensor: np.ndarray,
    basis: BasisSet,
    aux_basis: BasisSet,
    *,
    schwarz_tol: float,
    in_place: bool = False,
) -> np.ndarray:
    """Apply the canonical subshell-triple Schwarz mask ``Q_ab * Q_P >= schwarz_tol``.

    Zeros entries of a three-center tensor ``(n_aux, n_ao, n_ao)`` whose exact
    Cauchy-Schwarz product ``Q_ab * Q_P`` falls strictly below ``schwarz_tol``.
    Matches the exact subshell-triple screening rule enforced by
    `compute_eri_3c_metal`, independent of Metal chunking.

    Args:
        tensor: Three-center float64 array of shape ``(n_aux, n_ao, n_ao)``.
        basis: Orbital `BasisSet` instance.
        aux_basis: Auxiliary `BasisSet` instance.
        schwarz_tol: Nonnegative finite Cauchy-Schwarz screening threshold.
        in_place: When ``True``, modifies ``tensor`` in place when masking is
            needed. Defaults to ``False``.

    Returns:
        Float64 array of shape ``(n_aux, n_ao, n_ao)`` with screened
        subshell-triple blocks set to zero.

    Raises:
        ValueError: If ``basis``, ``aux_basis``, ``schwarz_tol``, or
            ``tensor.shape`` is invalid.
    """

    orb_basis = _validate_basis(basis, "basis")
    aux = _validate_basis(aux_basis, "aux_basis")
    s_tol = _validate_nonneg_real(schwarz_tol, "schwarz_tol")
    expected_shape = (aux.n_ao, orb_basis.n_ao, orb_basis.n_ao)
    if tensor.shape != expected_shape:
        msg = f"tensor must have shape {expected_shape}, got {tensor.shape}"
        raise ValueError(msg)
    if s_tol == 0.0:
        return tensor if in_place else np.array(tensor, dtype=np.float64, copy=True)

    ao_subs = _expand_basis(orb_basis)
    aux_subs = _expand_basis(aux)
    q_pair_sub = _compute_subshell_schwarz_bounds(ao_subs, spherical=orb_basis.spherical)
    q_aux_sub = _compute_aux_subshell_schwarz_bounds(aux_subs, spherical=aux.spherical)
    if (
        q_pair_sub.size > 0
        and q_aux_sub.size > 0
        and float(np.min(q_pair_sub)) * float(np.min(q_aux_sub)) >= s_tol
    ):
        return tensor if in_place else np.array(tensor, dtype=np.float64, copy=True)

    out = tensor if in_place else np.array(tensor, dtype=np.float64, copy=True)
    max_q_aux = float(np.max(q_aux_sub)) if q_aux_sub.size > 0 else 0.0
    if max_q_aux == 0.0:
        out.fill(0.0)
        return out

    min_q_aux = float(np.min(q_aux_sub))
    q_aux_func = _build_aux_func_schwarz_bounds(aux_subs, q_aux_sub, aux.n_ao)
    n_ao_sub = len(ao_subs)
    for ia in range(n_ao_sub):
        sa = ao_subs[ia]
        for ib in range(ia, n_ao_sub):
            q_ab = float(q_pair_sub[ia, ib])
            if q_ab * min_q_aux >= s_tol:
                continue
            sb = ao_subs[ib]
            if q_ab * max_q_aux < s_tol:
                out[:, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] = 0.0
                if ia != ib:
                    out[:, sb.ao_start : sb.ao_stop, sa.ao_start : sa.ao_stop] = 0.0
                continue
            drop_aux = (q_ab * q_aux_func) < s_tol
            if np.any(drop_aux):
                out[drop_aux, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] = 0.0
                if ia != ib:
                    out[drop_aux, sb.ao_start : sb.ao_stop, sa.ao_start : sa.ao_stop] = 0.0
    return out


def _scatter_eri_chunk(
    out: np.ndarray,
    eri_chunk: np.ndarray,
    chunk_kept: list[tuple[int, int]],
    ao_subs: list[_ContractedSubShell],
    q_ao_idx: np.ndarray,
    *,
    q_pair_sub: np.ndarray | None = None,
    q_aux_func: np.ndarray | None = None,
    schwarz_tol: float = 0.0,
) -> None:
    """Scatter a shell-pair ERI-3C chunk symmetrically into ``out``."""

    use_schwarz = q_pair_sub is not None and q_aux_func is not None and schwarz_tol > 0.0
    q_aux_slice = q_aux_func[q_ao_idx] if use_schwarz and q_aux_func is not None else None

    for s_i, (ia_sh, ib_sh) in enumerate(chunk_kept):
        sa = ao_subs[ia_sh]
        sb = ao_subs[ib_sh]
        blk = eri_chunk[s_i]
        q_idx_cur = q_ao_idx
        if use_schwarz and q_pair_sub is not None and q_aux_slice is not None:
            keep_q = (float(q_pair_sub[ia_sh, ib_sh]) * q_aux_slice) >= schwarz_tol
            if not np.any(keep_q):
                continue
            if not np.all(keep_q):
                q_idx_cur = q_ao_idx[keep_q]
                blk = blk[keep_q]
        if ia_sh == ib_sh:
            blk = 0.5 * (blk + blk.transpose(0, 2, 1))
            out[q_idx_cur, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] = blk
        else:
            out[q_idx_cur, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] = blk
            out[q_idx_cur, sb.ao_start : sb.ao_stop, sa.ao_start : sa.ao_stop] = blk.transpose(
                0, 2, 1
            )


def can_use_metal_eri_3c(
    basis: BasisSet,
    aux_basis: BasisSet,
    *,
    require_default_gpu: bool = True,
) -> bool:
    """Return whether Metal GPU three-center ERI evaluation can run for this basis pair.

    Returns ``True`` when Metal is available, the active MLX default device is
    a GPU when ``require_default_gpu`` is ``True``, and at least one
    orbital-pair plus auxiliary angular-momentum bucket satisfies
    ``l_a + l_b + l_q <= MAX_METAL_L_TOT``.

    Args:
        basis: Orbital `BasisSet` instance.
        aux_basis: Auxiliary `BasisSet` instance.
        require_default_gpu: When ``True`` (default), requires the active MLX
            default device to be a GPU and ``MLX_ATOMISTIC_DEVICE`` not set to
            ``"cpu"``. Pass ``False`` for explicit ``mx.stream(mx.gpu)`` calls.

    Returns:
        ``True`` if Metal GPU ERI-3C execution is available and eligible,
        otherwise ``False``.

    Raises:
        ValueError: If ``basis`` or ``aux_basis`` is not a `BasisSet`.
    """

    orb_basis = _validate_basis(basis, "basis")
    aux = _validate_basis(aux_basis, "aux_basis")
    if not mx.metal.is_available():
        return False
    if require_default_gpu:
        if os.environ.get("MLX_ATOMISTIC_DEVICE", "").strip().lower() == "cpu":
            return False
        if "gpu" not in str(mx.default_device()).lower():
            return False
    min_l_orb = min(sh.angular_momentum for sh in orb_basis.shells)
    min_l_aux = min(sh.angular_momentum for sh in aux.shells)
    return 2 * min_l_orb + min_l_aux <= MAX_METAL_L_TOT


@cache
def _eri3c_gpu_uses_block_matmul() -> bool:
    """Probe directly on ``mx.gpu`` whether ``mx.matmul`` applies TF32 rounding."""

    with mx.stream(mx.gpu):
        x = mx.full((64, 128), 1.0 + 2.0**-12, dtype=mx.float32)
        weight = mx.ones((128, 128), dtype=mx.float32)
        expected = 128.03125
        probe = mx.matmul(x, mx.swapaxes(weight, 0, 1))[0, 0]
        mx.eval(probe)
        if probe.item() == expected:
            return False
        probe_blk = mx.block_masked_mm(
            x,
            mx.swapaxes(weight, 0, 1),
            block_size=32,
            mask_out=mx.ones((1, 1), dtype=mx.bool_),
        )[0, 0]
        mx.eval(probe_blk)
        if probe_blk.item() != expected:
            msg = (
                "MLX did not preserve FP32 matrix products on Metal GPU. "
                "Restart with MLX_ENABLE_TF32=0."
            )
            raise RuntimeError(msg)
        return True


def _eri3c_gpu_matmul_fp32(a: mx.array, b: mx.array) -> mx.array:
    """Multiply FP32 arrays on ``mx.gpu`` without TF32 rounding."""

    if _eri3c_gpu_uses_block_matmul():
        return mx.block_masked_mm(
            a,
            b,
            block_size=32,
            mask_out=mx.ones((1, 1), dtype=mx.bool_),
        )
    return mx.matmul(a, b)


@dataclass(frozen=True)
class Eri3cExecutionInfo:
    """Actual execution telemetry returned by `compute_eri_3c_metal_with_info`.

    Attributes:
        used_fp32: ``True`` if at least one Metal GPU FP32 three-center ERI
            kernel actually executed, ``False`` if every bucket fell back to
            CPU float64 or was screened out.
        schwarz_applied: ``True`` if Cauchy-Schwarz shell-triple screening was
            applied during integral evaluation.
        schwarz_tol: Effective Cauchy-Schwarz threshold applied (``0.0`` when
            ``schwarz_applied`` is ``False``).
    """

    used_fp32: bool
    schwarz_applied: bool
    schwarz_tol: float


def compute_eri_3c_metal_with_info(
    basis: BasisSet,
    aux_basis: BasisSet,
    *,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float = 1e-12,
    precision: Literal["fp32", "fp64"] = "fp32",
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
    require_default_gpu: bool = True,
) -> tuple[np.ndarray, Eri3cExecutionInfo]:
    """Compute three-center ERIs along with actual FP32 and Schwarz execution info.

    Args:
        basis: Orbital `BasisSet` instance.
        aux_basis: Auxiliary `BasisSet` instance.
        pair_screen_tol: Primitive-pair overlap screening threshold. Defaults
            to ``1e-15``. Set to ``0.0`` to disable primitive screening.
        schwarz_tol: Exact Cauchy-Schwarz screening threshold applied to
            ``Q_ab * Q_P``. Defaults to ``1e-12``. Set to ``0.0`` to disable
            Schwarz screening.
        precision: Target precision mode, ``"fp32"`` for Metal GPU or
            ``"fp64"`` for exact CPU delegation. Defaults to ``"fp32"``.
        chunk_bytes: Maximum transient Metal buffer budget per chunk in bytes.
            Defaults to 64 MiB.
        require_default_gpu: When ``True`` (default), delegates to CPU unless
            the active MLX default device is a GPU. Pass ``False`` when
            explicitly requesting Metal execution on ``mx.stream(mx.gpu)``.

    Returns:
        Tuple ``(eri_3c, info)`` where ``eri_3c`` is a contiguous float64 array
        of shape ``(aux_basis.n_ao, basis.n_ao, basis.n_ao)`` and ``info`` is
        an `Eri3cExecutionInfo` describing actual execution precision and
        Schwarz screening state.

    Raises:
        ValueError: If any argument is invalid or if integral evaluation
            produces non-finite values.
    """

    orb_basis = _validate_basis(basis, "basis")
    aux = _validate_basis(aux_basis, "aux_basis")
    pair_tol = _validate_nonneg_real(pair_screen_tol, "pair_screen_tol")
    s_tol = _validate_nonneg_real(schwarz_tol, "schwarz_tol")
    prec = _validate_precision(precision)
    chunk_cap = _validate_chunk_bytes(chunk_bytes)

    if prec == "fp64" or not can_use_metal_eri_3c(
        orb_basis,
        aux,
        require_default_gpu=require_default_gpu,
    ):
        return (
            compute_eri_3c_tensor(orb_basis, aux, pair_screen_tol=pair_tol),
            Eri3cExecutionInfo(used_fp32=False, schwarz_applied=False, schwarz_tol=0.0),
        )

    schwarz_applied = s_tol > 0.0
    eff_schwarz_tol = s_tol if schwarz_applied else 0.0
    used_fp32 = False

    ao_subs = _expand_basis(orb_basis)
    aux_subs = _expand_basis(aux)
    n_ao = orb_basis.n_ao
    n_aux = aux.n_ao
    _admission.ensure_workspace(8 * n_aux * n_ao**2)
    out = np.zeros((n_aux, n_ao, n_ao), dtype=np.float64)

    # Shift all nuclear centers to a shared centroid in float64 before FP32 upload
    # so distant molecular coordinates never lose mantissa precision in P - C.
    all_centers = np.array(
        [sh.center for sh in ao_subs] + [sh.center for sh in aux_subs],
        dtype=np.float64,
    )
    origin = np.mean(all_centers, axis=0)

    q_pair_sub: np.ndarray | None = None
    q_aux_sub: np.ndarray | None = None
    q_aux_func: np.ndarray | None = None
    max_q_aux = math.inf
    if s_tol > 0.0:
        q_pair_sub = _compute_subshell_schwarz_bounds(ao_subs, spherical=orb_basis.spherical)
        q_aux_sub = _compute_aux_subshell_schwarz_bounds(aux_subs, spherical=aux.spherical)
        max_q_aux = float(np.max(q_aux_sub))
        if max_q_aux == 0.0:
            return out, Eri3cExecutionInfo(
                used_fp32=False,
                schwarz_applied=schwarz_applied,
                schwarz_tol=eff_schwarz_tol,
            )
        q_aux_func = _build_aux_func_schwarz_bounds(aux_subs, q_aux_sub, n_aux)

    ao_buckets = _group_shell_pairs_by_l(ao_subs)
    aux_groups = _group_aux_by_l(aux_subs, spherical=aux.spherical)
    aux_sub_idx_map = {id(sh): idx for idx, sh in enumerate(aux_subs)}
    log_aux_scale = _aux_screening_log_scale(aux_subs) if pair_tol > 0.0 else 0.0

    # Precompute overflow-free scaled auxiliary weights once per l_q group.
    aux_prepared: list[
        tuple[
            object,
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
            np.ndarray | None,
            np.ndarray,
        ]
    ] = []
    for gq in aux_groups:
        lq = gq.ang
        cen_shifted = np.ascontiguousarray(gq.centers - origin[None, :], dtype=np.float64)
        sub_indices = np.array(
            [aux_sub_idx_map[id(sh)] for sh in gq.subshells],
            dtype=np.intp,
        )
        if aux.spherical:
            sign_ket = -1.0 if (lq & 1) else 1.0
            with np.errstate(**_IGNORE_FP):
                q_scale_eff = np.ascontiguousarray(
                    _TWO_PI_5_2
                    * sign_ket
                    * gq.eff_coeffs
                    * np.power(2.0 * gq.exponents, -0.5 * lq)
                    / (gq.exponents * np.sqrt(gq.exponents)),
                    dtype=np.float64,
                )
            _check_finite_array(q_scale_eff, "aux_q_scale_eff")
            cart_h_eff = None
        else:
            assert gq.cart_h_ket is not None
            degs_q = _tuv_degrees(lq)
            with np.errstate(**_IGNORE_FP):
                q_fac = (
                    _TWO_PI_5_2
                    * np.power(2.0 * gq.exponents[:, None], 0.5 * degs_q[None, :])
                    / (gq.exponents * np.sqrt(gq.exponents))[:, None]
                )
                cart_h_eff = np.ascontiguousarray(
                    gq.cart_h_ket * q_fac[:, None, :],
                    dtype=np.float64,
                )
            _check_finite_array(cart_h_eff, "aux_cart_h_eff")
            q_scale_eff = None
        aux_prepared.append((gq, cen_shifted, sub_indices, q_scale_eff, cart_h_eff, gq.prim_starts))

    with _bounded_eri_metal_allocator(chunk_cap), mx.stream(mx.gpu):
        for (l_a, l_b), pairs in ao_buckets.items():
            if q_pair_sub is not None:
                active_pairs = [
                    (ia, ib) for ia, ib in pairs if q_pair_sub[ia, ib] * max_q_aux >= s_tol
                ]
                if not active_pairs:
                    continue
                # Sort descending by Q_ab so weak chunks screen more auxiliary shells.
                active_pairs.sort(
                    key=lambda pair: float(q_pair_sub[pair[0], pair[1]]),
                    reverse=True,
                )
            else:
                active_pairs = pairs

            l_ab = l_a + l_b
            n_tuv_ab = _tuv_count(l_ab)
            degs_ab = _tuv_degrees(l_ab)
            n_fa = (2 * l_a + 1) if orb_basis.spherical else n_cart(l_a)
            n_fb = (2 * l_b + 1) if orb_basis.spherical else n_cart(l_b)
            n_ab = n_fa * n_fb

            kept_all, starts_all, p_all, p_pos_all, pa_all, pb_all, k_all, c_all = (
                _collect_ao_pair_batch(
                    ao_subs,
                    active_pairs,
                    l_a,
                    l_b,
                    screen_tol=pair_tol,
                    log_aux_scale=log_aux_scale,
                )
            )
            if not kept_all:
                continue

            n_pp_total = p_all.shape[0]
            n_ca = n_cart(l_a)
            n_cb = n_cart(l_b)
            max_pp_e = max(
                1,
                chunk_cap // max(1, 16 * (n_ca * n_cb + n_ab) * n_tuv_ab),
            )
            ao_chunks = _shell_slice_chunks(starts_all, n_pp_total, min(max_pp_e, 512))

            degs_ab_gpu: mx.array | None = None

            for sp0, sp1, pp0, pp1 in ao_chunks:
                n_pp = pp1 - pp0
                chunk_kept = kept_all[sp0:sp1]
                n_sp = len(chunk_kept)
                sp_starts = starts_all[sp0:sp1] - pp0
                sp_bounds = np.empty(n_sp + 1, dtype=np.int32)
                sp_bounds[:n_sp] = sp_starts
                sp_bounds[n_sp] = n_pp

                p_c = p_all[pp0:pp1]
                p_pos_c = np.ascontiguousarray(
                    p_pos_all[pp0:pp1] - origin[None, :],
                    dtype=np.float64,
                )
                pa_c = pa_all[pp0:pp1]
                pb_c = pb_all[pp0:pp1]
                with np.errstate(**_IGNORE_FP):
                    kc_ab = k_all[pp0:pp1] * c_all[pp0:pp1]

                e_3d = _build_pair_e3d(
                    l_a,
                    l_b,
                    p_c,
                    pa_c,
                    pb_c,
                    spherical_a=orb_basis.spherical,
                    spherical_b=orb_basis.spherical,
                )
                with np.errstate(**_IGNORE_FP):
                    scale_ab = (
                        (kc_ab / (p_c * np.sqrt(p_c)))[:, None]
                        * np.power(2.0 * p_c[:, None], 0.5 * degs_ab[None, :])
                    )
                    e_3d_eff = np.ascontiguousarray(e_3d * scale_ab[:, None, :], dtype=np.float64)
                _check_finite_array(e_3d_eff, "eri3c_e3d_eff")

                ao_fp32_ok = (
                    _fp32_safe_array(e_3d_eff, max_limit=_FP32_SAFE_COEFF_MAX)
                    and _fp32_safe_exponents(p_c)
                    and _fp32_safe_array(p_pos_c, max_limit=_FP32_SAFE_COORD_MAX)
                )

                max_q_chunk = (
                    max(float(q_pair_sub[ia, ib]) for ia, ib in chunk_kept)
                    if q_pair_sub is not None
                    else math.inf
                )

                p_gpu: mx.array | None = None
                p_pos_gpu: mx.array | None = None
                e_3d_gpu: mx.array | None = None
                sp_bounds_gpu: mx.array | None = None

                for gq_obj, cen_shifted, sub_indices, q_scale_full, cart_h_full, _ in aux_prepared:
                    gq = gq_obj
                    lq = gq.ang
                    n_fq = gq.n_func
                    l_tot = l_ab + lq

                    # Filter auxiliary shells against this chunk's maximum Q_ab bound.
                    if q_aux_sub is not None:
                        keep_mask = (max_q_chunk * q_aux_sub[sub_indices]) >= s_tol
                        if not np.any(keep_mask):
                            continue
                        all_kept = bool(np.all(keep_mask))
                    else:
                        keep_mask = None
                        all_kept = True

                    if all_kept:
                        exp_q_act = gq.exponents
                        cen_q_act = cen_shifted
                        q_starts_act = gq.prim_starts
                        q_ao_starts_act = gq.ao_starts
                        q_scale_act = q_scale_full
                        cart_h_act = cart_h_full
                    else:
                        assert keep_mask is not None
                        kept_q_idx = np.flatnonzero(keep_mask)
                        prim_slices: list[slice] = []
                        starts_new: list[int] = []
                        cursor_q = 0
                        n_sh_gq = len(gq.subshells)
                        for s_i in kept_q_idx:
                            idx_i = int(s_i)
                            qp_a = int(gq.prim_starts[idx_i])
                            qp_b = (
                                int(gq.prim_starts[idx_i + 1])
                                if idx_i + 1 < n_sh_gq
                                else gq.exponents.size
                            )
                            prim_slices.append(slice(qp_a, qp_b))
                            starts_new.append(cursor_q)
                            cursor_q += qp_b - qp_a
                        exp_q_act = np.concatenate([gq.exponents[sl] for sl in prim_slices])
                        cen_q_act = np.ascontiguousarray(
                            np.concatenate([cen_shifted[sl] for sl in prim_slices], axis=0),
                            dtype=np.float64,
                        )
                        q_starts_act = np.asarray(starts_new, dtype=np.intp)
                        q_ao_starts_act = gq.ao_starts[kept_q_idx]
                        q_scale_act = (
                            np.concatenate([q_scale_full[sl] for sl in prim_slices])
                            if q_scale_full is not None
                            else None
                        )
                        cart_h_act = (
                            np.ascontiguousarray(
                                np.concatenate([cart_h_full[sl] for sl in prim_slices], axis=0),
                                dtype=np.float64,
                            )
                            if cart_h_full is not None
                            else None
                        )

                    n_qsh_act = q_starts_act.shape[0]
                    q_ao_all = _ao_indices_for_shell_chunk(q_ao_starts_act, n_fq)

                    aux_fp32_ok = (
                        _fp32_safe_exponents(exp_q_act)
                        and _fp32_safe_array(cen_q_act, max_limit=_FP32_SAFE_COORD_MAX)
                        and (
                            q_scale_act is None
                            or _fp32_safe_array(q_scale_act, max_limit=_FP32_SAFE_COEFF_MAX)
                        )
                        and (
                            cart_h_act is None
                            or _fp32_safe_array(cart_h_act, max_limit=_FP32_SAFE_COEFF_MAX)
                        )
                    )

                    if l_tot > MAX_METAL_L_TOT or not ao_fp32_ok or not aux_fp32_ok:
                        eri_blk = _eval_eri3c_bucket_cpu_f64(
                            e_3d_eff=e_3d_eff,
                            p_c=p_c,
                            p_pos_c=p_pos_c,
                            sp_starts=sp_starts,
                            n_sp=n_sp,
                            n_fa=n_fa,
                            n_fb=n_fb,
                            l_ab=l_ab,
                            lq=lq,
                            n_fq=n_fq,
                            spherical_aux=aux.spherical,
                            exp_q=exp_q_act,
                            cen_q=cen_q_act,
                            q_starts=q_starts_act,
                            n_qsh=n_qsh_act,
                            q_scale_eff=q_scale_act,
                            cart_h_eff=cart_h_act,
                            chunk_bytes=chunk_cap,
                        )
                        _scatter_eri_chunk(
                            out,
                            eri_blk,
                            chunk_kept,
                            ao_subs,
                            q_ao_all,
                            q_pair_sub=q_pair_sub,
                            q_aux_func=q_aux_func,
                            schwarz_tol=s_tol,
                        )
                        continue

                    # Lazily upload AO chunk arrays to Metal GPU once across all aux groups.
                    if degs_ab_gpu is None:
                        degs_ab_gpu = mx.array(degs_ab, dtype=mx.int32)
                    if p_gpu is None:
                        p_gpu = mx.array(p_c.astype(np.float32), dtype=mx.float32)
                        p_pos_gpu = mx.array(
                            p_pos_c.astype(np.float32).reshape(-1), dtype=mx.float32
                        )
                        e_3d_gpu = mx.array(e_3d_eff.astype(np.float32), dtype=mx.float32)
                        sp_bounds_gpu = mx.array(sp_bounds, dtype=mx.int32)
                    assert p_pos_gpu is not None
                    assert e_3d_gpu is not None
                    assert sp_bounds_gpu is not None
                    assert degs_ab_gpu is not None

                    gpu_bytes_per_q = max(1, 4 * n_pp * (n_tuv_ab + 2 * n_ab) * n_fq)
                    max_q = max(1, chunk_cap // gpu_bytes_per_q)
                    max_q = min(max_q, max(1, (1 << 28) // max(1, n_pp * max(1, n_fq * n_ab))))
                    q_chunks = _shell_slice_chunks(q_starts_act, exp_q_act.size, max_q)

                    if aux.spherical:
                        add_idx_gpu = mx.array(
                            _tuv_add_table(l_ab, lq, ket_exact_deg=True).astype(np.int32).ravel(),
                            dtype=mx.int32,
                        )
                        c_q_gpu = mx.array(
                            cart_to_sph_matrix(lq).astype(np.float32).ravel(),
                            dtype=mx.float32,
                        )
                        degs_q_gpu = None
                        r_kernel = _eri3c_r_sph_kernel(l_tot)
                    else:
                        add_idx_gpu = mx.array(
                            _tuv_add_table(l_ab, lq, ket_exact_deg=False).astype(np.int32).ravel(),
                            dtype=mx.int32,
                        )
                        degs_q_gpu = mx.array(_tuv_degrees(lq), dtype=mx.int32)
                        c_q_gpu = None
                        r_kernel = _eri3c_r_cart_kernel(l_tot)

                    reduce_kernel = _eri3c_reduce_kernel()

                    for q_sh0, q_sh1, qp0, qp1 in q_chunks:
                        n_qp = qp1 - qp0
                        n_qsh_c = q_sh1 - q_sh0
                        q_bounds = np.empty(n_qsh_c + 1, dtype=np.int32)
                        q_bounds[:n_qsh_c] = q_starts_act[q_sh0:q_sh1] - qp0
                        q_bounds[n_qsh_c] = n_qp
                        q_ao_idx = _ao_indices_for_shell_chunk(q_ao_starts_act[q_sh0:q_sh1], n_fq)

                        exp_q_gpu = mx.array(
                            exp_q_act[qp0:qp1].astype(np.float32), dtype=mx.float32
                        )
                        cen_q_gpu = mx.array(
                            cen_q_act[qp0:qp1].astype(np.float32).reshape(-1),
                            dtype=mx.float32,
                        )
                        q_bounds_gpu = mx.array(q_bounds, dtype=mx.int32)

                        n_threads = n_pp * n_qp
                        r_tg = min(128, n_threads)
                        used_fp32 = True
                        if aux.spherical:
                            assert q_scale_act is not None and c_q_gpu is not None
                            q_scale_gpu = mx.array(
                                q_scale_act[qp0:qp1].astype(np.float32),
                                dtype=mx.float32,
                            )
                            dims_gpu = mx.array(
                                [n_pp, n_qp, l_ab, lq, n_tuv_ab, n_fq],
                                dtype=mx.int32,
                            )
                            (r_for_ab_gpu,) = r_kernel(
                                inputs=[
                                    p_gpu,
                                    p_pos_gpu,
                                    exp_q_gpu,
                                    cen_q_gpu,
                                    q_scale_gpu,
                                    add_idx_gpu,
                                    degs_ab_gpu,
                                    c_q_gpu,
                                    dims_gpu,
                                ],
                                output_shapes=[(n_pp, n_tuv_ab, n_fq * n_qp)],
                                output_dtypes=[mx.float32],
                                grid=(n_threads, 1, 1),
                                threadgroup=(r_tg, 1, 1),
                                stream=mx.gpu,
                            )
                            del q_scale_gpu
                        else:
                            assert cart_h_act is not None and degs_q_gpu is not None
                            n_tuv_q = _tuv_count(lq)
                            cart_h_gpu = mx.array(
                                cart_h_act[qp0:qp1].astype(np.float32).reshape(-1),
                                dtype=mx.float32,
                            )
                            dims_gpu = mx.array(
                                [n_pp, n_qp, l_ab, lq, n_tuv_ab, n_fq, n_tuv_q],
                                dtype=mx.int32,
                            )
                            (r_for_ab_gpu,) = r_kernel(
                                inputs=[
                                    p_gpu,
                                    p_pos_gpu,
                                    exp_q_gpu,
                                    cen_q_gpu,
                                    cart_h_gpu,
                                    add_idx_gpu,
                                    degs_ab_gpu,
                                    degs_q_gpu,
                                    dims_gpu,
                                ],
                                output_shapes=[(n_pp, n_tuv_ab, n_fq * n_qp)],
                                output_dtypes=[mx.float32],
                                grid=(n_threads, 1, 1),
                                threadgroup=(r_tg, 1, 1),
                                stream=mx.gpu,
                            )
                            del cart_h_gpu

                        if n_ab == 1 and n_tuv_ab == 1:
                            eri_pp_gpu = e_3d_gpu * r_for_ab_gpu
                        else:
                            eri_pp_gpu = _eri3c_gpu_matmul_fp32(e_3d_gpu, r_for_ab_gpu)

                        n_out_elems = n_sp * n_qsh_c * n_fq * n_ab
                        red_dims_gpu = mx.array(
                            [n_sp, n_qsh_c, n_ab, n_fq, n_qp],
                            dtype=mx.int32,
                        )
                        (eri_chunk_gpu,) = reduce_kernel(
                            inputs=[eri_pp_gpu, sp_bounds_gpu, q_bounds_gpu, red_dims_gpu],
                            output_shapes=[(n_sp, n_qsh_c * n_fq, n_fa, n_fb)],
                            output_dtypes=[mx.float32],
                            grid=(n_out_elems, 1, 1),
                            threadgroup=(min(256, n_out_elems), 1, 1),
                            stream=mx.gpu,
                        )
                        mx.eval(eri_chunk_gpu)
                        eri_chunk = np.asarray(eri_chunk_gpu, dtype=np.float32).astype(
                            np.float64, copy=False
                        )
                        del (
                            exp_q_gpu,
                            cen_q_gpu,
                            q_bounds_gpu,
                            dims_gpu,
                            r_for_ab_gpu,
                            eri_pp_gpu,
                            red_dims_gpu,
                            eri_chunk_gpu,
                        )

                        _scatter_eri_chunk(
                            out,
                            eri_chunk,
                            chunk_kept,
                            ao_subs,
                            q_ao_idx,
                            q_pair_sub=q_pair_sub,
                            q_aux_func=q_aux_func,
                            schwarz_tol=s_tol,
                        )

                    del add_idx_gpu
                    if c_q_gpu is not None:
                        del c_q_gpu
                    if degs_q_gpu is not None:
                        del degs_q_gpu

                if p_gpu is not None:
                    del p_gpu, p_pos_gpu, e_3d_gpu, sp_bounds_gpu

            if degs_ab_gpu is not None:
                del degs_ab_gpu

    _check_finite_array(out, "eri_3c_metal")
    return out, Eri3cExecutionInfo(
        used_fp32=used_fp32,
        schwarz_applied=schwarz_applied,
        schwarz_tol=eff_schwarz_tol,
    )


def compute_eri_3c_metal(
    basis: BasisSet,
    aux_basis: BasisSet,
    *,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float = 1e-12,
    precision: Literal["fp32", "fp64"] = "fp32",
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
    require_default_gpu: bool = True,
) -> np.ndarray:
    """Compute the three-center ERI tensor ``(P | mu nu)`` on Metal GPU or CPU fallback.

    Uses an overflow-free dimensionless scaled Hermite recurrence on Apple
    Silicon Metal GPU when ``precision == "fp32"`` and Metal GPU execution is
    eligible. Delegates cleanly to float64 CPU evaluation when
    ``precision == "fp64"``, when Metal GPU is unavailable or inactive, or
    per ``(l_a, l_b, l_q)`` bucket whenever ``l_a + l_b + l_q > MAX_METAL_L_TOT``.

    Args:
        basis: Orbital `BasisSet` instance.
        aux_basis: Auxiliary `BasisSet` instance.
        pair_screen_tol: Primitive-pair overlap screening threshold. Defaults
            to ``1e-15``. Set to ``0.0`` to disable primitive screening.
        schwarz_tol: Exact Cauchy-Schwarz screening threshold applied to
            ``Q_ab * Q_P``. Defaults to ``1e-12``. Set to ``0.0`` to disable
            Schwarz screening.
        precision: Target precision mode, ``"fp32"`` for Metal GPU or
            ``"fp64"`` for exact CPU delegation. Defaults to ``"fp32"``.
        chunk_bytes: Maximum transient Metal buffer budget per chunk in bytes.
            Defaults to 64 MiB.
        require_default_gpu: When ``True`` (default), delegates to CPU unless
            the active MLX default device is a GPU. Pass ``False`` when
            explicitly requesting Metal execution on ``mx.stream(mx.gpu)``.

    Returns:
        Contiguous float64 array of shape ``(aux_basis.n_ao, basis.n_ao, basis.n_ao)``
        with symmetric ``(n_ao, n_ao)`` slices.

    Raises:
        ValueError: If any argument is invalid or if integral evaluation
            produces non-finite values.
    """

    out, _ = compute_eri_3c_metal_with_info(
        basis,
        aux_basis,
        pair_screen_tol=pair_screen_tol,
        schwarz_tol=schwarz_tol,
        precision=precision,
        chunk_bytes=chunk_bytes,
        require_default_gpu=require_default_gpu,
    )
    return out
