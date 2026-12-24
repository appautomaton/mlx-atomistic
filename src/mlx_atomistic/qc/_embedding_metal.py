"""Metal GPU kernels for QM/MM point-charge electrostatic embedding."""

from __future__ import annotations

import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache, lru_cache
from typing import TYPE_CHECKING, Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic.qc._backend import bounded_qc_allocator
from mlx_atomistic.qc._gto_kernels import (
    _IGNORE_FP,
    _NUC_SCRATCH_CAP_BYTES,
    _build_pair_e3d,
    _check_finite_array,
    _collect_ao_pair_batch,
    _coulomb_r_tensor,
    _expand_basis,
    _group_shell_pairs_by_l,
    _r_recurrence_plan,
    _tuv_count,
    _tuv_index_map,
    _tuv_list,
    compute_nuclear_matrix,
)
from mlx_atomistic.qc._spherical import n_cart
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.molecule import MolecularSystem

if TYPE_CHECKING:
    from mlx_atomistic.qc.embedding import PointChargeField

EmbeddingBackend = Literal["auto", "cpu", "metal"]

MAX_METAL_EMBEDDING_L_AB: int = 6

_DEFAULT_CHUNK_BYTES = 64 << 20
_METAL_CACHE_CAP_BYTES = 256 << 20
_AUTO_MIN_MM_CHARGES = 64
_AUTO_MIN_WORK_PRODUCT = 200_000
_TARGET_R_SUM_THREADS = 16_384
_TARGET_GRAD_MM_THREADS = 16_384
_MIN_MM_PER_TILE = 64
_MIN_PRIM_PER_TILE = 64
_MAX_AO_PRIMS_PER_CHUNK_V = 8_192
_MAX_AO_PRIMS_PER_CHUNK_GRAD = 4_096
_FP32_SAFE_COEFF_MAX = 1.0e15
_FP32_SAFE_EXP_MIN = 1.0e-12
_FP32_SAFE_EXP_MAX = 1.0e12
_FP32_SAFE_COORD_MAX = 1.0e6
_FP32_SAFE_LAM_POW_MAX = 1.0e30

_EMB_COMMON_HEADER = r"""
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

constant int EMB_MAX_BOYS_ORDER = 7;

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

inline float2 df_mul_f(float2 a, float b) {
    float2 p = df_two_prod(a.x, b);
    p.y = metal::precise::fma(a.y, b, p.y);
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
inline float3 emb_load3(FloatPtr coords, uint idx) {
    const size_t base = size_t(idx) * 3u;
    return float3(coords[base + 0u], coords[base + 1u], coords[base + 2u]);
}

inline void emb_boys_hat_df(int m_max, float t, float lam2, thread float* out_f) {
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
        float2 f_loc[EMB_MAX_BOYS_ORDER + 1];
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
inline void emb_hermite_r_hat(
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


def validate_embedding_backend(backend: object) -> EmbeddingBackend:
    """Validate an electrostatic point-charge embedding backend selector.

    Args:
        backend: Candidate backend selector, expected to be ``"auto"``,
            ``"cpu"``, or ``"metal"``.

    Returns:
        Validated backend literal.

    Raises:
        ValueError: If ``backend`` is not one of ``"auto"``, ``"cpu"``, or
            ``"metal"``.
    """

    if not isinstance(backend, str) or backend not in ("auto", "cpu", "metal"):
        msg = f"backend must be 'auto', 'cpu', or 'metal', got {backend!r}"
        raise ValueError(msg)
    return backend


def resolve_embedding_backend(
    backend: EmbeddingBackend,
    *,
    n_ao: int,
    n_mm: int,
) -> Literal["cpu", "metal"]:
    """Resolve an embedding backend selector to ``"cpu"`` or ``"metal"``.

    Honors the active MLX default device under ``"auto"`` so CPU-default test
    sessions stay on CPU while Metal-default sessions dispatch medium and large
    MM point-charge workloads to Metal GPU.

    Args:
        backend: Requested backend selector (``"auto"``, ``"cpu"``, or
            ``"metal"``).
        n_ao: Number of atomic orbital basis functions.
        n_mm: Number of classical MM point charges.

    Returns:
        Resolved concrete backend, either ``"cpu"`` or ``"metal"``.

    Raises:
        ValueError: If ``backend`` is not one of ``"auto"``, ``"cpu"``, or
            ``"metal"``.
        RuntimeError: If ``backend="metal"`` is requested without an available
            Apple Silicon Metal GPU.
    """

    validated = validate_embedding_backend(backend)
    if validated == "cpu":
        return "cpu"
    if validated == "metal":
        if not mx.metal.is_available():
            msg = "Point-charge embedding backend='metal' requires Apple Silicon Metal GPU"
            raise RuntimeError(msg)
        return "metal"

    if os.environ.get("MLX_ATOMISTIC_DEVICE", "").strip().lower() == "cpu":
        return "cpu"

    if (
        mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and (n_mm >= _AUTO_MIN_MM_CHARGES or n_ao * n_ao * n_mm >= _AUTO_MIN_WORK_PRODUCT)
    ):
        return "metal"
    return "cpu"


def _validate_chunk_bytes(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"chunk_bytes must be a positive integer, got {value!r}"
        raise ValueError(msg)
    out = int(value)
    if out < 1:
        msg = f"chunk_bytes must be at least 1, got {out}"
        raise ValueError(msg)
    return out


@lru_cache(maxsize=32)
def _tuv_degrees(l_max: int) -> np.ndarray:
    degs = np.array([t + u + v for t, u, v in _tuv_list(l_max)], dtype=np.int32)
    degs.setflags(write=False)
    return degs


@lru_cache(maxsize=32)
def _tuv_shift_indices(l_ab: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Hermite shift index tables ``(t, u, v) -> (t+dx, u+dy, v+dz)``."""

    bra = _tuv_list(l_ab)
    tot_map = _tuv_index_map(l_ab + 1)
    tables: list[np.ndarray] = []
    for axis in range(3):
        dx = 1 if axis == 0 else 0
        dy = 1 if axis == 1 else 0
        dz = 1 if axis == 2 else 0
        arr = np.array(
            [tot_map[(t + dx, u + dy, v + dz)] for t, u, v in bra],
            dtype=np.intp,
        )
        arr.setflags(write=False)
        tables.append(arr)
    return tables[0], tables[1], tables[2]


def _build_short_metal_table(name: str, values: np.ndarray | list[int]) -> str:
    flat_vals = [int(v) for v in values]
    rows: list[str] = []
    for i in range(0, len(flat_vals), 16):
        chunk = ", ".join(str(v) for v in flat_vals[i : i + 16])
        rows.append(f"    {chunk}")
    body = ",\n".join(rows)
    return f"\nconstant short {name}[{len(flat_vals)}] = {{\n{body}\n}};\n"


def _build_rec_plan_metal_table(l_tot: int) -> str:
    if l_tot <= 0:
        return ""
    plan = _r_recurrence_plan(l_tot)
    flat_vals: list[int] = []
    for _, axis, idx_m1, mult, idx_m2 in plan:
        flat_vals.extend((axis, idx_m1, mult, idx_m2))
    return _build_short_metal_table(f"k_emb_rec_plan_l{l_tot}", flat_vals)


def _build_r_sum_kernel_sources(l_max: int) -> tuple[str, str]:
    """Return ``(header, source)`` for double-float point-charge ``R_hat`` summation."""

    n_tuv = _tuv_count(l_max)
    header = _EMB_COMMON_HEADER
    if l_max > 0:
        header = (
            header
            + _build_rec_plan_metal_table(l_max)
            + _build_short_metal_table(f"k_emb_degs_l{l_max}", _tuv_degrees(l_max))
        )

    if l_max == 0:
        inner_body = """
        emb_boys_hat_df(0, t_arg, lam2, f_hat);
        acc[0] = df_add(acc[0], df_mul_f(neg_q, f_hat[0]));
"""
        loop_decls = ""
        p_scale_decl = ""
    else:
        p_scale_decl = "    const float s = sqrt(2.0f * p_val);\n"
        loop_decls = (
            f"    float r_buf[{n_tuv}];\n"
            f"    float inv_lam_pow[{l_max + 1}];\n"
            "    inv_lam_pow[0] = 1.0f;\n"
        )
        inner_body = f"""
        const float lam = (w2 > 1.0f) ? sqrt(w2) : 1.0f;
        const float inv_lam = 1.0f / lam;

        emb_boys_hat_df({l_max}, t_arg, lam2, f_hat);
        const float scale_w = s * inv_lam;
        const float3 wh = scale_w * disp;
        emb_hermite_r_hat({l_max}, wh.x, wh.y, wh.z, f_hat, k_emb_rec_plan_l{l_max}, r_buf);

        for (int d = 1; d <= {l_max}; ++d) {{
            inv_lam_pow[d] = inv_lam_pow[d - 1] * inv_lam;
        }}
        for (int t = 0; t < {n_tuv}; ++t) {{
            const float r_val = r_buf[t] * inv_lam_pow[k_emb_degs_l{l_max}[t]];
            acc[t] = df_add(acc[t], df_mul_f(neg_q, r_val));
        }}
"""

    source = f"""
    const uint n_p = uint(dims[0]);
    const uint n_mm = uint(dims[1]);
    const uint n_tiles = uint(dims[2]);
    const uint tile_mm = uint(dims[3]);
    const uint total = n_p * n_tiles;
    const uint tid = thread_position_in_grid.x;
    if (tid >= total) {{
        return;
    }}
    const uint tile_id = tid / n_p;
    const uint p_idx = tid - tile_id * n_p;
    const uint m0 = tile_id * tile_mm;
    const uint m1_cand = m0 + tile_mm;
    const uint m1 = (m1_cand < n_mm) ? m1_cand : n_mm;

    const float p_val = p_arr[p_idx];
{p_scale_decl}    const float3 p_xyz = emb_load3(p_pos, p_idx);

    float2 acc[{n_tuv}];
    for (int t = 0; t < {n_tuv}; ++t) {{
        acc[t] = float2(0.0f, 0.0f);
    }}

    float f_hat[{l_max + 1}];
{loop_decls}
    for (uint m = m0; m < m1; ++m) {{
        const float q_h = q_hi[m];
        const float q_l = q_lo[m];
        if (q_h == 0.0f && q_l == 0.0f) {{
            continue;
        }}
        const float3 r_xyz = emb_load3(mm_pos, m);
        const float3 disp = p_xyz - r_xyz;
        const float r2 = dot(disp, disp);
        const float t_arg = (r2 == 0.0f) ? 0.0f : max(0.0f, p_val * r2);
        const float w2 = 2.0f * t_arg;
        const float lam2 = (w2 > 1.0f) ? w2 : 1.0f;
        const float2 neg_q = float2(-q_h, -q_l);
{inner_body}    }}

    const size_t tile_base = size_t(tile_id) * size_t({n_tuv}) * size_t(n_p) + size_t(p_idx);
    for (int t = 0; t < {n_tuv}; ++t) {{
        const size_t out_idx = tile_base + size_t(t) * size_t(n_p);
        out_hi[out_idx] = acc[t].x;
        out_lo[out_idx] = acc[t].y;
    }}
"""
    return header, source


def _build_grad_mm_kernel_sources(l_ab: int) -> tuple[str, str]:
    """Return ``(header, source)`` for Hellmann-Feynman MM force accumulation."""

    l_max = l_ab + 1
    n_tuv_ab = _tuv_count(l_ab)
    n_tuv1 = _tuv_count(l_max)
    sx, sy, sz = _tuv_shift_indices(l_ab)
    header = (
        _EMB_COMMON_HEADER
        + _build_rec_plan_metal_table(l_max)
        + _build_short_metal_table(f"k_emb_degs_l{l_ab}", _tuv_degrees(l_ab))
        + _build_short_metal_table(f"k_emb_shift_x_l{l_ab}", sx)
        + _build_short_metal_table(f"k_emb_shift_y_l{l_ab}", sy)
        + _build_short_metal_table(f"k_emb_shift_z_l{l_ab}", sz)
    )

    source = f"""
    const uint n_mm = uint(dims[0]);
    const uint n_p = uint(dims[1]);
    const uint n_tiles = uint(dims[2]);
    const uint tile_p = uint(dims[3]);
    const uint total = n_mm * n_tiles;
    const uint tid = thread_position_in_grid.x;
    if (tid >= total) {{
        return;
    }}
    const uint tile_id = tid / n_mm;
    const uint m_idx = tid - tile_id * n_mm;
    const uint p0 = tile_id * tile_p;
    const uint p1_cand = p0 + tile_p;
    const uint p1 = (p1_cand < n_p) ? p1_cand : n_p;

    const float3 r_xyz = emb_load3(mm_pos, m_idx);
    float2 acc_x = float2(0.0f, 0.0f);
    float2 acc_y = float2(0.0f, 0.0f);
    float2 acc_z = float2(0.0f, 0.0f);

    float f_hat[{l_max + 1}];
    float r_buf[{n_tuv1}];
    float inv_lam_pow[{l_max + 1}];
    inv_lam_pow[0] = 1.0f;

    for (uint p_i = p0; p_i < p1; ++p_i) {{
        const float p_val = p_arr[p_i];
        const float s = sqrt(2.0f * p_val);
        const float3 p_xyz = emb_load3(p_pos, p_i);
        const float3 disp = p_xyz - r_xyz;
        const float r2 = dot(disp, disp);
        const float t_arg = (r2 == 0.0f) ? 0.0f : max(0.0f, p_val * r2);
        const float w2 = 2.0f * t_arg;
        const float lam2 = (w2 > 1.0f) ? w2 : 1.0f;
        const float lam = (w2 > 1.0f) ? sqrt(w2) : 1.0f;
        const float inv_lam = 1.0f / lam;

        emb_boys_hat_df({l_max}, t_arg, lam2, f_hat);
        const float scale_w = s * inv_lam;
        const float3 wh = scale_w * disp;
        emb_hermite_r_hat({l_max}, wh.x, wh.y, wh.z, f_hat, k_emb_rec_plan_l{l_max}, r_buf);

        for (int d = 1; d <= {l_max}; ++d) {{
            inv_lam_pow[d] = inv_lam_pow[d - 1] * inv_lam;
        }}

        const size_t ed_base = size_t(p_i) * size_t({n_tuv_ab});
        for (int t = 0; t < {n_tuv_ab}; ++t) {{
            const float ed_val = ed_scaled[ed_base + size_t(t)];
            if (ed_val != 0.0f) {{
                const float ed_w = ed_val * inv_lam_pow[k_emb_degs_l{l_ab}[t] + 1];
                acc_x = df_add_f(acc_x, ed_w * r_buf[k_emb_shift_x_l{l_ab}[t]]);
                acc_y = df_add_f(acc_y, ed_w * r_buf[k_emb_shift_y_l{l_ab}[t]]);
                acc_z = df_add_f(acc_z, ed_w * r_buf[k_emb_shift_z_l{l_ab}[t]]);
            }}
        }}
    }}

    const size_t base = size_t(tile_id) * 3u * size_t(n_mm) + size_t(m_idx);
    const size_t axis_stride = size_t(n_mm);
    out_hi[base + 0u * axis_stride] = acc_x.x;
    out_lo[base + 0u * axis_stride] = acc_x.y;
    out_hi[base + 1u * axis_stride] = acc_y.x;
    out_lo[base + 1u * axis_stride] = acc_y.y;
    out_hi[base + 2u * axis_stride] = acc_z.x;
    out_lo[base + 2u * axis_stride] = acc_z.y;
"""
    return header, source


@cache
def _emb_r_sum_kernel(l_max: int):
    header, source = _build_r_sum_kernel_sources(l_max)
    return mx.fast.metal_kernel(
        name=f"qc_emb_r_sum_l{l_max}",
        input_names=["p_arr", "p_pos", "mm_pos", "q_hi", "q_lo", "dims"],
        output_names=["out_hi", "out_lo"],
        header=header,
        source=source,
    )


@cache
def _emb_grad_mm_kernel(l_ab: int):
    header, source = _build_grad_mm_kernel_sources(l_ab)
    return mx.fast.metal_kernel(
        name=f"qc_emb_grad_mm_l{l_ab}",
        input_names=["p_arr", "p_pos", "ed_scaled", "mm_pos", "dims"],
        output_names=["out_hi", "out_lo"],
        header=header,
        source=source,
    )


@contextmanager
def _bounded_embedding_metal_allocator(chunk_bytes: int) -> Iterator[None]:
    """Bound Metal allocator memory and cache during QM/MM embedding loops."""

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
        prev_cache = mx.set_cache_limit(target_cache)
        try:
            yield
        finally:
            mx.set_cache_limit(prev_cache)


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


def _can_use_metal_chunk(
    p_vals: np.ndarray,
    p_pos_shifted: np.ndarray,
    *,
    mm_max_norm: float,
    l_max: int,
) -> bool:
    """Return whether a primitive-pair chunk is safe from FP32 overflow or underflow."""

    if not _fp32_safe_exponents(p_vals):
        return False
    if not _fp32_safe_array(p_pos_shifted, max_limit=_FP32_SAFE_COORD_MAX):
        return False
    if l_max <= 0:
        return True
    p_max_norm = float(np.max(np.linalg.norm(p_pos_shifted, axis=1)))
    max_r = p_max_norm + mm_max_norm
    max_p = float(np.max(p_vals))
    if not math.isfinite(max_r) or not math.isfinite(max_p):
        return False
    max_lam = max(1.0, math.sqrt(2.0 * max_p) * max_r)
    lam_limit = _FP32_SAFE_LAM_POW_MAX ** (1.0 / float(l_max + 1))
    return math.isfinite(max_lam) and max_lam <= lam_limit


def _choose_tile_layout(
    n_outer: int,
    n_inner: int,
    *,
    target_threads: int,
    min_inner_per_tile: int,
    bytes_per_tile: int,
    mem_cap_bytes: int,
) -> tuple[int, int]:
    """Choose ``(n_tiles, tile_inner)`` saturating GPU cores inside ``mem_cap_bytes``."""

    desired = max(1, (target_threads + n_outer - 1) // n_outer)
    max_by_work = max(1, (n_inner + min_inner_per_tile - 1) // min_inner_per_tile)
    max_by_mem = max(1, mem_cap_bytes // max(1, bytes_per_tile))
    target_tiles = min(desired, max_by_work, max_by_mem, n_inner)
    tile_inner = max(1, (n_inner + target_tiles - 1) // target_tiles)
    n_tiles = (n_inner + tile_inner - 1) // tile_inner
    return n_tiles, tile_inner


def _split_f64_hi_lo(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a float64 array into an exact double-float ``(hi, lo)`` pair."""

    f64 = np.ascontiguousarray(arr, dtype=np.float64)
    hi = np.ascontiguousarray(f64.astype(np.float32), dtype=np.float32)
    lo = np.ascontiguousarray((f64 - hi.astype(np.float64)).astype(np.float32), dtype=np.float32)
    return hi, lo


def _eval_r_hat_sum_metal(
    l_max: int,
    p_gpu: mx.array,
    p_pos_gpu: mx.array,
    n_p: int,
    mm_pos_shifted: np.ndarray,
    q_hi: np.ndarray,
    q_lo: np.ndarray,
    *,
    q_scale: float,
    preloaded_mm: tuple[mx.array, mx.array, mx.array] | None,
    mm_upload_cap: int,
    chunk_bytes: int,
) -> np.ndarray:
    """Evaluate ``r_hat_sum[t, p] = -sum_M q_M * lam(p,M)^(-deg(t)) * R_hat_t`` on Metal."""

    n_tuv = _tuv_count(l_max)
    n_mm_total = q_hi.shape[0]
    kernel = _emb_r_sum_kernel(l_max)
    acc = np.zeros((n_tuv, n_p), dtype=np.float64)
    out_mem_cap = max(1, chunk_bytes // 2)

    for m0 in range(0, n_mm_total, mm_upload_cap):
        m1 = min(n_mm_total, m0 + mm_upload_cap)
        n_mm = m1 - m0
        if preloaded_mm is not None:
            mm_pos_gpu, q_hi_gpu, q_lo_gpu = preloaded_mm
            owns_mm = False
        else:
            mm_pos_gpu = mx.array(
                mm_pos_shifted[m0:m1].astype(np.float32).reshape(-1),
                dtype=mx.float32,
            )
            q_hi_gpu = mx.array(q_hi[m0:m1], dtype=mx.float32)
            q_lo_gpu = mx.array(q_lo[m0:m1], dtype=mx.float32)
            owns_mm = True

        n_tiles, tile_mm = _choose_tile_layout(
            n_p,
            n_mm,
            target_threads=_TARGET_R_SUM_THREADS,
            min_inner_per_tile=_MIN_MM_PER_TILE,
            bytes_per_tile=8 * n_tuv * n_p,
            mem_cap_bytes=out_mem_cap,
        )
        n_threads = n_p * n_tiles
        tg = min(128, n_threads)
        dims_gpu = mx.array(
            [n_p, n_mm, n_tiles, tile_mm, n_tuv, 0, 0, 0],
            dtype=mx.int32,
        )
        out_hi_gpu, out_lo_gpu = kernel(
            inputs=[p_gpu, p_pos_gpu, mm_pos_gpu, q_hi_gpu, q_lo_gpu, dims_gpu],
            output_shapes=[(n_tiles, n_tuv, n_p), (n_tiles, n_tuv, n_p)],
            output_dtypes=[mx.float32, mx.float32],
            grid=(n_threads, 1, 1),
            threadgroup=(tg, 1, 1),
            stream=mx.gpu,
        )
        mx.eval(out_hi_gpu, out_lo_gpu)
        hi = np.asarray(out_hi_gpu, dtype=np.float32)
        lo = np.asarray(out_lo_gpu, dtype=np.float32)
        del out_hi_gpu, out_lo_gpu, dims_gpu
        if owns_mm:
            del mm_pos_gpu, q_hi_gpu, q_lo_gpu

        for tile_i in range(n_tiles):
            acc += hi[tile_i]
            acc += lo[tile_i]
        del hi, lo

    if q_scale != 1.0:
        acc *= q_scale
    _check_finite_array(acc, "point_charge_r_hat_sum_metal")
    return acc


def _eval_grad_mm_metal(
    l_ab: int,
    p_gpu: mx.array,
    p_pos_gpu: mx.array,
    ed_scaled: np.ndarray,
    mm_pos_shifted: np.ndarray,
    q_mm: np.ndarray,
    *,
    preloaded_mm_pos: mx.array | None,
    mm_upload_cap: int,
    chunk_bytes: int,
) -> np.ndarray:
    """Evaluate Hellmann-Feynman MM gradients for one AO primitive-pair chunk on Metal."""

    n_p = ed_scaled.shape[0]
    n_mm_total = q_mm.shape[0]
    grad_mm = np.zeros((n_mm_total, 3), dtype=np.float64)
    if n_p == 0:
        return grad_mm

    max_ed = float(np.max(np.abs(ed_scaled)))
    if max_ed == 0.0:
        return grad_mm
    ed_scale = max_ed
    ed_upload = (ed_scaled / ed_scale).astype(np.float32)

    ed_gpu = mx.array(ed_upload.reshape(-1), dtype=mx.float32)
    kernel = _emb_grad_mm_kernel(l_ab)
    n_tuv_ab = _tuv_count(l_ab)
    out_mem_cap = max(1, chunk_bytes // 2)

    try:
        for m0 in range(0, n_mm_total, mm_upload_cap):
            m1 = min(n_mm_total, m0 + mm_upload_cap)
            n_mm = m1 - m0
            if preloaded_mm_pos is not None:
                mm_pos_gpu = preloaded_mm_pos
                owns_mm = False
            else:
                mm_pos_gpu = mx.array(
                    mm_pos_shifted[m0:m1].astype(np.float32).reshape(-1),
                    dtype=mx.float32,
                )
                owns_mm = True

            n_tiles, tile_p = _choose_tile_layout(
                n_mm,
                n_p,
                target_threads=_TARGET_GRAD_MM_THREADS,
                min_inner_per_tile=_MIN_PRIM_PER_TILE,
                bytes_per_tile=24 * n_mm,
                mem_cap_bytes=out_mem_cap,
            )
            n_threads = n_mm * n_tiles
            tg = min(128, n_threads)
            dims_gpu = mx.array(
                [n_mm, n_p, n_tiles, tile_p, n_tuv_ab, 0, 0, 0],
                dtype=mx.int32,
            )
            out_hi_gpu, out_lo_gpu = kernel(
                inputs=[p_gpu, p_pos_gpu, ed_gpu, mm_pos_gpu, dims_gpu],
                output_shapes=[(n_tiles, 3, n_mm), (n_tiles, 3, n_mm)],
                output_dtypes=[mx.float32, mx.float32],
                grid=(n_threads, 1, 1),
                threadgroup=(tg, 1, 1),
                stream=mx.gpu,
            )
            mx.eval(out_hi_gpu, out_lo_gpu)
            hi = np.asarray(out_hi_gpu, dtype=np.float32)
            lo = np.asarray(out_lo_gpu, dtype=np.float32)
            del out_hi_gpu, out_lo_gpu, dims_gpu
            if owns_mm:
                del mm_pos_gpu

            acc_blk = np.zeros((3, n_mm), dtype=np.float64)
            for tile_i in range(n_tiles):
                acc_blk += hi[tile_i]
                acc_blk += lo[tile_i]
            del hi, lo

            scale_m = q_mm[m0:m1] * ed_scale
            grad_mm[m0:m1] = acc_blk.T * scale_m[:, None]
    finally:
        del ed_gpu

    _check_finite_array(grad_mm, "point_charge_mm_gradient_metal")
    return grad_mm


def _eval_v_chunk_cpu_f64(
    l_ab: int,
    p_act: np.ndarray,
    p_pos_act: np.ndarray,
    e_3d_act: np.ndarray,
    pref_act: np.ndarray,
    coords_mm: np.ndarray,
    q_mm: np.ndarray,
    n_fa: int,
    n_fb: int,
) -> np.ndarray:
    """Evaluate one primitive-pair chunk of ``V_mm`` in exact float64 on CPU."""

    n_act = p_act.shape[0]
    n_tuv = _tuv_count(l_ab)
    n_mm = q_mm.shape[0]
    r_mm = np.zeros((n_tuv, n_act), dtype=np.float64)
    mm_chunk = max(1, _NUC_SCRATCH_CAP_BYTES // max(1, 24 * n_tuv * n_act))
    for m0 in range(0, n_mm, mm_chunk):
        m1 = min(n_mm, m0 + mm_chunk)
        bm = m1 - m0
        disp = (p_pos_act[:, None, :] - coords_mm[None, m0:m1, :]).reshape(n_act * bm, 3)
        rho = np.repeat(p_act, bm)
        r_blk = _coulomb_r_tensor(l_ab, rho, disp).reshape(n_tuv, n_act, bm)
        r_mm -= np.tensordot(r_blk, q_mm[m0:m1], axes=([2], [0]))

    with np.errstate(**_IGNORE_FP):
        r_mm *= pref_act[None, :]
        return np.einsum("pmt,pt->pm", e_3d_act, r_mm.T).reshape(n_act, n_fa, n_fb)


def _eval_grad_chunk_cpu_f64(
    l_ab: int,
    p: np.ndarray,
    p_pos: np.ndarray,
    ed_prim: np.ndarray,
    eds_prim: np.ndarray,
    shift_idx: tuple[np.ndarray, np.ndarray, np.ndarray],
    coords_mm: np.ndarray,
    q_mm: np.ndarray,
    grad_mm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate one primitive-pair chunk of QM/MM gradients in exact float64 on CPU."""

    n_p = p.shape[0]
    n_mm = q_mm.shape[0]
    n_tuv1 = _tuv_count(l_ab + 1)
    r_mm_sum = np.zeros((n_tuv1, n_p), dtype=np.float64)
    g_c_sum_per_prim = np.zeros((n_p, 3), dtype=np.float64)
    mm_chunk = max(1, _NUC_SCRATCH_CAP_BYTES // max(1, 24 * n_tuv1 * n_p))
    for m0 in range(0, n_mm, mm_chunk):
        m1 = min(n_mm, m0 + mm_chunk)
        bm = m1 - m0
        disp = (p_pos[:, None, :] - coords_mm[None, m0:m1, :]).reshape(n_p * bm, 3)
        rho = np.repeat(p, bm)
        r_blk = _coulomb_r_tensor(l_ab + 1, rho, disp).reshape(n_tuv1, n_p, bm)
        with np.errstate(**_IGNORE_FP):
            r_mm_sum -= np.tensordot(r_blk, q_mm[m0:m1], axes=([2], [0]))
            for axis in range(3):
                r_shift = r_blk[shift_idx[axis]]
                contrib_pm = np.einsum("pt,tpm->pm", ed_prim, r_shift) * q_mm[None, m0:m1]
                grad_mm[m0:m1, axis] += np.sum(contrib_pm, axis=0)
                g_c_sum_per_prim[:, axis] += np.sum(contrib_pm, axis=1)

    with np.errstate(**_IGNORE_FP):
        g_small_prim = np.einsum("gpt,tp->pg", eds_prim, r_mm_sum)
    return g_small_prim, g_c_sum_per_prim


def compute_point_charge_attraction_metal(
    field: PointChargeField,
    basis: BasisSet,
    *,
    chunk_bytes: int | None = None,
) -> np.ndarray:
    """Compute the symmetric AO point-charge attraction matrix ``V_mm`` on Metal GPU.

    Evaluates ``V_mm[mu, nu] = -sum_M q_M <mu | 1 / |r - R_M| | nu>`` using a
    dimensionless scaled Hermite recurrence with double-float charge splitting
    and accumulation over MM point charges. Automatically delegates any
    ``(l_a, l_b)`` bucket above ``MAX_METAL_EMBEDDING_L_AB`` or outside FP32
    dynamic range to exact float64 CPU evaluation.

    Args:
        field: Validated classical `PointChargeField` in Bohr.
        basis: Validated orbital `BasisSet` instance.
        chunk_bytes: Optional maximum transient Metal buffer budget per chunk in
            bytes. Uses the default 64 MiB budget when omitted.

    Returns:
        Contiguous symmetric float64 matrix of shape ``(n_ao, n_ao)`` in
        Hartree.

    Raises:
        ValueError: If ``field``, ``basis``, or ``chunk_bytes`` is invalid or
            integral evaluation produces non-finite values.
        RuntimeError: If an Apple Silicon Metal GPU is unavailable.
    """

    from mlx_atomistic.qc.embedding import PointChargeField

    if not isinstance(field, PointChargeField):
        msg = f"field must be a PointChargeField, got {type(field).__name__}"
        raise ValueError(msg)
    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    chunk_cap = _validate_chunk_bytes(
        _DEFAULT_CHUNK_BYTES if chunk_bytes is None else chunk_bytes
    )
    if not mx.metal.is_available():
        msg = "compute_point_charge_attraction_metal requires Apple Silicon Metal GPU"
        raise RuntimeError(msg)

    n_ao = basis.n_ao
    out = np.zeros((n_ao, n_ao), dtype=np.float64)
    n_mm = field.n_charges
    if n_mm == 0:
        return out

    q_mm = field.charges
    coords_mm = field.coords_bohr
    q_scale = float(np.max(np.abs(q_mm)))
    if q_scale == 0.0:
        return out
    if not math.isfinite(q_scale):
        msg = "point-charge magnitudes must be finite"
        raise ValueError(msg)

    subs = _expand_basis(basis)
    origin = np.mean(np.array([sh.center for sh in subs], dtype=np.float64), axis=0)
    mm_pos_shifted = np.ascontiguousarray(coords_mm - origin[None, :], dtype=np.float64)
    mm_fp32_ok = _fp32_safe_array(
        mm_pos_shifted, max_limit=_FP32_SAFE_COORD_MAX
    ) and _fp32_safe_array(q_mm, max_limit=_FP32_SAFE_COEFF_MAX)
    if not mm_fp32_ok:
        return compute_nuclear_matrix(q_mm, coords_mm, basis)  # type: ignore[arg-type]

    mm_max_norm = float(np.max(np.linalg.norm(mm_pos_shifted, axis=1)))
    q_norm = np.ascontiguousarray(q_mm / q_scale, dtype=np.float64)
    q_hi, q_lo = _split_f64_hi_lo(q_norm)
    buckets = _group_shell_pairs_by_l(subs)
    mm_upload_cap = max(1, (chunk_cap // 4) // 20)

    with _bounded_embedding_metal_allocator(chunk_cap), mx.stream(mx.gpu):
        preloaded_mm: tuple[mx.array, mx.array, mx.array] | None = None
        if n_mm <= mm_upload_cap:
            preloaded_mm = (
                mx.array(mm_pos_shifted.astype(np.float32).reshape(-1), dtype=mx.float32),
                mx.array(q_hi, dtype=mx.float32),
                mx.array(q_lo, dtype=mx.float32),
            )

        try:
            for (l_a, l_b), pairs in buckets.items():
                l_ab = l_a + l_b
                n_tuv = _tuv_count(l_ab)
                degs = _tuv_degrees(l_ab)
                n_fa = (2 * l_a + 1) if basis.spherical else n_cart(l_a)
                n_fb = (2 * l_b + 1) if basis.spherical else n_cart(l_b)
                n_ca = n_cart(l_a)
                n_cb = n_cart(l_b)

                max_pp_host = max(1, _NUC_SCRATCH_CAP_BYTES // max(1, 16 * n_ca * n_cb * n_tuv))
                max_pp_gpu = max(1, (chunk_cap // 4) // max(1, 8 * n_tuv))
                max_pp = min(max_pp_host, max_pp_gpu, _MAX_AO_PRIMS_PER_CHUNK_V)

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
                    with np.errstate(**_IGNORE_FP):
                        pref = (2.0 * math.pi / p) * k_ab * c_ab
                    _check_finite_array(pref, "point_charge_prefactor")

                    active_mask = pref != 0.0
                    if not np.any(active_mask):
                        continue

                    p_act = p[active_mask]
                    p_pos_act_shifted = np.ascontiguousarray(
                        p_pos[active_mask] - origin[None, :],
                        dtype=np.float64,
                    )
                    e_scaled: np.ndarray | None = None
                    use_metal = l_ab <= MAX_METAL_EMBEDDING_L_AB and _can_use_metal_chunk(
                        p_act,
                        p_pos_act_shifted,
                        mm_max_norm=mm_max_norm,
                        l_max=l_ab,
                    )
                    if use_metal:
                        with np.errstate(**_IGNORE_FP):
                            scale_p = pref[active_mask, None] * np.power(
                                2.0 * p_act[:, None],
                                0.5 * degs[None, :],
                            )
                            e_scaled = e_3d[active_mask] * scale_p[:, None, :]
                        if not bool(np.all(np.isfinite(e_scaled))):
                            use_metal = False
                            e_scaled = None

                    if use_metal:
                        assert e_scaled is not None
                        p_gpu = mx.array(p_act.astype(np.float32), dtype=mx.float32)
                        p_pos_gpu = mx.array(
                            p_pos_act_shifted.astype(np.float32).reshape(-1),
                            dtype=mx.float32,
                        )
                        try:
                            r_hat_sum = _eval_r_hat_sum_metal(
                                l_ab,
                                p_gpu,
                                p_pos_gpu,
                                p_act.shape[0],
                                mm_pos_shifted,
                                q_hi,
                                q_lo,
                                q_scale=q_scale,
                                preloaded_mm=preloaded_mm,
                                mm_upload_cap=mm_upload_cap,
                                chunk_bytes=chunk_cap,
                            )
                        finally:
                            del p_gpu, p_pos_gpu

                        with np.errstate(**_IGNORE_FP):
                            v_act = np.einsum("pmt,pt->pm", e_scaled, r_hat_sum.T).reshape(
                                -1, n_fa, n_fb
                            )
                    else:
                        v_act = _eval_v_chunk_cpu_f64(
                            l_ab,
                            p_act,
                            p_pos[active_mask],
                            e_3d[active_mask],
                            pref[active_mask],
                            coords_mm,
                            q_mm,
                            n_fa,
                            n_fb,
                        )

                    v_prim = np.zeros((n_p, n_fa, n_fb), dtype=np.float64)
                    v_prim[active_mask] = v_act
                    v_shell = np.add.reduceat(v_prim, starts, axis=0)
                    for k_sp, (ia_sh, ib_sh) in enumerate(kept):
                        sa, sb = subs[ia_sh], subs[ib_sh]
                        blk = v_shell[k_sp]
                        out[sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] = blk
                        if ia_sh != ib_sh:
                            out[sb.ao_start : sb.ao_stop, sa.ao_start : sa.ao_stop] = blk.T
        finally:
            if preloaded_mm is not None:
                del preloaded_mm

    res = np.ascontiguousarray(0.5 * out + 0.5 * out.T, dtype=np.float64)
    _check_finite_array(res, "point_charge_attraction")
    return res


def contract_point_charge_gradients_metal(
    system: MolecularSystem,
    basis: BasisSet,
    field: PointChargeField,
    density: np.ndarray,
    *,
    chunk_bytes: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Contract electronic point-charge derivatives with a density on Metal GPU.

    Evaluates both QM Pulay basis-center gradients and MM Hellmann-Feynman
    point-charge gradients using overflow-free scaled Hermite recurrences with
    double-float charge splitting and accumulation. Automatically delegates any
    bucket above ``MAX_METAL_EMBEDDING_L_AB`` or outside FP32 dynamic range to
    exact float64 CPU evaluation.

    Args:
        system: Target QM `MolecularSystem` in Bohr.
        basis: Validated orbital `BasisSet` bound to ``system``.
        field: Validated classical `PointChargeField` in Bohr.
        density: Symmetric AO density matrix ``P`` of shape ``(n_ao, n_ao)``.
        chunk_bytes: Optional maximum transient Metal buffer budget per chunk in
            bytes. Uses the default 64 MiB budget when omitted.

    Returns:
        Tuple ``(grad_qm, grad_mm)`` of contiguous float64 arrays with shapes
        ``(n_atoms, 3)`` and ``(n_mm, 3)`` in Hartree/bohr.

    Raises:
        ValueError: If any argument is invalid, mismatched, or produces
            non-finite gradient values.
        RuntimeError: If an Apple Silicon Metal GPU is unavailable.
    """

    from mlx_atomistic.qc._gto_grad_kernels import (
        _NUC_GRAD_SCRATCH_CAP_BYTES,
        _build_pair_e3d_and_grad_small,
        _collect_ao_pair_batch_grad,
        _expand_basis_grad,
        _group_shell_pairs_by_l_grad,
    )
    from mlx_atomistic.qc.embedding import PointChargeField
    from mlx_atomistic.qc.integrals import (
        _as_real_f64_contiguous,
        _validate_basis_matches_system,
    )

    _validate_basis_matches_system(system, basis, "basis")
    if not isinstance(field, PointChargeField):
        msg = f"field must be a PointChargeField, got {type(field).__name__}"
        raise ValueError(msg)
    chunk_cap = _validate_chunk_bytes(
        _DEFAULT_CHUNK_BYTES if chunk_bytes is None else chunk_bytes
    )

    n_atoms = system.n_atoms
    n_mm = field.n_charges
    n_ao = basis.n_ao
    d_raw = _as_real_f64_contiguous(density, "density")
    if d_raw.shape != (n_ao, n_ao):
        msg = f"density must have shape {(n_ao, n_ao)}, got {d_raw.shape}"
        raise ValueError(msg)
    _check_finite_array(d_raw, "density")

    if not mx.metal.is_available():
        msg = "contract_point_charge_gradients_metal requires Apple Silicon Metal GPU"
        raise RuntimeError(msg)

    grad_qm = np.zeros((n_atoms, 3), dtype=np.float64)
    grad_mm = np.zeros((n_mm, 3), dtype=np.float64)
    if n_mm == 0:
        return grad_qm, grad_mm

    d_mat = np.ascontiguousarray(0.5 * d_raw + 0.5 * d_raw.T, dtype=np.float64)
    q_mm = field.charges
    coords_mm = field.coords_bohr
    q_scale = float(np.max(np.abs(q_mm)))
    if q_scale == 0.0 or float(np.max(np.abs(d_mat))) == 0.0:
        return grad_qm, grad_mm
    if not math.isfinite(q_scale):
        msg = "point-charge magnitudes must be finite"
        raise ValueError(msg)

    subs = _expand_basis_grad(basis)
    buckets = _group_shell_pairs_by_l_grad(subs)
    origin = np.mean(np.array([sh.center for sh in subs], dtype=np.float64), axis=0)
    mm_pos_shifted = np.ascontiguousarray(coords_mm - origin[None, :], dtype=np.float64)
    mm_fp32_ok = _fp32_safe_array(
        mm_pos_shifted, max_limit=_FP32_SAFE_COORD_MAX
    ) and _fp32_safe_array(q_mm, max_limit=_FP32_SAFE_COEFF_MAX)
    if not mm_fp32_ok:
        from mlx_atomistic.qc.embedding import contract_point_charge_gradients

        return contract_point_charge_gradients(system, basis, field, d_raw, backend="cpu")

    mm_max_norm = float(np.max(np.linalg.norm(mm_pos_shifted, axis=1)))
    q_norm = np.ascontiguousarray(q_mm / q_scale, dtype=np.float64)
    q_hi, q_lo = _split_f64_hi_lo(q_norm)
    mm_upload_cap = max(1, (chunk_cap // 4) // 20)

    with _bounded_embedding_metal_allocator(chunk_cap), mx.stream(mx.gpu):
        preloaded_mm: tuple[mx.array, mx.array, mx.array] | None = None
        if n_mm <= mm_upload_cap:
            preloaded_mm = (
                mx.array(mm_pos_shifted.astype(np.float32).reshape(-1), dtype=mx.float32),
                mx.array(q_hi, dtype=mx.float32),
                mx.array(q_lo, dtype=mx.float32),
            )

        try:
            for (l_a, l_b), pairs in buckets.items():
                l_ab = l_a + l_b
                l_max = l_ab + 1
                n_tuv1 = _tuv_count(l_max)
                degs_ab = _tuv_degrees(l_ab)
                degs1 = _tuv_degrees(l_max)
                n_fa = (2 * l_a + 1) if basis.spherical else n_cart(l_a)
                n_fb = (2 * l_b + 1) if basis.spherical else n_cart(l_b)
                n_ab = n_fa * n_fb
                shift_idx = _tuv_shift_indices(l_ab)

                n_ca = n_cart(l_a)
                n_cb = n_cart(l_b)
                max_pp_host = max(
                    1,
                    _NUC_GRAD_SCRATCH_CAP_BYTES // max(1, 32 * n_ca * n_cb * n_tuv1),
                )
                max_pp_gpu = max(1, (chunk_cap // 4) // max(1, 8 * n_tuv1))
                max_pp = min(max_pp_host, max_pp_gpu, _MAX_AO_PRIMS_PER_CHUNK_GRAD)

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

                    kept, starts, alpha_all, beta_all, p, p_pos, pa, pb, k_ab, c_ab = (
                        _collect_ao_pair_batch_grad(subs, chunk_pairs, l_a, l_b, screen_tol=0.0)
                    )
                    if not kept:
                        continue

                    n_p = p.shape[0]
                    n_sp = len(kept)
                    e_3d, e_3d_ds, mask_bra = _build_pair_e3d_and_grad_small(
                        l_a,
                        l_b,
                        alpha_all,
                        beta_all,
                        p,
                        pa,
                        pb,
                        spherical_a=basis.spherical,
                        spherical_b=basis.spherical,
                    )

                    d_sp = np.empty((n_sp, n_ab), dtype=np.float64)
                    counts = np.empty(n_sp, dtype=np.intp)
                    for k_sp, (ia_sh, ib_sh) in enumerate(kept):
                        sa, sb = subs[ia_sh], subs[ib_sh]
                        weight = 1.0 if ia_sh == ib_sh else 2.0
                        d_sp[k_sp] = weight * d_mat[
                            sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop
                        ].ravel()
                        p_end = int(starts[k_sp + 1]) if k_sp + 1 < n_sp else n_p
                        counts[k_sp] = p_end - int(starts[k_sp])
                    d_prim = np.repeat(d_sp, counts, axis=0)

                    with np.errstate(**_IGNORE_FP):
                        pref = (2.0 * math.pi / p) * k_ab * c_ab
                        ed_prim = np.einsum("pm,pmt->pt", d_prim, e_3d) * pref[:, None]
                        eds_prim = np.einsum("pm,gpmt->gpt", d_prim, e_3d_ds) * pref[None, :, None]
                    _check_finite_array(ed_prim, "point_charge_ed_prim")
                    _check_finite_array(eds_prim, "point_charge_eds_prim")

                    active_qm = np.any(ed_prim != 0.0, axis=1) | np.any(
                        eds_prim != 0.0, axis=(0, 2)
                    )
                    if not np.any(active_qm):
                        continue

                    p_qm = p[active_qm]
                    p_pos_qm_shifted = np.ascontiguousarray(
                        p_pos[active_qm] - origin[None, :],
                        dtype=np.float64,
                    )
                    with np.errstate(**_IGNORE_FP):
                        pow_ed = np.power(2.0 * p_qm[:, None], 0.5 * (degs_ab[None, :] + 1))
                        pow_eds = np.power(2.0 * p_qm[:, None], 0.5 * degs1[None, :])
                        ed_scaled_qm = np.ascontiguousarray(
                            ed_prim[active_qm] * pow_ed,
                            dtype=np.float64,
                        )
                        eds_scaled_qm = np.ascontiguousarray(
                            eds_prim[:, active_qm, :] * pow_eds[None, :, :],
                            dtype=np.float64,
                        )

                    ed_ok = (
                        bool(np.all(np.isfinite(ed_scaled_qm)))
                        and bool(np.all(np.isfinite(eds_scaled_qm)))
                        and _fp32_safe_array(ed_scaled_qm, max_limit=_FP32_SAFE_COEFF_MAX)
                    )
                    use_metal = (
                        l_ab <= MAX_METAL_EMBEDDING_L_AB
                        and ed_ok
                        and _can_use_metal_chunk(
                            p_qm,
                            p_pos_qm_shifted,
                            mm_max_norm=mm_max_norm,
                            l_max=l_max,
                        )
                    )

                    if use_metal:
                        p_gpu = mx.array(p_qm.astype(np.float32), dtype=mx.float32)
                        p_pos_gpu = mx.array(
                            p_pos_qm_shifted.astype(np.float32).reshape(-1),
                            dtype=mx.float32,
                        )
                        try:
                            r_hat_sum = _eval_r_hat_sum_metal(
                                l_max,
                                p_gpu,
                                p_pos_gpu,
                                p_qm.shape[0],
                                mm_pos_shifted,
                                q_hi,
                                q_lo,
                                q_scale=q_scale,
                                preloaded_mm=preloaded_mm,
                                mm_upload_cap=mm_upload_cap,
                                chunk_bytes=chunk_cap,
                            )

                            g_c_act = np.empty((p_qm.shape[0], 3), dtype=np.float64)
                            with np.errstate(**_IGNORE_FP):
                                for axis in range(3):
                                    g_c_act[:, axis] = -np.einsum(
                                        "pt,tp->p",
                                        ed_scaled_qm,
                                        r_hat_sum[shift_idx[axis]],
                                    )
                                g_small_act = np.einsum("gpt,tp->pg", eds_scaled_qm, r_hat_sum)

                            g_c_sum_per_prim = np.zeros((n_p, 3), dtype=np.float64)
                            g_small_prim = np.zeros((n_p, 3), dtype=np.float64)
                            g_c_sum_per_prim[active_qm] = g_c_act
                            g_small_prim[active_qm] = g_small_act

                            mm_sub = np.any(ed_scaled_qm != 0.0, axis=1)
                            if np.any(mm_sub):
                                preloaded_mm_pos = (
                                    preloaded_mm[0] if preloaded_mm is not None else None
                                )
                                if bool(np.all(mm_sub)):
                                    grad_mm += _eval_grad_mm_metal(
                                        l_ab,
                                        p_gpu,
                                        p_pos_gpu,
                                        ed_scaled_qm,
                                        mm_pos_shifted,
                                        q_mm,
                                        preloaded_mm_pos=preloaded_mm_pos,
                                        mm_upload_cap=mm_upload_cap,
                                        chunk_bytes=chunk_cap,
                                    )
                                else:
                                    p_mm_gpu = mx.array(
                                        p_qm[mm_sub].astype(np.float32),
                                        dtype=mx.float32,
                                    )
                                    p_pos_mm_gpu = mx.array(
                                        p_pos_qm_shifted[mm_sub].astype(np.float32).reshape(-1),
                                        dtype=mx.float32,
                                    )
                                    try:
                                        grad_mm += _eval_grad_mm_metal(
                                            l_ab,
                                            p_mm_gpu,
                                            p_pos_mm_gpu,
                                            ed_scaled_qm[mm_sub],
                                            mm_pos_shifted,
                                            q_mm,
                                            preloaded_mm_pos=preloaded_mm_pos,
                                            mm_upload_cap=mm_upload_cap,
                                            chunk_bytes=chunk_cap,
                                        )
                                    finally:
                                        del p_mm_gpu, p_pos_mm_gpu
                        finally:
                            del p_gpu, p_pos_gpu
                    else:
                        g_small_prim, g_c_sum_per_prim = _eval_grad_chunk_cpu_f64(
                            l_ab,
                            p,
                            p_pos,
                            ed_prim,
                            eds_prim,
                            shift_idx,
                            coords_mm,
                            q_mm,
                            grad_mm,
                        )

                    with np.errstate(**_IGNORE_FP):
                        g_a_prim = np.where(
                            mask_bra[:, None],
                            g_small_prim,
                            -(g_small_prim + g_c_sum_per_prim),
                        )
                    g_a_sh = np.add.reduceat(g_a_prim, starts, axis=0)
                    g_c_sh = np.add.reduceat(g_c_sum_per_prim, starts, axis=0)
                    g_b_sh = -(g_a_sh + g_c_sh)
                    for k_sp, (ia_sh, ib_sh) in enumerate(kept):
                        grad_qm[subs[ia_sh].atom_index] += g_a_sh[k_sp]
                        grad_qm[subs[ib_sh].atom_index] += g_b_sh[k_sp]
        finally:
            if preloaded_mm is not None:
                del preloaded_mm

    _check_finite_array(grad_qm, "point_charge_qm_gradient")
    _check_finite_array(grad_mm, "point_charge_mm_gradient")
    return grad_qm, grad_mm
