"""Metal-native Ozaki-II FP64 and mixed-precision FP32 RI-MP2 kernels."""

from __future__ import annotations

import math
import os
import platform
import sys
import time
from dataclasses import dataclass
from functools import cache
from typing import Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._ozaki import GemmInfo
from mlx_atomistic._ozaki import metal as _ozaki_metal
from mlx_atomistic._ozaki.policy import (
    HEADROOM,
    MAX_WORKSPACE,
    SLAB_K,
    Hardware,
    blas_provider,
    choose_prefix,
)
from mlx_atomistic._ozaki.tiles import GROUP, TILE_K, _padded
from mlx_atomistic._ozaki.workspace import input_usage, tile_usage
from mlx_atomistic.qc._backend import (
    bounded_qc_allocator,
    ensure_metal_fp32_available,
    ensure_ozaki_available,
    max_width_for_ozaki,
    ozaki_effective_budget,
    ozaki_gemm_fits,
    ozaki_operands_safe,
    ozaki_tile_dims,
    qc_gemm,
)

_MAX_REDUCE_GROUPS = 512
_PACK_CAP_BYTES = 4 << 30
_FP32_CAP_BYTES = 4 << 30
_FP32_BATCH_BLOCKS = 2
_COULOMB_DF64_SLAB_CAP_BYTES = 256 << 20
_OZAKI_HALF_TRANSFORM_CAP_BYTES = 128 << 20
_RI_B_CONTRACT_CAP_BYTES = 256 << 20

_TRANSPOSE_PLANES_SOURCE = """
    threadgroup char tile[16][17];
    const uint p = threadgroup_position_in_grid.z;
    const uint m = uint(dims[1]);
    const uint k = uint(dims[2]);
    const uint tx = thread_position_in_threadgroup.x;
    const uint ty = thread_position_in_threadgroup.y;
    const uint col_in = threadgroup_position_in_grid.x * 16u + tx;
    const uint row_in = threadgroup_position_in_grid.y * 16u + ty;
    const size_t plane_off = size_t(p) * size_t(m) * size_t(k);
    if (row_in < m && col_in < k) {
        tile[ty][tx] = src[plane_off + size_t(row_in) * size_t(k) + size_t(col_in)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint col_out = threadgroup_position_in_grid.y * 16u + tx;
    const uint row_out = threadgroup_position_in_grid.x * 16u + ty;
    if (row_out < k && col_out < m) {
        dst[plane_off + size_t(row_out) * size_t(m) + size_t(col_out)] = tile[tx][ty];
    }
"""

_DF_HEADER = """
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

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

inline float2 df_sub(float2 a, float2 b) {
    return df_add(a, float2(-b.x, -b.y));
}

inline float2 df_mul(float2 a, float2 b) {
    float2 p = df_two_prod(a.x, b.x);
    p.y = metal::precise::fma(a.x, b.y, p.y);
    p.y = metal::precise::fma(a.y, b.x, p.y);
    return df_two_sum(p.x, p.y);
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

inline float2 df_decode_f64(uint lo, uint hi) {
    const uint sign = hi >> 31u;
    const uint exp_field = (hi >> 20u) & 0x7ffu;
    const uint frac_hi = hi & 0xfffffu;
    if (exp_field == 2047u) {
        if ((frac_hi | lo) != 0u) {
            return float2(as_type<float>(0x7fc00000u), 0.0f);
        }
        return float2(as_type<float>((sign << 31u) | 0x7f800000u), 0.0f);
    }
    if (exp_field < 897u) {
        return float2(0.0f, 0.0f);
    }
    if (exp_field > 1142u) {
        return float2(as_type<float>((sign << 31u) | 0x7f800000u), 0.0f);
    }
    const uint f32_exp = exp_field - 896u;
    const uint top23 = (frac_hi << 3u) | (lo >> 29u);
    const float df_hi = as_type<float>((sign << 31u) | (f32_exp << 23u) | top23);
    const uint rem29 = lo & 0x1fffffffu;
    float df_lo = 0.0f;
    if (rem29 != 0u) {
        const uint rb = as_type<uint>(float(rem29));
        const int lo_exp = int((rb >> 23u) & 0xffu) + int(exp_field) - 1075;
        if (lo_exp >= 1) {
            df_lo = as_type<float>((sign << 31u) | (uint(lo_exp) << 23u) | (rb & 0x7fffffu));
        }
    }
    return df_two_sum(df_hi, df_lo);
}

inline float2 df_from_u64_scaled(ulong mag, int exp_lsb, uint sign) {
    if (mag == ulong(0)) {
        return float2(0.0f, 0.0f);
    }
    const uint lz = uint(metal::clz(mag));
    const ulong norm = mag << lz;
    const int exp_unbiased = exp_lsb + 63 - int(lz);
    const int f32_exp = exp_unbiased + 127;
    if (f32_exp <= 0) {
        return float2(0.0f, 0.0f);
    }
    if (f32_exp >= 255) {
        return float2(as_type<float>((sign << 31u) | 0x7f800000u), 0.0f);
    }
    const uint top23 = uint((norm >> 40u) & ulong(0x7fffff));
    const float df_hi = as_type<float>((sign << 31u) | (uint(f32_exp) << 23u) | top23);
    const ulong rem40 = norm & ulong(0xffffffffff);
    float df_lo = 0.0f;
    if (rem40 != ulong(0)) {
        const uint lz_r = uint(metal::clz(rem40));
        const ulong norm_r = rem40 << lz_r;
        ulong top24_r = norm_r >> 40u;
        const ulong round_bit = (norm_r >> 39u) & ulong(1);
        const ulong sticky = (norm_r & ulong(0x7fffffffff)) != ulong(0) ? ulong(1) : ulong(0);
        if (round_bit != ulong(0) && (sticky != ulong(0) || (top24_r & ulong(1)) != ulong(0))) {
            top24_r += ulong(1);
        }
        int exp_r = exp_unbiased - int(lz_r);
        if (top24_r == (ulong(1) << 24u)) {
            top24_r >>= 1u;
            exp_r += 1;
        }
        const int lo_f32_exp = exp_r + 127;
        if (lo_f32_exp >= 1 && lo_f32_exp < 255) {
            df_lo = as_type<float>(
                (sign << 31u) | (uint(lo_f32_exp) << 23u) | uint(top24_r & ulong(0x7fffff))
            );
        }
    }
    return df_two_sum(df_hi, df_lo);
}

inline float2 df_sub_f64_words(uint2 w1, uint2 w2) {
    const uint s1 = w1.y >> 31u;
    const uint e1 = (w1.y >> 20u) & 0x7ffu;
    const uint f1 = w1.y & 0xfffffu;
    const uint s2 = w2.y >> 31u;
    const uint e2 = (w2.y >> 20u) & 0x7ffu;
    const uint f2 = w2.y & 0xfffffu;
    const int de = int(e1) - int(e2);
    if (e1 == 2047u || e2 == 2047u || e1 == 0u || e2 == 0u || s1 != s2 || de < -1 || de > 1) {
        return df_sub(df_decode_f64(w1.x, w1.y), df_decode_f64(w2.x, w2.y));
    }
    ulong m1 = (ulong(1) << 52u) | (ulong(f1) << 32u) | ulong(w1.x);
    ulong m2 = (ulong(1) << 52u) | (ulong(f2) << 32u) | ulong(w2.x);
    int base_exp;
    if (e1 == e2) {
        base_exp = int(e1) - 1075;
    } else if (e1 == e2 + 1u) {
        m1 <<= 1u;
        base_exp = int(e2) - 1075;
    } else {
        m2 <<= 1u;
        base_exp = int(e1) - 1075;
    }
    if (m1 >= m2) {
        return df_from_u64_scaled(m1 - m2, base_exp, s1);
    }
    return df_from_u64_scaled(m2 - m1, base_exp, s1 ^ 1u);
}

inline uint2 decode_tri(uint t) {
    float f = (sqrt(8.0f * float(t) + 1.0f) - 1.0f) * 0.5f;
    uint r = f > 0.0f ? uint(f) : 0u;
    while (((r + 1u) * (r + 2u)) >> 1u <= t) ++r;
    while ((r * (r + 1u)) >> 1u > t) --r;
    uint c = t - ((r * (r + 1u)) >> 1u);
    return uint2(c, r);
}
"""

_MP2_REDUCE_BODY_TEMPLATE = """
    threadgroup float2 tile_t[16][17];
    threadgroup float2 s_ea[16];
    threadgroup float2 s_eb[16];
    threadgroup float2 s_os[256];
    threadgroup float2 s_ss[256];

    const uint padded_n = uint(dims[0]);
    const uint bj = uint(dims[2]);
    const uint n_virt = uint(dims[3]);
    const uint is_diag_block = uint(dims[4]);
    const uint n_ab_tiles = uint(dims[6]);
    const uint n_ij_pairs = uint(dims[7]);
    const uint i0 = uint(dims[8]);
    const uint j0 = uint(dims[9]);
    const uint num_groups = uint(dims[10]);

    const uint tx = thread_position_in_threadgroup.x;
    const uint ty = thread_position_in_threadgroup.y;
    const uint tid = ty * 16u + tx;
    const uint gid = threadgroup_position_in_grid.x;
    const uint total_work = n_ij_pairs * n_ab_tiles;

    float2 os_acc = float2(0.0f, 0.0f);
    float2 ss_acc = float2(0.0f, 0.0f);

    for (uint work_id = gid; work_id < total_work; work_id += num_groups) {
        const uint ij_idx = work_id / n_ab_tiles;
        const uint ab_idx = work_id - ij_idx * n_ab_tiles;
        uint li;
        uint lj;
        if (is_diag_block != 0u) {
            uint2 ij = decode_tri(ij_idx);
            li = ij.x;
            lj = ij.y;
        } else {
            li = ij_idx / bj;
            lj = ij_idx - li * bj;
        }
        const uint2 ab = decode_tri(ab_idx);
        const uint a0 = ab.x * 16u;
        const uint b0 = ab.y * 16u;
        const bool same_occ = (is_diag_block != 0u) && (li == lj);

        if (ty == 0u) {
            const uint aa = a0 + tx;
            s_ea[tx] = aa < n_virt
                ? float2(eps_vir[2u * aa], eps_vir[2u * aa + 1u])
                : float2(0.0f, 0.0f);
        }
        if (ty == 1u) {
            const uint bb = b0 + tx;
            s_eb[tx] = bb < n_virt
                ? float2(eps_vir[2u * bb], eps_vir[2u * bb + 1u])
                : float2(0.0f, 0.0f);
        }

        if (!same_occ) {
            const uint bt_row = b0 + ty;
            const uint at_col = a0 + tx;
            if (bt_row < n_virt && at_col < n_virt) {
                const size_t idx2 = size_t(li * n_virt + bt_row) * size_t(padded_n)
                    + size_t(lj * n_virt + at_col);
                tile_t[ty][tx] = __LOAD_EXPR__(idx2);
            } else {
                tile_t[ty][tx] = float2(0.0f, 0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint a = a0 + ty;
        const uint b = b0 + tx;
        if (a < n_virt && b < n_virt && a <= b) {
            const size_t idx1 = size_t(li * n_virt + a) * size_t(padded_n)
                + size_t(lj * n_virt + b);
            const float2 v1 = __LOAD_EXPR__(idx1);
            const uint gi = i0 + li;
            const uint gj = j0 + lj;
            const float2 eps_i = float2(eps_occ[2u * gi], eps_occ[2u * gi + 1u]);
            const float2 eps_j = float2(eps_occ[2u * gj], eps_occ[2u * gj + 1u]);
            const float2 denom = df_sub(df_add(eps_i, eps_j), df_add(s_ea[ty], s_eb[tx]));
            const float2 inv_d = df_div(float2(1.0f, 0.0f), denom);
            if (same_occ) {
                const float2 sq1 = df_mul(v1, v1);
                const float2 term = (a == b) ? sq1 : float2(2.0f * sq1.x, 2.0f * sq1.y);
                os_acc = df_add(os_acc, df_mul(term, inv_d));
            } else if (a == b) {
                const float2 sq1 = df_mul(v1, v1);
                os_acc = df_add(os_acc, df_mul(float2(2.0f * sq1.x, 2.0f * sq1.y), inv_d));
            } else {
                const float2 v2 = tile_t[tx][ty];
                const float2 sq1 = df_mul(v1, v1);
                const float2 sq2 = df_mul(v2, v2);
                const float2 os_sum = df_add(sq1, sq2);
                os_acc = df_add(os_acc, df_mul(float2(2.0f * os_sum.x, 2.0f * os_sum.y), inv_d));
                const float2 diff = df_sub(v1, v2);
                const float2 ss_sq = df_mul(diff, diff);
                ss_acc = df_add(ss_acc, df_mul(float2(2.0f * ss_sq.x, 2.0f * ss_sq.y), inv_d));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    s_os[tid] = os_acc;
    s_ss[tid] = ss_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            s_os[tid] = df_add(s_os[tid], s_os[tid + stride]);
            s_ss[tid] = df_add(s_ss[tid], s_ss[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        partials[4u * gid + 0u] = s_os[0].x;
        partials[4u * gid + 1u] = s_os[0].y;
        partials[4u * gid + 2u] = s_ss[0].x;
        partials[4u * gid + 3u] = s_ss[0].y;
    }
"""

_MP2_REDUCE_U64_SOURCE = """
    threadgroup uint2 tile_t[16][17];
    threadgroup float2 s_ea[16];
    threadgroup float2 s_eb[16];
    threadgroup float2 s_os[256];
    threadgroup float2 s_ss[256];

    const uint padded_n = uint(dims[0]);
    const uint bj = uint(dims[2]);
    const uint n_virt = uint(dims[3]);
    const uint is_diag_block = uint(dims[4]);
    const uint n_ab_tiles = uint(dims[6]);
    const uint n_ij_pairs = uint(dims[7]);
    const uint i0 = uint(dims[8]);
    const uint j0 = uint(dims[9]);
    const uint num_groups = uint(dims[10]);

    const uint tx = thread_position_in_threadgroup.x;
    const uint ty = thread_position_in_threadgroup.y;
    const uint tid = ty * 16u + tx;
    const uint gid = threadgroup_position_in_grid.x;
    const uint total_work = n_ij_pairs * n_ab_tiles;

    float2 os_acc = float2(0.0f, 0.0f);
    float2 ss_acc = float2(0.0f, 0.0f);

    for (uint work_id = gid; work_id < total_work; work_id += num_groups) {
        const uint ij_idx = work_id / n_ab_tiles;
        const uint ab_idx = work_id - ij_idx * n_ab_tiles;
        uint li;
        uint lj;
        if (is_diag_block != 0u) {
            uint2 ij = decode_tri(ij_idx);
            li = ij.x;
            lj = ij.y;
        } else {
            li = ij_idx / bj;
            lj = ij_idx - li * bj;
        }
        const uint2 ab = decode_tri(ab_idx);
        const uint a0 = ab.x * 16u;
        const uint b0 = ab.y * 16u;
        const bool same_occ = (is_diag_block != 0u) && (li == lj);

        if (ty == 0u) {
            const uint aa = a0 + tx;
            s_ea[tx] = aa < n_virt
                ? float2(eps_vir[2u * aa], eps_vir[2u * aa + 1u])
                : float2(0.0f, 0.0f);
        }
        if (ty == 1u) {
            const uint bb = b0 + tx;
            s_eb[tx] = bb < n_virt
                ? float2(eps_vir[2u * bb], eps_vir[2u * bb + 1u])
                : float2(0.0f, 0.0f);
        }

        if (!same_occ) {
            const uint bt_row = b0 + ty;
            const uint at_col = a0 + tx;
            if (bt_row < n_virt && at_col < n_virt) {
                const size_t idx2 = size_t(li * n_virt + bt_row) * size_t(padded_n)
                    + size_t(lj * n_virt + at_col);
                tile_t[ty][tx] = uint2(data[2u * idx2], data[2u * idx2 + 1u]);
            } else {
                tile_t[ty][tx] = uint2(0u, 0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint a = a0 + ty;
        const uint b = b0 + tx;
        if (a < n_virt && b < n_virt && a <= b) {
            const size_t idx1 = size_t(li * n_virt + a) * size_t(padded_n)
                + size_t(lj * n_virt + b);
            const uint2 w1 = uint2(data[2u * idx1], data[2u * idx1 + 1u]);
            const float2 v1 = df_decode_f64(w1.x, w1.y);
            const uint gi = i0 + li;
            const uint gj = j0 + lj;
            const float2 eps_i = float2(eps_occ[2u * gi], eps_occ[2u * gi + 1u]);
            const float2 eps_j = float2(eps_occ[2u * gj], eps_occ[2u * gj + 1u]);
            const float2 denom = df_sub(df_add(eps_i, eps_j), df_add(s_ea[ty], s_eb[tx]));
            const float2 inv_d = df_div(float2(1.0f, 0.0f), denom);
            if (same_occ) {
                const float2 sq1 = df_mul(v1, v1);
                const float2 term = (a == b) ? sq1 : float2(2.0f * sq1.x, 2.0f * sq1.y);
                os_acc = df_add(os_acc, df_mul(term, inv_d));
            } else if (a == b) {
                const float2 sq1 = df_mul(v1, v1);
                os_acc = df_add(os_acc, df_mul(float2(2.0f * sq1.x, 2.0f * sq1.y), inv_d));
            } else {
                const uint2 w2 = tile_t[tx][ty];
                const float2 v2 = df_decode_f64(w2.x, w2.y);
                const float2 sq1 = df_mul(v1, v1);
                const float2 sq2 = df_mul(v2, v2);
                const float2 os_sum = df_add(sq1, sq2);
                os_acc = df_add(os_acc, df_mul(float2(2.0f * os_sum.x, 2.0f * os_sum.y), inv_d));
                const float2 diff = df_sub_f64_words(w1, w2);
                const float2 ss_sq = df_mul(diff, diff);
                ss_acc = df_add(ss_acc, df_mul(float2(2.0f * ss_sq.x, 2.0f * ss_sq.y), inv_d));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    s_os[tid] = os_acc;
    s_ss[tid] = ss_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            s_os[tid] = df_add(s_os[tid], s_os[tid + stride]);
            s_ss[tid] = df_add(s_ss[tid], s_ss[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        partials[4u * gid + 0u] = s_os[0].x;
        partials[4u * gid + 1u] = s_os[0].y;
        partials[4u * gid + 2u] = s_ss[0].x;
        partials[4u * gid + 3u] = s_ss[0].y;
    }
"""

_MP2_REDUCE_F32_SOURCE = _MP2_REDUCE_BODY_TEMPLATE.replace(
    "__LOAD_EXPR__(idx2)",
    "float2(data[idx2], 0.0f)",
).replace(
    "__LOAD_EXPR__(idx1)",
    "float2(data[idx1], 0.0f)",
)

_COULOMB_VAUX_DF64_SOURCE = """
    threadgroup float2 s_buf[256];
    const uint bp = uint(dims[0]);
    const uint n_ao2 = uint(dims[1]);
    const uint tid = thread_position_in_threadgroup.x;
    const uint p = threadgroup_position_in_grid.y;
    if (p >= bp) {
        return;
    }
    const size_t row_off = size_t(p) * size_t(n_ao2);
    float2 acc = float2(0.0f, 0.0f);
    for (uint idx = tid; idx < n_ao2; idx += 256u) {
        const size_t pos = row_off + size_t(idx);
        const float2 b_val = float2(b_hi[pos], b_lo[pos]);
        const float2 d_val = float2(d_hi[size_t(idx)], d_lo[size_t(idx)]);
        acc = df_add(acc, df_mul(b_val, d_val));
    }
    s_buf[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            s_buf[tid] = df_add(s_buf[tid], s_buf[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        v_hi[size_t(p)] = s_buf[0].x;
        v_lo[size_t(p)] = s_buf[0].y;
    }
"""

_COULOMB_J_DF64_SOURCE = """
    const uint bp = uint(dims[0]);
    const uint n_ao2 = uint(dims[1]);
    const uint idx = thread_position_in_grid.x;
    if (idx >= n_ao2) {
        return;
    }
    float2 acc = float2(0.0f, 0.0f);
    for (uint p = 0u; p < bp; ++p) {
        const size_t pos = size_t(p) * size_t(n_ao2) + size_t(idx);
        const float2 b_val = float2(b_hi[pos], b_lo[pos]);
        const float2 v_val = float2(v_hi[size_t(p)], v_lo[size_t(p)]);
        acc = df_add(acc, df_mul(b_val, v_val));
    }
    j_hi[size_t(idx)] = acc.x;
    j_lo[size_t(idx)] = acc.y;
"""


_MPP_FP32_HEADER = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_MPP_FP32_BODY_TEMPLATE = """
    const uint3 tile = threadgroup_position_in_grid;
    const int M = dims[0], N = dims[1], K = dims[2];
    const int row = int(tile.y) * __RM__, col = int(tile.x) * 64;
    using Ext = dextents<int, 2>;
    tensor<device float, Ext, tensor_inline> a(const_cast<device float*>(lhs), Ext(K, M));
    tensor<device float, Ext, tensor_inline> b(const_cast<device float*>(rhs), Ext(K, N));
    tensor<device float, Ext, tensor_inline> c(out, Ext(N, M));
    constexpr auto desc = matmul2d_descriptor(
        __RM__, 64, static_cast<int>(metal::dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sa = a.slice<metal::dynamic_extent, __RM__>(0, row);
    auto sb = b.slice<metal::dynamic_extent, 64>(0, col);
    auto sc = c.slice<64, __RM__>(col, row);
    op.run(sa, sb, sc);
"""


@cache
def _mpp_fp32_kernel(rows_per_group: int):
    return mx.fast.metal_kernel(
        name=f"qc_fp32_matmul_mpp_{rows_per_group}_64",
        input_names=["lhs", "rhs", "dims"],
        output_names=["out"],
        header=_MPP_FP32_HEADER,
        source=_MPP_FP32_BODY_TEMPLATE.replace("__RM__", str(rows_per_group)),
    )


def _supports_mpp_fp32_gpu() -> bool:
    """Check the exact FP32 MPP path independently of Ozaki's integer products."""
    if sys.platform != "darwin" or not mx.metal.is_available():
        return False
    info = mx.device_info(mx.gpu)
    name = info.get("device_name", "")
    arch = info.get("architecture", "")
    recognized = (
        name in {"Apple M5", "Apple M5 Pro", "Apple M5 Max"}
        and arch.startswith("applegpu_g17")
        and not os.environ.get("MLX_METAL_GPU_ARCH")
    )
    major = platform.mac_ver()[0].partition(".")[0]
    macos_major = int(major) if major.isdecimal() else 0
    return recognized and macos_major >= 26


def _supports_mpp_fp32() -> bool:
    return mx.default_device().type == mx.DeviceType.gpu and _supports_mpp_fp32_gpu()


def _block_matmul_gpu(a: mx.array, b: mx.array) -> mx.array:
    return mx.block_masked_mm(a, b, block_size=32, mask_out=mx.ones((1, 1), dtype=mx.bool_))


@cache
def _mp2_gpu_uses_block_matmul() -> bool:
    """Probe directly on ``mx.gpu`` whether ``mx.matmul`` applies TF32 rounding."""

    with mx.stream(mx.gpu):
        x = mx.full((64, 128), 1.0 + 2.0**-12, dtype=mx.float32)
        weight = mx.ones((128, 128), dtype=mx.float32)
        expected = 128.03125
        probe = mx.matmul(x, mx.swapaxes(weight, 0, 1))[0, 0]
        mx.eval(probe)
        if probe.item() == expected:
            return False
        probe_blk = _block_matmul_gpu(x, mx.swapaxes(weight, 0, 1))[0, 0]
        mx.eval(probe_blk)
        if probe_blk.item() != expected:
            msg = (
                "MLX did not preserve FP32 matrix products on Metal GPU. "
                "Restart with MLX_ENABLE_TF32=0."
            )
            raise RuntimeError(msg)
        return True


def _mp2_gpu_matmul_fp32(a: mx.array, b: mx.array) -> mx.array:
    """Multiply FP32 arrays on ``mx.gpu`` without TF32 rounding."""

    return _block_matmul_gpu(a, b) if _mp2_gpu_uses_block_matmul() else mx.matmul(a, b)


def _fp32_padded_extent(size: int) -> int:
    return _padded(size, 128) if size > 64 else _padded(size, 64)


@cache
def _transpose_planes_kernel():
    return mx.fast.metal_kernel(
        name="qc_ozaki_transpose_planes",
        input_names=["src", "dims"],
        output_names=["dst"],
        source=_TRANSPOSE_PLANES_SOURCE,
    )


@cache
def _mp2_reduce_u64_kernel():
    return mx.fast.metal_kernel(
        name="qc_mp2_reduce_u64",
        input_names=["data", "eps_occ", "eps_vir", "dims"],
        output_names=["partials"],
        header=_DF_HEADER,
        source=_MP2_REDUCE_U64_SOURCE,
    )


@cache
def _mp2_reduce_f32_kernel():
    return mx.fast.metal_kernel(
        name="qc_mp2_reduce_f32",
        input_names=["data", "eps_occ", "eps_vir", "dims"],
        output_names=["partials"],
        header=_DF_HEADER,
        source=_MP2_REDUCE_F32_SOURCE,
    )


@cache
def _coulomb_vaux_df64_kernel():
    return mx.fast.metal_kernel(
        name="qc_coulomb_vaux_df64",
        input_names=["b_hi", "b_lo", "d_hi", "d_lo", "dims"],
        output_names=["v_hi", "v_lo"],
        header=_DF_HEADER,
        source=_COULOMB_VAUX_DF64_SOURCE,
    )


@cache
def _coulomb_j_df64_kernel():
    return mx.fast.metal_kernel(
        name="qc_coulomb_j_df64",
        input_names=["b_hi", "b_lo", "v_hi", "v_lo", "dims"],
        output_names=["j_hi", "j_lo"],
        header=_DF_HEADER,
        source=_COULOMB_J_DF64_SOURCE,
    )


def _split_f64_hi_lo(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.ascontiguousarray(values, dtype=np.float64)
    hi = arr.astype(np.float32)
    lo = (arr - hi.astype(np.float64)).astype(np.float32)
    return hi, lo


def _gpu_coulomb_df64(
    b_hi: mx.array,
    b_lo: mx.array,
    d_hi: mx.array,
    d_lo: mx.array,
    n_ao: int,
) -> np.ndarray:
    """Evaluate a double-float Coulomb slab ``(B @ d) @ B`` on Metal GPU.

    Args:
        b_hi: High float32 part of the auxiliary slab with shape
            ``(bp, n_ao * n_ao)`` or ``(bp, n_ao, n_ao)``.
        b_lo: Low float32 residual of the auxiliary slab matching ``b_hi``.
        d_hi: High float32 part of the AO density with ``n_ao * n_ao`` elements.
        d_lo: Low float32 residual of the AO density matching ``d_hi``.
        n_ao: Number of atomic orbitals.

    Returns:
        Host float64 Coulomb slab contribution of shape ``(n_ao, n_ao)``.
    """

    bp = int(b_hi.shape[0])
    n_ao2 = n_ao * n_ao
    if bp == 0 or n_ao2 == 0:
        return np.zeros((n_ao, n_ao), dtype=np.float64)
    b_hi_2d = b_hi if b_hi.ndim == 2 else mx.reshape(b_hi, (bp, n_ao2))
    b_lo_2d = b_lo if b_lo.ndim == 2 else mx.reshape(b_lo, (bp, n_ao2))
    d_hi_1d = d_hi if d_hi.ndim == 1 else mx.reshape(d_hi, (n_ao2,))
    d_lo_1d = d_lo if d_lo.ndim == 1 else mx.reshape(d_lo, (n_ao2,))
    dims = mx.array([bp, n_ao2, 0, 0, 0, 0, 0, 0], dtype=mx.int32)
    v_hi, v_lo = _coulomb_vaux_df64_kernel()(
        inputs=[b_hi_2d, b_lo_2d, d_hi_1d, d_lo_1d, dims],
        output_shapes=[(bp,), (bp,)],
        output_dtypes=[mx.float32, mx.float32],
        grid=(256, bp, 1),
        threadgroup=(256, 1, 1),
        stream=mx.gpu,
    )
    j_hi, j_lo = _coulomb_j_df64_kernel()(
        inputs=[b_hi_2d, b_lo_2d, v_hi, v_lo, dims],
        output_shapes=[(n_ao2,), (n_ao2,)],
        output_dtypes=[mx.float32, mx.float32],
        grid=(_padded(n_ao2, 256), 1, 1),
        threadgroup=(256, 1, 1),
        stream=mx.gpu,
    )
    mx.eval(j_hi, j_lo)
    j_blk = (
        np.asarray(j_hi, dtype=np.float32).astype(np.float64)
        + np.asarray(j_lo, dtype=np.float32).astype(np.float64)
    ).reshape(n_ao, n_ao)
    del v_hi, v_lo, j_hi, j_lo
    return j_blk


def build_coulomb_metal_df64(
    b_tensor: np.ndarray,
    density: np.ndarray,
) -> np.ndarray:
    """Build the AO Coulomb matrix ``J`` in ~48-bit double-float on Metal.

    Streams auxiliary slabs through ``qc_coulomb_vaux_df64`` and
    ``qc_coulomb_j_df64`` within a 256 MiB scratch budget. Double-float
    arithmetic provides ~48 bits of mantissa (~1e-14 relative accuracy) rather
    than full 53-bit binary64. Exact power-of-two scaling keeps density and
    auxiliary slabs in ``[0.5, 1.0)``, and slabs with extreme scale or wide
    per-row dynamic range fall back to exact float64 CPU BLAS-2 to avoid
    float32 overflow or subnormal underflow.

    Args:
        b_tensor: Three-center RI factor of shape ``(n_aux, n_ao, n_ao)``.
        density: Symmetric AO density matrix of shape ``(n_ao, n_ao)``.

    Returns:
        Contiguous symmetric float64 Coulomb matrix of shape ``(n_ao, n_ao)``.

    Raises:
        RuntimeError: If an Apple Silicon Metal GPU is unavailable when Metal
            execution is required.
    """

    n_aux, n_ao, _ = b_tensor.shape
    if n_aux == 0 or n_ao == 0:
        return np.zeros((n_ao, n_ao), dtype=np.float64)

    d_flat = np.ascontiguousarray(density, dtype=np.float64).ravel()
    with np.errstate(over="ignore", invalid="ignore"):
        d_max = float(np.max(np.abs(d_flat)))
    if d_max == 0.0:
        return np.zeros((n_ao, n_ao), dtype=np.float64)
    if not np.isfinite(d_max) or d_max > 1e150 or d_max < 1e-150:
        with np.errstate(over="ignore", invalid="ignore"):
            b_flat = b_tensor.reshape(n_aux, n_ao * n_ao)
            v_aux = b_flat @ d_flat
            coul = (v_aux @ b_flat).reshape(n_ao, n_ao)
        return np.ascontiguousarray(0.5 * coul + 0.5 * coul.T, dtype=np.float64)

    if not mx.metal.is_available():
        msg = "build_coulomb_metal_df64 requires Apple Silicon Metal GPU"
        raise RuntimeError(msg)

    _, d_exp_raw = math.frexp(d_max)
    d_exp = d_exp_raw
    d_scaled = d_flat * math.ldexp(1.0, -d_exp) if d_exp != 0 else d_flat
    d_hi_np, d_lo_np = _split_f64_hi_lo(d_scaled)

    n_ao2 = n_ao * n_ao
    bytes_per_p = max(1, 16 * n_ao2)
    p_blk = max(1, min(n_aux, _COULOMB_DF64_SLAB_CAP_BYTES // bytes_per_p))
    coulomb = np.zeros((n_ao, n_ao), dtype=np.float64)

    with bounded_qc_allocator(), mx.stream(mx.gpu):
        d_hi = mx.array(d_hi_np, dtype=mx.float32)
        d_lo = mx.array(d_lo_np, dtype=mx.float32)
        mx.eval(d_hi, d_lo)
        try:
            for p0 in range(0, n_aux, p_blk):
                p1 = min(n_aux, p0 + p_blk)
                bp = p1 - p0
                b_slab = b_tensor[p0:p1].reshape(bp, n_ao2)
                with np.errstate(over="ignore", invalid="ignore"):
                    row_max = np.max(np.abs(b_slab), axis=1)
                    b_max = float(np.max(row_max))
                if b_max == 0.0:
                    continue
                nz_rows = row_max > 0.0
                row_min_nz = float(np.min(row_max[nz_rows])) if np.any(nz_rows) else b_max
                if (
                    not np.isfinite(b_max)
                    or b_max > 1e150
                    or b_max < 1e-150
                    or row_min_nz < b_max * 1e-12
                ):
                    with np.errstate(over="ignore", invalid="ignore"):
                        v_cpu = b_slab @ d_flat
                        coulomb += (v_cpu @ b_slab).reshape(n_ao, n_ao)
                    continue
                _, b_exp_raw = math.frexp(b_max)
                b_exp = b_exp_raw
                b_scaled = b_slab * math.ldexp(1.0, -b_exp) if b_exp != 0 else b_slab
                b_hi_np, b_lo_np = _split_f64_hi_lo(b_scaled)
                b_hi = mx.array(b_hi_np, dtype=mx.float32)
                b_lo = mx.array(b_lo_np, dtype=mx.float32)
                j_blk = _gpu_coulomb_df64(b_hi, b_lo, d_hi, d_lo, n_ao)
                total_exp = 2 * b_exp + d_exp
                if total_exp != 0:
                    with np.errstate(over="ignore"):
                        j_blk = np.ldexp(j_blk, total_exp)
                if not np.all(np.isfinite(j_blk)):
                    with np.errstate(over="ignore", invalid="ignore"):
                        v_cpu = b_slab @ d_flat
                        j_blk = (v_cpu @ b_slab).reshape(n_ao, n_ao)
                coulomb += j_blk
                del b_scaled, b_hi, b_lo, b_hi_np, b_lo_np
        finally:
            del d_hi, d_lo

    return np.ascontiguousarray(0.5 * coulomb + 0.5 * coulomb.T, dtype=np.float64)


def _build_b_iap_ozaki(
    b_tensor: np.ndarray,
    c_occ: np.ndarray,
    c_vir: np.ndarray,
    *,
    symmetrize_chunks: bool = False,
    workspace: int = MAX_WORKSPACE,
    target_prefix: Literal[16, 18] = 18,
    min_dim: int = 256,
    min_ops: int = 2**31,
) -> np.ndarray:
    """Transform AO three-center tensor into ``(n_occ, n_vir, n_aux)`` via Ozaki-II.

    Args:
        b_tensor: Three-center AO factor of shape ``(n_aux, n_ao, n_ao)``.
        c_occ: Active occupied MO coefficients of shape ``(n_ao, n_occ)``.
        c_vir: Active virtual MO coefficients of shape ``(n_ao, n_vir)``.
        symmetrize_chunks: If ``True``, symmetrize each auxiliary slab over AO
            indices before contraction.
        workspace: Metal workspace cap in bytes for Ozaki-II GEMMs.
        target_prefix: CRT modulus prefix target, ``16`` or ``18``.
        min_dim: Minimum matrix dimension for Ozaki-II GPU dispatch.
        min_ops: Minimum ``2*m*n*k`` flop count for Ozaki-II GPU dispatch.

    Returns:
        C-contiguous float64 array of shape ``(n_occ, n_vir, n_aux)``.
    """

    n_aux, n_ao, _ = b_tensor.shape
    n_occ = int(c_occ.shape[1])
    n_vir = int(c_vir.shape[1])
    if n_occ == 0 or n_vir == 0 or n_aux == 0:
        return np.empty((n_occ, n_vir, n_aux), dtype=np.float64, order="C")

    b_iap = np.empty((n_occ, n_vir, n_aux), dtype=np.float64, order="C")
    c_occ_c = np.ascontiguousarray(c_occ, dtype=np.float64)
    c_vir_c = np.ascontiguousarray(c_vir, dtype=np.float64)
    bytes_per_p = max(1, 8 * (n_ao * n_ao + 2 * n_ao * n_occ + n_occ * n_vir))
    host_cap_p = max(1, min(n_aux, _OZAKI_HALF_TRANSFORM_CAP_BYTES // bytes_per_p))
    host = ensure_ozaki_available(workspace=workspace)
    eff_budget = ozaki_effective_budget(workspace, host.recommended_bytes)
    lo, hi = 1, host_cap_p
    while lo <= hi:
        mid = (lo + hi) // 2
        fits_1 = ozaki_gemm_fits(
            mid * n_ao,
            n_occ,
            n_ao,
            budget=eff_budget,
            prefix=target_prefix,
            shared=False,
        )
        fits_2 = ozaki_gemm_fits(
            mid * n_occ,
            n_vir,
            n_ao,
            budget=eff_budget,
            prefix=target_prefix,
            shared=False,
        )
        if fits_1 and fits_2:
            lo = mid + 1
        else:
            hi = mid - 1
    p_blk = max(1, hi)

    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        b_blk = b_tensor[p0:p1]
        if symmetrize_chunks:
            b_blk = 0.5 * b_blk + 0.5 * b_blk.transpose(0, 2, 1)
        b_2d = np.ascontiguousarray(b_blk, dtype=np.float64).reshape(bp * n_ao, n_ao)
        tmp_2d, _ = qc_gemm(
            b_2d,
            c_occ_c,
            op_a="N",
            op_b="N",
            backend="ozaki",
            workspace=workspace,
            target_prefix=target_prefix,
            min_dim=min_dim,
            min_ops=min_ops,
        )
        tmp_piu = np.ascontiguousarray(
            tmp_2d.reshape(bp, n_ao, n_occ).transpose(0, 2, 1),
            dtype=np.float64,
        ).reshape(bp * n_occ, n_ao)
        del tmp_2d
        b_pia_2d, _ = qc_gemm(
            tmp_piu,
            c_vir_c,
            op_a="N",
            op_b="N",
            backend="ozaki",
            workspace=workspace,
            target_prefix=target_prefix,
            min_dim=min_dim,
            min_ops=min_ops,
        )
        b_iap[:, :, p0:p1] = b_pia_2d.reshape(bp, n_occ, n_vir).transpose(1, 2, 0)
        del b_2d, tmp_piu, b_pia_2d

    return b_iap


def _max_abs_without_copy(arr: np.ndarray) -> float:
    """Return max(|arr|) without materializing a full abs(arr) temporary."""

    if arr.size == 0:
        return 0.0
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return math.nan if (math.isnan(lo) or math.isnan(hi)) else math.inf
    return max(abs(lo), abs(hi))


def contract_ri_b_metal(
    projector: np.ndarray,
    eri_2d: np.ndarray,
    *,
    precision: Literal["fp64", "fp32"] = "fp64",
    workspace: int = MAX_WORKSPACE,
    target_prefix: Literal[16, 18] = 18,
    min_dim: int = 256,
    min_ops: int = 2**31,
) -> np.ndarray:
    """Contract ``projector @ eri_2d`` on Metal GPU within bounded scratch caps.

    Args:
        projector: Metric inverse-square-root factor of shape
            ``(n_eff, n_aux)``.
        eri_2d: Flattened three-center ERI matrix of shape
            ``(n_aux, n_ao * n_ao)``.
        precision: Contraction precision, ``"fp64"`` (Metal 4 Ozaki-II) or
            ``"fp32"`` (exact IEEE-754 Metal FP32).
        workspace: Metal workspace cap in bytes for Ozaki-II GEMMs.
        target_prefix: CRT modulus prefix target for Ozaki-II, ``16`` or ``18``.
        min_dim: Minimum matrix dimension for Ozaki-II GPU dispatch.
        min_ops: Minimum ``2*m*n*k`` flop count for Ozaki-II GPU dispatch.

    Returns:
        Contiguous float64 array of shape ``(n_eff, n_ao * n_ao)``.

    Raises:
        ValueError: If ``precision`` or operand shapes are invalid.
        RuntimeError: If the requested Metal GPU backend is unavailable.
    """

    if not isinstance(precision, str) or precision not in ("fp64", "fp32"):
        msg = f"precision must be 'fp64' or 'fp32', got {precision!r}"
        raise ValueError(msg)
    proj = np.ascontiguousarray(projector, dtype=np.float64)
    eri = np.asarray(eri_2d, dtype=np.float64)
    if proj.ndim != 2 or eri.ndim != 2:
        msg = f"contract_ri_b_metal expects 2D inputs, got {proj.shape} and {eri.shape}"
        raise ValueError(msg)
    n_eff, n_aux = proj.shape
    n_aux_e, n_cols = eri.shape
    if n_aux != n_aux_e:
        msg = f"incompatible contraction shapes: {proj.shape} and {eri.shape}"
        raise ValueError(msg)
    if n_eff == 0 or n_aux == 0 or n_cols == 0:
        return np.zeros((n_eff, n_cols), dtype=np.float64)

    out = np.empty((n_eff, n_cols), dtype=np.float64, order="C")

    if precision == "fp64":
        try:
            max_width = max_width_for_ozaki(n_aux, target_prefix=target_prefix)
        except ValueError:
            return np.ascontiguousarray(proj @ eri, dtype=np.float64)
        if not ozaki_operands_safe(proj, eri, max_width=max_width, shared=False):
            return np.ascontiguousarray(proj @ eri, dtype=np.float64)

        host = ensure_ozaki_available(workspace=workspace)
        eff_budget = ozaki_effective_budget(workspace, host.recommended_bytes)
        max_rows = max(1, _RI_B_CONTRACT_CAP_BYTES // max(1, 8 * n_aux))
        max_cols = max(1, _RI_B_CONTRACT_CAP_BYTES // max(1, 8 * n_aux))
        tiled = ozaki_tile_dims(
            n_eff,
            n_cols,
            n_aux,
            budget=eff_budget,
            prefix=target_prefix,
            max_m=max_rows,
            max_n=max_cols,
        )
        if tiled is None:
            return np.ascontiguousarray(proj @ eri, dtype=np.float64)
        row_blk, col_blk = tiled
        with bounded_qc_allocator():
            for r0 in range(0, n_eff, row_blk):
                r1 = min(n_eff, r0 + row_blk)
                proj_chunk = np.ascontiguousarray(proj[r0:r1], dtype=np.float64)
                for c0 in range(0, n_cols, col_blk):
                    c1 = min(n_cols, c0 + col_blk)
                    eri_chunk = np.ascontiguousarray(eri[:, c0:c1], dtype=np.float64)
                    prod, _ = qc_gemm(
                        proj_chunk,
                        eri_chunk,
                        op_a="N",
                        op_b="N",
                        backend="ozaki",
                        workspace=workspace,
                        target_prefix=target_prefix,
                        min_dim=min_dim,
                        min_ops=min_ops,
                    )
                    out[r0:r1, c0:c1] = prod
                    del eri_chunk, prod
                del proj_chunk
        return out

    ensure_metal_fp32_available()
    with np.errstate(over="ignore", invalid="ignore"):
        proj_max = _max_abs_without_copy(proj)
        eri_max = _max_abs_without_copy(eri)
    if proj_max == 0.0 or eri_max == 0.0:
        return np.zeros((n_eff, n_cols), dtype=np.float64)
    if not (
        np.isfinite(proj_max)
        and np.isfinite(eri_max)
        and 1e-15 <= proj_max <= 1e15
        and 1e-15 <= eri_max <= 1e15
    ):
        with np.errstate(over="ignore", invalid="ignore"):
            return np.ascontiguousarray(proj @ eri, dtype=np.float64)
    row_blk = max(1, min(n_eff, (128 << 20) // max(1, 4 * n_aux)))
    col_blk = max(1, min(n_cols, (128 << 20) // max(1, 8 * (n_aux + row_blk))))

    with bounded_qc_allocator(), mx.stream(mx.gpu):
        use_mpp_hw = _supports_mpp_fp32()
        for r0 in range(0, n_eff, row_blk):
            r1 = min(n_eff, r0 + row_blk)
            br = r1 - r0
            with np.errstate(over="ignore", invalid="ignore"):
                proj_f32 = np.ascontiguousarray(proj[r0:r1], dtype=np.float32)
            proj_gpu = mx.array(proj_f32, dtype=mx.float32)
            pm = _fp32_padded_extent(br) if (use_mpp_hw and br >= 64) else br
            proj_pad_gpu: mx.array | None = None
            if use_mpp_hw and br >= 64 and max(pm, n_aux, pm * n_aux) < 2**31:
                proj_pad_gpu = (
                    proj_gpu
                    if pm == br
                    else mx.pad(proj_gpu, [(0, pm - br), (0, 0)])
                )
                mx.eval(proj_pad_gpu)
            else:
                mx.eval(proj_gpu)
            try:
                for c0 in range(0, n_cols, col_blk):
                    c1 = min(n_cols, c0 + col_blk)
                    bc = c1 - c0
                    with np.errstate(over="ignore", invalid="ignore"):
                        eri_t_f32 = np.ascontiguousarray(eri[:, c0:c1].T, dtype=np.float32)
                    eri_t_gpu = mx.array(eri_t_f32, dtype=mx.float32)
                    pn = _fp32_padded_extent(bc) if (use_mpp_hw and bc >= 64) else bc
                    can_mpp = (
                        proj_pad_gpu is not None
                        and bc >= 64
                        and max(pm, pn, n_aux, pm * pn, pm * n_aux, pn * n_aux) < 2**31
                    )
                    if can_mpp:
                        assert proj_pad_gpu is not None
                        eri_pad_gpu = (
                            eri_t_gpu
                            if pn == bc
                            else mx.pad(eri_t_gpu, [(0, pn - bc), (0, 0)])
                        )
                        rm = 128 if pm % 128 == 0 else 64
                        dims = mx.array([pm, pn, n_aux, 0, 0, 0, 0, 0], dtype=mx.int32)
                        (prod_pad,) = _mpp_fp32_kernel(rm)(
                            inputs=[proj_pad_gpu, eri_pad_gpu, dims],
                            output_shapes=[(pm, pn)],
                            output_dtypes=[mx.float32],
                            grid=(128 * (pn // 64), pm // rm, 1),
                            threadgroup=GROUP,
                            stream=mx.gpu,
                        )
                        prod_gpu = prod_pad if (pm == br and pn == bc) else prod_pad[:br, :bc]
                        mx.eval(prod_gpu)
                        out[r0:r1, c0:c1] = np.asarray(prod_gpu, dtype=np.float32).astype(
                            np.float64
                        )
                        del eri_pad_gpu, prod_pad, prod_gpu
                    else:
                        prod_gpu = _mp2_gpu_matmul_fp32(
                            proj_gpu,
                            mx.swapaxes(eri_t_gpu, 0, 1),
                        )
                        mx.eval(prod_gpu)
                        out[r0:r1, c0:c1] = np.asarray(prod_gpu, dtype=np.float32).astype(
                            np.float64
                        )
                        del prod_gpu
                    del eri_t_gpu, eri_t_f32
            finally:
                if proj_pad_gpu is not None and proj_pad_gpu is not proj_gpu:
                    del proj_pad_gpu
                del proj_gpu, proj_f32

    return out


def _split_f64_to_df_gpu(values: np.ndarray) -> mx.array:
    arr = np.ascontiguousarray(values, dtype=np.float64)
    hi = arr.astype(np.float32)
    lo = (arr - hi.astype(np.float64)).astype(np.float32)
    return mx.array(np.stack([hi, lo], axis=-1).reshape(-1), dtype=mx.float32)


def _ozaki_padded_extent(size: int, depth: int) -> int:
    if depth >= 1024 and size > 64:
        return _padded(size, 128)
    return _padded(size, 64)


def _record_memory_peak(profile: dict[str, object] | None) -> None:
    if profile is None or not mx.metal.is_available():
        return
    try:
        active = int(mx.get_active_memory())
        cache = int(mx.get_cache_memory())
        peak = int(mx.get_peak_memory())
    except RuntimeError:
        return
    total = active + cache
    profile["peak_active_bytes"] = max(int(profile.get("peak_active_bytes", 0)), active)
    profile["peak_cache_bytes"] = max(int(profile.get("peak_cache_bytes", 0)), cache)
    profile["peak_active_plus_cache_bytes"] = max(
        int(profile.get("peak_active_plus_cache_bytes", 0)),
        total,
    )
    profile["peak_memory_bytes"] = max(int(profile.get("peak_memory_bytes", 0)), peak)


def _sum_partials_host(partials: mx.array) -> tuple[float, float]:
    arr = np.asarray(partials, dtype=np.float32).reshape(-1, 4).astype(np.float64)
    e_os = float(np.sum(arr[:, 0]) + np.sum(arr[:, 1]))
    e_ss = float(np.sum(arr[:, 2]) + np.sum(arr[:, 3]))
    if not (np.isfinite(e_os) and np.isfinite(e_ss)):
        msg = "Non-finite Metal MP2 energy accumulation"
        raise ArithmeticError(msg)
    return e_os, e_ss


def _dispatch_mp2_reduce(
    data: mx.array,
    eps_occ_df: mx.array,
    eps_vir_df: mx.array,
    *,
    padded_n: int,
    bi: int,
    bj: int,
    n_virt: int,
    i0: int,
    j0: int,
    use_u64: bool,
) -> mx.array:
    is_diag = 1 if i0 == j0 else 0
    nt = (n_virt + 15) // 16
    n_ab_tiles = nt * (nt + 1) // 2
    n_ij_pairs = (bi * (bi + 1) // 2) if is_diag else (bi * bj)
    total_work = n_ij_pairs * n_ab_tiles
    num_groups = max(1, min(total_work, _MAX_REDUCE_GROUPS))
    dims = mx.array(
        [
            padded_n,
            bi,
            bj,
            n_virt,
            is_diag,
            nt,
            n_ab_tiles,
            n_ij_pairs,
            i0,
            j0,
            num_groups,
        ],
        dtype=mx.int32,
    )
    k_fn = _mp2_reduce_u64_kernel() if use_u64 else _mp2_reduce_f32_kernel()
    (partials,) = k_fn(
        inputs=[data, eps_occ_df, eps_vir_df, dims],
        output_shapes=[(4 * num_groups,)],
        output_dtypes=[mx.float32],
        grid=(16 * num_groups, 16, 1),
        threadgroup=(16, 16, 1),
        stream=mx.gpu,
    )
    return partials


@dataclass(frozen=True)
class _PackedOzakiBlock:
    lhs: mx.array
    exp_gpu: mx.array
    m: int
    padded_m: int
    width: int
    planes: int
    upload_bytes: int


def _pack_ozaki_block(
    b_2d: np.ndarray,
    *,
    padded_m: int,
    depth: int,
    planes: int,
    column: bool = False,
) -> _PackedOzakiBlock:
    m, k = b_2d.shape
    # The private pre-rounded block stays unchanged through mx.eval(packed).
    source = b_2d.view()
    source.flags.writeable = False
    bits, metadata, _, shared_bytes = _ozaki_metal._scan(source, column=False)
    mx.eval(metadata)
    bounds = np.asarray(metadata)[: 3 * m].reshape(3, m)
    if bounds[2].any():
        msg = "Cannot encode NaN or infinity as an integer"
        raise ValueError(msg)
    exponents = bounds[0]
    max_w = int(bounds[1].max())
    if max_w > HEADROOM[22]:
        msg = "Panel width exceeds Ozaki-II residue power table"
        raise OverflowError(msg)

    exp_padded = np.zeros(padded_m, dtype=np.int32)
    exp_padded[:m] = exponents
    exp_gpu = mx.array(exp_padded, dtype=mx.int32)

    h, w = (depth, padded_m) if column else (padded_m, depth)
    dims = mx.array(
        [w, h, m, k, 0, 0, m, int(column), 1, 0, 0, 0],
        dtype=mx.int32,
    )
    bits_mode = 32 if max_w <= 32 else 64 if max_w <= 64 else HEADROOM[22]
    (packed,) = _ozaki_metal.kernel(_ozaki_metal.PACK)(
        template=[("OZ_PLANES", planes), ("OZ_BITS", bits_mode)],
        inputs=[bits, metadata, dims],
        output_shapes=[(planes, h, w)],
        output_dtypes=[mx.int8],
        grid=(w, h, 1),
        threadgroup=(32, 4, 1),
        stream=mx.gpu,
    )
    mx.eval(packed, exp_gpu)
    del bits, metadata
    return _PackedOzakiBlock(
        lhs=packed,
        exp_gpu=exp_gpu,
        m=m,
        padded_m=padded_m,
        width=max_w,
        planes=planes,
        upload_bytes=int(b_2d.nbytes - shared_bytes + 12 * m),
    )


def _transpose_ozaki_planes(lhs: mx.array) -> mx.array:
    planes, padded_m, depth = lhs.shape
    dims = mx.array([planes, padded_m, depth, 0, 0, 0, 0, 0], dtype=mx.int32)
    (rhs,) = _transpose_planes_kernel()(
        inputs=[lhs, dims],
        output_shapes=[(planes, depth, padded_m)],
        output_dtypes=[mx.int8],
        grid=(_padded(depth, 16), _padded(padded_m, 16), planes),
        threadgroup=(16, 16, 1),
        stream=mx.gpu,
    )
    return rhs


def _ozaki_single_tile_fits(
    m: int,
    n: int,
    n_aux: int,
    planes: int,
    eff_budget: int,
) -> bool:
    if n_aux > SLAB_K:
        return False
    depth = _padded(n_aux, TILE_K)
    pm = _ozaki_padded_extent(m, depth)
    pn = _ozaki_padded_extent(n, depth)
    if max(n_aux, planes * max(pm * pn, pm * depth, depth * pn)) >= 2**31:
        return False
    scratch = planes * (pm * depth + depth * pn + pm * pn) + 8 * pm * pn + 4 * (pm + pn + 16)
    return scratch <= eff_budget


def _cpu_accumulate_block(
    i_flat: np.ndarray,
    eps_occ: np.ndarray,
    eps_vv: np.ndarray,
    *,
    i0: int,
    j0: int,
    bi: int,
    bj: int,
    n_virt: int,
    iajb_buf: np.ndarray,
    denom_buf: np.ndarray,
    t_buf: np.ndarray,
) -> tuple[float, float]:
    i_block = i_flat.reshape(bi, n_virt, bj, n_virt)
    e_os = 0.0
    e_ss = 0.0
    for li in range(bi):
        gi = i0 + li
        lj_start = li if i0 == j0 else 0
        ei = float(eps_occ[gi])
        for lj in range(lj_start, bj):
            gj = j0 + lj
            np.copyto(iajb_buf, i_block[li, :, lj, :])
            np.subtract(ei + float(eps_occ[gj]), eps_vv, out=denom_buf)
            np.divide(iajb_buf, denom_buf, out=t_buf)
            weight = 1.0 if gi == gj else 2.0
            e_os += weight * float(np.dot(iajb_buf.ravel(), t_buf.ravel()))
            if gi < gj:
                np.subtract(iajb_buf, iajb_buf.T, out=denom_buf)
                e_ss += weight * float(np.dot(denom_buf.ravel(), t_buf.ravel()))
    return e_os, e_ss


def _partition_stripes(
    indices: list[int] | range,
    block_bytes: dict[int, int],
    cap_bytes: int,
) -> list[list[int]]:
    stripes: list[list[int]] = []
    cur: list[int] = []
    cur_bytes = 0
    for idx in indices:
        b_bytes = block_bytes[idx]
        if cur and cur_bytes + b_bytes > cap_bytes:
            stripes.append(cur)
            cur = [idx]
            cur_bytes = b_bytes
        else:
            cur.append(idx)
            cur_bytes += b_bytes
    if cur:
        stripes.append(cur)
    return stripes


def _admit_ozaki_pack_phase(
    b_a: np.ndarray,
    b_b: np.ndarray,
    ranges_a: list[tuple[int, int]],
    ranges_b: list[tuple[int, int]],
    stripes: list[list[int]],
    *,
    depth: int,
    target_prefix: Literal[16, 18],
    eff_budget: int,
    need_cpu_bufs: bool,
    has_gemm_fallback: bool,
    eps_count: int,
    same_spin: bool = True,
) -> None:
    n_va, n_aux = int(b_a.shape[1]), int(b_a.shape[2])
    n_vb = int(b_b.shape[1])
    max_bi = max((i1 - i0 for i0, i1 in ranges_a), default=0)
    max_bj = max((j1 - j0 for j0, j1 in ranges_b), default=0)
    max_m, max_n = max_bi * n_va, max_bj * n_vb
    cpu_bufs = 32 * n_va * n_vb if need_cpu_bufs else 0
    peak = cpu_bufs + (8 * max_m * max_n if need_cpu_bufs else 0)
    if has_gemm_fallback and min(max_m, max_n, n_aux) > 0:
        inp = input_usage(max_m, max_n, n_aux, False, shared=False).peak_bytes
        tile = tile_usage(max_m, max_n, n_aux, (target_prefix,)).peak_bytes
        c_a = b_a.dtype == np.dtype(np.float64) and b_a.flags.c_contiguous
        c_b = b_b.dtype == np.dtype(np.float64) and b_b.flags.c_contiguous
        copy_ab = (0 if c_a else 8 * max_m * n_aux) + (0 if c_b else 8 * max_n * n_aux)
        peak = max(peak, cpu_bufs + 8 * max_m * max_n + copy_ab + min(eff_budget, inp + tile))

    if stripes and max_n > 0 and n_aux > 0:
        def _pack_transient(arr: np.ndarray, rows: int, pm: int) -> int:
            le_f64, c_ord = arr.dtype == np.dtype("<f8"), bool(arr.flags.c_contiguous)
            per_elem = 0 if (le_f64 and c_ord) else (8 if (le_f64 or c_ord) else arr.itemsize + 8)
            return (
                int(per_elem) * rows * n_aux
                + max(32, 8 * rows * n_aux)
                + 8 * max(8, 3 * rows)
                + 4 * pm
                + 48
            )

        base = cpu_bufs + 8 * eps_count
        peak = max(peak, base + 16 * eps_count)
        max_pn = _ozaki_padded_extent(max_n, depth)
        in_stripe_only = same_spin and len(stripes) == 1
        rhs_ret = target_prefix * depth * max_pn + (0 if in_stripe_only else 4 * max_pn)
        rhs_trans = 32 if in_stripe_only else _pack_transient(b_b, max_n, max_pn)
        nt_a, nt_b = (n_va + 15) // 16, (n_vb + 15) // 16
        n_ab = (nt_a * (nt_a + 1) // 2) if same_spin else (nt_a * nt_b)
        max_groups = max(1, min(max_bi * max_bj * n_ab, _MAX_REDUCE_GROUPS))
        reduce_live = 64 * max_groups + (76 if same_spin else 112)
        for stripe in stripes:
            stripe_ret = max_pm = 0
            for ib in stripe:
                m = (ranges_a[ib][1] - ranges_a[ib][0]) * n_va
                pm = _ozaki_padded_extent(m, depth)
                ret_i = target_prefix * pm * depth + 4 * pm
                peak = max(peak, base + stripe_ret + ret_i + _pack_transient(b_a, m, pm))
                stripe_ret += ret_i
                max_pm = max(max_pm, pm)
            pair_live = (target_prefix + 8) * max_pm * max_pn + reduce_live
            peak = max(peak, base + stripe_ret + rhs_ret + max(rhs_trans, pair_live))

    if peak > 0:
        _admission.admit(additional_bytes=int(peak))


def _admit_fp32_pack_phase(
    b_a: np.ndarray | mx.array,
    b_b: np.ndarray | mx.array,
    ranges_a: list[tuple[int, int]],
    ranges_b: list[tuple[int, int]],
    stripes: list[list[int]],
    *,
    use_mpp: bool,
    eps_count: int,
    same_spin: bool = True,
) -> None:
    n_va, n_aux = int(b_a.shape[1]), int(b_a.shape[2])
    n_vb = int(b_b.shape[1])
    if not stripes or not ranges_b or n_va <= 0 or n_vb <= 0 or n_aux <= 0:
        return

    def _blk_bytes(arr: np.ndarray | mx.array, rows: int) -> tuple[int, int, int]:
        pm = _fp32_padded_extent(rows) if use_mpp else rows
        if isinstance(arr, mx.array):
            if arr.dtype == mx.float32:
                return pm, (0 if pm == rows else 4 * pm * n_aux), 0
            return pm, 4 * pm * n_aux, (0 if pm == rows else 4 * rows * n_aux)
        ret = 4 * pm * n_aux
        is_c_f32 = pm == rows and arr.dtype == np.dtype(np.float32) and arr.flags.c_contiguous
        return pm, ret, (0 if is_c_f32 else ret)

    eps_df, peak = 8 * eps_count, 24 * eps_count
    max_bi = max(i1 - i0 for i0, i1 in ranges_a)
    max_bj = max(j1 - j0 for j0, j1 in ranges_b)
    max_n = max_bj * n_vb
    if same_spin and len(stripes) == 1:
        max_pn, rhs_ret, rhs_stage = (_fp32_padded_extent(max_n) if use_mpp else max_n), 0, 0
    else:
        max_pn, rhs_ret, rhs_stage = _blk_bytes(b_b, max_n)
    nt_a, nt_b = (n_va + 15) // 16, (n_vb + 15) // 16
    n_ab = (nt_a * (nt_a + 1) // 2) if same_spin else (nt_a * nt_b)
    max_groups = max(1, min(max_bi * max_bj * n_ab, _MAX_REDUCE_GROUPS))
    desc = (32 if use_mpp else 1) + (44 if same_spin else 48)
    is_gpu_a = isinstance(b_a, mx.array)

    for stripe in stripes:
        stripe_ret = lazy_stage = 0
        pms: list[int] = []
        for ib in stripe:
            pm, ret_i, stage_i = _blk_bytes(b_a, (ranges_a[ib][1] - ranges_a[ib][0]) * n_va)
            pms.append(pm)
            if is_gpu_a:
                stripe_ret += ret_i
                lazy_stage += stage_i
            else:
                peak = max(peak, eps_df + stripe_ret + ret_i + stage_i)
                stripe_ret += ret_i
        if is_gpu_a:
            peak = max(peak, eps_df + stripe_ret + lazy_stage)
        pms.sort(reverse=True)
        batch_live = (
            sum(4 * pm * max_pn + 16 * max_groups + desc for pm in pms[:_FP32_BATCH_BLOCKS])
            + 48 * max_groups
        )
        peak = max(peak, eps_df + stripe_ret + rhs_ret + max(rhs_stage, batch_live))

    if peak > 0:
        _admission.admit(additional_bytes=int(peak))


def run_rimp2_ozaki_metal(
    b_iap: np.ndarray,
    eps_occ: np.ndarray,
    eps_vir: np.ndarray,
    *,
    block_size: int,
    target_prefix: Literal[16, 18],
    workspace: int,
    min_dim: int,
    min_ops: int,
    host: Hardware,
    profile: dict[str, object] | None = None,
    _pack_cap_bytes: int | None = None,
) -> tuple[float, float, list[GemmInfo]]:
    """Run Metal-native pre-packed Ozaki-II FP64 RI-MP2 with fused GPU reduction."""

    n_occ_active, n_virt, n_aux = b_iap.shape
    depth = _padded(n_aux, TILE_K)
    recommended = host.recommended_bytes or (16 << 30)
    eff_budget = min(workspace, MAX_WORKSPACE, recommended // 10)
    pack_cap = (
        _pack_cap_bytes
        if _pack_cap_bytes is not None
        else max(eff_budget, min(_PACK_CAP_BYTES, recommended // 4))
    )

    ranges = [
        (i0, min(n_occ_active, i0 + block_size))
        for i0 in range(0, n_occ_active, block_size)
    ]
    n_blocks = len(ranges)

    # Identify which pairs use pre-packed GPU Ozaki-II vs small CPU or multi-tile fallback.
    gpu_blocks: set[int] = set()
    pair_mode: dict[tuple[int, int], str] = {}
    for ib in range(n_blocks):
        bi = ranges[ib][1] - ranges[ib][0]
        m = bi * n_virt
        for jb in range(ib, n_blocks):
            bj = ranges[jb][1] - ranges[jb][0]
            n = bj * n_virt
            if min(m, n, n_aux) < min_dim or 2 * m * n * n_aux < min_ops:
                pair_mode[(ib, jb)] = "cpu_small"
            elif _ozaki_single_tile_fits(m, n, n_aux, target_prefix, eff_budget):
                pair_mode[(ib, jb)] = "gpu_prepacked"
                gpu_blocks.add(ib)
                gpu_blocks.add(jb)
            else:
                pair_mode[(ib, jb)] = "qc_gemm_fallback"

    e_os = 0.0
    e_ss = 0.0
    gemm_infos: list[GemmInfo] = []
    prepack_s = 0.0
    contract_reduce_s = 0.0

    need_cpu_bufs = any(mode != "gpu_prepacked" for mode in pair_mode.values())
    has_gemm_fallback = any(mode == "qc_gemm_fallback" for mode in pair_mode.values())
    sorted_gpu = sorted(gpu_blocks)
    stripes = _partition_stripes(
        sorted_gpu,
        {
            b: target_prefix
            * _ozaki_padded_extent((ranges[b][1] - ranges[b][0]) * n_virt, depth)
            * depth
            for b in sorted_gpu
        },
        pack_cap,
    )
    _admit_ozaki_pack_phase(
        b_iap, b_iap, ranges, ranges, stripes,
        depth=depth, target_prefix=target_prefix, eff_budget=eff_budget,
        need_cpu_bufs=need_cpu_bufs, has_gemm_fallback=has_gemm_fallback,
        eps_count=int(eps_occ.size) + int(eps_vir.size),
    )

    # Handle any non-prepacked pairs (small crossover or multi-slab/multi-tile fallback).
    if need_cpu_bufs:
        eps_vv = eps_vir[:, None] + eps_vir[None, :]
        iajb_buf = np.empty((n_virt, n_virt), dtype=np.float64)
        denom_buf = np.empty((n_virt, n_virt), dtype=np.float64)
        t_buf = np.empty((n_virt, n_virt), dtype=np.float64)
        t_fb = time.perf_counter()
        for ib in range(n_blocks):
            i0, i1 = ranges[ib]
            bi = i1 - i0
            b_i = b_iap[i0:i1].reshape(bi * n_virt, n_aux)
            for jb in range(ib, n_blocks):
                mode = pair_mode[(ib, jb)]
                if mode == "gpu_prepacked":
                    continue
                j0, j1 = ranges[jb]
                bj = j1 - j0
                b_j = b_i if ib == jb else b_iap[j0:j1].reshape(bj * n_virt, n_aux)
                if mode == "cpu_small":
                    i_flat = np.asarray(b_i @ b_j.T, dtype=np.float64)
                    info = GemmInfo("blas", "below ozaki crossover", blas=blas_provider())
                else:
                    i_flat, info = qc_gemm(
                        b_i,
                        b_j,
                        op_a="N",
                        op_b="T",
                        backend="ozaki",
                        workspace=workspace,
                        target_prefix=target_prefix,
                        min_dim=min_dim,
                        min_ops=min_ops,
                        pre_rounded=True,
                    )
                gemm_infos.append(info)
                d_os, d_ss = _cpu_accumulate_block(
                    i_flat,
                    eps_occ,
                    eps_vv,
                    i0=i0,
                    j0=j0,
                    bi=bi,
                    bj=bj,
                    n_virt=n_virt,
                    iajb_buf=iajb_buf,
                    denom_buf=denom_buf,
                    t_buf=t_buf,
                )
                del i_flat  # Release any exported MLX result before the next block.
                e_os += d_os
                e_ss += d_ss
        contract_reduce_s += time.perf_counter() - t_fb

    if not gpu_blocks:
        if profile is not None:
            profile["prepack_s"] = float(profile.get("prepack_s", 0.0)) + prepack_s
            profile["contract_reduce_s"] = contract_reduce_s
        return e_os, e_ss, gemm_infos

    with mx.stream(mx.gpu):
        eps_occ_df = _split_f64_to_df_gpu(eps_occ)
        eps_vir_df = _split_f64_to_df_gpu(eps_vir)
        mx.eval(eps_occ_df, eps_vir_df)

        for stripe in stripes:
            stripe_used = [
                ib
                for ib in stripe
                if any(
                    pair_mode[(ib, jb)] == "gpu_prepacked"
                    for jb in range(ib, n_blocks)
                )
                or any(
                    pair_mode[(other_ib, ib)] == "gpu_prepacked"
                    for other_ib in stripe
                    if other_ib <= ib
                )
            ]
            if not stripe_used:
                continue
            stripe_set = set(stripe_used)
            stripe_min = stripe_used[0]
            packed_lhs: dict[int, _PackedOzakiBlock] = {}
            t_pack = time.perf_counter()
            for ib in stripe_used:
                i0, i1 = ranges[ib]
                bi = i1 - i0
                b_i = np.ascontiguousarray(b_iap[i0:i1].reshape(bi * n_virt, n_aux))
                pm = _ozaki_padded_extent(bi * n_virt, depth)
                packed_lhs[ib] = _pack_ozaki_block(
                    b_i,
                    padded_m=pm,
                    depth=depth,
                    planes=target_prefix,
                    column=False,
                )
            lhs_unbilled: dict[int, int] = {
                ib: packed_lhs[ib].upload_bytes for ib in stripe_used
            }
            prepack_s += time.perf_counter() - t_pack
            _record_memory_peak(profile)

            for jb in range(stripe_min, n_blocks):
                active_ibs = [
                    ib for ib in stripe_used if ib <= jb and pair_mode[(ib, jb)] == "gpu_prepacked"
                ]
                if not active_ibs:
                    continue

                j0, j1 = ranges[jb]
                bj = j1 - j0
                if jb in stripe_set:
                    blk_j = packed_lhs[jb]
                    t_c = time.perf_counter()
                    rhs_j = _transpose_ozaki_planes(blk_j.lhs)
                    mx.eval(rhs_j)
                    contract_reduce_s += time.perf_counter() - t_c
                    exp_j_gpu = blk_j.exp_gpu
                    pn = blk_j.padded_m
                    width_j = blk_j.width
                    j_copy_bytes = lhs_unbilled.pop(jb, 0)
                else:
                    t_pack_j = time.perf_counter()
                    b_j = np.ascontiguousarray(b_iap[j0:j1].reshape(bj * n_virt, n_aux))
                    pn = _ozaki_padded_extent(bj * n_virt, depth)
                    blk_j = _pack_ozaki_block(
                        b_j,
                        padded_m=pn,
                        depth=depth,
                        planes=target_prefix,
                        column=True,
                    )
                    prepack_s += time.perf_counter() - t_pack_j
                    rhs_j = blk_j.lhs
                    exp_j_gpu = blk_j.exp_gpu
                    width_j = blk_j.width
                    j_copy_bytes = blk_j.upload_bytes

                t_c = time.perf_counter()
                for ib in active_ibs:
                    i0, i1 = ranges[ib]
                    bi = i1 - i0
                    blk_i = packed_lhs[ib]
                    pm = blk_i.padded_m
                    pair_prefix = choose_prefix(blk_i.width, width_j, n_aux, allow_14=False)
                    if pair_prefix is None or pair_prefix > target_prefix:
                        msg = (
                            f"Pre-rounded block pair ({ib}, {jb}) exceeded "
                            f"target_prefix={target_prefix}"
                        )
                        raise OverflowError(msg)

                    rows_per_group = 128 if (depth >= 1024 and pm % 128 == 0) else 64
                    fused_dims = mx.array([pm, pn, depth, pair_prefix], dtype=mx.int32)
                    (merged,) = _ozaki_metal.kernel(_ozaki_metal.FUSED[rows_per_group, 64])(
                        inputs=[blk_i.lhs, rhs_j, fused_dims],
                        output_shapes=[(pair_prefix, pm, pn)],
                        output_dtypes=[mx.uint8],
                        grid=(128 * (pn // 64), pm // rows_per_group, pair_prefix),
                        threadgroup=GROUP,
                        stream=mx.gpu,
                    )
                    garner_dims = mx.array([pm, pn, 0, pair_prefix], dtype=mx.int32)
                    (words,) = _ozaki_metal.kernel(_ozaki_metal.GARNER)(
                        template=[("OZ_FIRST", pair_prefix)],
                        inputs=[merged, blk_i.exp_gpu, exp_j_gpu, garner_dims],
                        output_shapes=[(pm, pn, 2)],
                        output_dtypes=[mx.uint32],
                        grid=(pn, pm, 1),
                        threadgroup=(32, 4, 1),
                        stream=mx.gpu,
                    )
                    partials = _dispatch_mp2_reduce(
                        words,
                        eps_occ_df,
                        eps_vir_df,
                        padded_n=pn,
                        bi=bi,
                        bj=bj,
                        n_virt=n_virt,
                        i0=i0,
                        j0=j0,
                        use_u64=True,
                    )
                    mx.eval(partials)
                    d_os, d_ss = _sum_partials_host(partials)
                    e_os += d_os
                    e_ss += d_ss

                    scratch_bytes = (
                        pair_prefix * (pm * depth + depth * pn + pm * pn) + 8 * pm * pn
                    )
                    i_copy_bytes = lhs_unbilled.pop(ib, 0)
                    gemm_infos.append(
                        GemmInfo(
                            "gpu",
                            "prepacked Metal 4",
                            prefixes=(pair_prefix,),
                            slabs=1,
                            tiles=1,
                            peak_bytes=scratch_bytes,
                            copy_bytes=i_copy_bytes + j_copy_bytes + int(partials.nbytes),
                        )
                    )
                    j_copy_bytes = 0
                    del merged, words, partials
                contract_reduce_s += time.perf_counter() - t_c
                _record_memory_peak(profile)
                del rhs_j
                if jb not in stripe_set:
                    del blk_j, exp_j_gpu

            del packed_lhs
        del eps_occ_df, eps_vir_df

    if profile is not None:
        profile["prepack_s"] = float(profile.get("prepack_s", 0.0)) + prepack_s
        profile["contract_reduce_s"] = contract_reduce_s
    return e_os, e_ss, gemm_infos


def run_rimp2_mlx_fp32(
    b_iap: np.ndarray | mx.array,
    eps_occ: np.ndarray,
    eps_vir: np.ndarray,
    *,
    block_size: int,
    working_set_bytes: int | None,
    profile: dict[str, object] | None = None,
    _cap_bytes: int | None = None,
) -> tuple[float, float, list[GemmInfo]]:
    """Run mixed-precision FP32 Metal GEMM + double-float GPU reduction RI-MP2."""

    n_occ_active, n_virt, n_aux = b_iap.shape
    ranges = [
        (i0, min(n_occ_active, i0 + block_size))
        for i0 in range(0, n_occ_active, block_size)
    ]
    n_blocks = len(ranges)

    if _cap_bytes is not None:
        cap_bytes = max(1, _cap_bytes)
    else:
        cap_bytes = (
            min(_FP32_CAP_BYTES, working_set_bytes // 4)
            if working_set_bytes is not None and working_set_bytes > 0
            else (2 << 30)
        )
        cap_bytes = max(cap_bytes, 256 << 20)

    e_os = 0.0
    e_ss = 0.0
    gemm_infos: list[GemmInfo] = []
    prepack_s = 0.0
    contract_reduce_s = 0.0

    with mx.stream(mx.gpu):
        # On Apple10 Metal 4, MLX mx.matmul uses reduced-precision TF32 NAX.
        # Use exact IEEE-754 FP32 MPP matmul2d (relaxed_precision=false) on
        # Apple10, and exact FP32 matmul_fp32 on earlier or unrecognized GPUs.
        use_mpp = _supports_mpp_fp32()
        stripes = _partition_stripes(
            range(n_blocks),
            {
                b: 4
                * (
                    _fp32_padded_extent((ranges[b][1] - ranges[b][0]) * n_virt)
                    if use_mpp
                    else (ranges[b][1] - ranges[b][0]) * n_virt
                )
                * n_aux
                for b in range(n_blocks)
            },
            cap_bytes,
        )
        _admit_fp32_pack_phase(
            b_iap, b_iap, ranges, ranges, stripes,
            use_mpp=use_mpp, eps_count=int(eps_occ.size) + int(eps_vir.size),
        )

        def _mpp_fits_int32(pm: int, pn: int) -> bool:
            return max(pm, pn, n_aux, pm * pn, pm * n_aux, pn * n_aux) < 2**31

        def _upload_fp32_block(i0: int, i1: int) -> tuple[mx.array, int, int]:
            bi = i1 - i0
            m = bi * n_virt
            if isinstance(b_iap, mx.array):
                raw_gpu = mx.reshape(b_iap[i0:i1], (m, n_aux))
                if raw_gpu.dtype != mx.float32:
                    raw_gpu = raw_gpu.astype(mx.float32)
                if use_mpp:
                    pm = _fp32_padded_extent(m)
                    if pm == m:
                        return mx.contiguous(raw_gpu), pm, 0
                    return mx.pad(raw_gpu, [(0, pm - m), (0, 0)]), pm, 0
                return mx.contiguous(raw_gpu), m, 0
            raw = b_iap[i0:i1].reshape(m, n_aux)
            if use_mpp:
                pm = _fp32_padded_extent(m)
                if pm == m:
                    arr = np.ascontiguousarray(raw, dtype=np.float32)
                else:
                    arr = np.zeros((pm, n_aux), dtype=np.float32)
                    arr[:m, :] = raw
                return mx.array(arr, dtype=mx.float32), pm, int(arr.nbytes)
            arr = np.ascontiguousarray(raw, dtype=np.float32)
            return mx.array(arr, dtype=mx.float32), m, int(arr.nbytes)

        eps_occ_df = _split_f64_to_df_gpu(eps_occ)
        eps_vir_df = _split_f64_to_df_gpu(eps_vir)
        mx.eval(eps_occ_df, eps_vir_df)

        for stripe in stripes:
            stripe_set = set(stripe)
            stripe_min = stripe[0]
            b_gpu_stripe: dict[int, tuple[mx.array, int]] = {}
            lhs_unbilled: dict[int, int] = {}
            t_up = time.perf_counter()
            for ib in stripe:
                i0, i1 = ranges[ib]
                buf, pm, i_bytes = _upload_fp32_block(i0, i1)
                b_gpu_stripe[ib] = (buf, pm)
                lhs_unbilled[ib] = i_bytes
            mx.eval(*(buf for buf, _ in b_gpu_stripe.values()))
            prepack_s += time.perf_counter() - t_up
            _record_memory_peak(profile)

            for jb in range(stripe_min, n_blocks):
                j0, j1 = ranges[jb]
                bj = j1 - j0
                if jb in stripe_set:
                    b_j_gpu, pn = b_gpu_stripe[jb]
                    j_copy_bytes = lhs_unbilled.pop(jb, 0)
                else:
                    t_up_j = time.perf_counter()
                    b_j_gpu, pn, j_copy_bytes = _upload_fp32_block(j0, j1)
                    mx.eval(b_j_gpu)
                    prepack_s += time.perf_counter() - t_up_j

                b_j_t = None if use_mpp else mx.swapaxes(b_j_gpu, 0, 1)
                active_ibs = [ib for ib in stripe if ib <= jb]
                t_c = time.perf_counter()
                pending: list[tuple[mx.array, int, int, int, int]] = []
                for ib in active_ibs:
                    i0, i1 = ranges[ib]
                    bi = i1 - i0
                    b_i_gpu, pm = b_gpu_stripe[ib]
                    if use_mpp and _mpp_fits_int32(pm, pn):
                        rm = 128 if pm % 128 == 0 else 64
                        dims = mx.array([pm, pn, n_aux, 0, 0, 0, 0, 0], dtype=mx.int32)
                        (i_flat,) = _mpp_fp32_kernel(rm)(
                            inputs=[b_i_gpu, b_j_gpu, dims],
                            output_shapes=[(pm, pn)],
                            output_dtypes=[mx.float32],
                            grid=(128 * (pn // 64), pm // rm, 1),
                            threadgroup=GROUP,
                            stream=mx.gpu,
                        )
                        reduce_padded_n = pn
                    elif use_mpp:
                        m_i = bi * n_virt
                        n_j = bj * n_virt
                        i_flat = _mp2_gpu_matmul_fp32(
                            b_i_gpu[:m_i, :],
                            mx.swapaxes(b_j_gpu[:n_j, :], 0, 1),
                        )
                        reduce_padded_n = n_j
                    else:
                        assert b_j_t is not None
                        i_flat = _mp2_gpu_matmul_fp32(b_i_gpu, b_j_t)
                        reduce_padded_n = pn
                    partials = _dispatch_mp2_reduce(
                        i_flat,
                        eps_occ_df,
                        eps_vir_df,
                        padded_n=reduce_padded_n,
                        bi=bi,
                        bj=bj,
                        n_virt=n_virt,
                        i0=i0,
                        j0=j0,
                        use_u64=False,
                    )
                    i_copy_bytes = lhs_unbilled.pop(ib, 0)
                    pending.append(
                        (partials, bi, bj, int(i_flat.nbytes), i_copy_bytes + j_copy_bytes)
                    )
                    j_copy_bytes = 0
                    if len(pending) >= _FP32_BATCH_BLOCKS:
                        mx.eval(*(item[0] for item in pending))
                        for p_arr, _, _, tile_bytes, c_bytes in pending:
                            d_os, d_ss = _sum_partials_host(p_arr)
                            e_os += d_os
                            e_ss += d_ss
                            gemm_infos.append(
                                GemmInfo(
                                    "gpu_fp32",
                                    "mlx_fp32 metal",
                                    tiles=1,
                                    peak_bytes=tile_bytes,
                                    copy_bytes=c_bytes + int(p_arr.nbytes),
                                )
                            )
                        pending.clear()

                if pending:
                    mx.eval(*(item[0] for item in pending))
                    for p_arr, _, _, tile_bytes, c_bytes in pending:
                        d_os, d_ss = _sum_partials_host(p_arr)
                        e_os += d_os
                        e_ss += d_ss
                        gemm_infos.append(
                            GemmInfo(
                                "gpu_fp32",
                                "mlx_fp32 metal",
                                tiles=1,
                                peak_bytes=tile_bytes,
                                copy_bytes=c_bytes + int(p_arr.nbytes),
                            )
                        )
                    pending.clear()
                contract_reduce_s += time.perf_counter() - t_c
                _record_memory_peak(profile)
                if b_j_t is not None:
                    del b_j_t
                if jb not in stripe_set:
                    del b_j_gpu

            del b_gpu_stripe
        del eps_occ_df, eps_vir_df

    if profile is not None:
        profile["prepack_s"] = prepack_s
        profile["contract_reduce_s"] = contract_reduce_s
    return e_os, e_ss, gemm_infos


def warmup_mp2_metal_kernels(*, include_ozaki: bool = True) -> None:
    """Compile Metal MP2 reduction, transpose, and Ozaki-II kernels before timing."""

    rng = np.random.default_rng(0)
    with mx.stream(mx.gpu):
        eps_occ_df = _split_f64_to_df_gpu(np.array([-0.5, -0.4], dtype=np.float64))
        eps_vir_df = _split_f64_to_df_gpu(np.array([0.5, 0.6], dtype=np.float64))
        dummy_f32 = mx.zeros((4, 4), dtype=mx.float32)
        p_f32 = _dispatch_mp2_reduce(
            dummy_f32,
            eps_occ_df,
            eps_vir_df,
            padded_n=4,
            bi=2,
            bj=2,
            n_virt=2,
            i0=0,
            j0=0,
            use_u64=False,
        )
        dummy_u64 = mx.zeros((64, 64, 2), dtype=mx.uint32)
        p_u64 = _dispatch_mp2_reduce(
            dummy_u64,
            eps_occ_df,
            eps_vir_df,
            padded_n=64,
            bi=2,
            bj=2,
            n_virt=2,
            i0=0,
            j0=0,
            use_u64=True,
        )
        dummy_planes = mx.zeros((16, 64, 64), dtype=mx.int8)
        transposed = _transpose_ozaki_planes(dummy_planes)
        if _supports_mpp_fp32():
            a64 = mx.zeros((64, 64), dtype=mx.float32)
            a128 = mx.zeros((128, 64), dtype=mx.float32)
            (c64,) = _mpp_fp32_kernel(64)(
                inputs=[a64, a64, mx.array([64, 64, 64, 0, 0, 0, 0, 0], dtype=mx.int32)],
                output_shapes=[(64, 64)],
                output_dtypes=[mx.float32],
                grid=(128, 1, 1),
                threadgroup=GROUP,
                stream=mx.gpu,
            )
            (c128,) = _mpp_fp32_kernel(128)(
                inputs=[a128, a64, mx.array([128, 64, 64, 0, 0, 0, 0, 0], dtype=mx.int32)],
                output_shapes=[(128, 64)],
                output_dtypes=[mx.float32],
                grid=(128, 1, 1),
                threadgroup=GROUP,
                stream=mx.gpu,
            )
            mx.eval(p_f32, p_u64, transposed, c64, c128)
            del a64, a128, c64, c128
        else:
            a32 = mx.array(rng.standard_normal((256, 256)).astype(np.float32))
            b32 = mx.array(rng.standard_normal((256, 256)).astype(np.float32))
            c32 = _mp2_gpu_matmul_fp32(a32, mx.swapaxes(b32, 0, 1))
            mx.eval(p_f32, p_u64, transposed, c32)
            del a32, b32, c32
        del eps_occ_df, eps_vir_df, dummy_f32, p_f32, dummy_u64, p_u64, dummy_planes
        del transposed

    if include_ozaki:
        # Compile large Ozaki-II kernels (ozaki_fused_128_64, ozaki_scan_columns, 64-bit PACK).
        a_large = rng.standard_normal((2048, 1024))
        b_large = rng.standard_normal((2048, 1024))
        b_cols = np.ascontiguousarray(b_large.T)
        for prefix in (18, 16):
            qc_gemm(
                a_large,
                a_large,
                op_b="T",
                backend="ozaki",
                target_prefix=prefix,
                min_dim=0,
                min_ops=0,
            )
            qc_gemm(
                a_large,
                b_cols,
                op_b="N",
                backend="ozaki",
                target_prefix=prefix,
                min_dim=0,
                min_ops=0,
            )
        del a_large, b_large, b_cols
