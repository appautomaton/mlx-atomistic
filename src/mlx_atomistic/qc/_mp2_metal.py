"""Metal-native Ozaki-II FP64 and mixed-precision FP32 RI-MP2 kernels."""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import cache
from typing import Literal

import mlx.core as mx
import numpy as np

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
from mlx_atomistic.qc._backend import qc_gemm

_MAX_REDUCE_GROUPS = 512
_PACK_CAP_BYTES = 4 << 30
_FP32_CAP_BYTES = 4 << 30
_FP32_BATCH_BLOCKS = 2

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

_MP2_REDUCE_U64_SOURCE = _MP2_REDUCE_BODY_TEMPLATE.replace(
    "__LOAD_EXPR__(idx2)",
    "df_decode_f64(data[2u * idx2], data[2u * idx2 + 1u])",
).replace(
    "__LOAD_EXPR__(idx1)",
    "df_decode_f64(data[2u * idx1], data[2u * idx1 + 1u])",
)

_MP2_REDUCE_F32_SOURCE = _MP2_REDUCE_BODY_TEMPLATE.replace(
    "__LOAD_EXPR__(idx2)",
    "float2(data[idx2], 0.0f)",
).replace(
    "__LOAD_EXPR__(idx1)",
    "float2(data[idx1], 0.0f)",
)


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


def _supports_mpp_fp32() -> bool:
    host = _ozaki_metal.hardware()
    return host.apple_family == 10 and host.macos_major >= 26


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
    dims = mx.array([planes, padded_m, depth], dtype=mx.int32)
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

    # Handle any non-prepacked pairs (small crossover or multi-slab/multi-tile fallback).
    need_cpu_bufs = any(mode != "gpu_prepacked" for mode in pair_mode.values())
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

    # Partition GPU block indices into memory-bounded stripes.
    sorted_gpu_blocks = sorted(gpu_blocks)
    stripes: list[list[int]] = []
    cur_stripe: list[int] = []
    cur_bytes = 0
    for b_idx in sorted_gpu_blocks:
        bi = ranges[b_idx][1] - ranges[b_idx][0]
        pm = _ozaki_padded_extent(bi * n_virt, depth)
        blk_bytes = target_prefix * pm * depth
        if cur_stripe and cur_bytes + blk_bytes > pack_cap:
            stripes.append(cur_stripe)
            cur_stripe = [b_idx]
            cur_bytes = blk_bytes
        else:
            cur_stripe.append(b_idx)
            cur_bytes += blk_bytes
    if cur_stripe:
        stripes.append(cur_stripe)

    with mx.stream(mx.gpu):
        eps_occ_df = _split_f64_to_df_gpu(eps_occ)
        eps_vir_df = _split_f64_to_df_gpu(eps_vir)
        mx.eval(eps_occ_df, eps_vir_df)

        for stripe in stripes:
            stripe_set = set(stripe)
            stripe_min = stripe[0]
            packed_lhs: dict[int, _PackedOzakiBlock] = {}
            t_pack = time.perf_counter()
            for ib in stripe:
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
            prepack_s += time.perf_counter() - t_pack
            _record_memory_peak(profile)

            for jb in range(stripe_min, n_blocks):
                active_ibs = [
                    ib for ib in stripe if ib <= jb and pair_mode[(ib, jb)] == "gpu_prepacked"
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
                    j_copy_bytes = 0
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
                    gemm_infos.append(
                        GemmInfo(
                            "gpu",
                            "prepacked Metal 4",
                            prefixes=(pair_prefix,),
                            slabs=1,
                            tiles=1,
                            peak_bytes=scratch_bytes,
                            copy_bytes=j_copy_bytes + int(partials.nbytes),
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

        def _mpp_fits_int32(pm: int, pn: int) -> bool:
            return max(pm, pn, n_aux, pm * pn, pm * n_aux, pn * n_aux) < 2**31

        def _block_rows(bi: int) -> int:
            m = bi * n_virt
            return _fp32_padded_extent(m) if use_mpp else m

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

        stripes: list[list[int]] = []
        cur_stripe: list[int] = []
        cur_bytes = 0
        for b_idx in range(n_blocks):
            bi = ranges[b_idx][1] - ranges[b_idx][0]
            blk_bytes = 4 * _block_rows(bi) * n_aux
            if cur_stripe and cur_bytes + blk_bytes > cap_bytes:
                stripes.append(cur_stripe)
                cur_stripe = [b_idx]
                cur_bytes = blk_bytes
            else:
                cur_stripe.append(b_idx)
                cur_bytes += blk_bytes
        if cur_stripe:
            stripes.append(cur_stripe)

        eps_occ_df = _split_f64_to_df_gpu(eps_occ)
        eps_vir_df = _split_f64_to_df_gpu(eps_vir)
        mx.eval(eps_occ_df, eps_vir_df)

        for stripe in stripes:
            stripe_set = set(stripe)
            stripe_min = stripe[0]
            b_gpu_stripe: dict[int, tuple[mx.array, int]] = {}
            t_up = time.perf_counter()
            for ib in stripe:
                i0, i1 = ranges[ib]
                buf, pm, _ = _upload_fp32_block(i0, i1)
                b_gpu_stripe[ib] = (buf, pm)
            mx.eval(*(buf for buf, _ in b_gpu_stripe.values()))
            prepack_s += time.perf_counter() - t_up
            _record_memory_peak(profile)

            for jb in range(stripe_min, n_blocks):
                j0, j1 = ranges[jb]
                bj = j1 - j0
                if jb in stripe_set:
                    b_j_gpu, pn = b_gpu_stripe[jb]
                    j_copy_bytes = 0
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
                        dims = mx.array([pm, pn, n_aux], dtype=mx.int32)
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
                    pending.append((partials, bi, bj, int(i_flat.nbytes), j_copy_bytes))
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
                inputs=[a64, a64, mx.array([64, 64, 64], dtype=mx.int32)],
                output_shapes=[(64, 64)],
                output_dtypes=[mx.float32],
                grid=(128, 1, 1),
                threadgroup=GROUP,
                stream=mx.gpu,
            )
            (c128,) = _mpp_fp32_kernel(128)(
                inputs=[a128, a64, mx.array([128, 64, 64], dtype=mx.int32)],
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
