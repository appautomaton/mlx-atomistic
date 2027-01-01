"""Metal-native Ozaki-II FP64 and mixed-precision FP32 RI-UMP2 kernels."""

from __future__ import annotations

import time
from functools import cache
from typing import Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic._ozaki import GemmInfo
from mlx_atomistic._ozaki import metal as _ozaki_metal
from mlx_atomistic._ozaki.policy import (
    MAX_WORKSPACE,
    Hardware,
    blas_provider,
    choose_prefix,
)
from mlx_atomistic._ozaki.tiles import GROUP, TILE_K, _padded
from mlx_atomistic.qc._backend import qc_gemm
from mlx_atomistic.qc._mp2_metal import (
    _DF_HEADER,
    _FP32_BATCH_BLOCKS,
    _FP32_CAP_BYTES,
    _MAX_REDUCE_GROUPS,
    _PACK_CAP_BYTES,
    _admit_fp32_pack_phase,
    _admit_ozaki_pack_phase,
    _fp32_padded_extent,
    _mpp_fp32_kernel,
    _ozaki_padded_extent,
    _ozaki_single_tile_fits,
    _pack_ozaki_block,
    _partition_stripes,
    _record_memory_peak,
    _split_f64_to_df_gpu,
    _sum_partials_host,
    _supports_mpp_fp32,
    run_rimp2_mlx_fp32,
    run_rimp2_ozaki_metal,
)

__all__ = [
    "_build_spin_b_iap_metal",
    "_gpu_coulomb_df",
    "_gpu_gemm_fp32_nn",
    "_gpu_gemm_fp32_nt",
    "_gpu_matmul_fp32",
    "_gpu_syrk_df",
    "run_rimp2_mlx_fp32",
    "run_rimp2_ozaki_metal",
    "run_riump2_os_mlx_fp32",
    "run_riump2_os_ozaki_metal",
]

_UMP2_METAL_HALF_TRANSFORM_CAP_BYTES = 128 << 20
_UMP2_METAL_RESIDENT_B_IAP_CAP_BYTES = 512 << 20

_UMP2_OS_REDUCE_BODY_TEMPLATE = """
    threadgroup float2 s_ea[16];
    threadgroup float2 s_eb[16];
    threadgroup float2 s_eij;
    threadgroup float2 s_os[256];

    const uint padded_n = uint(dims[0]);
    const uint bj = uint(dims[2]);
    const uint n_va = uint(dims[3]);
    const uint n_vb = uint(dims[4]);
    const uint nt_b = uint(dims[6]);
    const uint n_ab_tiles = uint(dims[7]);
    const uint n_ij_pairs = uint(dims[8]);
    const uint i0 = uint(dims[9]);
    const uint j0 = uint(dims[10]);
    const uint num_groups = uint(dims[11]);

    const uint tx = thread_position_in_threadgroup.x;
    const uint ty = thread_position_in_threadgroup.y;
    const uint tid = ty * 16u + tx;
    const uint gid = threadgroup_position_in_grid.x;
    const uint total_work = n_ij_pairs * n_ab_tiles;

    float2 os_acc = float2(0.0f, 0.0f);

    for (uint work_id = gid; work_id < total_work; work_id += num_groups) {
        const uint ij_idx = work_id / n_ab_tiles;
        const uint ab_idx = work_id - ij_idx * n_ab_tiles;
        const uint li = ij_idx / bj;
        const uint lj = ij_idx - li * bj;
        const uint ta = ab_idx / nt_b;
        const uint tb = ab_idx - ta * nt_b;
        const uint a0 = ta * 16u;
        const uint b0 = tb * 16u;

        if (ty == 0u) {
            const uint aa = a0 + tx;
            s_ea[tx] = aa < n_va
                ? float2(eps_vir_a[2u * aa], eps_vir_a[2u * aa + 1u])
                : float2(0.0f, 0.0f);
        }
        if (ty == 1u) {
            const uint bb = b0 + tx;
            s_eb[tx] = bb < n_vb
                ? float2(eps_vir_b[2u * bb], eps_vir_b[2u * bb + 1u])
                : float2(0.0f, 0.0f);
        }
        if (tid == 0u) {
            const uint gi = i0 + li;
            const uint gj = j0 + lj;
            const float2 eps_i = float2(eps_occ_a[2u * gi], eps_occ_a[2u * gi + 1u]);
            const float2 eps_j = float2(eps_occ_b[2u * gj], eps_occ_b[2u * gj + 1u]);
            s_eij = df_add(eps_i, eps_j);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint a = a0 + ty;
        const uint b = b0 + tx;
        if (a < n_va && b < n_vb) {
            const size_t idx = (size_t(li) * size_t(n_va) + size_t(a)) * size_t(padded_n)
                + (size_t(lj) * size_t(n_vb) + size_t(b));
            const float2 v = __LOAD_EXPR__(idx);
            const float2 denom = df_sub(s_eij, df_add(s_ea[ty], s_eb[tx]));
            const float2 inv_d = df_div(float2(1.0f, 0.0f), denom);
            const float2 sq = df_mul(v, v);
            os_acc = df_add(os_acc, df_mul(sq, inv_d));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    s_os[tid] = os_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            s_os[tid] = df_add(s_os[tid], s_os[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        partials[4u * gid + 0u] = s_os[0].x;
        partials[4u * gid + 1u] = s_os[0].y;
        partials[4u * gid + 2u] = 0.0f;
        partials[4u * gid + 3u] = 0.0f;
    }
"""

_UMP2_OS_REDUCE_U64_SOURCE = _UMP2_OS_REDUCE_BODY_TEMPLATE.replace(
    "__LOAD_EXPR__(idx)",
    "df_decode_f64(data[size_t(2u) * idx], data[size_t(2u) * idx + size_t(1u)])",
)

_UMP2_OS_REDUCE_F32_SOURCE = _UMP2_OS_REDUCE_BODY_TEMPLATE.replace(
    "__LOAD_EXPR__(idx)",
    "float2(data[idx], 0.0f)",
)

_UHF_COULOMB_VAUX_DF_SOURCE = """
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
    for (uint k = tid; k < n_ao2; k += 256u) {
        const float b_val = b_slab[row_off + size_t(k)];
        const float2 p_val = float2(
            p_df[size_t(2u) * size_t(k)],
            p_df[size_t(2u) * size_t(k) + size_t(1u)]
        );
        acc = df_add(acc, df_mul(float2(b_val, 0.0f), p_val));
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
        v_aux_df[size_t(2u) * size_t(p) + size_t(0u)] = s_buf[0].x;
        v_aux_df[size_t(2u) * size_t(p) + size_t(1u)] = s_buf[0].y;
    }
"""

_UHF_COULOMB_J_DF_SOURCE = """
    const uint bp = uint(dims[0]);
    const uint n_ao2 = uint(dims[1]);
    const uint k = thread_position_in_grid.x;
    if (k >= n_ao2) {
        return;
    }
    float2 acc = float2(0.0f, 0.0f);
    for (uint p = 0u; p < bp; ++p) {
        const float b_val = b_slab[size_t(p) * size_t(n_ao2) + size_t(k)];
        const float2 v_val = float2(
            v_aux_df[size_t(2u) * size_t(p)],
            v_aux_df[size_t(2u) * size_t(p) + size_t(1u)]
        );
        acc = df_add(acc, df_mul(v_val, float2(b_val, 0.0f)));
    }
    j_df[size_t(2u) * size_t(k) + size_t(0u)] = acc.x;
    j_df[size_t(2u) * size_t(k) + size_t(1u)] = acc.y;
"""

_UHF_SYRK_DF_SOURCE = """
    threadgroup float sa[16][17];
    threadgroup float sb[16][17];
    const uint n_ao = uint(dims[0]);
    const uint k_len = uint(dims[1]);
    const uint tx = thread_position_in_threadgroup.x;
    const uint ty = thread_position_in_threadgroup.y;
    const uint row = threadgroup_position_in_grid.y * 16u + ty;
    const uint col = threadgroup_position_in_grid.x * 16u + tx;
    const uint col_load = threadgroup_position_in_grid.x * 16u + ty;

    float2 acc = float2(0.0f, 0.0f);
    for (uint k0 = 0u; k0 < k_len; k0 += 16u) {
        const uint k_load = k0 + tx;
        sa[ty][tx] = (row < n_ao && k_load < k_len)
            ? l_mat[size_t(row) * size_t(k_len) + size_t(k_load)]
            : 0.0f;
        sb[ty][tx] = (col_load < n_ao && k_load < k_len)
            ? l_mat[size_t(col_load) * size_t(k_len) + size_t(k_load)]
            : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 16u; ++kk) {
            acc = df_add(acc, df_two_prod(sa[ty][kk], sb[tx][kk]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < n_ao && col < n_ao) {
        const size_t out_idx = size_t(row) * size_t(n_ao) + size_t(col);
        out_df[size_t(2u) * out_idx + size_t(0u)] = acc.x;
        out_df[size_t(2u) * out_idx + size_t(1u)] = acc.y;
    }
"""


@cache
def _gpu_fp32_probe() -> tuple[bool, bool]:
    """Probe Metal GPU matmul behavior directly on mx.gpu for TF32 rounding.

    Returns:
        Tuple ``(needs_block_mm, gemv_is_exact)`` where ``needs_block_mm`` is
        ``True`` when ``mx.matmul`` rounds 2D GEMM operands to TF32 and
        ``gemv_is_exact`` is ``True`` when single-row and single-column GPU
        products preserve IEEE-754 float32 precision.
    """

    with mx.stream(mx.gpu):
        expected = 128.03125
        x = mx.full((64, 128), 1.0 + 2.0**-12, dtype=mx.float32)
        w = mx.ones((128, 128), dtype=mx.float32)
        gemm_exact = mx.matmul(x, w.T)[0, 0].item() == expected
        if not gemm_exact:
            masked = mx.block_masked_mm(
                x,
                w.T,
                block_size=32,
                mask_out=mx.ones((1, 1), mx.bool_),
            )
            if masked[0, 0].item() != expected:
                msg = (
                    "Metal GPU did not preserve FP32 matrix products. "
                    "Restart with MLX_ENABLE_TF32=0."
                )
                raise RuntimeError(msg)
        x1 = mx.full((1, 128), 1.0 + 2.0**-12, dtype=mx.float32)
        w1 = mx.ones((128, 1), dtype=mx.float32)
        gemv_exact = (
            mx.matmul(x1, w.T)[0, 0].item() == expected
            and mx.matmul(x, w1)[0, 0].item() == expected
        )
        return (not gemm_exact), gemv_exact


def _gpu_matmul_fp32(a: mx.array, b: mx.array) -> mx.array:
    """Multiply two float32 GPU matrices without TF32 operand rounding."""

    needs_block_mm, gemv_exact = _gpu_fp32_probe()
    if not needs_block_mm:
        return mx.matmul(a, b)
    if a.ndim == 2 and b.ndim == 2 and (a.shape[0] == 1 or b.shape[1] == 1) and gemv_exact:
        return mx.matmul(a, b)
    return mx.block_masked_mm(a, b, block_size=32, mask_out=mx.ones((1, 1), mx.bool_))


def _gpu_gemm_fp32_nt(lhs: mx.array, rhs: mx.array) -> mx.array:
    """Compute exact IEEE-754 float32 ``lhs @ rhs.T`` on the active Metal GPU stream."""

    m, k = int(lhs.shape[0]), int(lhs.shape[1])
    n = int(rhs.shape[0])
    if m == 0 or n == 0 or k == 0:
        return mx.zeros((m, n), dtype=mx.float32)
    if _supports_mpp_fp32() and m >= 64 and n >= 64:
        pm = _fp32_padded_extent(m)
        pn = _fp32_padded_extent(n)
        if max(pm, pn, k, pm * pn, pm * k, pn * k) < 2**31:
            lhs_p = lhs if pm == m else mx.pad(lhs, [(0, pm - m), (0, 0)])
            rhs_p = rhs if pn == n else mx.pad(rhs, [(0, pn - n), (0, 0)])
            rm = 128 if pm % 128 == 0 else 64
            dims = mx.array([pm, pn, k, 0, 0, 0, 0, 0], dtype=mx.int32)
            (out_p,) = _mpp_fp32_kernel(rm)(
                inputs=[lhs_p, rhs_p, dims],
                output_shapes=[(pm, pn)],
                output_dtypes=[mx.float32],
                grid=(128 * (pn // 64), pm // rm, 1),
                threadgroup=GROUP,
                stream=mx.gpu,
            )
            return out_p if (pm == m and pn == n) else out_p[:m, :n]
    return _gpu_matmul_fp32(lhs, mx.swapaxes(rhs, 0, 1))


def _gpu_gemm_fp32_nn(lhs: mx.array, rhs: mx.array) -> mx.array:
    """Compute exact IEEE-754 float32 ``lhs @ rhs`` on the active Metal GPU stream."""

    m, k = int(lhs.shape[0]), int(lhs.shape[1])
    n = int(rhs.shape[1])
    if m == 0 or n == 0 or k == 0:
        return mx.zeros((m, n), dtype=mx.float32)
    if _supports_mpp_fp32() and m >= 64 and n >= 64:
        pm = _fp32_padded_extent(m)
        pn = _fp32_padded_extent(n)
        if max(pm, pn, k, pm * pn, pm * k, pn * k) < 2**31:
            return _gpu_gemm_fp32_nt(lhs, mx.swapaxes(rhs, 0, 1))
    return _gpu_matmul_fp32(lhs, rhs)


@cache
def _uhf_coulomb_vaux_df_kernel():
    return mx.fast.metal_kernel(
        name="qc_uhf_coulomb_vaux_df",
        input_names=["b_slab", "p_df", "dims"],
        output_names=["v_aux_df"],
        header=_DF_HEADER,
        source=_UHF_COULOMB_VAUX_DF_SOURCE,
    )


@cache
def _uhf_coulomb_j_df_kernel():
    return mx.fast.metal_kernel(
        name="qc_uhf_coulomb_j_df",
        input_names=["b_slab", "v_aux_df", "dims"],
        output_names=["j_df"],
        header=_DF_HEADER,
        source=_UHF_COULOMB_J_DF_SOURCE,
    )


@cache
def _uhf_syrk_df_kernel():
    return mx.fast.metal_kernel(
        name="qc_uhf_syrk_df",
        input_names=["l_mat", "dims"],
        output_names=["out_df"],
        header=_DF_HEADER,
        source=_UHF_SYRK_DF_SOURCE,
    )


def _gpu_coulomb_df(
    b_flat_gpu: mx.array,
    p_df_gpu: mx.array,
    n_ao: int,
) -> tuple[np.ndarray, int, int]:
    """Evaluate a Coulomb slab ``(b_flat @ p) @ b_flat`` in double-float on Metal.

    Args:
        b_flat_gpu: Float32 GPU slab of shape ``(bp, n_ao * n_ao)``.
        p_df_gpu: Double-float split density vector of shape ``(2 * n_ao * n_ao,)``.
        n_ao: Number of atomic orbitals.

    Returns:
        Tuple ``(j_blk_f64, peak_bytes, output_bytes)`` where ``j_blk_f64`` has
        shape ``(n_ao, n_ao)`` in float64 on host.
    """

    bp = int(b_flat_gpu.shape[0])
    n_ao2 = int(b_flat_gpu.shape[1])
    if bp == 0 or n_ao2 == 0:
        return np.zeros((n_ao, n_ao), dtype=np.float64), 0, 0
    dims = mx.array([bp, n_ao2, 0, 0, 0, 0, 0, 0], dtype=mx.int32)
    (v_aux_df,) = _uhf_coulomb_vaux_df_kernel()(
        inputs=[b_flat_gpu, p_df_gpu, dims],
        output_shapes=[(2 * bp,)],
        output_dtypes=[mx.float32],
        grid=(256, bp, 1),
        threadgroup=(256, 1, 1),
        stream=mx.gpu,
    )
    (j_df,) = _uhf_coulomb_j_df_kernel()(
        inputs=[b_flat_gpu, v_aux_df, dims],
        output_shapes=[(2 * n_ao2,)],
        output_dtypes=[mx.float32],
        grid=(_padded(n_ao2, 256), 1, 1),
        threadgroup=(256, 1, 1),
        stream=mx.gpu,
    )
    mx.eval(j_df)
    peak_bytes = int(b_flat_gpu.nbytes + v_aux_df.nbytes + j_df.nbytes)
    out_bytes = int(j_df.nbytes)
    arr = np.asarray(j_df, dtype=np.float32).reshape(n_ao, n_ao, 2)
    j_blk = arr[:, :, 0].astype(np.float64) + arr[:, :, 1].astype(np.float64)
    del v_aux_df, j_df
    return j_blk, peak_bytes, out_bytes


def _gpu_syrk_df(l_2d_gpu: mx.array) -> tuple[np.ndarray, int, int]:
    """Evaluate ``l_2d @ l_2d.T`` in double-float accumulation on Metal.

    Args:
        l_2d_gpu: Float32 GPU matrix of shape ``(n_ao, k_len)``.

    Returns:
        Tuple ``(k_blk_f64, peak_bytes, output_bytes)`` where ``k_blk_f64`` has
        shape ``(n_ao, n_ao)`` in float64 on host.
    """

    n_ao = int(l_2d_gpu.shape[0])
    k_len = int(l_2d_gpu.shape[1])
    if n_ao == 0 or k_len == 0:
        return np.zeros((n_ao, n_ao), dtype=np.float64), 0, 0
    dims = mx.array([n_ao, k_len, 0, 0, 0, 0, 0, 0], dtype=mx.int32)
    grid_n = _padded(n_ao, 16)
    (out_df,) = _uhf_syrk_df_kernel()(
        inputs=[l_2d_gpu, dims],
        output_shapes=[(n_ao, n_ao, 2)],
        output_dtypes=[mx.float32],
        grid=(grid_n, grid_n, 1),
        threadgroup=(16, 16, 1),
        stream=mx.gpu,
    )
    mx.eval(out_df)
    peak_bytes = int(l_2d_gpu.nbytes + out_df.nbytes)
    out_bytes = int(out_df.nbytes)
    arr = np.asarray(out_df, dtype=np.float32)
    k_blk = arr[:, :, 0].astype(np.float64) + arr[:, :, 1].astype(np.float64)
    del out_df
    return k_blk, peak_bytes, out_bytes


@cache
def _ump2_os_reduce_u64_kernel():
    return mx.fast.metal_kernel(
        name="qc_ump2_os_reduce_u64",
        input_names=[
            "data",
            "eps_occ_a",
            "eps_occ_b",
            "eps_vir_a",
            "eps_vir_b",
            "dims",
        ],
        output_names=["partials"],
        header=_DF_HEADER,
        source=_UMP2_OS_REDUCE_U64_SOURCE,
    )


@cache
def _ump2_os_reduce_f32_kernel():
    return mx.fast.metal_kernel(
        name="qc_ump2_os_reduce_f32",
        input_names=[
            "data",
            "eps_occ_a",
            "eps_occ_b",
            "eps_vir_a",
            "eps_vir_b",
            "dims",
        ],
        output_names=["partials"],
        header=_DF_HEADER,
        source=_UMP2_OS_REDUCE_F32_SOURCE,
    )


def _dispatch_ump2_os_reduce(
    data: mx.array,
    eps_occ_a_df: mx.array,
    eps_occ_b_df: mx.array,
    eps_vir_a_df: mx.array,
    eps_vir_b_df: mx.array,
    *,
    padded_n: int,
    bi: int,
    bj: int,
    n_va: int,
    n_vb: int,
    i0: int,
    j0: int,
    use_u64: bool,
) -> mx.array:
    nt_a = (n_va + 15) // 16
    nt_b = (n_vb + 15) // 16
    n_ab_tiles = nt_a * nt_b
    n_ij_pairs = bi * bj
    total_work = n_ij_pairs * n_ab_tiles
    num_groups = max(1, min(total_work, _MAX_REDUCE_GROUPS))
    dims = mx.array(
        [
            padded_n,
            bi,
            bj,
            n_va,
            n_vb,
            nt_a,
            nt_b,
            n_ab_tiles,
            n_ij_pairs,
            i0,
            j0,
            num_groups,
        ],
        dtype=mx.int32,
    )
    k_fn = _ump2_os_reduce_u64_kernel() if use_u64 else _ump2_os_reduce_f32_kernel()
    (partials,) = k_fn(
        inputs=[data, eps_occ_a_df, eps_occ_b_df, eps_vir_a_df, eps_vir_b_df, dims],
        output_shapes=[(4 * num_groups,)],
        output_dtypes=[mx.float32],
        grid=(16 * num_groups, 16, 1),
        threadgroup=(16, 16, 1),
        stream=mx.gpu,
    )
    return partials


def _cpu_accumulate_os_block(
    i_flat: np.ndarray,
    eps_occ_a: np.ndarray,
    eps_occ_b: np.ndarray,
    eps_vv: np.ndarray,
    *,
    i0: int,
    j0: int,
    bi: int,
    bj: int,
    n_va: int,
    n_vb: int,
    iajb_buf: np.ndarray,
    denom_buf: np.ndarray,
    t_buf: np.ndarray,
) -> float:
    i_block = i_flat.reshape(bi, n_va, bj, n_vb)
    e_os = 0.0
    for li in range(bi):
        ei = float(eps_occ_a[i0 + li])
        for lj in range(bj):
            np.copyto(iajb_buf, i_block[li, :, lj, :])
            np.subtract(ei + float(eps_occ_b[j0 + lj]), eps_vv, out=denom_buf)
            np.divide(iajb_buf, denom_buf, out=t_buf)
            e_os += float(np.dot(iajb_buf.ravel(), t_buf.ravel()))
    return e_os


def _build_spin_b_iap_metal(
    b_tensor: np.ndarray,
    c_occ: np.ndarray,
    c_vir: np.ndarray,
    *,
    symmetrize_chunks: bool = False,
    return_gpu: bool = False,
    resident_cap_bytes: int | None = None,
) -> np.ndarray | mx.array:
    """Transform AO three-center tensor into ``(n_occ, n_vir, n_aux)`` FP32 on Metal.

    Args:
        b_tensor: Three-center AO factor of shape ``(n_aux, n_ao, n_ao)``.
        c_occ: Active occupied MO coefficients of shape ``(n_ao, n_occ)``.
        c_vir: Active virtual MO coefficients of shape ``(n_ao, n_vir)``.
        symmetrize_chunks: If ``True``, symmetrize each auxiliary slab over AO
            indices before contraction.
        return_gpu: If ``True`` and the transformed FP32 tensor fits within
            ``resident_cap_bytes``, return an evaluated GPU `mx.array` directly
            so downstream Metal consumers avoid host staging round-trips.
        resident_cap_bytes: Optional byte limit for returning a GPU-resident
            `mx.array`. Defaults to ``_UMP2_METAL_RESIDENT_B_IAP_CAP_BYTES``.

    Returns:
        C-contiguous float32 `np.ndarray` or GPU-resident float32 `mx.array` of
        shape ``(n_occ, n_vir, n_aux)``.
    """

    n_aux, n_ao, _ = b_tensor.shape
    n_occ = int(c_occ.shape[1])
    n_vir = int(c_vir.shape[1])
    cap = (
        _UMP2_METAL_RESIDENT_B_IAP_CAP_BYTES
        if resident_cap_bytes is None
        else max(0, int(resident_cap_bytes))
    )
    keep_on_gpu = return_gpu and (4 * n_occ * n_vir * n_aux <= cap)

    if n_occ == 0 or n_vir == 0 or n_aux == 0:
        if keep_on_gpu:
            with mx.stream(mx.gpu):
                return mx.zeros((n_occ, n_vir, n_aux), dtype=mx.float32)
        return np.empty((n_occ, n_vir, n_aux), dtype=np.float32, order="C")

    b_iap = None if keep_on_gpu else np.empty((n_occ, n_vir, n_aux), dtype=np.float32, order="C")
    gpu_slabs: list[mx.array] = []
    bytes_per_p = max(1, 4 * (n_ao * n_ao + 2 * n_ao * n_occ + n_occ * n_vir))
    p_blk = max(1, min(n_aux, _UMP2_METAL_HALF_TRANSFORM_CAP_BYTES // bytes_per_p))

    with mx.stream(mx.gpu):
        c_occ_gpu = mx.array(np.ascontiguousarray(c_occ, dtype=np.float32), dtype=mx.float32)
        c_vir_gpu = mx.array(np.ascontiguousarray(c_vir, dtype=np.float32), dtype=mx.float32)
        mx.eval(c_occ_gpu, c_vir_gpu)

        for p0 in range(0, n_aux, p_blk):
            p1 = min(n_aux, p0 + p_blk)
            bp = p1 - p0
            b_blk = b_tensor[p0:p1]
            if symmetrize_chunks:
                b_blk = 0.5 * b_blk + 0.5 * b_blk.transpose(0, 2, 1)
            b_blk_gpu = mx.array(
                np.ascontiguousarray(b_blk, dtype=np.float32),
                dtype=mx.float32,
            )
            b_2d = mx.reshape(b_blk_gpu, (bp * n_ao, n_ao))
            tmp_pui = mx.reshape(_gpu_gemm_fp32_nn(b_2d, c_occ_gpu), (bp, n_ao, n_occ))
            tmp_piu = mx.reshape(mx.transpose(tmp_pui, (0, 2, 1)), (bp * n_occ, n_ao))
            b_pia = mx.reshape(_gpu_gemm_fp32_nn(tmp_piu, c_vir_gpu), (bp, n_occ, n_vir))
            b_iap_blk = mx.transpose(b_pia, (1, 2, 0))
            mx.eval(b_iap_blk)
            if keep_on_gpu:
                gpu_slabs.append(b_iap_blk)
            else:
                assert b_iap is not None
                b_iap[:, :, p0:p1] = np.asarray(b_iap_blk, dtype=np.float32)
            del b_blk_gpu, b_2d, tmp_pui, tmp_piu, b_pia, b_iap_blk

        del c_occ_gpu, c_vir_gpu
        if keep_on_gpu:
            out_gpu = (
                mx.contiguous(gpu_slabs[0])
                if len(gpu_slabs) == 1
                else mx.concatenate(gpu_slabs, axis=2)
            )
            mx.eval(out_gpu)
            gpu_slabs.clear()
            return out_gpu

    assert b_iap is not None
    return b_iap


def run_riump2_os_mlx_fp32(
    b_iap_a: np.ndarray | mx.array,
    b_iap_b: np.ndarray | mx.array,
    eps_occ_a: np.ndarray,
    eps_vir_a: np.ndarray,
    eps_occ_b: np.ndarray,
    eps_vir_b: np.ndarray,
    *,
    block_a: int,
    block_b: int,
    working_set_bytes: int | None,
    profile: dict[str, object] | None = None,
    _cap_bytes: int | None = None,
) -> tuple[float, list[GemmInfo]]:
    """Run mixed-precision Metal FP32 opposite-spin RI-UMP2 with DF reduction.

    Args:
        b_iap_a: Alpha transformed three-center factor ``(n_oa, n_va, n_aux)``
            as a host `np.ndarray` or GPU-resident `mx.array`.
        b_iap_b: Beta transformed three-center factor ``(n_ob, n_vb, n_aux)``
            as a host `np.ndarray` or GPU-resident `mx.array`.
        eps_occ_a: Active alpha occupied orbital energies ``(n_oa,)``.
        eps_vir_a: Alpha virtual orbital energies ``(n_va,)``.
        eps_occ_b: Active beta occupied orbital energies ``(n_ob,)``.
        eps_vir_b: Beta virtual orbital energies ``(n_vb,)``.
        block_a: Alpha occupied tile size.
        block_b: Beta occupied tile size.
        working_set_bytes: Metal recommended working-set size in bytes or None.
        profile: Optional dictionary updated with timing and memory metrics.
        _cap_bytes: Optional internal override for resident alpha stripe bytes.

    Returns:
        Tuple ``(e_os, gemm_infos)`` with the opposite-spin alpha-beta
        correlation energy in Hartree and per-tile GEMM metadata.

    Raises:
        ValueError: If alpha and beta auxiliary dimensions differ.
    """

    n_oa, n_va, n_aux = b_iap_a.shape
    n_ob, n_vb, n_aux_b = b_iap_b.shape
    if n_aux != n_aux_b:
        msg = f"alpha and beta auxiliary counts differ: {n_aux} vs {n_aux_b}"
        raise ValueError(msg)
    if n_oa == 0 or n_ob == 0 or n_va == 0 or n_vb == 0 or n_aux == 0:
        return 0.0, []

    ranges_a = [(i0, min(n_oa, i0 + block_a)) for i0 in range(0, n_oa, block_a)]
    ranges_b = [(j0, min(n_ob, j0 + block_b)) for j0 in range(0, n_ob, block_b)]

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
    gemm_infos: list[GemmInfo] = []
    prepack_s = 0.0
    contract_reduce_s = 0.0

    with mx.stream(mx.gpu):
        use_mpp = _supports_mpp_fp32()
        stripes_a = _partition_stripes(
            range(len(ranges_a)),
            {
                ib: 4
                * (_fp32_padded_extent((i1 - i0) * n_va) if use_mpp else (i1 - i0) * n_va)
                * n_aux
                for ib, (i0, i1) in enumerate(ranges_a)
            },
            cap_bytes,
        )
        eps_total = (
            int(eps_occ_a.size) + int(eps_vir_a.size) + int(eps_occ_b.size) + int(eps_vir_b.size)
        )
        _admit_fp32_pack_phase(
            b_iap_a, b_iap_b, ranges_a, ranges_b, stripes_a,
            use_mpp=use_mpp, eps_count=eps_total, same_spin=False,
        )

        def _mpp_fits_int32(pm: int, pn: int) -> bool:
            return max(pm, pn, n_aux, pm * pn, pm * n_aux, pn * n_aux) < 2**31

        def _upload_fp32_block(
            b_iap: np.ndarray | mx.array,
            start: int,
            stop: int,
            n_vir: int,
        ) -> tuple[mx.array, int, int]:
            rows = (stop - start) * n_vir
            if isinstance(b_iap, mx.array):
                raw_gpu = mx.reshape(b_iap[start:stop], (rows, n_aux))
                if raw_gpu.dtype != mx.float32:
                    raw_gpu = raw_gpu.astype(mx.float32)
                if use_mpp:
                    padded_rows = _fp32_padded_extent(rows)
                    if padded_rows == rows:
                        return mx.contiguous(raw_gpu), padded_rows, 0
                    return mx.pad(raw_gpu, [(0, padded_rows - rows), (0, 0)]), padded_rows, 0
                return mx.contiguous(raw_gpu), rows, 0
            raw = b_iap[start:stop].reshape(rows, n_aux)
            if use_mpp:
                padded_rows = _fp32_padded_extent(rows)
                if padded_rows == rows:
                    arr = np.ascontiguousarray(raw, dtype=np.float32)
                else:
                    arr = np.zeros((padded_rows, n_aux), dtype=np.float32)
                    arr[:rows, :] = raw
                return mx.array(arr, dtype=mx.float32), padded_rows, int(arr.nbytes)
            arr = np.ascontiguousarray(raw, dtype=np.float32)
            return mx.array(arr, dtype=mx.float32), rows, int(arr.nbytes)

        eps_occ_a_df = _split_f64_to_df_gpu(eps_occ_a)
        eps_vir_a_df = _split_f64_to_df_gpu(eps_vir_a)
        eps_occ_b_df = _split_f64_to_df_gpu(eps_occ_b)
        eps_vir_b_df = _split_f64_to_df_gpu(eps_vir_b)
        mx.eval(eps_occ_a_df, eps_vir_a_df, eps_occ_b_df, eps_vir_b_df)

        for stripe in stripes_a:
            b_a_stripe: dict[int, tuple[mx.array, int]] = {}
            lhs_unbilled: dict[int, int] = {}
            t_up = time.perf_counter()
            for ib in stripe:
                i0, i1 = ranges_a[ib]
                buf, pm, i_bytes = _upload_fp32_block(b_iap_a, i0, i1, n_va)
                b_a_stripe[ib] = (buf, pm)
                lhs_unbilled[ib] = i_bytes
            mx.eval(*(buf for buf, _ in b_a_stripe.values()))
            prepack_s += time.perf_counter() - t_up
            _record_memory_peak(profile)

            for j0, j1 in ranges_b:
                bj = j1 - j0
                t_up_j = time.perf_counter()
                b_j_gpu, pn, j_copy_bytes = _upload_fp32_block(b_iap_b, j0, j1, n_vb)
                mx.eval(b_j_gpu)
                prepack_s += time.perf_counter() - t_up_j

                b_j_t = None if use_mpp else mx.swapaxes(b_j_gpu, 0, 1)
                t_c = time.perf_counter()
                pending: list[tuple[mx.array, int, int]] = []
                for ib in stripe:
                    i0, i1 = ranges_a[ib]
                    bi = i1 - i0
                    b_i_gpu, pm = b_a_stripe[ib]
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
                        m_i = bi * n_va
                        n_j = bj * n_vb
                        i_flat = _gpu_matmul_fp32(
                            b_i_gpu[:m_i, :],
                            mx.swapaxes(b_j_gpu[:n_j, :], 0, 1),
                        )
                        reduce_padded_n = n_j
                    else:
                        assert b_j_t is not None
                        i_flat = _gpu_matmul_fp32(b_i_gpu, b_j_t)
                        reduce_padded_n = pn

                    partials = _dispatch_ump2_os_reduce(
                        i_flat,
                        eps_occ_a_df,
                        eps_occ_b_df,
                        eps_vir_a_df,
                        eps_vir_b_df,
                        padded_n=reduce_padded_n,
                        bi=bi,
                        bj=bj,
                        n_va=n_va,
                        n_vb=n_vb,
                        i0=i0,
                        j0=j0,
                        use_u64=False,
                    )
                    i_copy_bytes = lhs_unbilled.pop(ib, 0)
                    pending.append((partials, int(i_flat.nbytes), i_copy_bytes + j_copy_bytes))
                    del i_flat
                    j_copy_bytes = 0
                    if len(pending) >= _FP32_BATCH_BLOCKS:
                        mx.eval(*(item[0] for item in pending))
                        for p_arr, tile_bytes, c_bytes in pending:
                            d_os, _ = _sum_partials_host(p_arr)
                            e_os += d_os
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
                    for p_arr, tile_bytes, c_bytes in pending:
                        d_os, _ = _sum_partials_host(p_arr)
                        e_os += d_os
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
                del b_j_gpu

            del b_a_stripe
        del eps_occ_a_df, eps_vir_a_df, eps_occ_b_df, eps_vir_b_df

    if profile is not None:
        profile["os_prepack_s"] = prepack_s
        profile["os_contract_reduce_s"] = contract_reduce_s
    return e_os, gemm_infos


def run_riump2_os_ozaki_metal(
    b_iap_a: np.ndarray,
    b_iap_b: np.ndarray,
    eps_occ_a: np.ndarray,
    eps_vir_a: np.ndarray,
    eps_occ_b: np.ndarray,
    eps_vir_b: np.ndarray,
    *,
    block_a: int,
    block_b: int,
    target_prefix: Literal[16, 18],
    workspace: int,
    min_dim: int,
    min_ops: int,
    host: Hardware,
    profile: dict[str, object] | None = None,
    _pack_cap_bytes: int | None = None,
) -> tuple[float, list[GemmInfo]]:
    """Run Metal-native Ozaki-II FP64 opposite-spin RI-UMP2 with DF reduction.

    Args:
        b_iap_a: Pre-rounded float64 alpha factor ``(n_oa, n_va, n_aux)``.
        b_iap_b: Pre-rounded float64 beta factor ``(n_ob, n_vb, n_aux)``.
        eps_occ_a: Active alpha occupied orbital energies ``(n_oa,)``.
        eps_vir_a: Alpha virtual orbital energies ``(n_va,)``.
        eps_occ_b: Active beta occupied orbital energies ``(n_ob,)``.
        eps_vir_b: Beta virtual orbital energies ``(n_vb,)``.
        block_a: Alpha occupied tile size.
        block_b: Beta occupied tile size.
        target_prefix: Ozaki-II CRT modulus prefix target (``16`` or ``18``).
        workspace: Ozaki-II Metal workspace budget in bytes.
        min_dim: Minimum matrix dimension for Ozaki-II GPU dispatch.
        min_ops: Minimum ``2*m*n*k`` flop count for Ozaki-II GPU dispatch.
        host: Validated Metal 4 `Hardware` descriptor.
        profile: Optional dictionary updated with timing and memory metrics.
        _pack_cap_bytes: Optional internal override for resident alpha pack cap.

    Returns:
        Tuple ``(e_os, gemm_infos)`` with the opposite-spin alpha-beta
        correlation energy in Hartree and per-tile GEMM metadata.

    Raises:
        ValueError: If alpha and beta auxiliary dimensions differ.
        OverflowError: If panel width exceeds Ozaki-II residue power limits.
    """

    n_oa, n_va, n_aux = b_iap_a.shape
    n_ob, n_vb, n_aux_b = b_iap_b.shape
    if n_aux != n_aux_b:
        msg = f"alpha and beta auxiliary counts differ: {n_aux} vs {n_aux_b}"
        raise ValueError(msg)
    if n_oa == 0 or n_ob == 0 or n_va == 0 or n_vb == 0 or n_aux == 0:
        return 0.0, []

    depth = _padded(n_aux, TILE_K)
    recommended = host.recommended_bytes or (16 << 30)
    eff_budget = min(workspace, MAX_WORKSPACE, recommended // 10)
    pack_cap = (
        _pack_cap_bytes
        if _pack_cap_bytes is not None
        else max(eff_budget, min(_PACK_CAP_BYTES, recommended // 4))
    )

    ranges_a = [(i0, min(n_oa, i0 + block_a)) for i0 in range(0, n_oa, block_a)]
    ranges_b = [(j0, min(n_ob, j0 + block_b)) for j0 in range(0, n_ob, block_b)]
    n_blocks_a = len(ranges_a)
    n_blocks_b = len(ranges_b)

    gpu_blocks_a: set[int] = set()
    pair_mode: dict[tuple[int, int], str] = {}
    for ib in range(n_blocks_a):
        bi = ranges_a[ib][1] - ranges_a[ib][0]
        m = bi * n_va
        for jb in range(n_blocks_b):
            bj = ranges_b[jb][1] - ranges_b[jb][0]
            n = bj * n_vb
            if min(m, n, n_aux) < min_dim or 2 * m * n * n_aux < min_ops:
                pair_mode[(ib, jb)] = "cpu_small"
            elif _ozaki_single_tile_fits(m, n, n_aux, target_prefix, eff_budget):
                pair_mode[(ib, jb)] = "gpu_prepacked"
                gpu_blocks_a.add(ib)
            else:
                pair_mode[(ib, jb)] = "qc_gemm_fallback"

    e_os = 0.0
    gemm_infos: list[GemmInfo] = []
    prepack_s = 0.0
    contract_reduce_s = 0.0

    need_cpu_bufs = any(mode != "gpu_prepacked" for mode in pair_mode.values())
    has_gemm_fallback = any(mode == "qc_gemm_fallback" for mode in pair_mode.values())
    sorted_gpu_a = sorted(gpu_blocks_a)
    stripes_a = _partition_stripes(
        sorted_gpu_a,
        {
            ib: target_prefix
            * _ozaki_padded_extent((ranges_a[ib][1] - ranges_a[ib][0]) * n_va, depth)
            * depth
            for ib in sorted_gpu_a
        },
        pack_cap,
    )
    eps_total = (
        int(eps_occ_a.size) + int(eps_vir_a.size) + int(eps_occ_b.size) + int(eps_vir_b.size)
    )
    _admit_ozaki_pack_phase(
        b_iap_a, b_iap_b, ranges_a, ranges_b, stripes_a,
        depth=depth, target_prefix=target_prefix, eff_budget=eff_budget,
        need_cpu_bufs=need_cpu_bufs, has_gemm_fallback=has_gemm_fallback,
        eps_count=eps_total, same_spin=False,
    )

    if need_cpu_bufs:
        eps_vv = eps_vir_a[:, None] + eps_vir_b[None, :]
        iajb_buf = np.empty((n_va, n_vb), dtype=np.float64)
        denom_buf = np.empty((n_va, n_vb), dtype=np.float64)
        t_buf = np.empty((n_va, n_vb), dtype=np.float64)
        t_fb = time.perf_counter()
        for ib in range(n_blocks_a):
            i0, i1 = ranges_a[ib]
            bi = i1 - i0
            b_i = b_iap_a[i0:i1].reshape(bi * n_va, n_aux)
            for jb in range(n_blocks_b):
                mode = pair_mode[(ib, jb)]
                if mode == "gpu_prepacked":
                    continue
                j0, j1 = ranges_b[jb]
                bj = j1 - j0
                b_j = b_iap_b[j0:j1].reshape(bj * n_vb, n_aux)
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
                e_os += _cpu_accumulate_os_block(
                    i_flat,
                    eps_occ_a,
                    eps_occ_b,
                    eps_vv,
                    i0=i0,
                    j0=j0,
                    bi=bi,
                    bj=bj,
                    n_va=n_va,
                    n_vb=n_vb,
                    iajb_buf=iajb_buf,
                    denom_buf=denom_buf,
                    t_buf=t_buf,
                )
                del i_flat  # Release any exported MLX result before the next block.
        contract_reduce_s += time.perf_counter() - t_fb

    if not gpu_blocks_a:
        if profile is not None:
            profile["os_prepack_s"] = prepack_s
            profile["os_contract_reduce_s"] = contract_reduce_s
        return e_os, gemm_infos

    with mx.stream(mx.gpu):
        eps_occ_a_df = _split_f64_to_df_gpu(eps_occ_a)
        eps_vir_a_df = _split_f64_to_df_gpu(eps_vir_a)
        eps_occ_b_df = _split_f64_to_df_gpu(eps_occ_b)
        eps_vir_b_df = _split_f64_to_df_gpu(eps_vir_b)
        mx.eval(eps_occ_a_df, eps_vir_a_df, eps_occ_b_df, eps_vir_b_df)

        for stripe in stripes_a:
            packed_lhs = {}
            t_pack = time.perf_counter()
            for ib in stripe:
                i0, i1 = ranges_a[ib]
                bi = i1 - i0
                b_i = np.ascontiguousarray(b_iap_a[i0:i1].reshape(bi * n_va, n_aux))
                pm = _ozaki_padded_extent(bi * n_va, depth)
                packed_lhs[ib] = _pack_ozaki_block(
                    b_i,
                    padded_m=pm,
                    depth=depth,
                    planes=target_prefix,
                    column=False,
                )
            lhs_unbilled_oz: dict[int, int] = {
                ib: packed_lhs[ib].upload_bytes for ib in stripe
            }
            prepack_s += time.perf_counter() - t_pack
            _record_memory_peak(profile)

            for jb in range(n_blocks_b):
                active_ibs = [ib for ib in stripe if pair_mode[(ib, jb)] == "gpu_prepacked"]
                if not active_ibs:
                    continue

                j0, j1 = ranges_b[jb]
                bj = j1 - j0
                t_pack_j = time.perf_counter()
                b_j = np.ascontiguousarray(b_iap_b[j0:j1].reshape(bj * n_vb, n_aux))
                pn = _ozaki_padded_extent(bj * n_vb, depth)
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
                    i0, i1 = ranges_a[ib]
                    bi = i1 - i0
                    blk_i = packed_lhs[ib]
                    pm = blk_i.padded_m
                    pair_prefix = choose_prefix(blk_i.width, width_j, n_aux, allow_14=False)
                    if pair_prefix is None or pair_prefix > target_prefix:
                        msg = (
                            f"Pre-rounded opposite-spin block pair ({ib}, {jb}) exceeded "
                            f"target_prefix={target_prefix}"
                        )
                        raise OverflowError(msg)

                    rows_per_group = 128 if (depth >= 1024 and pm % 128 == 0) else 64
                    fused_dims = mx.array(
                        [pm, pn, depth, pair_prefix, 0, 0, 0, 0],
                        dtype=mx.int32,
                    )
                    (merged,) = _ozaki_metal.kernel(_ozaki_metal.FUSED[rows_per_group, 64])(
                        inputs=[blk_i.lhs, rhs_j, fused_dims],
                        output_shapes=[(pair_prefix, pm, pn)],
                        output_dtypes=[mx.uint8],
                        grid=(128 * (pn // 64), pm // rows_per_group, pair_prefix),
                        threadgroup=GROUP,
                        stream=mx.gpu,
                    )
                    garner_dims = mx.array(
                        [pm, pn, 0, pair_prefix, 0, 0, 0, 0],
                        dtype=mx.int32,
                    )
                    (words,) = _ozaki_metal.kernel(_ozaki_metal.GARNER)(
                        template=[("OZ_FIRST", pair_prefix)],
                        inputs=[merged, blk_i.exp_gpu, exp_j_gpu, garner_dims],
                        output_shapes=[(pm, pn, 2)],
                        output_dtypes=[mx.uint32],
                        grid=(pn, pm, 1),
                        threadgroup=(32, 4, 1),
                        stream=mx.gpu,
                    )
                    partials = _dispatch_ump2_os_reduce(
                        words,
                        eps_occ_a_df,
                        eps_occ_b_df,
                        eps_vir_a_df,
                        eps_vir_b_df,
                        padded_n=pn,
                        bi=bi,
                        bj=bj,
                        n_va=n_va,
                        n_vb=n_vb,
                        i0=i0,
                        j0=j0,
                        use_u64=True,
                    )
                    mx.eval(partials)
                    d_os, _ = _sum_partials_host(partials)
                    e_os += d_os

                    scratch_bytes = (
                        pair_prefix * (pm * depth + depth * pn + pm * pn) + 8 * pm * pn
                    )
                    i_copy_bytes = lhs_unbilled_oz.pop(ib, 0)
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
                del rhs_j, exp_j_gpu, blk_j

            del packed_lhs
        del eps_occ_a_df, eps_vir_a_df, eps_occ_b_df, eps_vir_b_df

    if profile is not None:
        profile["os_prepack_s"] = prepack_s
        profile["os_contract_reduce_s"] = contract_reduce_s
    return e_os, gemm_infos
