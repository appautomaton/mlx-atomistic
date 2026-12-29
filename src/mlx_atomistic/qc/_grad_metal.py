"""Metal GPU analytical gradient kernels, CPHF operators, and 3c-ERI derivatives."""

from __future__ import annotations

import math
import os
import platform
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from typing import Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._ozaki.tiles import GROUP, _padded
from mlx_atomistic.qc._backend import bounded_qc_allocator, bounded_qc_cache
from mlx_atomistic.qc._eri_metal import (
    _ERI3C_COMMON_HEADER,
    _FP32_SAFE_COEFF_MAX,
    _FP32_SAFE_COORD_MAX,
    _build_rec_plan_metal_table,
    _fp32_safe_array,
    _fp32_safe_exponents,
    _scaled_coulomb_r_hat_f64,
    _tuv_degrees,
    apply_eri_3c_schwarz_mask,
    compute_eri_3c_metal,
)
from mlx_atomistic.qc._gto_grad_kernels import (
    _aux_grad_screening_log_scale,
    _build_pair_e3d_and_grad_small,
    _collect_ao_pair_batch_grad,
    _expand_basis_grad,
    _group_aux_by_l_grad,
    _group_shell_pairs_by_l_grad,
    _resolve_n_atoms,
    _tuv_add_table_shifted,
)
from mlx_atomistic.qc._gto_kernels import (
    _IGNORE_FP,
    _TWO_PI_5_2,
    _ao_indices_for_shell_chunk,
    _check_finite_array,
    _shell_slice_chunks,
    _tuv_add_table,
    _tuv_count,
)
from mlx_atomistic.qc._mp2_metal import _fp32_padded_extent, _mpp_fp32_kernel
from mlx_atomistic.qc._spherical import cart_to_sph_matrix, n_cart
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.integrals import (
    _as_real_array,
    _as_real_f64_contiguous,
    _contiguous_ri_factor,
    _validate_nonneg_real,
)

GradBackend = Literal["auto", "cpu", "metal"]

MAX_METAL_GRAD_L_TOT: int = 10

_AUTO_MIN_FLOP_PROXY = 1_000_000
_AUTO_MIN_N_AO = 64
_CPHF_RESIDENT_CAP_BYTES = 512 << 20
_CPHF_STREAM_SLAB_BYTES = 256 << 20
_CPHF_EXCH_SCRATCH_CAP_BYTES = 64 << 20
_DEFAULT_GRAD_CHUNK_BYTES = 64 << 20
_METAL_CACHE_CAP_BYTES = 256 << 20
_MPP_MIN_OPS = 65_536

_DF_CPHF_HEADER = r"""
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

inline float2 df_add_f(float2 a, float b) {
    float2 s = df_two_sum(a.x, b);
    s.y += a.y;
    return df_two_sum(s.x, s.y);
}

inline float2 df_mul_f(float2 a, float b) {
    float2 p = df_two_prod(a.x, b);
    p.y = metal::precise::fma(a.y, b, p.y);
    return df_two_sum(p.x, p.y);
}
"""

_CPHF_COULOMB_V_SOURCE = r"""
    threadgroup float2 s_acc[128];
    const uint n_aux = uint(dims[0]);
    const uint n_ao2 = uint(dims[1]);
    const uint q = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    if (q >= n_aux) {
        return;
    }

    float2 acc = float2(0.0f, 0.0f);
    const size_t row_base = size_t(q) * size_t(n_ao2);
    for (uint k = tid; k < n_ao2; k += 128u) {
        const float b_val = b_flat[row_base + size_t(k)];
        const float2 m_val = float2(m_hi[k], m_lo[k]);
        acc = df_add(acc, df_mul_f(m_val, b_val));
    }

    s_acc[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 64u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            s_acc[tid] = df_add(s_acc[tid], s_acc[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        v_df[size_t(q) * 2u + 0u] = s_acc[0].x;
        v_df[size_t(q) * 2u + 1u] = s_acc[0].y;
    }
"""

_CPHF_COULOMB_J_SOURCE = r"""
    const uint n_aux = uint(dims[0]);
    const uint n_ao2 = uint(dims[1]);
    const uint k = thread_position_in_grid.x;
    if (k >= n_ao2) {
        return;
    }

    float2 acc = float2(0.0f, 0.0f);
    for (uint q = 0u; q < n_aux; ++q) {
        const float b_val = b_flat[size_t(q) * size_t(n_ao2) + size_t(k)];
        const float2 vq = float2(v_df[size_t(q) * 2u + 0u], v_df[size_t(q) * 2u + 1u]);
        acc = df_add(acc, df_mul_f(vq, b_val));
    }

    j_df[size_t(k) * 2u + 0u] = acc.x;
    j_df[size_t(k) * 2u + 1u] = acc.y;
"""

_ERI3C_GRAD_REDUCE_PP_SOURCE = r"""
    const uint n_pp = uint(dims[0]);
    const uint n_qp = uint(dims[1]);
    const size_t total = size_t(n_pp) * 6u;
    const size_t idx = size_t(thread_position_in_grid.x);
    if (idx >= total) {
        return;
    }

    const uint pp = uint(idx / 6u);
    const uint comp = uint(idx - size_t(pp) * 6u);
    const size_t row_base = size_t(pp) * size_t(n_qp) * 6u + size_t(comp);

    float2 acc = float2(0.0f, 0.0f);
    for (uint qp = 0u; qp < n_qp; ++qp) {
        acc = df_add_f(acc, pair_out[row_base + size_t(qp) * 6u]);
    }

    out_pp[idx * 2u + 0u] = acc.x;
    out_pp[idx * 2u + 1u] = acc.y;
"""

_ERI3C_GRAD_REDUCE_QP_SOURCE = r"""
    const uint n_pp = uint(dims[0]);
    const uint n_qp = uint(dims[1]);
    const size_t total = size_t(n_qp) * 3u;
    const size_t idx = size_t(thread_position_in_grid.x);
    if (idx >= total) {
        return;
    }

    const uint qp = uint(idx / 3u);
    const uint axis = uint(idx - size_t(qp) * 3u);
    const size_t col_off = size_t(qp) * 6u + size_t(3u + axis);
    const size_t pp_stride = size_t(n_qp) * 6u;

    float2 acc = float2(0.0f, 0.0f);
    for (uint pp = 0u; pp < n_pp; ++pp) {
        acc = df_add_f(acc, pair_out[size_t(pp) * pp_stride + col_off]);
    }

    out_qp[idx * 2u + 0u] = acc.x;
    out_qp[idx * 2u + 1u] = acc.y;
"""


def validate_grad_backend(backend: object) -> GradBackend:
    """Validate an analytical gradient backend selector.

    Args:
        backend: Candidate backend string, expected to be ``"auto"``,
            ``"cpu"``, or ``"metal"``.

    Returns:
        Validated `GradBackend` literal.

    Raises:
        ValueError: If ``backend`` is not one of ``"auto"``, ``"cpu"``, or
            ``"metal"``.
    """

    if not isinstance(backend, str) or backend not in ("auto", "cpu", "metal"):
        msg = f"backend must be 'auto', 'cpu', or 'metal', got {backend!r}"
        raise ValueError(msg)
    return backend


def resolve_grad_backend(
    backend: object,
    *,
    n_ao: int,
    n_aux: int,
) -> Literal["cpu", "metal"]:
    """Resolve ``"auto"``, ``"cpu"``, or ``"metal"`` to a concrete execution backend.

    Respects the active MLX default device under ``"auto"`` so CPU-default test
    suites stay on the exact float64 CPU path unless ``backend="metal"`` is
    requested explicitly. Fails closed with `RuntimeError` when
    ``backend="metal"`` is requested without an available Metal GPU.

    Args:
        backend: Requested backend selector (``"auto"``, ``"cpu"``, or
            ``"metal"``).
        n_ao: Orbital basis function count.
        n_aux: Auxiliary basis function count.

    Returns:
        Concrete backend string, either ``"cpu"`` or ``"metal"``.

    Raises:
        ValueError: If ``backend`` is invalid or ``n_ao`` / ``n_aux`` are
            negative.
        RuntimeError: If ``backend="metal"`` is requested without an available
            Apple Silicon Metal GPU.
    """

    selected = validate_grad_backend(backend)
    if isinstance(n_ao, bool) or not isinstance(n_ao, (int, np.integer)) or int(n_ao) < 0:
        msg = f"n_ao must be a nonnegative integer, got {n_ao!r}"
        raise ValueError(msg)
    if isinstance(n_aux, bool) or not isinstance(n_aux, (int, np.integer)) or int(n_aux) < 0:
        msg = f"n_aux must be a nonnegative integer, got {n_aux!r}"
        raise ValueError(msg)

    if selected == "cpu":
        return "cpu"
    if selected == "metal":
        if not mx.metal.is_available():
            msg = "Metal GPU gradient backend requires Apple Silicon Metal GPU"
            raise RuntimeError(msg)
        return "metal"

    if os.environ.get("MLX_ATOMISTIC_DEVICE", "").strip().lower() == "cpu":
        return "cpu"

    n_ao_i = int(n_ao)
    n_aux_i = int(n_aux)
    if (
        mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and (n_ao_i * n_ao_i * n_aux_i >= _AUTO_MIN_FLOP_PROXY or n_ao_i >= _AUTO_MIN_N_AO)
    ):
        return "metal"
    return "cpu"


@cache
def _supports_mpp_fp32_gpu() -> bool:
    """Return whether the Metal GPU supports exact IEEE-754 FP32 MPP matmul2d.

    Queries ``mx.device_info(mx.gpu)`` directly rather than inspecting the outer
    ``mx.default_device()`` so explicit ``mx.stream(mx.gpu)`` calls under a CPU
    default device still dispatch to Apple10 MPP.
    """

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


@cache
def _gpu_matmul_uses_tf32() -> bool:
    """Probe directly on ``mx.gpu`` whether ``mx.matmul`` truncates FP32 to TF32."""

    with mx.stream(mx.gpu):
        x = mx.full((64, 128), 1.0 + 2.0**-12, dtype=mx.float32)
        weight = mx.ones((128, 128), dtype=mx.float32)
        expected = 128.03125
        val = mx.matmul(x, mx.swapaxes(weight, 0, 1))[0, 0]
        mx.eval(val)
        return float(val.item()) != expected


@cache
def _gpu_block_mm_is_exact_fp32() -> bool:
    """Probe directly on ``mx.gpu`` whether ``mx.block_masked_mm`` is exact FP32."""

    with mx.stream(mx.gpu):
        x = mx.full((64, 128), 1.0 + 2.0**-12, dtype=mx.float32)
        weight = mx.ones((128, 128), dtype=mx.float32)
        expected = 128.03125
        val = mx.block_masked_mm(
            x,
            mx.swapaxes(weight, 0, 1),
            block_size=32,
            mask_out=mx.ones((1, 1), dtype=mx.bool_),
        )[0, 0]
        mx.eval(val)
        return float(val.item()) == expected


def _pad_rows_f32_gpu(mat: mx.array, padded_rows: int) -> mx.array:
    rows = int(mat.shape[0])
    if rows == padded_rows:
        return mx.contiguous(mat)
    return mx.pad(mat, [(0, padded_rows - rows), (0, 0)])


def _mpp_fits_int32(pm: int, pn: int, k: int) -> bool:
    return max(pm, pn, k, pm * pn, pm * k, pn * k) < 2**31


def _gpu_matmul_fp32_nt(a: mx.array, b: mx.array) -> mx.array:
    """Compute exact IEEE-754 FP32 ``a @ b.T`` on ``mx.gpu`` without TF32 rounding."""

    m, k = int(a.shape[0]), int(a.shape[1])
    n = int(b.shape[0])
    if m == 0 or n == 0 or k == 0:
        return mx.zeros((m, n), dtype=mx.float32)

    if not _gpu_matmul_uses_tf32():
        return mx.matmul(a, mx.swapaxes(b, 0, 1))

    use_mpp = _supports_mpp_fp32_gpu()
    block_exact = _gpu_block_mm_is_exact_fp32()
    if use_mpp and (2 * m * n * k >= _MPP_MIN_OPS or not block_exact):
        pm = _fp32_padded_extent(m)
        pn = _padded(n, 64)
        if _mpp_fits_int32(pm, pn, k):
            lhs_pad = _pad_rows_f32_gpu(a, pm)
            rhs_pad = _pad_rows_f32_gpu(b, pn)
            rm = 128 if pm % 128 == 0 else 64
            # Pad dims to 8 int32 values (32 B) for MLX 0.33 address-space safety.
            dims = mx.array([pm, pn, k, 0, 0, 0, 0, 0], dtype=mx.int32)
            (out_pad,) = _mpp_fp32_kernel(rm)(
                inputs=[lhs_pad, rhs_pad, dims],
                output_shapes=[(pm, pn)],
                output_dtypes=[mx.float32],
                grid=(128 * (pn // 64), pm // rm, 1),
                threadgroup=GROUP,
                stream=mx.gpu,
            )
            return out_pad[:m, :n]

    if block_exact:
        return mx.block_masked_mm(
            a,
            mx.swapaxes(b, 0, 1),
            block_size=32,
            mask_out=mx.ones((1, 1), dtype=mx.bool_),
        )

    msg = (
        "Metal GPU did not preserve exact IEEE-754 FP32 matrix products. "
        "Restart with MLX_ENABLE_TF32=0."
    )
    raise RuntimeError(msg)


def _gpu_matmul_fp32(a: mx.array, b: mx.array) -> mx.array:
    """Compute exact IEEE-754 FP32 ``a @ b`` on ``mx.gpu`` without TF32 rounding."""

    m, k = int(a.shape[0]), int(a.shape[1])
    n = int(b.shape[1])
    if m == 0 or n == 0 or k == 0:
        return mx.zeros((m, n), dtype=mx.float32)

    if not _gpu_matmul_uses_tf32():
        return mx.matmul(a, b)

    use_mpp = _supports_mpp_fp32_gpu()
    block_exact = _gpu_block_mm_is_exact_fp32()
    if use_mpp and (2 * m * n * k >= _MPP_MIN_OPS or not block_exact):
        pm = _fp32_padded_extent(m)
        pn = _padded(n, 64)
        if _mpp_fits_int32(pm, pn, k):
            b_t = mx.contiguous(mx.swapaxes(b, 0, 1))
            return _gpu_matmul_fp32_nt(a, b_t)

    if block_exact:
        return mx.block_masked_mm(
            a,
            b,
            block_size=32,
            mask_out=mx.ones((1, 1), dtype=mx.bool_),
        )

    msg = (
        "Metal GPU did not preserve exact IEEE-754 FP32 matrix products. "
        "Restart with MLX_ENABLE_TF32=0."
    )
    raise RuntimeError(msg)


def _gpu_matmul_fp32_batched(a: mx.array, b: mx.array) -> mx.array:
    """Compute exact IEEE-754 FP32 batched ``a @ b`` for 3D ``(B, M, K) @ (B, K, N)``."""

    batch, m, k = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
    n = int(b.shape[2])
    if batch == 0 or m == 0 or n == 0 or k == 0:
        return mx.zeros((batch, m, n), dtype=mx.float32)
    if batch == 1:
        return _gpu_matmul_fp32(a[0], b[0])[None, :, :]
    if not _gpu_matmul_uses_tf32():
        return mx.matmul(a, b)
    if _gpu_block_mm_is_exact_fp32():
        return mx.block_masked_mm(
            a,
            b,
            block_size=32,
            mask_out=mx.ones((1, 1), dtype=mx.bool_),
        )
    if _supports_mpp_fp32_gpu():
        slices = [_gpu_matmul_fp32(a[i], b[i]) for i in range(batch)]
        return mx.stack(slices, axis=0)
    msg = (
        "Metal GPU did not preserve exact IEEE-754 FP32 batched matrix products. "
        "Restart with MLX_ENABLE_TF32=0."
    )
    raise RuntimeError(msg)


@_admission.workspace_scope()
def compute_eri_3c_for_grad(
    basis: BasisSet,
    aux_basis: BasisSet,
    *,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float = 1e-12,
    precision: Literal["fp64", "fp32"] = "fp64",
    backend: GradBackend = "cpu",
) -> np.ndarray:
    """Evaluate three-center ERIs for gradient workflows on CPU or Metal GPU.

    When ``backend == "metal"`` and ``precision == "fp32"``, dispatches
    directly to `compute_eri_3c_metal` with ``require_default_gpu=False`` so
    explicit ``backend="metal"`` gradient calls execute on Metal GPU even under
    a CPU default MLX device. Raises `RuntimeError` if ``backend == "metal"``
    is requested without an available Apple Silicon Metal GPU.

    Args:
        basis: Orbital `BasisSet` instance.
        aux_basis: Auxiliary `BasisSet` instance.
        pair_screen_tol: Primitive-pair screening tolerance. Defaults to
            ``1e-15``.
        schwarz_tol: Cauchy-Schwarz shell-triple screening threshold used on
            the Metal FP32 path. Defaults to ``1e-12``.
        precision: Integral precision, ``"fp64"`` or ``"fp32"``.
        backend: Execution backend selector, ``"auto"``, ``"cpu"``, or
            ``"metal"``. Defaults to ``"cpu"``.

    Returns:
        Contiguous float64 three-center ERI tensor of shape
        ``(n_aux, n_ao, n_ao)``.

    Raises:
        ValueError: If ``backend``, ``precision``, or ``schwarz_tol`` is
            invalid.
        RuntimeError: If ``backend="metal"`` is requested without an available
            Apple Silicon Metal GPU.
    """

    from mlx_atomistic.qc.integrals import compute_eri_3c

    backend_val = validate_grad_backend(backend)
    schwarz_val = _validate_nonneg_real(schwarz_tol, "schwarz_tol")
    if precision not in ("fp64", "fp32"):
        msg = f"precision must be 'fp64' or 'fp32', got {precision!r}"
        raise ValueError(msg)
    if backend_val == "metal":
        if not mx.metal.is_available():
            msg = "compute_eri_3c_for_grad backend='metal' requires Apple Silicon Metal GPU"
            raise RuntimeError(msg)
        if precision == "fp32":
            # The other routes pass the same check inside compute_eri_3c.
            _admission.ensure_workspace(8 * aux_basis.n_ao * basis.n_ao**2)
            return compute_eri_3c_metal(
                basis,
                aux_basis,
                pair_screen_tol=pair_screen_tol,
                schwarz_tol=schwarz_val,
                precision="fp32",
                require_default_gpu=False,
            )
    return compute_eri_3c(
        basis,
        aux_basis,
        pair_screen_tol=pair_screen_tol,
        schwarz_tol=schwarz_val,
        precision=precision,
        backend=backend_val,
    )


@cache
def _cphf_coulomb_v_kernel():
    return mx.fast.metal_kernel(
        name="qc_cphf_coulomb_v_df",
        input_names=["b_flat", "m_hi", "m_lo", "dims"],
        output_names=["v_df"],
        header=_DF_CPHF_HEADER,
        source=_CPHF_COULOMB_V_SOURCE,
    )


@cache
def _cphf_coulomb_j_kernel():
    return mx.fast.metal_kernel(
        name="qc_cphf_coulomb_j_df",
        input_names=["b_flat", "v_df", "dims"],
        output_names=["j_df"],
        header=_DF_CPHF_HEADER,
        source=_CPHF_COULOMB_J_SOURCE,
    )


def _split_f64_hi_lo(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f64 = np.ascontiguousarray(arr, dtype=np.float64)
    hi = f64.astype(np.float32)
    lo = (f64 - hi.astype(np.float64)).astype(np.float32)
    return hi, lo


def _coulomb_slab_df_gpu(b_slab_gpu: mx.array, m_unit_flat: np.ndarray) -> mx.array:
    """Compute double-float Coulomb slab ``(B_slab @ m) @ B_slab`` on ``mx.gpu``."""

    bp = int(b_slab_gpu.shape[0])
    n_ao = int(b_slab_gpu.shape[1])
    n_ao2 = n_ao * n_ao
    b_flat = mx.contiguous(b_slab_gpu.reshape(bp, n_ao2))

    m_hi_np, m_lo_np = _split_f64_hi_lo(m_unit_flat)
    m_hi_gpu = mx.array(m_hi_np, dtype=mx.float32)
    m_lo_gpu = mx.array(m_lo_np, dtype=mx.float32)
    dims = mx.array([bp, n_ao2, 0, 0, 0, 0, 0, 0], dtype=mx.int32)

    (v_df,) = _cphf_coulomb_v_kernel()(
        inputs=[b_flat, m_hi_gpu, m_lo_gpu, dims],
        output_shapes=[(bp, 2)],
        output_dtypes=[mx.float32],
        grid=(128 * bp, 1, 1),
        threadgroup=(128, 1, 1),
        stream=mx.gpu,
    )
    (j_df,) = _cphf_coulomb_j_kernel()(
        inputs=[b_flat, v_df, dims],
        output_shapes=[(n_ao2, 2)],
        output_dtypes=[mx.float32],
        grid=(n_ao2, 1, 1),
        threadgroup=(min(256, n_ao2), 1, 1),
        stream=mx.gpu,
    )
    return j_df


def _decode_df_matrix_host(df_gpu: mx.array, n_ao: int) -> np.ndarray:
    arr = np.asarray(df_gpu, dtype=np.float32).reshape(n_ao, n_ao, 2).astype(np.float64)
    return arr[:, :, 0] + arr[:, :, 1]


def _exchange_slab_k_gpu(
    b_slab_gpu: mx.array,
    m_unit_gpu: mx.array,
    *,
    exch_scratch_cap: int | None = None,
) -> mx.array | np.ndarray:
    """Compute full exchange ``sum_Q B_Q @ M @ B_Q`` over a GPU ``B`` slab.

    Returns an unevaluated `mx.array` when the slab fits in a single exchange
    sub-slab so callers can fuse synchronization with Coulomb, or a host
    float64 array accumulated across sub-slabs when chunking is required.
    """

    if exch_scratch_cap is None:
        cap = _CPHF_EXCH_SCRATCH_CAP_BYTES
    else:
        if isinstance(exch_scratch_cap, bool) or not isinstance(
            exch_scratch_cap, (int, np.integer)
        ):
            msg = (
                "exch_scratch_cap must be a positive integer or None, "
                f"got {exch_scratch_cap!r}"
            )
            raise ValueError(msg)
        cap = int(exch_scratch_cap)
        if cap < 1:
            msg = f"exch_scratch_cap must be at least 1, got {cap}"
            raise ValueError(msg)
    bp = int(b_slab_gpu.shape[0])
    n_ao = int(b_slab_gpu.shape[1])
    sub_bp = max(1, min(bp, cap // max(1, 4 * n_ao * n_ao)))

    if sub_bp >= bp:
        b_2d = mx.contiguous(b_slab_gpu.reshape(bp * n_ao, n_ao))
        w_2d = _gpu_matmul_fp32(b_2d, m_unit_gpu)
        w_tr = mx.contiguous(
            mx.transpose(w_2d.reshape(bp, n_ao, n_ao), (1, 0, 2))
        ).reshape(n_ao, bp * n_ao)
        b_tr = mx.contiguous(mx.transpose(b_slab_gpu, (1, 0, 2))).reshape(n_ao, bp * n_ao)
        return _gpu_matmul_fp32_nt(w_tr, b_tr)

    k_acc = np.zeros((n_ao, n_ao), dtype=np.float64)
    for p0 in range(0, bp, sub_bp):
        p1 = min(bp, p0 + sub_bp)
        cur_bp = p1 - p0
        b_sub = b_slab_gpu[p0:p1]
        b_2d = mx.contiguous(b_sub.reshape(cur_bp * n_ao, n_ao))
        w_2d = _gpu_matmul_fp32(b_2d, m_unit_gpu)
        w_tr = mx.contiguous(
            mx.transpose(w_2d.reshape(cur_bp, n_ao, n_ao), (1, 0, 2))
        ).reshape(n_ao, cur_bp * n_ao)
        b_tr = mx.contiguous(mx.transpose(b_sub, (1, 0, 2))).reshape(n_ao, cur_bp * n_ao)
        k_sub = _gpu_matmul_fp32_nt(w_tr, b_tr)
        mx.eval(k_sub)
        k_acc += np.asarray(k_sub, dtype=np.float32).astype(np.float64)
        del b_sub, b_2d, w_2d, w_tr, b_tr, k_sub
    return k_acc


def _validate_b_tensor_for_cphf(b_tensor: np.ndarray) -> np.ndarray:
    arr = _as_real_array(b_tensor, "b_tensor")
    if arr.ndim != 3 or arr.shape[1] != arr.shape[2] or arr.shape[1] < 1:
        msg = f"b_tensor must have shape (n_aux, n_ao, n_ao), got {arr.shape}"
        raise ValueError(msg)
    arr = _contiguous_ri_factor(arr)
    _check_finite_array(arr, "b_tensor")
    return arr


def _validate_ao_matrix_for_cphf(matrix_ao: np.ndarray, n_ao: int, name: str) -> np.ndarray:
    arr = _as_real_f64_contiguous(matrix_ao, name)
    if arr.shape != (n_ao, n_ao):
        msg = f"{name} must have shape {(n_ao, n_ao)}, got {arr.shape}"
        raise ValueError(msg)
    _check_finite_array(arr, name)
    return np.ascontiguousarray(0.5 * arr + 0.5 * arr.T, dtype=np.float64)


class _BaseCPHFMetalOperator:
    """Shared lifecycle and resident/streaming buffer management for Metal CPHF."""

    def __init__(
        self,
        b_tensor: np.ndarray,
        *,
        resident_cap_bytes: int = _CPHF_RESIDENT_CAP_BYTES,
        stream_slab_bytes: int = _CPHF_STREAM_SLAB_BYTES,
    ) -> None:
        if not mx.metal.is_available():
            msg = "Metal GPU CPHF operator requires Apple Silicon Metal GPU"
            raise RuntimeError(msg)
        if (
            isinstance(resident_cap_bytes, bool)
            or not isinstance(resident_cap_bytes, (int, np.integer))
            or int(resident_cap_bytes) < 1
        ):
            msg = f"resident_cap_bytes must be a positive integer, got {resident_cap_bytes!r}"
            raise ValueError(msg)
        if (
            isinstance(stream_slab_bytes, bool)
            or not isinstance(stream_slab_bytes, (int, np.integer))
            or int(stream_slab_bytes) < 1
        ):
            msg = f"stream_slab_bytes must be a positive integer, got {stream_slab_bytes!r}"
            raise ValueError(msg)

        b_arr = _validate_b_tensor_for_cphf(b_tensor)
        self._n_aux = int(b_arr.shape[0])
        self._n_ao = int(b_arr.shape[1])
        self._resident_cap_bytes = int(resident_cap_bytes)
        self._stream_slab_bytes = int(stream_slab_bytes)
        self._b_host: np.ndarray | None = b_arr
        self._b_gpu: mx.array | None = None
        self._closed = False

        fp32_bytes = 4 * self._n_aux * self._n_ao * self._n_ao
        self._resident = fp32_bytes <= self._resident_cap_bytes
        self._slab_size = max(
            1,
            min(
                max(1, self._n_aux),
                self._stream_slab_bytes // max(1, 4 * self._n_ao * self._n_ao),
            ),
        )

        # One admission covers every response of the solve. The upload holds a host and a
        # GPU copy of the resident tensor or slab. A borrowed slab needs only one, but the
        # copy stays reserved for the fallback. Exchange then works in smaller sub-slabs.
        row_bytes = 4 * self._n_ao**2
        held = (self._n_aux if self._resident else self._slab_size) * row_bytes
        exchange = min(held, max(row_bytes, _CPHF_EXCH_SCRATCH_CAP_BYTES))
        _admission.admit(
            additional_bytes=int(held + max(held, 4 * exchange) + 64 * self._n_ao**2)
        )
        self._allocator_cm = bounded_qc_allocator()
        self._allocator_cm.__enter__()
        try:
            if self._resident and self._n_aux > 0:
                with mx.stream(mx.gpu):
                    b_f32 = np.ascontiguousarray(b_arr, dtype=np.float32)
                    self._b_gpu = mx.array(b_f32, dtype=mx.float32)
                    mx.eval(self._b_gpu)
                self._b_host = None
        except Exception:
            self.close()
            raise

    @property
    def is_resident(self) -> bool:
        """Return whether ``b_scf`` is held resident in Metal GPU memory."""

        return self._resident

    def close(self) -> None:
        """Release resident Metal buffers and restore allocator limits."""

        if self._closed:
            return
        self._closed = True
        self._b_gpu = None
        self._b_host = None
        self._allocator_cm.__exit__(None, None, None)

    def __enter__(self):
        if self._closed:
            msg = "cannot enter a closed Metal CPHF operator"
            raise RuntimeError(msg)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class ClosedShellCPHFMetalOperator(_BaseCPHFMetalOperator):
    """Metal GPU closed-shell RI-JK response operator ``G(M) = J(M) - 0.5 * K(M)``.

    Keeps the FP32 three-center RI factor ``b_scf`` resident on Metal GPU up to
    512 MiB and automatically streams 256 MiB slabs over ``n_aux`` for larger
    systems. Uses double-float Metal kernels for the Coulomb contraction and
    exact IEEE-754 FP32 2D GPU GEMMs for exchange.
    """

    def response(self, matrix_ao: np.ndarray) -> np.ndarray:
        """Evaluate ``G(M) = J(M) - 0.5 * K(M)`` in the AO basis on Metal GPU.

        Args:
            matrix_ao: Symmetric AO response matrix of shape ``(n_ao, n_ao)``.

        Returns:
            Contiguous symmetric float64 array of shape ``(n_ao, n_ao)``.

        Raises:
            RuntimeError: If the operator has already been closed.
            ValueError: If ``matrix_ao`` has an invalid shape or non-finite
                entries.
        """

        if self._closed:
            msg = "cannot call response() on a closed ClosedShellCPHFMetalOperator"
            raise RuntimeError(msg)

        n_ao = self._n_ao
        m_sym = _validate_ao_matrix_for_cphf(matrix_ao, n_ao, "matrix_ao")
        if self._n_aux == 0:
            return np.zeros((n_ao, n_ao), dtype=np.float64)

        m_scale = float(np.max(np.abs(m_sym)))
        if m_scale == 0.0:
            return np.zeros((n_ao, n_ao), dtype=np.float64)
        m_unit = np.ascontiguousarray(m_sym / m_scale, dtype=np.float64)

        with mx.stream(mx.gpu):
            m_unit_gpu = mx.array(m_unit.astype(np.float32), dtype=mx.float32)
            if self._resident:
                assert self._b_gpu is not None
                j_df = _coulomb_slab_df_gpu(self._b_gpu, m_unit.ravel())
                k_out = _exchange_slab_k_gpu(self._b_gpu, m_unit_gpu)
                if isinstance(k_out, mx.array):
                    mx.eval(j_df, k_out)
                    j_ao = _decode_df_matrix_host(j_df, n_ao)
                    k_ao = np.asarray(k_out, dtype=np.float32).astype(np.float64)
                else:
                    mx.eval(j_df)
                    j_ao = _decode_df_matrix_host(j_df, n_ao)
                    k_ao = k_out
                del j_df, k_out
            else:
                assert self._b_host is not None
                j_ao = np.zeros((n_ao, n_ao), dtype=np.float64)
                k_ao = np.zeros((n_ao, n_ao), dtype=np.float64)
                for p0 in range(0, self._n_aux, self._slab_size):
                    p1 = min(self._n_aux, p0 + self._slab_size)
                    # The factor is float64, so this cast always owns new memory. MLX borrows
                    # it for the life of the slab, or copies it if Metal cannot wrap it.
                    b_slab = mx.asarray(
                        np.ascontiguousarray(self._b_host[p0:p1], dtype=np.float32),
                        dtype=mx.float32,
                    )
                    j_df = _coulomb_slab_df_gpu(b_slab, m_unit.ravel())
                    k_out = _exchange_slab_k_gpu(b_slab, m_unit_gpu)
                    if isinstance(k_out, mx.array):
                        mx.eval(j_df, k_out)
                        j_ao += _decode_df_matrix_host(j_df, n_ao)
                        k_ao += np.asarray(k_out, dtype=np.float32).astype(np.float64)
                    else:
                        mx.eval(j_df)
                        j_ao += _decode_df_matrix_host(j_df, n_ao)
                        k_ao += k_out
                    del b_slab, j_df, k_out
            del m_unit_gpu

        j_ao = (0.5 * j_ao + 0.5 * j_ao.T) * m_scale
        k_half = (0.25 * k_ao + 0.25 * k_ao.T) * m_scale
        g_ao = j_ao - k_half
        out = np.ascontiguousarray(0.5 * g_ao + 0.5 * g_ao.T, dtype=np.float64)
        _check_finite_array(out, "ri_jk_response_metal")
        return out


class OpenShellCPHFMetalOperator(_BaseCPHFMetalOperator):
    """Metal GPU open-shell RI-JK response operator ``(J(M_a+M_b)-K(M_a), J(M_a+M_b)-K(M_b))``.

    Keeps the FP32 three-center RI factor ``b_scf`` resident on Metal GPU up to
    512 MiB and automatically streams 256 MiB slabs over ``n_aux`` for larger
    systems, reusing each uploaded slab across Coulomb and both spin exchange
    contractions.
    """

    def response(
        self,
        matrix_a: np.ndarray,
        matrix_b: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate spin-separated ``(J(M_a + M_b) - K(M_a), J(M_a + M_b) - K(M_b))``.

        Args:
            matrix_a: Symmetric alpha AO response matrix of shape ``(n_ao, n_ao)``.
            matrix_b: Symmetric beta AO response matrix of shape ``(n_ao, n_ao)``.

        Returns:
            Tuple ``(g_a, g_b)`` of contiguous symmetric float64 matrices of
            shape ``(n_ao, n_ao)``.

        Raises:
            RuntimeError: If the operator has already been closed.
            ValueError: If ``matrix_a`` or ``matrix_b`` has an invalid shape or
                non-finite entries.
        """

        if self._closed:
            msg = "cannot call response() on a closed OpenShellCPHFMetalOperator"
            raise RuntimeError(msg)

        n_ao = self._n_ao
        ma_sym = _validate_ao_matrix_for_cphf(matrix_a, n_ao, "matrix_a")
        mb_sym = _validate_ao_matrix_for_cphf(matrix_b, n_ao, "matrix_b")
        if self._n_aux == 0:
            z = np.zeros((n_ao, n_ao), dtype=np.float64)
            return z, z.copy()

        m_tot = ma_sym + mb_sym
        s_tot = float(np.max(np.abs(m_tot)))
        s_a = float(np.max(np.abs(ma_sym)))
        s_b = float(np.max(np.abs(mb_sym)))
        if s_tot == 0.0 and s_a == 0.0 and s_b == 0.0:
            z = np.zeros((n_ao, n_ao), dtype=np.float64)
            return z, z.copy()

        m_tot_unit = np.ascontiguousarray(m_tot / s_tot, dtype=np.float64) if s_tot > 0.0 else None
        ma_unit = np.ascontiguousarray(ma_sym / s_a, dtype=np.float64) if s_a > 0.0 else None
        mb_unit = np.ascontiguousarray(mb_sym / s_b, dtype=np.float64) if s_b > 0.0 else None

        j_ao = np.zeros((n_ao, n_ao), dtype=np.float64)
        k_a = np.zeros((n_ao, n_ao), dtype=np.float64)
        k_b = np.zeros((n_ao, n_ao), dtype=np.float64)

        with mx.stream(mx.gpu):
            ma_gpu = (
                mx.array(ma_unit.astype(np.float32), dtype=mx.float32)
                if ma_unit is not None
                else None
            )
            mb_gpu = (
                mx.array(mb_unit.astype(np.float32), dtype=mx.float32)
                if mb_unit is not None
                else None
            )

            def _eval_slab(
                b_slab: mx.array,
                ma_buf: mx.array | None,
                mb_buf: mx.array | None,
            ) -> None:
                nonlocal j_ao, k_a, k_b
                pending: list[mx.array] = []
                j_df = (
                    _coulomb_slab_df_gpu(b_slab, m_tot_unit.ravel())
                    if m_tot_unit is not None
                    else None
                )
                if j_df is not None:
                    pending.append(j_df)
                ka_out = _exchange_slab_k_gpu(b_slab, ma_buf) if ma_buf is not None else None
                if isinstance(ka_out, mx.array):
                    pending.append(ka_out)
                kb_out = _exchange_slab_k_gpu(b_slab, mb_buf) if mb_buf is not None else None
                if isinstance(kb_out, mx.array):
                    pending.append(kb_out)
                if pending:
                    mx.eval(*pending)
                if j_df is not None:
                    j_ao += _decode_df_matrix_host(j_df, n_ao)
                if ka_out is not None:
                    k_a += (
                        np.asarray(ka_out, dtype=np.float32).astype(np.float64)
                        if isinstance(ka_out, mx.array)
                        else ka_out
                    )
                if kb_out is not None:
                    k_b += (
                        np.asarray(kb_out, dtype=np.float32).astype(np.float64)
                        if isinstance(kb_out, mx.array)
                        else kb_out
                    )

            if self._resident:
                assert self._b_gpu is not None
                _eval_slab(self._b_gpu, ma_gpu, mb_gpu)
            else:
                assert self._b_host is not None
                for p0 in range(0, self._n_aux, self._slab_size):
                    p1 = min(self._n_aux, p0 + self._slab_size)
                    b_slab = mx.array(
                        np.ascontiguousarray(self._b_host[p0:p1], dtype=np.float32),
                        dtype=mx.float32,
                    )
                    _eval_slab(b_slab, ma_gpu, mb_gpu)
                    del b_slab

            del ma_gpu, mb_gpu

        j_ao = (0.5 * j_ao + 0.5 * j_ao.T) * s_tot
        k_a = (0.5 * k_a + 0.5 * k_a.T) * s_a
        k_b = (0.5 * k_b + 0.5 * k_b.T) * s_b
        g_a = j_ao - k_a
        g_b = j_ao - k_b
        out_a = np.ascontiguousarray(0.5 * g_a + 0.5 * g_a.T, dtype=np.float64)
        out_b = np.ascontiguousarray(0.5 * g_b + 0.5 * g_b.T, dtype=np.float64)
        _check_finite_array(out_a, "ri_uhf_jk_response_metal_alpha")
        _check_finite_array(out_b, "ri_uhf_jk_response_metal_beta")
        return out_a, out_b


def ri_jk_response_metal(b_tensor: np.ndarray, matrix_ao: np.ndarray) -> np.ndarray:
    """Compute one-shot closed-shell ``G(M) = J(M) - 0.5 * K(M)`` on Metal GPU.

    Args:
        b_tensor: Three-center RI factor ``B`` of shape ``(n_aux, n_ao, n_ao)``.
        matrix_ao: Symmetric AO matrix of shape ``(n_ao, n_ao)``.

    Returns:
        Contiguous symmetric float64 matrix of shape ``(n_ao, n_ao)``.

    Raises:
        RuntimeError: If no Apple Silicon Metal GPU is available.
        ValueError: If inputs have invalid shapes or non-finite entries.
    """

    with ClosedShellCPHFMetalOperator(b_tensor) as op:
        return op.response(matrix_ao)


def ri_uhf_jk_response_metal(
    b_tensor: np.ndarray,
    matrix_a: np.ndarray,
    matrix_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute one-shot open-shell ``(J(M_a+M_b)-K(M_a), J(M_a+M_b)-K(M_b))`` on Metal GPU.

    Args:
        b_tensor: Three-center RI factor ``B`` of shape ``(n_aux, n_ao, n_ao)``.
        matrix_a: Symmetric alpha AO matrix of shape ``(n_ao, n_ao)``.
        matrix_b: Symmetric beta AO matrix of shape ``(n_ao, n_ao)``.

    Returns:
        Tuple ``(g_a, g_b)`` of contiguous symmetric float64 matrices of shape
        ``(n_ao, n_ao)``.

    Raises:
        RuntimeError: If no Apple Silicon Metal GPU is available.
        ValueError: If inputs have invalid shapes or non-finite entries.
    """

    with OpenShellCPHFMetalOperator(b_tensor) as op:
        return op.response(matrix_a, matrix_b)


def _build_eri3c_grad_sph_sources(l_tot: int) -> tuple[str, str]:
    """Return ``(header, source)`` for spherical-aux 3c-ERI derivative contraction."""

    n_tuv_tot = _tuv_count(l_tot)
    header = _ERI3C_COMMON_HEADER + _build_rec_plan_metal_table(l_tot)

    source = f"""
    const uint n_pp = uint(dims[0]);
    const uint n_qp = uint(dims[1]);
    const size_t total = size_t(n_pp) * size_t(n_qp);
    const size_t idx = size_t(thread_position_in_grid.x);
    if (idx >= total) {{
        return;
    }}
    const uint pp = uint(idx / size_t(n_qp));
    const uint qp = uint(idx - size_t(pp) * size_t(n_qp));

    const int l_ab = dims[2];
    const int l_q = dims[3];
    const int n_tuv_ab = dims[4];
    const int n_tuv_ab1 = dims[5];
    const int n_fq = dims[6];
    const int n_qsh = dims[7];
    const int n_cq = dims[8];
    const int n_h_tot = dims[9];
    const int qsh = qsh_of_qp[qp];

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
    const float s = sqrt(2.0f * rho);
    const float3 w = s * disp;
    const float wh_x = w.x * inv_lam;
    const float wh_y = w.y * inv_lam;
    const float wh_z = w.z * inv_lam;
    eri_hermite_r_hat({l_tot}, wh_x, wh_y, wh_z, f_hat, k_rec_plan_l{l_tot}, r_buf);

    const float pref_k = sqrt(rho);
    const float b_ab = sqrt(aq / pq_sum) * inv_lam;
    const float b_q = sqrt(p_val / pq_sum) * inv_lam;

    float b_q_lq = 1.0f;
    for (int k = 0; k < l_q; ++k) {{
        b_q_lq *= b_q;
    }}
    const float q_fac = (pref_k * q_scale_eff[qp]) * b_q_lq;
    const float q_fac_aux = -(q_fac * (s * inv_lam));

    float b_ab_pow[{l_tot + 1}];
    b_ab_pow[0] = 1.0f;
    for (int d = 1; d <= l_ab + 1; ++d) {{
        b_ab_pow[d] = b_ab_pow[d - 1] * b_ab;
    }}

    const size_t n_qf = size_t(n_qsh) * size_t(n_fq);
    const size_t pp_qsh_base =
        size_t(pp) * size_t(n_h_tot) * n_qf + size_t(qsh) * size_t(n_fq);

    float2 ds_x = float2(0.0f, 0.0f);
    float2 ds_y = float2(0.0f, 0.0f);
    float2 ds_z = float2(0.0f, 0.0f);

    for (int t1 = 0; t1 < n_tuv_ab1; ++t1) {{
        const float ab_scale = q_fac * b_ab_pow[degs_ab1[t1]];
        const int add_row = t1 * n_cq;
        const size_t h_x = pp_qsh_base + size_t(n_tuv_ab + 3 * t1) * n_qf;
        const size_t h_y = h_x + n_qf;
        const size_t h_z = h_y + n_qf;
        if (l_q <= 1) {{
            for (int m = 0; m < n_fq; ++m) {{
                const float r_val = r_buf[add_idx_bra[add_row + m]] * ab_scale;
                ds_x = df_add(ds_x, df_two_prod(g_stack[h_x + size_t(m)], r_val));
                ds_y = df_add(ds_y, df_two_prod(g_stack[h_y + size_t(m)], r_val));
                ds_z = df_add(ds_z, df_two_prod(g_stack[h_z + size_t(m)], r_val));
            }}
        }} else {{
            for (int m = 0; m < n_fq; ++m) {{
                const int cq_row = m * n_cq;
                float acc = 0.0f;
                for (int c = 0; c < n_cq; ++c) {{
                    const float coeff = c_q[cq_row + c];
                    if (coeff != 0.0f) {{
                        acc = metal::precise::fma(coeff, r_buf[add_idx_bra[add_row + c]], acc);
                    }}
                }}
                const float r_val = acc * ab_scale;
                ds_x = df_add(ds_x, df_two_prod(g_stack[h_x + size_t(m)], r_val));
                ds_y = df_add(ds_y, df_two_prod(g_stack[h_y + size_t(m)], r_val));
                ds_z = df_add(ds_z, df_two_prod(g_stack[h_z + size_t(m)], r_val));
            }}
        }}
    }}

    float2 aux_x = float2(0.0f, 0.0f);
    float2 aux_y = float2(0.0f, 0.0f);
    float2 aux_z = float2(0.0f, 0.0f);
    const int aux_axis_stride = n_tuv_ab * n_cq;

    for (int t = 0; t < n_tuv_ab; ++t) {{
        const float ab_scale = q_fac_aux * b_ab_pow[degs_ab1[t]];
        const int add_row0 = t * n_cq;
        const int add_row1 = add_row0 + aux_axis_stride;
        const int add_row2 = add_row1 + aux_axis_stride;
        const size_t h_0 = pp_qsh_base + size_t(t) * n_qf;
        if (l_q <= 1) {{
            for (int m = 0; m < n_fq; ++m) {{
                const float g0 = g_stack[h_0 + size_t(m)] * ab_scale;
                aux_x = df_add(aux_x, df_two_prod(g0, r_buf[add_idx_aux[add_row0 + m]]));
                aux_y = df_add(aux_y, df_two_prod(g0, r_buf[add_idx_aux[add_row1 + m]]));
                aux_z = df_add(aux_z, df_two_prod(g0, r_buf[add_idx_aux[add_row2 + m]]));
            }}
        }} else {{
            for (int m = 0; m < n_fq; ++m) {{
                const int cq_row = m * n_cq;
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                float acc2 = 0.0f;
                for (int c = 0; c < n_cq; ++c) {{
                    const float coeff = c_q[cq_row + c];
                    if (coeff != 0.0f) {{
                        acc0 = metal::precise::fma(coeff, r_buf[add_idx_aux[add_row0 + c]], acc0);
                        acc1 = metal::precise::fma(coeff, r_buf[add_idx_aux[add_row1 + c]], acc1);
                        acc2 = metal::precise::fma(coeff, r_buf[add_idx_aux[add_row2 + c]], acc2);
                    }}
                }}
                const float g0 = g_stack[h_0 + size_t(m)] * ab_scale;
                aux_x = df_add(aux_x, df_two_prod(g0, acc0));
                aux_y = df_add(aux_y, df_two_prod(g0, acc1));
                aux_z = df_add(aux_z, df_two_prod(g0, acc2));
            }}
        }}
    }}

    const size_t out_base = idx * 6u;
    pair_out[out_base + 0u] = ds_x.x;
    pair_out[out_base + 1u] = ds_y.x;
    pair_out[out_base + 2u] = ds_z.x;
    pair_out[out_base + 3u] = aux_x.x;
    pair_out[out_base + 4u] = aux_y.x;
    pair_out[out_base + 5u] = aux_z.x;
"""
    return header, source


def _build_eri3c_grad_cart_sources(l_tot: int) -> tuple[str, str]:
    """Return ``(header, source)`` for Cartesian-aux 3c-ERI derivative contraction."""

    n_tuv_tot = _tuv_count(l_tot)
    header = _ERI3C_COMMON_HEADER + _build_rec_plan_metal_table(l_tot)

    source = f"""
    const uint n_pp = uint(dims[0]);
    const uint n_qp = uint(dims[1]);
    const size_t total = size_t(n_pp) * size_t(n_qp);
    const size_t idx = size_t(thread_position_in_grid.x);
    if (idx >= total) {{
        return;
    }}
    const uint pp = uint(idx / size_t(n_qp));
    const uint qp = uint(idx - size_t(pp) * size_t(n_qp));

    const int l_ab = dims[2];
    const int l_q = dims[3];
    const int n_tuv_ab = dims[4];
    const int n_tuv_ab1 = dims[5];
    const int n_fq = dims[6];
    const int n_qsh = dims[7];
    const int n_tuv_q = dims[8];
    const int n_h_tot = dims[9];
    const int qsh = qsh_of_qp[qp];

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
    const float s = sqrt(2.0f * rho);
    const float3 w = s * disp;
    const float wh_x = w.x * inv_lam;
    const float wh_y = w.y * inv_lam;
    const float wh_z = w.z * inv_lam;
    eri_hermite_r_hat({l_tot}, wh_x, wh_y, wh_z, f_hat, k_rec_plan_l{l_tot}, r_buf);

    const float pref_k = sqrt(rho);
    const float b_ab = sqrt(aq / pq_sum) * inv_lam;
    const float b_q = sqrt(p_val / pq_sum) * inv_lam;
    const float neg_s_inv_lam = -(s * inv_lam);

    float b_q_pow[{l_tot + 1}];
    b_q_pow[0] = pref_k;
    for (int d = 1; d <= l_q; ++d) {{
        b_q_pow[d] = b_q_pow[d - 1] * b_q;
    }}

    float b_ab_pow[{l_tot + 1}];
    b_ab_pow[0] = 1.0f;
    for (int d = 1; d <= l_ab + 1; ++d) {{
        b_ab_pow[d] = b_ab_pow[d - 1] * b_ab;
    }}

    const size_t n_qf = size_t(n_qsh) * size_t(n_fq);
    const size_t pp_qsh_base =
        size_t(pp) * size_t(n_h_tot) * n_qf + size_t(qsh) * size_t(n_fq);
    const size_t hq_q_base = size_t(qp) * size_t(n_fq) * size_t(n_tuv_q);

    float2 ds_x = float2(0.0f, 0.0f);
    float2 ds_y = float2(0.0f, 0.0f);
    float2 ds_z = float2(0.0f, 0.0f);

    for (int t1 = 0; t1 < n_tuv_ab1; ++t1) {{
        const float ab_scale = b_ab_pow[degs_ab1[t1]];
        const int add_row = t1 * n_tuv_q;
        const size_t h_x = pp_qsh_base + size_t(n_tuv_ab + 3 * t1) * n_qf;
        const size_t h_y = h_x + n_qf;
        const size_t h_z = h_y + n_qf;
        for (int m = 0; m < n_fq; ++m) {{
            const size_t hq_row = hq_q_base + size_t(m) * size_t(n_tuv_q);
            float acc = 0.0f;
            for (int k = 0; k < n_tuv_q; ++k) {{
                const float h_val = cart_h_eff[hq_row + size_t(k)];
                if (h_val != 0.0f) {{
                    const float rq = r_buf[add_idx_bra[add_row + k]] * b_q_pow[degs_q[k]];
                    acc = metal::precise::fma(h_val, rq, acc);
                }}
            }}
            const float r_val = acc * ab_scale;
            ds_x = df_add(ds_x, df_two_prod(g_stack[h_x + size_t(m)], r_val));
            ds_y = df_add(ds_y, df_two_prod(g_stack[h_y + size_t(m)], r_val));
            ds_z = df_add(ds_z, df_two_prod(g_stack[h_z + size_t(m)], r_val));
        }}
    }}

    float2 aux_x = float2(0.0f, 0.0f);
    float2 aux_y = float2(0.0f, 0.0f);
    float2 aux_z = float2(0.0f, 0.0f);
    const int aux_axis_stride = n_tuv_ab * n_tuv_q;

    for (int t = 0; t < n_tuv_ab; ++t) {{
        const float ab_scale = neg_s_inv_lam * b_ab_pow[degs_ab1[t]];
        const int add_row0 = t * n_tuv_q;
        const int add_row1 = add_row0 + aux_axis_stride;
        const int add_row2 = add_row1 + aux_axis_stride;
        const size_t h_0 = pp_qsh_base + size_t(t) * n_qf;
        for (int m = 0; m < n_fq; ++m) {{
            const size_t hq_row = hq_q_base + size_t(m) * size_t(n_tuv_q);
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            for (int k = 0; k < n_tuv_q; ++k) {{
                const float h_val = cart_h_eff[hq_row + size_t(k)];
                if (h_val != 0.0f) {{
                    const float hb = h_val * b_q_pow[degs_q[k]];
                    acc0 = metal::precise::fma(hb, r_buf[add_idx_aux[add_row0 + k]], acc0);
                    acc1 = metal::precise::fma(hb, r_buf[add_idx_aux[add_row1 + k]], acc1);
                    acc2 = metal::precise::fma(hb, r_buf[add_idx_aux[add_row2 + k]], acc2);
                }}
            }}
            const float g0 = g_stack[h_0 + size_t(m)] * ab_scale;
            aux_x = df_add(aux_x, df_two_prod(g0, acc0));
            aux_y = df_add(aux_y, df_two_prod(g0, acc1));
            aux_z = df_add(aux_z, df_two_prod(g0, acc2));
        }}
    }}

    const size_t out_base = idx * 6u;
    pair_out[out_base + 0u] = ds_x.x;
    pair_out[out_base + 1u] = ds_y.x;
    pair_out[out_base + 2u] = ds_z.x;
    pair_out[out_base + 3u] = aux_x.x;
    pair_out[out_base + 4u] = aux_y.x;
    pair_out[out_base + 5u] = aux_z.x;
"""
    return header, source


@cache
def _eri3c_grad_sph_kernel(l_tot: int):
    header, source = _build_eri3c_grad_sph_sources(l_tot)
    return mx.fast.metal_kernel(
        name=f"qc_eri3c_grad_sph_l{l_tot}",
        input_names=[
            "p_arr",
            "p_pos",
            "exp_q",
            "cen_q",
            "q_scale_eff",
            "qsh_of_qp",
            "g_stack",
            "add_idx_bra",
            "add_idx_aux",
            "degs_ab1",
            "c_q",
            "dims",
        ],
        output_names=["pair_out"],
        header=header,
        source=source,
    )


@cache
def _eri3c_grad_cart_kernel(l_tot: int):
    header, source = _build_eri3c_grad_cart_sources(l_tot)
    return mx.fast.metal_kernel(
        name=f"qc_eri3c_grad_cart_l{l_tot}",
        input_names=[
            "p_arr",
            "p_pos",
            "exp_q",
            "cen_q",
            "cart_h_eff",
            "qsh_of_qp",
            "g_stack",
            "add_idx_bra",
            "add_idx_aux",
            "degs_ab1",
            "degs_q",
            "dims",
        ],
        output_names=["pair_out"],
        header=header,
        source=source,
    )


@cache
def _eri3c_grad_reduce_pp_kernel():
    return mx.fast.metal_kernel(
        name="qc_eri3c_grad_reduce_pp_df",
        input_names=["pair_out", "dims"],
        output_names=["out_pp"],
        header=_DF_CPHF_HEADER,
        source=_ERI3C_GRAD_REDUCE_PP_SOURCE,
    )


@cache
def _eri3c_grad_reduce_qp_kernel():
    return mx.fast.metal_kernel(
        name="qc_eri3c_grad_reduce_qp_df",
        input_names=["pair_out", "dims"],
        output_names=["out_qp"],
        header=_DF_CPHF_HEADER,
        source=_ERI3C_GRAD_REDUCE_QP_SOURCE,
    )


@contextmanager
def _bounded_grad_metal_allocator(chunk_bytes: int) -> Iterator[None]:
    """Bound Metal allocator memory and cache across multi-shape gradient buckets."""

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


def _eval_eri3c_grad_bucket_cpu_f64(
    *,
    grad: np.ndarray,
    g3: np.ndarray,
    ao_subs: list,
    chunk_kept: list[tuple[int, int]],
    atoms_a: np.ndarray,
    atoms_b: np.ndarray,
    sp_starts: np.ndarray,
    sp_of_pp: np.ndarray,
    mask_bra: np.ndarray,
    e_3d_eff: np.ndarray,
    e_3d_ds_eff: np.ndarray,
    p_c: np.ndarray,
    p_pos_c: np.ndarray,
    l_ab: int,
    gq,
    cen_shifted: np.ndarray,
    q_scale_eff: np.ndarray | None,
    cart_h_eff: np.ndarray | None,
    spherical_aux: bool,
    chunk_bytes: int,
) -> None:
    """Evaluate one ``(ao_chunk, aux_group)`` 3c-ERI gradient bucket in scaled float64."""

    n_pp = p_c.shape[0]
    n_sp = len(chunk_kept)
    n_ab = e_3d_eff.shape[1]
    n_tuv_ab = _tuv_count(l_ab)
    n_tuv_ab1 = _tuv_count(l_ab + 1)
    lq = gq.ang
    n_fq = gq.n_func
    l_tot = l_ab + lq + 1
    n_tuv_tot = _tuv_count(l_tot)
    degs_ab1 = _tuv_degrees(l_ab + 1)
    degs_ab = degs_ab1[:n_tuv_ab]

    add_idx_bra = _tuv_add_table(l_ab + 1, lq, ket_exact_deg=spherical_aux)
    add_idx_aux = [
        _tuv_add_table_shifted(
            l_ab,
            lq,
            axis,
            bra_exact_deg=False,
            ket_exact_deg=spherical_aux,
        )
        for axis in range(3)
    ]
    if spherical_aux:
        c_q = cart_to_sph_matrix(lq)
        n_cq = c_q.shape[1]
        assert q_scale_eff is not None
        degs_q = None
    else:
        c_q = None
        n_cq = 0
        degs_q = _tuv_degrees(lq)
        assert cart_h_eff is not None

    n_h_tot = n_tuv_ab + 3 * n_tuv_ab1
    bytes_per_q = max(
        1,
        (24 * n_tuv_tot + 8 * (n_h_tot + n_ab) * n_fq + 48) * n_pp,
    )
    max_q = max(1, chunk_bytes // bytes_per_q)
    q_chunks = _shell_slice_chunks(gq.prim_starts, gq.exponents.size, max_q)

    e0_t = np.ascontiguousarray(e_3d_eff.transpose(0, 2, 1), dtype=np.float64)
    eds_t = np.ascontiguousarray(
        e_3d_ds_eff.transpose(1, 3, 0, 2).reshape(n_pp, 3 * n_tuv_ab1, n_ab),
        dtype=np.float64,
    )
    e_stack = np.concatenate([e0_t, eds_t], axis=1)

    for q_sh0, q_sh1, qp0, qp1 in q_chunks:
        n_qp = qp1 - qp0
        n_qsh = q_sh1 - q_sh0
        q_rel_starts = gq.prim_starts[q_sh0:q_sh1] - qp0
        q_bounds = np.empty(n_qsh + 1, dtype=np.intp)
        q_bounds[:n_qsh] = q_rel_starts
        q_bounds[n_qsh] = n_qp
        qsh_of_qp = np.repeat(np.arange(n_qsh, dtype=np.intp), np.diff(q_bounds))
        q_ao_idx = _ao_indices_for_shell_chunk(gq.ao_starts[q_sh0:q_sh1], n_fq)
        q_atoms = gq.atom_indices[q_sh0:q_sh1]
        exp_q = gq.exponents[qp0:qp1]
        cen_q = cen_shifted[qp0:qp1]

        g_chunk = np.empty((n_sp, n_ab, n_qsh * n_fq), dtype=np.float64)
        for s_i, (ia_sh, ib_sh) in enumerate(chunk_kept):
            sa = ao_subs[ia_sh]
            sb = ao_subs[ib_sh]
            blk_g = g3[q_ao_idx, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop]
            blk_g_sym = 0.5 * (
                blk_g
                + g3[q_ao_idx, sb.ao_start : sb.ao_stop, sa.ao_start : sa.ao_stop].transpose(
                    0, 2, 1
                )
            )
            weight = 1.0 if ia_sh == ib_sh else 2.0
            g_chunk[s_i] = weight * blk_g_sym.reshape(n_qsh * n_fq, n_ab).T

        if not np.any(g_chunk):
            continue

        g_stack = np.matmul(e_stack, g_chunk[sp_of_pp]).reshape(n_pp, n_h_tot, n_qsh, n_fq)
        g0_pp = g_stack[:, :n_tuv_ab, :, :]
        gds_pp = g_stack[:, n_tuv_ab:, :, :].reshape(n_pp, n_tuv_ab1, 3, n_qsh, n_fq)

        with np.errstate(**_IGNORE_FP):
            pq_sum = p_c[:, None] + exp_q[None, :]
            rho = (p_c[:, None] / pq_sum) * exp_q[None, :]
            pref_k = np.sqrt(rho)
            disp = (p_pos_c[:, None, :] - cen_q[None, :, :]).reshape(n_pp * n_qp, 3)

        r_hat, lam = _scaled_coulomb_r_hat_f64(l_tot, rho.ravel(), disp)
        r_hat = r_hat.reshape(n_tuv_tot, n_pp, n_qp)
        lam = lam.reshape(n_pp, n_qp)

        with np.errstate(**_IGNORE_FP):
            s_inv_lam = np.sqrt(2.0 * rho) / lam
            b_ab = np.sqrt(exp_q[None, :] / pq_sum) / lam
            b_q = np.sqrt(p_c[:, None] / pq_sum) / lam
            b_ab_pows = np.empty((l_ab + 2, n_pp, n_qp), dtype=np.float64)
            b_ab_pows[0] = 1.0
            for d in range(1, l_ab + 2):
                b_ab_pows[d] = b_ab_pows[d - 1] * b_ab

            gds_qp = gds_pp[:, :, :, qsh_of_qp, :]  # (n_pp, n_tuv_ab1, 3, n_qp, n_fq)
            g0_qp = g0_pp[:, :, qsh_of_qp, :]  # (n_pp, n_tuv_ab, n_qp, n_fq)

            if spherical_aux:
                assert q_scale_eff is not None and c_q is not None
                b_q_lq = np.power(b_q, lq) if lq > 0 else np.ones((n_pp, n_qp), dtype=np.float64)
                q_fac = (pref_k * q_scale_eff[None, qp0:qp1]) * b_q_lq
                q_fac_aux = -(q_fac * s_inv_lam)

                r_bra_raw = (
                    r_hat[add_idx_bra] * q_fac[None, None, :, :] * b_ab_pows[degs_ab1, None, :, :]
                )
                if lq >= 2:
                    r_bra_2d = np.ascontiguousarray(r_bra_raw.transpose(1, 0, 2, 3)).reshape(
                        n_cq, n_tuv_ab1 * n_pp * n_qp
                    )
                    r_bra = (c_q @ r_bra_2d).reshape(n_fq, n_tuv_ab1, n_pp, n_qp).transpose(
                        2, 1, 3, 0
                    )
                else:
                    r_bra = r_bra_raw.transpose(2, 0, 3, 1)

                d_small_pair = np.einsum("ptgqm,ptqm->pqg", gds_qp, r_bra)
                d_aux_pair = np.empty((n_pp, n_qp, 3), dtype=np.float64)
                for axis in range(3):
                    r_aux_raw = (
                        r_hat[add_idx_aux[axis]]
                        * q_fac_aux[None, None, :, :]
                        * b_ab_pows[degs_ab, None, :, :]
                    )
                    if lq >= 2:
                        r_aux_2d = np.ascontiguousarray(r_aux_raw.transpose(1, 0, 2, 3)).reshape(
                            n_cq, n_tuv_ab * n_pp * n_qp
                        )
                        r_aux = (c_q @ r_aux_2d).reshape(n_fq, n_tuv_ab, n_pp, n_qp).transpose(
                            2, 1, 3, 0
                        )
                    else:
                        r_aux = r_aux_raw.transpose(2, 0, 3, 1)
                    d_aux_pair[:, :, axis] = np.einsum("ptqm,ptqm->pq", g0_qp, r_aux)
            else:
                assert cart_h_eff is not None and degs_q is not None
                hq = cart_h_eff[qp0:qp1]
                b_q_pows = np.empty((lq + 1, n_pp, n_qp), dtype=np.float64)
                b_q_pows[0] = pref_k
                for d in range(1, lq + 1):
                    b_q_pows[d] = b_q_pows[d - 1] * b_q

                r_bra_raw = (
                    r_hat[add_idx_bra] * b_q_pows[None, degs_q, :, :]
                ) * b_ab_pows[degs_ab1, None, :, :]
                r_bra = np.einsum("qmk,tkpq->ptqm", hq, r_bra_raw)
                d_small_pair = np.einsum("ptgqm,ptqm->pqg", gds_qp, r_bra)

                d_aux_pair = np.empty((n_pp, n_qp, 3), dtype=np.float64)
                for axis in range(3):
                    r_aux_raw = (
                        r_hat[add_idx_aux[axis]]
                        * b_q_pows[None, degs_q, :, :]
                        * (-s_inv_lam[None, None, :, :] * b_ab_pows[degs_ab, None, :, :])
                    )
                    r_aux = np.einsum("qmk,tkpq->ptqm", hq, r_aux_raw)
                    d_aux_pair[:, :, axis] = np.einsum("ptqm,ptqm->pq", g0_qp, r_aux)

            g_small_prim = np.sum(d_small_pair, axis=1)
            g_aux_prim = np.sum(d_aux_pair, axis=1)
            g_aux_qp = np.sum(d_aux_pair, axis=0)

            g_a_prim = np.where(mask_bra[:, None], g_small_prim, -(g_small_prim + g_aux_prim))
            g_a_sh = np.add.reduceat(g_a_prim, sp_starts, axis=0)
            g_aux_sh_from_ao = np.add.reduceat(g_aux_prim, sp_starts, axis=0)
            g_b_sh = -(g_a_sh + g_aux_sh_from_ao)
            g_q_sh = np.add.reduceat(g_aux_qp, q_rel_starts, axis=0) if n_qsh < n_qp else g_aux_qp

            np.add.at(grad, atoms_a, g_a_sh)
            np.add.at(grad, atoms_b, g_b_sh)
            np.add.at(grad, q_atoms, g_q_sh)


def contract_eri_3c_gradient_metal(
    basis: BasisSet,
    aux_basis: BasisSet,
    gamma_3c: np.ndarray,
    *,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float = 0.0,
    n_atoms: int | None = None,
    chunk_bytes: int | None = None,
) -> np.ndarray:
    """Contract three-center ERI derivatives on Apple Silicon Metal GPU.

    Evaluates ``sum_{P,mu,nu} gamma_3c[P,mu,nu] * d(P|mu nu)/dR`` using an
    overflow-free dimensionless scaled Hermite recurrence and double-float
    Metal accumulation for every angular-momentum bucket with
    ``l_a + l_b + l_q + 1 <= MAX_METAL_GRAD_L_TOT``. Buckets above the Metal
    angular-momentum ceiling or outside FP32 exponent/coordinate bounds fall
    back automatically to scaled float64 CPU evaluation.

    Args:
        basis: Orbital `BasisSet` instance.
        aux_basis: Auxiliary `BasisSet` instance.
        gamma_3c: Float64 tensor of shape ``(n_aux, n_ao, n_ao)`` symmetric in
            the last two axes.
        pair_screen_tol: Primitive-pair screening threshold. Defaults to
            ``1e-15``. Set to ``0.0`` to disable screening.
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold.
            When positive, zeros entries of ``gamma_3c`` whose subshell-triple
            Schwarz bound ``Q_ab * Q_P`` falls strictly below ``schwarz_tol``
            to match the screened energy tensor. Defaults to ``0.0``.
        n_atoms: Optional atom count. Inferred from ``basis`` and ``aux_basis``
            when omitted.
        chunk_bytes: Optional maximum transient Metal buffer budget per chunk in
            bytes. Uses the default 64 MiB budget when omitted.

    Returns:
        Contiguous float64 gradient array of shape ``(n_atoms, 3)`` in
        Hartree/bohr.

    Raises:
        ValueError: If any input is invalid or produces non-finite values.
        RuntimeError: If no Apple Silicon Metal GPU is available.
    """

    if not mx.metal.is_available():
        msg = "contract_eri_3c_gradient_metal requires Apple Silicon Metal GPU"
        raise RuntimeError(msg)
    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    if not isinstance(aux_basis, BasisSet):
        msg = f"aux_basis must be a BasisSet, got {type(aux_basis).__name__}"
        raise ValueError(msg)
    if isinstance(pair_screen_tol, bool) or not isinstance(
        pair_screen_tol, (int, float, np.number)
    ):
        msg = f"pair_screen_tol must be a nonnegative finite real number, got {pair_screen_tol!r}"
        raise ValueError(msg)
    if isinstance(pair_screen_tol, (complex, np.complexfloating)):
        msg = "pair_screen_tol must be real-valued"
        raise ValueError(msg)
    screen_tol = float(pair_screen_tol)
    if not math.isfinite(screen_tol) or screen_tol < 0.0:
        msg = f"pair_screen_tol must be finite and nonnegative, got {screen_tol!r}"
        raise ValueError(msg)
    s_tol = _validate_nonneg_real(schwarz_tol, "schwarz_tol")
    chunk_raw = _DEFAULT_GRAD_CHUNK_BYTES if chunk_bytes is None else chunk_bytes
    if isinstance(chunk_raw, bool) or not isinstance(chunk_raw, (int, np.integer)):
        msg = f"chunk_bytes must be a positive integer, got {chunk_raw!r}"
        raise ValueError(msg)
    chunk_cap = int(chunk_raw)
    if chunk_cap < 1:
        msg = f"chunk_bytes must be at least 1, got {chunk_cap}"
        raise ValueError(msg)

    n_ao = basis.n_ao
    n_aux = aux_basis.n_ao
    g3 = _as_real_array(gamma_3c, "gamma_3c")
    if g3.shape != (n_aux, n_ao, n_ao):
        msg = f"gamma_3c must have shape {(n_aux, n_ao, n_ao)}, got {g3.shape}"
        raise ValueError(msg)
    copies = int(g3.dtype != np.float64 or not g3.flags.c_contiguous) + int(s_tol > 0.0)
    if copies:
        _admission.admit(additional_bytes=8 * g3.size * copies)
    g3 = np.ascontiguousarray(g3, dtype=np.float64)
    _check_finite_array(g3, "gamma_3c")
    if s_tol > 0.0:
        g3 = apply_eri_3c_schwarz_mask(
            g3,
            basis,
            aux_basis,
            schwarz_tol=s_tol,
            in_place=False,
        )

    n_at = _resolve_n_atoms((basis, aux_basis), n_atoms)
    grad = np.zeros((n_at, 3), dtype=np.float64)

    ao_subs = _expand_basis_grad(basis)
    aux_subs = _expand_basis_grad(aux_basis)
    ao_buckets = _group_shell_pairs_by_l_grad(ao_subs)
    aux_groups = _group_aux_by_l_grad(aux_subs, spherical=aux_basis.spherical)
    if not ao_buckets or not aux_groups:
        return grad

    # Shift all nuclear centers to a common centroid in float64 before FP32 upload.
    all_centers = np.array(
        [sh.center for sh in ao_subs] + [sh.center for sh in aux_subs],
        dtype=np.float64,
    )
    origin = np.mean(all_centers, axis=0)

    max_g3 = 0.0
    if screen_tol > 0.0:
        for p0 in range(0, n_aux, 64):
            blk_max = float(np.max(np.abs(g3[p0 : p0 + 64])))
            if blk_max > max_g3:
                max_g3 = blk_max
    log_aux_scale = (
        _aux_grad_screening_log_scale(aux_subs, max_g3) if screen_tol > 0.0 else 0.0
    )

    aux_prepared: list[tuple[object, np.ndarray, np.ndarray | None, np.ndarray | None]] = []
    max_n_fq = 1
    for gq in aux_groups:
        lq = gq.ang
        max_n_fq = max(max_n_fq, gq.n_func)
        cen_shifted = np.ascontiguousarray(gq.centers - origin[None, :], dtype=np.float64)
        if aux_basis.spherical:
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
            _check_finite_array(q_scale_eff, "aux_grad_q_scale_eff")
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
            _check_finite_array(cart_h_eff, "aux_grad_cart_h_eff")
            q_scale_eff = None
        aux_prepared.append((gq, cen_shifted, q_scale_eff, cart_h_eff))

    reduce_pp_kernel = _eri3c_grad_reduce_pp_kernel()
    reduce_qp_kernel = _eri3c_grad_reduce_qp_kernel()

    with _bounded_grad_metal_allocator(chunk_cap), mx.stream(mx.gpu):
        for (l_a, l_b), pairs in ao_buckets.items():
            l_ab = l_a + l_b
            n_tuv_ab = _tuv_count(l_ab)
            n_tuv_ab1 = _tuv_count(l_ab + 1)
            n_h_tot = n_tuv_ab + 3 * n_tuv_ab1
            degs_ab1 = _tuv_degrees(l_ab + 1)
            degs_ab = degs_ab1[:n_tuv_ab]
            n_fa = (2 * l_a + 1) if basis.spherical else n_cart(l_a)
            n_fb = (2 * l_b + 1) if basis.spherical else n_cart(l_b)
            n_ab = n_fa * n_fb

            (
                kept_all,
                starts_all,
                alpha_all,
                beta_all,
                p_all,
                p_pos_all,
                pa_all,
                pb_all,
                k_all,
                c_all,
            ) = _collect_ao_pair_batch_grad(
                ao_subs,
                pairs,
                l_a,
                l_b,
                screen_tol=screen_tol,
                log_aux_scale=log_aux_scale,
            )
            if not kept_all:
                continue

            n_pp_total = p_all.shape[0]
            n_ca = n_cart(l_a)
            n_cb = n_cart(l_b)
            max_pp_host = max(
                1,
                chunk_cap // max(1, 48 * (n_ca * n_cb + n_ab) * n_tuv_ab1),
            )
            max_pp_gpu = max(
                1,
                chunk_cap // max(1, 16 * (n_h_tot + 2 * n_ab) * max_n_fq),
            )
            ao_chunks = _shell_slice_chunks(
                starts_all,
                n_pp_total,
                min(max_pp_host, max_pp_gpu, 256),
            )
            degs_ab1_gpu = mx.array(degs_ab1, dtype=mx.int32)

            for sp0, sp1, pp0, pp1 in ao_chunks:
                n_pp = pp1 - pp0
                n_sp = sp1 - sp0
                sp_starts = starts_all[sp0:sp1] - pp0
                sp_bounds = np.empty(n_sp + 1, dtype=np.intp)
                sp_bounds[:n_sp] = sp_starts
                sp_bounds[n_sp] = n_pp
                sp_of_pp = np.repeat(np.arange(n_sp, dtype=np.int32), np.diff(sp_bounds))
                chunk_kept = kept_all[sp0:sp1]

                alpha_c = alpha_all[pp0:pp1]
                beta_c = beta_all[pp0:pp1]
                p_c = p_all[pp0:pp1]
                p_pos_c = np.ascontiguousarray(
                    p_pos_all[pp0:pp1] - origin[None, :],
                    dtype=np.float64,
                )
                pa_c = pa_all[pp0:pp1]
                pb_c = pb_all[pp0:pp1]
                with np.errstate(**_IGNORE_FP):
                    kc_ab = k_all[pp0:pp1] * c_all[pp0:pp1]

                e_3d, e_3d_ds, mask_bra = _build_pair_e3d_and_grad_small(
                    l_a,
                    l_b,
                    alpha_c,
                    beta_c,
                    p_c,
                    pa_c,
                    pb_c,
                    spherical_a=basis.spherical,
                    spherical_b=basis.spherical,
                )
                with np.errstate(**_IGNORE_FP):
                    base_ab = kc_ab / (p_c * np.sqrt(p_c))
                    scale_ab = base_ab[:, None] * np.power(
                        2.0 * p_c[:, None], 0.5 * degs_ab[None, :]
                    )
                    scale_ab1 = base_ab[:, None] * np.power(
                        2.0 * p_c[:, None], 0.5 * degs_ab1[None, :]
                    )
                    e_3d_eff = np.ascontiguousarray(e_3d * scale_ab[:, None, :], dtype=np.float64)
                    e_3d_ds_eff = np.ascontiguousarray(
                        e_3d_ds * scale_ab1[None, :, None, :],
                        dtype=np.float64,
                    )
                _check_finite_array(e_3d_eff, "eri3c_grad_e3d_eff")
                _check_finite_array(e_3d_ds_eff, "eri3c_grad_e3d_ds_eff")

                atoms_a = np.array([ao_subs[ia].atom_index for ia, _ in chunk_kept], dtype=np.intp)
                atoms_b = np.array([ao_subs[ib].atom_index for _, ib in chunk_kept], dtype=np.intp)

                e0_scale = float(np.max(np.abs(e_3d_eff))) if e_3d_eff.size > 0 else 0.0
                eds_scale = float(np.max(np.abs(e_3d_ds_eff))) if e_3d_ds_eff.size > 0 else 0.0

                ao_fp32_ok = (
                    _fp32_safe_exponents(p_c)
                    and _fp32_safe_array(p_pos_c, max_limit=_FP32_SAFE_COORD_MAX)
                    and (e0_scale == 0.0 or (1.0e-200 <= e0_scale <= _FP32_SAFE_COEFF_MAX))
                    and (eds_scale == 0.0 or (1.0e-200 <= eds_scale <= _FP32_SAFE_COEFF_MAX))
                )

                p_gpu: mx.array | None = None
                p_pos_gpu: mx.array | None = None
                e_stack_gpu: mx.array | None = None
                sp_of_pp_gpu: mx.array | None = None

                for gq_obj, cen_shifted, q_scale_full, cart_h_full in aux_prepared:
                    gq = gq_obj
                    lq = gq.ang
                    n_fq = gq.n_func
                    l_tot = l_ab + lq + 1

                    aux_fp32_ok = _fp32_safe_exponents(gq.exponents) and _fp32_safe_array(
                        cen_shifted, max_limit=_FP32_SAFE_COORD_MAX
                    )
                    if q_scale_full is not None:
                        aux_fp32_ok = aux_fp32_ok and _fp32_safe_array(
                            q_scale_full, max_limit=_FP32_SAFE_COEFF_MAX
                        )
                    if cart_h_full is not None:
                        aux_fp32_ok = aux_fp32_ok and _fp32_safe_array(
                            cart_h_full, max_limit=_FP32_SAFE_COEFF_MAX
                        )

                    if l_tot > MAX_METAL_GRAD_L_TOT or not ao_fp32_ok or not aux_fp32_ok:
                        _eval_eri3c_grad_bucket_cpu_f64(
                            grad=grad,
                            g3=g3,
                            ao_subs=ao_subs,
                            chunk_kept=chunk_kept,
                            atoms_a=atoms_a,
                            atoms_b=atoms_b,
                            sp_starts=sp_starts,
                            sp_of_pp=sp_of_pp.astype(np.intp),
                            mask_bra=mask_bra,
                            e_3d_eff=e_3d_eff,
                            e_3d_ds_eff=e_3d_ds_eff,
                            p_c=p_c,
                            p_pos_c=p_pos_c,
                            l_ab=l_ab,
                            gq=gq,
                            cen_shifted=cen_shifted,
                            q_scale_eff=q_scale_full,
                            cart_h_eff=cart_h_full,
                            spherical_aux=aux_basis.spherical,
                            chunk_bytes=chunk_cap,
                        )
                        continue

                    if e0_scale == 0.0 and eds_scale == 0.0:
                        continue

                    # Lazily upload unit-normalized AO chunk buffers once across aux groups.
                    if p_gpu is None:
                        e0_unit = (
                            (e_3d_eff / e0_scale).transpose(0, 2, 1)
                            if e0_scale > 0.0
                            else np.zeros((n_pp, n_tuv_ab, n_ab), dtype=np.float64)
                        )
                        eds_unit = (
                            (e_3d_ds_eff / eds_scale)
                            .transpose(1, 3, 0, 2)
                            .reshape(n_pp, 3 * n_tuv_ab1, n_ab)
                            if eds_scale > 0.0
                            else np.zeros((n_pp, 3 * n_tuv_ab1, n_ab), dtype=np.float64)
                        )
                        e_stack_np = np.ascontiguousarray(
                            np.concatenate([e0_unit, eds_unit], axis=1),
                            dtype=np.float32,
                        )
                        p_gpu = mx.array(p_c.astype(np.float32), dtype=mx.float32)
                        p_pos_gpu = mx.array(
                            p_pos_c.astype(np.float32).reshape(-1), dtype=mx.float32
                        )
                        e_stack_gpu = mx.array(e_stack_np, dtype=mx.float32)
                        sp_of_pp_gpu = mx.array(sp_of_pp, dtype=mx.int32)
                    assert p_pos_gpu is not None
                    assert e_stack_gpu is not None
                    assert sp_of_pp_gpu is not None

                    gpu_bytes_per_q = max(
                        1,
                        4 * n_pp * ((n_h_tot + 2 * n_ab) * n_fq + 6),
                    )
                    max_q = max(1, chunk_cap // gpu_bytes_per_q)
                    max_q = min(max_q, max(1, (1 << 25) // max(1, n_pp)))
                    max_q = min(max_q, max(1, (1 << 28) // max(1, n_pp * n_h_tot * n_fq)))
                    q_chunks = _shell_slice_chunks(gq.prim_starts, gq.exponents.size, max_q)

                    add_idx_bra_np = _tuv_add_table(
                        l_ab + 1, lq, ket_exact_deg=aux_basis.spherical
                    )
                    add_idx_aux_np = np.stack(
                        [
                            _tuv_add_table_shifted(
                                l_ab,
                                lq,
                                axis,
                                bra_exact_deg=False,
                                ket_exact_deg=aux_basis.spherical,
                            )
                            for axis in range(3)
                        ],
                        axis=0,
                    )
                    add_idx_bra_gpu = mx.array(
                        add_idx_bra_np.astype(np.int32).ravel(), dtype=mx.int32
                    )
                    add_idx_aux_gpu = mx.array(
                        add_idx_aux_np.astype(np.int32).ravel(), dtype=mx.int32
                    )
                    if aux_basis.spherical:
                        c_q_np = cart_to_sph_matrix(lq)
                        n_cq = c_q_np.shape[1]
                        c_q_gpu = mx.array(c_q_np.astype(np.float32).ravel(), dtype=mx.float32)
                        degs_q_gpu = None
                        grad_kernel = _eri3c_grad_sph_kernel(l_tot)
                    else:
                        n_cq = 0
                        c_q_gpu = None
                        degs_q_gpu = mx.array(_tuv_degrees(lq), dtype=mx.int32)
                        grad_kernel = _eri3c_grad_cart_kernel(l_tot)

                    for q_sh0, q_sh1, qp0, qp1 in q_chunks:
                        n_qp = qp1 - qp0
                        n_qsh_c = q_sh1 - q_sh0
                        q_rel_starts = gq.prim_starts[q_sh0:q_sh1] - qp0
                        q_bounds = np.empty(n_qsh_c + 1, dtype=np.int32)
                        q_bounds[:n_qsh_c] = q_rel_starts
                        q_bounds[n_qsh_c] = n_qp
                        qsh_of_qp = np.repeat(
                            np.arange(n_qsh_c, dtype=np.int32), np.diff(q_bounds)
                        )
                        q_ao_idx = _ao_indices_for_shell_chunk(gq.ao_starts[q_sh0:q_sh1], n_fq)
                        q_atoms = gq.atom_indices[q_sh0:q_sh1]

                        g_chunk = np.empty((n_sp, n_ab, n_qsh_c * n_fq), dtype=np.float64)
                        for s_i, (ia_sh, ib_sh) in enumerate(chunk_kept):
                            sa = ao_subs[ia_sh]
                            sb = ao_subs[ib_sh]
                            blk_g = g3[q_ao_idx, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop]
                            blk_g_sym = 0.5 * (
                                blk_g
                                + g3[
                                    q_ao_idx, sb.ao_start : sb.ao_stop, sa.ao_start : sa.ao_stop
                                ].transpose(0, 2, 1)
                            )
                            weight = 1.0 if ia_sh == ib_sh else 2.0
                            g_chunk[s_i] = weight * blk_g_sym.reshape(n_qsh_c * n_fq, n_ab).T

                        g_scale = float(np.max(np.abs(g_chunk)))
                        if g_scale == 0.0:
                            continue

                        if aux_basis.spherical:
                            assert q_scale_full is not None
                            q_slice = q_scale_full[qp0:qp1]
                        else:
                            assert cart_h_full is not None
                            q_slice = cart_h_full[qp0:qp1]
                        q_scale_norm = float(np.max(np.abs(q_slice)))
                        if q_scale_norm == 0.0:
                            continue

                        g_unit_gpu = mx.array(
                            (g_chunk / g_scale).astype(np.float32), dtype=mx.float32
                        )
                        gamma_pp_gpu = mx.take(g_unit_gpu, sp_of_pp_gpu, axis=0)
                        if n_ab == 1:
                            g_stack_gpu = mx.contiguous(e_stack_gpu * gamma_pp_gpu)
                        else:
                            g_stack_gpu = mx.contiguous(
                                _gpu_matmul_fp32_batched(e_stack_gpu, gamma_pp_gpu)
                            )
                        del g_unit_gpu, gamma_pp_gpu

                        exp_q_gpu = mx.array(
                            gq.exponents[qp0:qp1].astype(np.float32), dtype=mx.float32
                        )
                        cen_q_gpu = mx.array(
                            cen_shifted[qp0:qp1].astype(np.float32).reshape(-1),
                            dtype=mx.float32,
                        )
                        qsh_of_qp_gpu = mx.array(qsh_of_qp, dtype=mx.int32)

                        n_threads = n_pp * n_qp
                        r_tg = min(128, n_threads)
                        if aux_basis.spherical:
                            assert c_q_gpu is not None
                            q_scale_gpu = mx.array(
                                (q_slice / q_scale_norm).astype(np.float32),
                                dtype=mx.float32,
                            )
                            dims_gpu = mx.array(
                                [
                                    n_pp,
                                    n_qp,
                                    l_ab,
                                    lq,
                                    n_tuv_ab,
                                    n_tuv_ab1,
                                    n_fq,
                                    n_qsh_c,
                                    n_cq,
                                    n_h_tot,
                                    0,
                                    0,
                                ],
                                dtype=mx.int32,
                            )
                            (pair_out_gpu,) = grad_kernel(
                                inputs=[
                                    p_gpu,
                                    p_pos_gpu,
                                    exp_q_gpu,
                                    cen_q_gpu,
                                    q_scale_gpu,
                                    qsh_of_qp_gpu,
                                    g_stack_gpu,
                                    add_idx_bra_gpu,
                                    add_idx_aux_gpu,
                                    degs_ab1_gpu,
                                    c_q_gpu,
                                    dims_gpu,
                                ],
                                output_shapes=[(n_pp, n_qp, 6)],
                                output_dtypes=[mx.float32],
                                grid=(n_threads, 1, 1),
                                threadgroup=(r_tg, 1, 1),
                                stream=mx.gpu,
                            )
                            del q_scale_gpu
                        else:
                            assert degs_q_gpu is not None
                            n_tuv_q = _tuv_count(lq)
                            cart_h_gpu = mx.array(
                                (q_slice / q_scale_norm).astype(np.float32).reshape(-1),
                                dtype=mx.float32,
                            )
                            dims_gpu = mx.array(
                                [
                                    n_pp,
                                    n_qp,
                                    l_ab,
                                    lq,
                                    n_tuv_ab,
                                    n_tuv_ab1,
                                    n_fq,
                                    n_qsh_c,
                                    n_tuv_q,
                                    n_h_tot,
                                    0,
                                    0,
                                ],
                                dtype=mx.int32,
                            )
                            (pair_out_gpu,) = grad_kernel(
                                inputs=[
                                    p_gpu,
                                    p_pos_gpu,
                                    exp_q_gpu,
                                    cen_q_gpu,
                                    cart_h_gpu,
                                    qsh_of_qp_gpu,
                                    g_stack_gpu,
                                    add_idx_bra_gpu,
                                    add_idx_aux_gpu,
                                    degs_ab1_gpu,
                                    degs_q_gpu,
                                    dims_gpu,
                                ],
                                output_shapes=[(n_pp, n_qp, 6)],
                                output_dtypes=[mx.float32],
                                grid=(n_threads, 1, 1),
                                threadgroup=(r_tg, 1, 1),
                                stream=mx.gpu,
                            )
                            del cart_h_gpu

                        red_dims_gpu = mx.array(
                            [n_pp, n_qp, 0, 0, 0, 0, 0, 0],
                            dtype=mx.int32,
                        )
                        n_pp_threads = n_pp * 6
                        n_qp_threads = n_qp * 3
                        (out_pp_gpu,) = reduce_pp_kernel(
                            inputs=[pair_out_gpu, red_dims_gpu],
                            output_shapes=[(n_pp, 6, 2)],
                            output_dtypes=[mx.float32],
                            grid=(n_pp_threads, 1, 1),
                            threadgroup=(min(256, n_pp_threads), 1, 1),
                            stream=mx.gpu,
                        )
                        (out_qp_gpu,) = reduce_qp_kernel(
                            inputs=[pair_out_gpu, red_dims_gpu],
                            output_shapes=[(n_qp, 3, 2)],
                            output_dtypes=[mx.float32],
                            grid=(n_qp_threads, 1, 1),
                            threadgroup=(min(256, n_qp_threads), 1, 1),
                            stream=mx.gpu,
                        )
                        mx.eval(out_pp_gpu, out_qp_gpu)

                        pp_arr = (
                            np.asarray(out_pp_gpu, dtype=np.float32)
                            .reshape(n_pp, 6, 2)
                            .astype(np.float64)
                        )
                        pp_sum = pp_arr[:, :, 0] + pp_arr[:, :, 1]
                        ds_factor = eds_scale * g_scale * q_scale_norm
                        aux_factor = e0_scale * g_scale * q_scale_norm
                        g_small_prim = pp_sum[:, 0:3] * ds_factor
                        g_aux_prim = pp_sum[:, 3:6] * aux_factor

                        qp_arr = (
                            np.asarray(out_qp_gpu, dtype=np.float32)
                            .reshape(n_qp, 3, 2)
                            .astype(np.float64)
                        )
                        g_aux_qp = (qp_arr[:, :, 0] + qp_arr[:, :, 1]) * aux_factor

                        del (
                            g_stack_gpu,
                            exp_q_gpu,
                            cen_q_gpu,
                            qsh_of_qp_gpu,
                            dims_gpu,
                            pair_out_gpu,
                            red_dims_gpu,
                            out_pp_gpu,
                            out_qp_gpu,
                        )

                        g_a_prim = np.where(
                            mask_bra[:, None],
                            g_small_prim,
                            -(g_small_prim + g_aux_prim),
                        )
                        g_a_sh = np.add.reduceat(g_a_prim, sp_starts, axis=0)
                        g_aux_sh_from_ao = np.add.reduceat(g_aux_prim, sp_starts, axis=0)
                        g_b_sh = -(g_a_sh + g_aux_sh_from_ao)
                        g_q_sh = (
                            np.add.reduceat(g_aux_qp, q_rel_starts, axis=0)
                            if n_qsh_c < n_qp
                            else g_aux_qp
                        )

                        np.add.at(grad, atoms_a, g_a_sh)
                        np.add.at(grad, atoms_b, g_b_sh)
                        np.add.at(grad, q_atoms, g_q_sh)

                    del add_idx_bra_gpu, add_idx_aux_gpu
                    if c_q_gpu is not None:
                        del c_q_gpu
                    if degs_q_gpu is not None:
                        del degs_q_gpu

                if p_gpu is not None:
                    del p_gpu, p_pos_gpu, e_stack_gpu, sp_of_pp_gpu

            del degs_ab1_gpu

    _check_finite_array(grad, "eri_3c_gradient_metal")
    return grad
