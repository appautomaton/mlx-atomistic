"""Metal GPU contractions for closed-shell and open-shell RI excited states."""

from __future__ import annotations

import math
import os
from functools import cache
from typing import Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._ozaki.tiles import GROUP, _padded
from mlx_atomistic.qc._backend import bounded_qc_allocator
from mlx_atomistic.qc._mp2_metal import (
    _fp32_padded_extent,
    _mpp_fp32_kernel,
    _supports_mpp_fp32,
)

__all__ = [
    "ClosedShellADC2MetalOps",
    "ClosedShellCISMetalOperator",
    "ExcitedBackend",
    "OpenShellUADC2MetalOps",
    "OpenShellUCISMetalOperator",
    "gpu_matmul_fp32",
    "gpu_matmul_nt_fp32",
    "resolve_excited_backend",
    "transform_b_mo_block_metal",
    "validate_excited_backend",
]

ExcitedBackend = Literal["auto", "cpu", "metal"]

_AUTO_METAL_MIN_DIM = 512
_AUTO_METAL_MIN_DIM_AUX = 1_000_000
_AUTO_METAL_MIN_TOL = 1e-8
_TRANSFORM_CHUNK_CAP_BYTES = 128 << 20
_CIS_RESIDENT_CAP_BYTES = 256 << 20
_CIS_SLAB_CAP_BYTES = 128 << 20
_ADC2_SLAB_CAP_BYTES = 256 << 20
_ADC2_PAIR_CAP_BYTES = 48 << 20
_ADC2_M11_CAP_BYTES = 2 << 30
_ADC2_SLAB_BYTES_PER_ELEMENT = 52
_V_RESIDENT_CAP_BYTES = 256 << 20
_POLE_SAFETY_GAP_F32 = 1e-5


def validate_excited_backend(backend: object) -> ExcitedBackend:
    """Validate an excited-state backend selector and fail closed if Metal is missing.

    Args:
        backend: Requested backend name, one of ``"auto"``, ``"cpu"``, or
            ``"metal"``.

    Returns:
        Validated backend literal.

    Raises:
        ValueError: If ``backend`` is not ``"auto"``, ``"cpu"``, or ``"metal"``.
        RuntimeError: If ``backend == "metal"`` and no Metal GPU is available.
    """

    if not isinstance(backend, str) or backend not in ("auto", "cpu", "metal"):
        msg = f"backend must be 'auto', 'cpu', or 'metal', got {backend!r}"
        raise ValueError(msg)
    if backend == "metal" and not mx.metal.is_available():
        msg = "excited-state backend='metal' requires Apple Silicon Metal GPU"
        raise RuntimeError(msg)
    return backend


def resolve_excited_backend(
    backend: str,
    *,
    n_dim: int,
    n_aux: int,
    tol: float | None = None,
) -> Literal["cpu", "metal"]:
    """Resolve an excited-state backend selector to ``"cpu"`` or ``"metal"``.

    Args:
        backend: Requested backend name, one of ``"auto"``, ``"cpu"``, or
            ``"metal"``.
        n_dim: Singles excitation space dimension.
        n_aux: Number of auxiliary density-fitting functions.
        tol: Optional convergence tolerance requested by the caller. When
            ``backend == "auto"`` and ``tol < 1e-8``, keeps execution on
            float64 CPU to honor tight float64 tolerances.

    Returns:
        Concrete backend literal ``"cpu"`` or ``"metal"``.

    Raises:
        ValueError: If ``backend`` is not a valid backend string.
        RuntimeError: If ``backend == "metal"`` and Metal GPU is unavailable.
    """

    validated = validate_excited_backend(backend)
    if validated == "cpu":
        return "cpu"
    if validated == "metal":
        return "metal"
    if os.environ.get("MLX_ATOMISTIC_DEVICE", "").strip().lower() == "cpu":
        return "cpu"
    if tol is not None and tol < _AUTO_METAL_MIN_TOL:
        return "cpu"
    if (
        mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and (n_dim * n_aux >= _AUTO_METAL_MIN_DIM_AUX or n_dim >= _AUTO_METAL_MIN_DIM)
    ):
        return "metal"
    return "cpu"


def _block_matmul_gpu(a: mx.array, b: mx.array) -> mx.array:
    """Multiply arrays on Metal GPU using exact FP32 block-masked matmul."""

    return mx.block_masked_mm(a, b, block_size=32, mask_out=mx.ones((1, 1), dtype=mx.bool_))


@cache
def _gpu_fp32_probe() -> tuple[bool, bool]:
    """Probe on ``mx.gpu`` whether GEMM and GEMV preserve IEEE-754 FP32."""

    with mx.stream(mx.gpu):
        x = mx.full((64, 128), 1.0 + 2.0**-12, dtype=mx.float32)
        weight = mx.ones((128, 128), dtype=mx.float32)
        expected = 128.03125
        probe_mm = mx.matmul(x, mx.swapaxes(weight, 0, 1))[0, 0]
        mx.eval(probe_mm)
        if probe_mm.item() == expected:
            return False, True
        probe_blk = _block_matmul_gpu(x, mx.swapaxes(weight, 0, 1))[0, 0]
        mx.eval(probe_blk)
        if probe_blk.item() != expected:
            msg = (
                "MLX did not preserve FP32 matrix products on Metal GPU. "
                "Restart with MLX_ENABLE_TF32=0."
            )
            raise RuntimeError(msg)
        vec = mx.ones((128, 1), dtype=mx.float32)
        probe_mv_r = mx.matmul(x, vec)[0, 0]
        probe_mv_l = mx.matmul(mx.ones((1, 128), dtype=mx.float32), mx.swapaxes(x, 0, 1))[0, 0]
        mx.eval(probe_mv_r, probe_mv_l)
        gemv_exact = (probe_mv_r.item() == expected) and (probe_mv_l.item() == expected)
        return True, gemv_exact


def _gpu_exact_matmul(a: mx.array, b: mx.array) -> mx.array:
    use_block, gemv_exact = _gpu_fp32_probe()
    if not use_block:
        return mx.matmul(a, b)
    if gemv_exact and a.ndim == 2 and b.ndim == 2 and (a.shape[0] == 1 or b.shape[1] == 1):
        return mx.matmul(a, b)
    return _block_matmul_gpu(a, b)


@cache
def _supports_mpp_for_device(device_type: object) -> bool:
    del device_type
    return _supports_mpp_fp32()


def _use_mpp_fp32() -> bool:
    return _supports_mpp_for_device(mx.default_device().type)


def _mpp_fits_int32(pm: int, pn: int, k: int) -> bool:
    return max(pm, pn, k, pm * pn, pm * k, pn * k) < 2**31


def gpu_matmul_nt_fp32(a: mx.array, b: mx.array) -> mx.array:
    """Compute exact IEEE-754 FP32 ``a @ b.T`` on Metal GPU.

    Uses Metal Performance Primitives ``matmul2d`` with relaxed precision off
    on Apple10 Metal 4 for large 2D products, and falls back to exact FP32
    ``block_masked_mm`` or ``mx.matmul`` for smaller or batched tensors. Must
    be called inside ``with mx.stream(mx.gpu):``.

    Args:
        a: Left FP32 MLX array of shape ``(..., m, k)``.
        b: Right FP32 MLX array of shape ``(..., n, k)``.

    Returns:
        Exact FP32 MLX array of shape ``(..., m, n)`` equal to ``a @ b.T``.

    Raises:
        ValueError: If inputs have fewer than 2 dimensions or inner
            contraction dimensions do not match.
    """

    a32 = a if a.dtype == mx.float32 else a.astype(mx.float32)
    b32 = b if b.dtype == mx.float32 else b.astype(mx.float32)
    if a32.ndim < 2 or b32.ndim < 2:
        msg = f"gpu_matmul_nt_fp32 requires ndim >= 2, got {a32.shape} and {b32.shape}"
        raise ValueError(msg)
    if a32.ndim == 2 and b32.ndim == 2:
        m, k = a32.shape
        n, kb = b32.shape
        if k != kb:
            msg = f"Incompatible shapes for gpu_matmul_nt_fp32: {a32.shape} and {b32.shape}"
            raise ValueError(msg)
        if m == 0 or n == 0 or k == 0:
            return mx.zeros((m, n), dtype=mx.float32)
        if m >= 64 and n >= 64 and _use_mpp_fp32():
            pm = _fp32_padded_extent(m)
            pn = _padded(n, 64)
            if _mpp_fits_int32(pm, pn, k):
                lhs = (
                    mx.pad(a32, [(0, pm - m), (0, 0)])
                    if pm != m
                    else mx.contiguous(a32)
                )
                rhs = (
                    mx.pad(b32, [(0, pn - n), (0, 0)])
                    if pn != n
                    else mx.contiguous(b32)
                )
                rm = 128 if pm % 128 == 0 else 64
                dims = mx.array([pm, pn, k, 0, 0, 0, 0, 0], dtype=mx.int32)
                (out,) = _mpp_fp32_kernel(rm)(
                    inputs=[lhs, rhs, dims],
                    output_shapes=[(pm, pn)],
                    output_dtypes=[mx.float32],
                    grid=(128 * (pn // 64), pm // rm, 1),
                    threadgroup=GROUP,
                    stream=mx.gpu,
                )
                return out[:m, :n] if (pm != m or pn != n) else out
        return _gpu_exact_matmul(a32, mx.swapaxes(b32, 0, 1))

    if a32.shape[-1] != b32.shape[-1]:
        msg = f"Incompatible shapes for gpu_matmul_nt_fp32: {a32.shape} and {b32.shape}"
        raise ValueError(msg)
    if a32.shape[-2] == 0 or b32.shape[-2] == 0 or a32.shape[-1] == 0:
        batch = np.broadcast_shapes(a32.shape[:-2], b32.shape[:-2])
        return mx.zeros((*batch, a32.shape[-2], b32.shape[-2]), dtype=mx.float32)
    return _gpu_exact_matmul(a32, mx.swapaxes(b32, -2, -1))


def gpu_matmul_fp32(a: mx.array, b: mx.array) -> mx.array:
    """Compute exact IEEE-754 FP32 ``a @ b`` on Metal GPU.

    Dispatches large 2D products through ``gpu_matmul_nt_fp32`` on Apple10
    Metal 4 and uses exact FP32 ``block_masked_mm`` or ``mx.matmul`` otherwise.
    Must be called inside ``with mx.stream(mx.gpu):``.

    Args:
        a: Left FP32 MLX array of shape ``(..., m, k)``.
        b: Right FP32 MLX array of shape ``(..., k, n)``.

    Returns:
        Exact FP32 MLX array of shape ``(..., m, n)`` equal to ``a @ b``.

    Raises:
        ValueError: If inputs have fewer than 2 dimensions or inner
            contraction dimensions do not match.
    """

    a32 = a if a.dtype == mx.float32 else a.astype(mx.float32)
    b32 = b if b.dtype == mx.float32 else b.astype(mx.float32)
    if a32.ndim < 2 or b32.ndim < 2:
        msg = f"gpu_matmul_fp32 requires ndim >= 2, got {a32.shape} and {b32.shape}"
        raise ValueError(msg)
    if a32.ndim == 2 and b32.ndim == 2:
        m, k = a32.shape
        kb, n = b32.shape
        if k != kb:
            msg = f"Incompatible shapes for gpu_matmul_fp32: {a32.shape} and {b32.shape}"
            raise ValueError(msg)
        if m == 0 or n == 0 or k == 0:
            return mx.zeros((m, n), dtype=mx.float32)
        if m >= 64 and n >= 64 and _use_mpp_fp32():
            pm = _fp32_padded_extent(m)
            pn = _padded(n, 64)
            if _mpp_fits_int32(pm, pn, k):
                return gpu_matmul_nt_fp32(a32, mx.swapaxes(b32, 0, 1))
        return _gpu_exact_matmul(a32, b32)

    if a32.shape[-1] != b32.shape[-2]:
        msg = f"Incompatible shapes for gpu_matmul_fp32: {a32.shape} and {b32.shape}"
        raise ValueError(msg)
    if a32.shape[-2] == 0 or b32.shape[-1] == 0 or a32.shape[-1] == 0:
        batch = np.broadcast_shapes(a32.shape[:-2], b32.shape[:-2])
        return mx.zeros((*batch, a32.shape[-2], b32.shape[-1]), dtype=mx.float32)
    return _gpu_exact_matmul(a32, b32)


def _self_energy_product(left: mx.array, right: mx.array) -> mx.array:
    """Reduce equal-shaped self-energy factors without a single long FP32 dot."""
    rows, k = left.shape
    # Diagonal entries can sum millions of same-sign products. Once the
    # running sum is large, small terms round away before the FP64 host sum.
    # Limit partial matrices to a quarter of one factor, without padding K.
    width = max(256, _padded(4 * rows, 32))
    if k <= width:
        return gpu_matmul_nt_fp32(left, right)
    count, tail = divmod(k, width)
    end = count * width

    def tiles(x: mx.array) -> mx.array:
        return mx.swapaxes(x[:, :end].reshape(rows, count, width), 0, 1)

    sums = mx.sum(gpu_matmul_nt_fp32(tiles(left), tiles(right)), axis=0)
    if tail:
        sums = sums + gpu_matmul_nt_fp32(left[:, end:], right[:, end:])
    return sums


def _safe_inv_denom_gpu(denom: mx.array) -> mx.array:
    """Safely compute ``1 / denom`` on GPU where ``|denom| > 1e-5``."""

    mask = mx.abs(denom) > _POLE_SAFETY_GAP_F32
    safe = mx.where(mask, denom, mx.ones_like(denom))
    return mx.where(mask, 1.0 / safe, mx.zeros_like(denom))


def _block_ranges(total: int, block: int) -> list[tuple[int, int]]:
    return [(start, min(total, start + block)) for start in range(0, total, block)]


def _slab_size_for_oovv(
    n_aux: int,
    no: int,
    nv: int,
    *,
    resident: bool,
) -> int:
    bytes_per_p = (
        max(1, 8 * no * nv)
        if resident
        else max(1, 4 * (no * no + nv * nv + 2 * no * nv))
    )
    return max(1, min(n_aux, _CIS_SLAB_CAP_BYTES // bytes_per_p))


def _metal_mo_transform_workspace_bytes(
    n_aux: int, n_ao: int, width: int, *, chunk_cap_bytes: int = _TRANSFORM_CHUNK_CAP_BYTES
) -> int:
    """Bound the FP32 input, half transform and output for one auxiliary chunk."""
    chunk_row = 4 * (n_ao**2 + n_ao * width + width**2)
    chunk = min(n_aux * chunk_row, max(chunk_cap_bytes, chunk_row))
    return 2 * chunk + 8 * n_ao * width


def _admit_metal_cis(
    active: tuple[tuple[int, int, int], ...],
    n_aux: int,
    *,
    resident_oovv: bool,
    resident_ov: bool,
    coulomb_block: int,
) -> int:
    """Charge resident copies and the larger of sequential exchange or Coulomb work."""
    ov_width = sum(no * nv for no, nv, _ in active)
    oovv_width = sum(no**2 + nv**2 for no, nv, _ in active)
    resident = n_aux * (resident_oovv * oovv_width + resident_ov * ov_width)
    exchange = max(
        (
            p_blk * (2 * no * nv + (0 if resident_oovv else no**2 + nv**2))
            for no, nv, p_blk in active
        ),
        default=0,
    )
    # Both spins' Coulomb tiles are uploaded together when they are not resident.
    coulomb = 0 if resident_ov else coulomb_block * ov_width
    workspace = 4 * max(exchange, coulomb) + 24 * ov_width
    _admission.admit(additional_bytes=4 * resident + workspace)
    return workspace


def _folded_accumulator_bytes(
    elements: int, n_occ: int, pair_width: int, mixed_width: int | None = None
) -> int:
    """Forecast a folded ov accumulator and copies required by its tile layout."""
    if 4 * elements > _V_RESIDENT_CAP_BYTES:
        return 8 * elements
    # Concatenating multiple device tiles makes a full second copy. A mixed
    # tile with a different width first accumulates into a float64 host array.
    concat = 4 * elements if pair_width < n_occ else 0
    mixed = 8 * elements if mixed_width is not None and mixed_width != pair_width else 0
    return 4 * elements + max(concat, mixed)


def _admit_metal_adc2(
    spins: tuple[tuple[int, int, int, bool], ...],
    n_aux: int,
    *,
    resident_oovv: bool,
    slab_elements: int,
    pair_elements: int,
    accumulator_bytes: int,
    cis_workspace_bytes: int,
) -> tuple[int, int, int]:
    """Charge the peak and return setup, action and process budgets in bytes."""
    active = tuple(spin for spin in spins if spin[0] and spin[1])
    ov_bytes = 4 * n_aux * sum(no * nv for no, nv, _, _ in active)
    new_exchange = sum(
        n_aux * (no**2 + nv**2) for no, nv, _, shared in active if resident_oovv and not shared
    )
    energies = sum(no + nv + nv**2 for no, nv, _, _ in active)
    if len(active) == 2:
        energies += active[0][1] * active[1][1]
    resident = ov_bytes + 4 * (new_exchange + energies)
    self_energies = 24 * sum(no**2 + nv**2 for no, nv, _, _ in spins)
    # The reordered ov host staging and its device copy coexist on upload.
    # Exchange tiles form dressed factors and can copy a transposed RI slab.
    exchange = max(
        (
            4 * p_blk * (3 * no * nv + (1 if shared or resident_oovv else 2) * (no**2 + nv**2))
            for no, nv, p_blk, shared in active
        ),
        default=0,
    )
    # Matmul images, antisymmetrized values, reciprocals, and permutations
    # coexist within a tile. The solver processes occupied tiles serially.
    folded = 2 * ov_bytes + accumulator_bytes + max(exchange, 40 * pair_elements)
    # The CIS action and doubles contractions run sequentially while both
    # operators' resident buffers remain live.
    # Up to four spin-block self-energies, each with at most one quarter
    # slab of partial matrices. Charge two more slabs for operand packing.
    actions = max(folded, cis_workspace_bytes)
    workspace = max(_ADC2_SLAB_BYTES_PER_ELEMENT * slab_elements + ov_bytes, actions)
    grant = _admission.admit(additional_bytes=resident + self_energies + workspace)
    return workspace, actions, grant


def _m11_cache_slab(
    no: int, nv: int, n_aux: int, *, available: int, actions: int, solver: int
) -> int:
    """Fit both FP32 matrices and the largest concurrent phase in the original grant."""
    dim = no * nv
    retained = 8 * dim**2
    # Cache all occupied slabs or none. Keep room for the CIS and folded
    # actions, both intermediate vectors, their slices and the final result.
    if (
        no < 2
        or nv < 2
        or retained > _ADC2_M11_CAP_BYTES
        or retained + solver + max(actions, 32 * dim) > available
    ):
        return 0
    # Build after MP2 using the existing slab forecast with a reduced width.
    # The construction and the iterative actions run at different times.
    scratch = available - retained - 4 * n_aux * dim
    return max(0, min(no, scratch // (_ADC2_SLAB_BYTES_PER_ELEMENT * dim * nv)))


def _cis_exchange_gpu(
    x_gpu: mx.array,
    b_oo_host: np.ndarray,
    b_vv_host: np.ndarray,
    b_oo_gpu: mx.array | None,
    b_vv_gpu: mx.array | None,
    p_blk: int,
) -> np.ndarray:
    """Compute ``sum_Q B_oo[Q] @ X @ B_vv[Q]`` via slabbed 2D FP32 GPU GEMMs."""

    n_aux, no, _ = b_oo_host.shape
    nv = b_vv_host.shape[1]
    out = np.zeros((no, nv), dtype=np.float64)
    if no == 0 or nv == 0 or n_aux == 0:
        return out
    for p0, p1 in _block_ranges(n_aux, p_blk):
        bp = p1 - p0
        if b_oo_gpu is not None and b_vv_gpu is not None:
            boo_s = b_oo_gpu[p0:p1]
            bvv_s = b_vv_gpu[p0:p1]
        else:
            boo_s = mx.array(np.ascontiguousarray(b_oo_host[p0:p1], dtype=np.float32))
            bvv_s = mx.array(np.ascontiguousarray(b_vv_host[p0:p1], dtype=np.float32))
        t_2d = gpu_matmul_fp32(boo_s.reshape(bp * no, no), x_gpu)
        t_i_pb = mx.swapaxes(t_2d.reshape(bp, no, nv), 0, 1).reshape(no, bp * nv)
        exch_s = gpu_matmul_fp32(t_i_pb, bvv_s.reshape(bp * nv, nv))
        mx.eval(exch_s)
        out += np.asarray(exch_s, dtype=np.float64)
        del boo_s, bvv_s, t_2d, t_i_pb, exch_s
    return out


def _build_dressed_b_iap_gpu(
    x_gpu: mx.array,
    b_oo_host: np.ndarray,
    b_vv_host: np.ndarray,
    b_oo_gpu: mx.array | None,
    b_vv_gpu: mx.array | None,
    p_blk: int,
) -> mx.array:
    """Build ``B_tilde[i, a, Q] = (X @ B_vv[Q] - B_oo[Q] @ X)[i, a]`` on GPU."""

    n_aux, no, _ = b_oo_host.shape
    nv = b_vv_host.shape[1]
    if no == 0 or nv == 0 or n_aux == 0:
        return mx.zeros((no, nv, n_aux), dtype=mx.float32)

    slabs: list[mx.array] = []
    for p0, p1 in _block_ranges(n_aux, p_blk):
        bp = p1 - p0
        if b_oo_gpu is not None and b_vv_gpu is not None:
            boo_s = b_oo_gpu[p0:p1]
            bvv_s = b_vv_gpu[p0:p1]
        else:
            boo_s = mx.array(np.ascontiguousarray(b_oo_host[p0:p1], dtype=np.float32))
            bvv_s = mx.array(np.ascontiguousarray(b_vv_host[p0:p1], dtype=np.float32))
        bvv_pa_b = mx.swapaxes(bvv_s, 1, 2).reshape(bp * nv, nv)
        t1 = mx.swapaxes(gpu_matmul_nt_fp32(x_gpu, bvv_pa_b).reshape(no, bp, nv), 1, 2)
        t2 = mx.transpose(
            gpu_matmul_fp32(boo_s.reshape(bp * no, no), x_gpu).reshape(bp, no, nv),
            (1, 2, 0),
        )
        bt_s = t1 - t2
        mx.eval(bt_s)
        slabs.append(bt_s)
        del boo_s, bvv_s, bvv_pa_b, t1, t2

    if len(slabs) == 1:
        return slabs[0]
    bt_all = mx.concatenate(slabs, axis=2)
    mx.eval(bt_all)
    slabs.clear()
    return bt_all


def _contract_v_to_sigma_gpu(
    v_iap_gpu: mx.array | None,
    v_iap_host: np.ndarray | None,
    b_oo_host: np.ndarray,
    b_vv_host: np.ndarray,
    b_oo_gpu: mx.array | None,
    b_vv_gpu: mx.array | None,
    p_blk: int,
) -> np.ndarray:
    """Compute ``sum_Q (v[Q] @ B_vv[Q] - B_oo[Q] @ v[Q])`` via 2D GPU GEMMs."""

    n_aux, no, _ = b_oo_host.shape
    nv = b_vv_host.shape[1]
    sig = np.zeros((no, nv), dtype=np.float64)
    if no == 0 or nv == 0 or n_aux == 0:
        return sig

    for p0, p1 in _block_ranges(n_aux, p_blk):
        bp = p1 - p0
        if v_iap_gpu is not None:
            v_s = v_iap_gpu[:, :, p0:p1]
        else:
            assert v_iap_host is not None
            v_s = mx.array(np.ascontiguousarray(v_iap_host[:, :, p0:p1], dtype=np.float32))
        if b_oo_gpu is not None and b_vv_gpu is not None:
            boo_s = b_oo_gpu[p0:p1]
            bvv_s = b_vv_gpu[p0:p1]
        else:
            boo_s = mx.array(np.ascontiguousarray(b_oo_host[p0:p1], dtype=np.float32))
            bvv_s = mx.array(np.ascontiguousarray(b_vv_host[p0:p1], dtype=np.float32))

        v_i_pb = mx.swapaxes(v_s, 1, 2).reshape(no, bp * nv)
        t1 = gpu_matmul_fp32(v_i_pb, bvv_s.reshape(bp * nv, nv))
        boo_i_pj = mx.swapaxes(boo_s, 0, 1).reshape(no, bp * no)
        v_pj_a = mx.transpose(v_s, (2, 0, 1)).reshape(bp * no, nv)
        t2 = gpu_matmul_fp32(boo_i_pj, v_pj_a)
        sig_s = t1 - t2
        mx.eval(sig_s)
        sig += np.asarray(sig_s, dtype=np.float64)
        del v_s, boo_s, bvv_s, v_i_pb, t1, boo_i_pj, v_pj_a, sig_s
    return sig


def _transform_dipole_ao_ov(
    dipole_ao: np.ndarray,
    c_occ: np.ndarray,
    c_vir: np.ndarray,
) -> np.ndarray:
    """Transform AO dipole integrals to the ``(3, n_occ, n_virt)`` MO block."""

    n_occ = c_occ.shape[1]
    n_vir = c_vir.shape[1]
    r_ov = np.empty((3, n_occ, n_vir), dtype=np.float64)
    if n_occ == 0 or n_vir == 0:
        return r_ov
    occ_first = n_occ <= n_vir
    for x in range(3):
        dip_x = dipole_ao[x]
        if occ_first:
            r_ov[x] = (c_occ.T @ dip_x) @ c_vir
        else:
            r_ov[x] = c_occ.T @ (dip_x @ c_vir)
    return r_ov


def _transform_dipole_ao_blocks(
    dipole_ao: np.ndarray,
    c_occ: np.ndarray,
    c_vir: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform AO dipole integrals to ``(r_oo, r_ov, r_vv)`` MO blocks."""

    n_occ = c_occ.shape[1]
    n_vir = c_vir.shape[1]
    r_oo = np.empty((3, n_occ, n_occ), dtype=np.float64)
    r_ov = np.empty((3, n_occ, n_vir), dtype=np.float64)
    r_vv = np.empty((3, n_vir, n_vir), dtype=np.float64)
    if n_occ == 0 and n_vir == 0:
        return r_oo, r_ov, r_vv
    if n_occ == 0:
        for x in range(3):
            r_vv[x] = (c_vir.T @ dipole_ao[x]) @ c_vir
        return r_oo, r_ov, r_vv
    if n_vir == 0:
        for x in range(3):
            r_oo[x] = (c_occ.T @ dipole_ao[x]) @ c_occ
        return r_oo, r_ov, r_vv
    c_all = np.concatenate((c_occ, c_vir), axis=1)
    for x in range(3):
        half = c_all.T @ dipole_ao[x]
        half_o = half[:n_occ]
        half_v = half[n_occ:]
        r_oo[x] = half_o @ c_occ
        r_ov[x] = half_o @ c_vir
        r_vv[x] = half_v @ c_vir
    return r_oo, r_ov, r_vv


def transform_b_mo_block_metal(
    b_tensor: np.ndarray,
    c_left: np.ndarray,
    c_right: np.ndarray,
) -> np.ndarray:
    """Transform AO RI factor ``(n_aux, n_ao, n_ao)`` to MO basis on Metal GPU.

    Chunks along ``n_aux`` so live GPU scratch stays within 128 MiB per chunk,
    contracting the smaller orbital dimension first to minimize FLOPs and
    temporary memory. Returns FP32 slabs directly to avoid host FP64 round-trips.

    Args:
        b_tensor: AO-basis RI three-center factor of shape
            ``(n_aux, n_ao, n_ao)``.
        c_left: Left MO coefficient matrix of shape ``(n_ao, n_l)``.
        c_right: Right MO coefficient matrix of shape ``(n_ao, n_r)``.

    Returns:
        Contiguous float32 array of shape ``(n_aux, n_l, n_r)``.
    """

    n_aux, n_ao, _ = b_tensor.shape
    n_l = c_left.shape[1]
    n_r = c_right.shape[1]
    if n_aux == 0 or n_l == 0 or n_r == 0:
        return np.empty((n_aux, n_l, n_r), dtype=np.float32)
    if n_ao == 0:
        return np.zeros((n_aux, n_l, n_r), dtype=np.float32)

    out = np.empty((n_aux, n_l, n_r), dtype=np.float32)
    bytes_per_p = max(1, 4 * (n_ao * n_ao + n_ao * min(n_l, n_r) + n_l * n_r))
    p_blk = max(1, min(n_aux, _TRANSFORM_CHUNK_CAP_BYTES // bytes_per_p))
    left_first = n_l < n_r

    with bounded_qc_allocator(), mx.stream(mx.gpu):
        c_left_t = mx.array(np.ascontiguousarray(c_left.T, dtype=np.float32), dtype=mx.float32)
        c_right_t = mx.array(np.ascontiguousarray(c_right.T, dtype=np.float32), dtype=mx.float32)
        mx.eval(c_left_t, c_right_t)
        for p0, p1 in _block_ranges(n_aux, p_blk):
            bp = p1 - p0
            b_blk = mx.array(
                np.ascontiguousarray(b_tensor[p0:p1], dtype=np.float32),
                dtype=mx.float32,
            )
            if left_first:
                b_pvu = mx.swapaxes(b_blk, 1, 2).reshape(bp * n_ao, n_ao)
                tmp = gpu_matmul_nt_fp32(b_pvu, c_left_t).reshape(bp, n_ao, n_l)
                tmp_plv = mx.swapaxes(tmp, 1, 2).reshape(bp * n_l, n_ao)
                res = gpu_matmul_nt_fp32(tmp_plv, c_right_t).reshape(bp, n_l, n_r)
                del b_pvu, tmp, tmp_plv
            else:
                b_puv = b_blk.reshape(bp * n_ao, n_ao)
                tmp = gpu_matmul_nt_fp32(b_puv, c_right_t).reshape(bp, n_ao, n_r)
                tmp_pru = mx.swapaxes(tmp, 1, 2).reshape(bp * n_r, n_ao)
                res = mx.swapaxes(
                    gpu_matmul_nt_fp32(tmp_pru, c_left_t).reshape(bp, n_r, n_l),
                    1,
                    2,
                )
                del b_puv, tmp, tmp_pru
            if c_left is c_right:
                res = 0.5 * (res + mx.swapaxes(res, 1, 2))
            mx.eval(res)
            out[p0:p1] = np.asarray(res, dtype=np.float32)
            del b_blk, res
        del c_left_t, c_right_t
    return out


class ClosedShellCISMetalOperator:
    """Metal GPU matrix-free RI-CIS operator for closed-shell singlets and triplets."""

    def __init__(
        self,
        eps_act: np.ndarray,
        eps_vir: np.ndarray,
        b_oo: np.ndarray,
        b_ov: np.ndarray,
        b_vv: np.ndarray,
        *,
        is_singlet: bool,
    ) -> None:
        """Initialize the closed-shell Metal RI-CIS operator.

        Args:
            eps_act: Active occupied orbital energies of shape ``(n_occ,)``.
            eps_vir: Virtual orbital energies of shape ``(n_virt,)``.
            b_oo: Occupied-occupied RI factor of shape ``(n_aux, n_occ, n_occ)``.
            b_ov: Occupied-virtual RI factor of shape ``(n_aux, n_occ, n_virt)``.
            b_vv: Virtual-virtual RI factor of shape ``(n_aux, n_virt, n_virt)``.
            is_singlet: ``True`` for singlet CIS and ``False`` for triplet CIS.
        """

        self.eps_act = np.ascontiguousarray(eps_act, dtype=np.float64)
        self.eps_vir = np.ascontiguousarray(eps_vir, dtype=np.float64)
        self.eps_diff = np.ascontiguousarray(
            self.eps_vir[None, :] - self.eps_act[:, None],
            dtype=np.float64,
        )
        self.b_oo = b_oo
        self.b_ov = b_ov
        self.b_vv = b_vv
        self.is_singlet = is_singlet
        self.n_aux = int(b_ov.shape[0])
        self.no = int(eps_act.shape[0])
        self.nv = int(eps_vir.shape[0])
        self.n_dim = self.no * self.nv

        oovv_bytes = 4 * self.n_aux * (self.no * self.no + self.nv * self.nv)
        ov_bytes = 4 * self.n_aux * self.n_dim
        self._resident_oovv = oovv_bytes <= _CIS_RESIDENT_CAP_BYTES
        self._resident_ov = self.is_singlet and (ov_bytes <= _CIS_RESIDENT_CAP_BYTES)
        self._p_blk_exch = _slab_size_for_oovv(
            self.n_aux,
            self.no,
            self.nv,
            resident=self._resident_oovv,
        )
        self._p_blk_ov = max(1, min(self.n_aux, _CIS_SLAB_CAP_BYTES // max(1, 4 * self.n_dim)))
        self._workspace_bytes = _admit_metal_cis(
            ((self.no, self.nv, self._p_blk_exch),), self.n_aux,
            resident_oovv=self._resident_oovv, resident_ov=self._resident_ov,
            coulomb_block=self._p_blk_ov if self.is_singlet else 0,
        )

        self._b_oo_gpu: mx.array | None = None
        self._b_vv_gpu: mx.array | None = None
        self._b_ov_p_ia_gpu: mx.array | None = None

        if self._resident_oovv or self._resident_ov:
            with bounded_qc_allocator(), mx.stream(mx.gpu):
                to_eval: list[mx.array] = []
                if self._resident_oovv:
                    self._b_oo_gpu = mx.array(
                        np.ascontiguousarray(self.b_oo, dtype=np.float32),
                        dtype=mx.float32,
                    )
                    self._b_vv_gpu = mx.array(
                        np.ascontiguousarray(self.b_vv, dtype=np.float32),
                        dtype=mx.float32,
                    )
                    to_eval.extend([self._b_oo_gpu, self._b_vv_gpu])
                if self._resident_ov:
                    self._b_ov_p_ia_gpu = mx.array(
                        np.ascontiguousarray(
                            self.b_ov.reshape(self.n_aux, self.n_dim),
                            dtype=np.float32,
                        ),
                        dtype=mx.float32,
                    )
                    to_eval.append(self._b_ov_p_ia_gpu)
                if to_eval:
                    mx.eval(*to_eval)

    def diag(self) -> np.ndarray:
        """Return the exact float64 diagonal of the closed-shell RI-CIS matrix.

        Returns:
            Contiguous float64 diagonal vector of shape ``(n_occ * n_virt,)``.
        """

        diag = self.eps_diff.copy()
        if self.is_singlet:
            diag += 2.0 * np.einsum("pia,pia->ia", self.b_ov, self.b_ov, dtype=np.float64)
        b_oo_d = np.diagonal(self.b_oo, axis1=1, axis2=2).astype(np.float64, copy=False)
        b_vv_d = np.diagonal(self.b_vv, axis1=1, axis2=2).astype(np.float64, copy=False)
        diag -= b_oo_d.T @ b_vv_d
        return np.ascontiguousarray(diag.ravel(), dtype=np.float64)

    def matvec(self, vec: np.ndarray) -> np.ndarray:
        """Apply the closed-shell RI-CIS operator on Metal GPU.

        Args:
            vec: Input trial vector of shape ``(n_occ * n_virt,)``.

        Returns:
            Contiguous float64 sigma vector of shape ``(n_occ * n_virt,)``.
        """

        x_mat = vec.reshape(self.no, self.nv)
        sigma = self.eps_diff * x_mat

        with bounded_qc_allocator(), mx.stream(mx.gpu):
            x_gpu = mx.array(np.ascontiguousarray(x_mat, dtype=np.float32), dtype=mx.float32)
            if self.is_singlet:
                x_col = x_gpu.reshape(self.n_dim, 1)
                if self._b_ov_p_ia_gpu is not None:
                    v_q = gpu_matmul_fp32(self._b_ov_p_ia_gpu, x_col)
                    coul = gpu_matmul_fp32(mx.swapaxes(v_q, 0, 1), self._b_ov_p_ia_gpu)
                    mx.eval(coul)
                    sigma += 2.0 * np.asarray(coul.reshape(self.no, self.nv), dtype=np.float64)
                    del v_q, coul
                else:
                    for p0, p1 in _block_ranges(self.n_aux, self._p_blk_ov):
                        bp = p1 - p0
                        b_s = mx.array(
                            np.ascontiguousarray(
                                self.b_ov[p0:p1].reshape(bp, self.n_dim),
                                dtype=np.float32,
                            ),
                            dtype=mx.float32,
                        )
                        v_q = gpu_matmul_fp32(b_s, x_col)
                        coul = gpu_matmul_fp32(mx.swapaxes(v_q, 0, 1), b_s)
                        mx.eval(coul)
                        sigma += 2.0 * np.asarray(coul.reshape(self.no, self.nv), dtype=np.float64)
                        del b_s, v_q, coul
                del x_col

            sigma -= _cis_exchange_gpu(
                x_gpu,
                self.b_oo,
                self.b_vv,
                self._b_oo_gpu,
                self._b_vv_gpu,
                self._p_blk_exch,
            )
            del x_gpu

        return np.ascontiguousarray(sigma.ravel(), dtype=np.float64)

    def close(self) -> None:
        """Release resident GPU buffers owned by this operator."""

        self._b_oo_gpu = None
        self._b_vv_gpu = None
        self._b_ov_p_ia_gpu = None

    def __enter__(self) -> ClosedShellCISMetalOperator:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class OpenShellUCISMetalOperator:
    """Metal GPU matrix-free RI-UCIS operator for spin-unrestricted states."""

    def __init__(
        self,
        e_oa: np.ndarray,
        e_va: np.ndarray,
        e_ob: np.ndarray,
        e_vb: np.ndarray,
        boo_a: np.ndarray,
        bov_a: np.ndarray,
        bvv_a: np.ndarray,
        boo_b: np.ndarray,
        bov_b: np.ndarray,
        bvv_b: np.ndarray,
    ) -> None:
        """Initialize the open-shell Metal RI-UCIS operator.

        Args:
            e_oa: Active alpha occupied orbital energies of shape ``(noa,)``.
            e_va: Alpha virtual orbital energies of shape ``(nva,)``.
            e_ob: Active beta occupied orbital energies of shape ``(nob,)``.
            e_vb: Beta virtual orbital energies of shape ``(nvb,)``.
            boo_a: Alpha occupied-occupied RI factor ``(n_aux, noa, noa)``.
            bov_a: Alpha occupied-virtual RI factor ``(n_aux, noa, nva)``.
            bvv_a: Alpha virtual-virtual RI factor ``(n_aux, nva, nva)``.
            boo_b: Beta occupied-occupied RI factor ``(n_aux, nob, nob)``.
            bov_b: Beta occupied-virtual RI factor ``(n_aux, nob, nvb)``.
            bvv_b: Beta virtual-virtual RI factor ``(n_aux, nvb, nvb)``.
        """

        self.e_oa = np.ascontiguousarray(e_oa, dtype=np.float64)
        self.e_va = np.ascontiguousarray(e_va, dtype=np.float64)
        self.e_ob = np.ascontiguousarray(e_ob, dtype=np.float64)
        self.e_vb = np.ascontiguousarray(e_vb, dtype=np.float64)
        self.eps_diff_a = np.ascontiguousarray(
            self.e_va[None, :] - self.e_oa[:, None],
            dtype=np.float64,
        )
        self.eps_diff_b = np.ascontiguousarray(
            self.e_vb[None, :] - self.e_ob[:, None],
            dtype=np.float64,
        )
        self.boo_a = boo_a
        self.bov_a = bov_a
        self.bvv_a = bvv_a
        self.boo_b = boo_b
        self.bov_b = bov_b
        self.bvv_b = bvv_b

        self.n_aux = int(bov_a.shape[0])
        self.noa = int(e_oa.shape[0])
        self.nva = int(e_va.shape[0])
        self.nob = int(e_ob.shape[0])
        self.nvb = int(e_vb.shape[0])
        self.na1 = self.noa * self.nva
        self.nb1 = self.nob * self.nvb
        self.n_dim = self.na1 + self.nb1

        oovv_bytes = 4 * self.n_aux * (
            self.noa * self.noa + self.nva * self.nva + self.nob * self.nob + self.nvb * self.nvb
        )
        ov_bytes = 4 * self.n_aux * self.n_dim
        self._resident_oovv = oovv_bytes <= _CIS_RESIDENT_CAP_BYTES
        self._resident_ov = ov_bytes <= _CIS_RESIDENT_CAP_BYTES
        self._p_blk_exch_a = _slab_size_for_oovv(
            self.n_aux,
            self.noa,
            self.nva,
            resident=self._resident_oovv,
        )
        self._p_blk_exch_b = _slab_size_for_oovv(
            self.n_aux,
            self.nob,
            self.nvb,
            resident=self._resident_oovv,
        )
        self._p_blk_ov = max(1, min(self.n_aux, _CIS_SLAB_CAP_BYTES // max(1, 4 * self.n_dim)))
        active = tuple(
            spin for spin in (
                (self.noa, self.nva, self._p_blk_exch_a),
                (self.nob, self.nvb, self._p_blk_exch_b),
            ) if spin[0] and spin[1]
        )
        self._workspace_bytes = _admit_metal_cis(
            active, self.n_aux,
            resident_oovv=self._resident_oovv, resident_ov=self._resident_ov,
            coulomb_block=self._p_blk_ov,
        )

        self._boo_a_gpu: mx.array | None = None
        self._bvv_a_gpu: mx.array | None = None
        self._bov_a_p_ia_gpu: mx.array | None = None
        self._boo_b_gpu: mx.array | None = None
        self._bvv_b_gpu: mx.array | None = None
        self._bov_b_p_ia_gpu: mx.array | None = None

        if self._resident_oovv or self._resident_ov:
            with bounded_qc_allocator(), mx.stream(mx.gpu):
                to_eval: list[mx.array] = []
                if self._resident_oovv:
                    if self.na1 > 0:
                        self._boo_a_gpu = mx.array(
                            np.ascontiguousarray(self.boo_a, dtype=np.float32),
                            dtype=mx.float32,
                        )
                        self._bvv_a_gpu = mx.array(
                            np.ascontiguousarray(self.bvv_a, dtype=np.float32),
                            dtype=mx.float32,
                        )
                        to_eval.extend([self._boo_a_gpu, self._bvv_a_gpu])
                    if self.nb1 > 0:
                        self._boo_b_gpu = mx.array(
                            np.ascontiguousarray(self.boo_b, dtype=np.float32),
                            dtype=mx.float32,
                        )
                        self._bvv_b_gpu = mx.array(
                            np.ascontiguousarray(self.bvv_b, dtype=np.float32),
                            dtype=mx.float32,
                        )
                        to_eval.extend([self._boo_b_gpu, self._bvv_b_gpu])
                if self._resident_ov:
                    if self.na1 > 0:
                        self._bov_a_p_ia_gpu = mx.array(
                            np.ascontiguousarray(
                                self.bov_a.reshape(self.n_aux, self.na1),
                                dtype=np.float32,
                            ),
                            dtype=mx.float32,
                        )
                        to_eval.append(self._bov_a_p_ia_gpu)
                    if self.nb1 > 0:
                        self._bov_b_p_ia_gpu = mx.array(
                            np.ascontiguousarray(
                                self.bov_b.reshape(self.n_aux, self.nb1),
                                dtype=np.float32,
                            ),
                            dtype=mx.float32,
                        )
                        to_eval.append(self._bov_b_p_ia_gpu)
                if to_eval:
                    mx.eval(*to_eval)

    def diag(self) -> np.ndarray:
        """Return the exact float64 diagonal of the open-shell RI-UCIS matrix.

        Returns:
            Contiguous float64 diagonal vector of shape ``(na1 + nb1,)``.
        """

        parts: list[np.ndarray] = []
        for eo, ev, boo, bov, bvv in (
            (self.e_oa, self.e_va, self.boo_a, self.bov_a, self.bvv_a),
            (self.e_ob, self.e_vb, self.boo_b, self.bov_b, self.bvv_b),
        ):
            if eo.size == 0 or ev.size == 0:
                continue
            d = (ev[None, :] - eo[:, None]).copy()
            d += np.einsum("pia,pia->ia", bov, bov, dtype=np.float64)
            b_oo_d = np.diagonal(boo, axis1=1, axis2=2).astype(np.float64, copy=False)
            b_vv_d = np.diagonal(bvv, axis1=1, axis2=2).astype(np.float64, copy=False)
            d -= b_oo_d.T @ b_vv_d
            parts.append(d.ravel())
        return np.ascontiguousarray(np.concatenate(parts), dtype=np.float64)

    def matvec(self, vec: np.ndarray) -> np.ndarray:
        """Apply the open-shell RI-UCIS operator on Metal GPU.

        Args:
            vec: Input trial vector of shape ``(na1 + nb1,)``.

        Returns:
            Contiguous float64 sigma vector of shape ``(na1 + nb1,)``.
        """

        xa = vec[: self.na1].reshape(self.noa, self.nva)
        xb = vec[self.na1 :].reshape(self.nob, self.nvb)
        sa = (self.eps_diff_a * xa) if self.na1 > 0 else np.empty((self.noa, self.nva), np.float64)
        sb = (self.eps_diff_b * xb) if self.nb1 > 0 else np.empty((self.nob, self.nvb), np.float64)

        with bounded_qc_allocator(), mx.stream(mx.gpu):
            xa_gpu = (
                mx.array(np.ascontiguousarray(xa, dtype=np.float32), dtype=mx.float32)
                if self.na1 > 0
                else None
            )
            xb_gpu = (
                mx.array(np.ascontiguousarray(xb, dtype=np.float32), dtype=mx.float32)
                if self.nb1 > 0
                else None
            )

            if self._resident_ov:
                v_q: mx.array | None = None
                if self.na1 > 0 and xa_gpu is not None and self._bov_a_p_ia_gpu is not None:
                    v_q = gpu_matmul_fp32(self._bov_a_p_ia_gpu, xa_gpu.reshape(self.na1, 1))
                if self.nb1 > 0 and xb_gpu is not None and self._bov_b_p_ia_gpu is not None:
                    v_qb = gpu_matmul_fp32(self._bov_b_p_ia_gpu, xb_gpu.reshape(self.nb1, 1))
                    v_q = v_qb if v_q is None else (v_q + v_qb)
                if v_q is not None:
                    v_q_t = mx.swapaxes(v_q, 0, 1)
                    eval_list: list[mx.array] = []
                    ca: mx.array | None = None
                    cb: mx.array | None = None
                    if self.na1 > 0 and self._bov_a_p_ia_gpu is not None:
                        ca = gpu_matmul_fp32(v_q_t, self._bov_a_p_ia_gpu).reshape(
                            self.noa, self.nva
                        )
                        eval_list.append(ca)
                    if self.nb1 > 0 and self._bov_b_p_ia_gpu is not None:
                        cb = gpu_matmul_fp32(v_q_t, self._bov_b_p_ia_gpu).reshape(
                            self.nob, self.nvb
                        )
                        eval_list.append(cb)
                    if eval_list:
                        mx.eval(*eval_list)
                    if ca is not None:
                        sa += np.asarray(ca, dtype=np.float64)
                    if cb is not None:
                        sb += np.asarray(cb, dtype=np.float64)
                    del v_q, v_q_t, ca, cb
            else:
                for p0, p1 in _block_ranges(self.n_aux, self._p_blk_ov):
                    bp = p1 - p0
                    ba_s = (
                        mx.array(
                            np.ascontiguousarray(
                                self.bov_a[p0:p1].reshape(bp, self.na1),
                                dtype=np.float32,
                            ),
                            dtype=mx.float32,
                        )
                        if self.na1 > 0
                        else None
                    )
                    bb_s = (
                        mx.array(
                            np.ascontiguousarray(
                                self.bov_b[p0:p1].reshape(bp, self.nb1),
                                dtype=np.float32,
                            ),
                            dtype=mx.float32,
                        )
                        if self.nb1 > 0
                        else None
                    )
                    v_q_s: mx.array | None = None
                    if ba_s is not None and xa_gpu is not None:
                        v_q_s = gpu_matmul_fp32(ba_s, xa_gpu.reshape(self.na1, 1))
                    if bb_s is not None and xb_gpu is not None:
                        v_qb_s = gpu_matmul_fp32(bb_s, xb_gpu.reshape(self.nb1, 1))
                        v_q_s = v_qb_s if v_q_s is None else (v_q_s + v_qb_s)
                    if v_q_s is not None:
                        v_q_t = mx.swapaxes(v_q_s, 0, 1)
                        ca_s = (
                            gpu_matmul_fp32(v_q_t, ba_s).reshape(self.noa, self.nva)
                            if ba_s is not None
                            else None
                        )
                        cb_s = (
                            gpu_matmul_fp32(v_q_t, bb_s).reshape(self.nob, self.nvb)
                            if bb_s is not None
                            else None
                        )
                        to_eval = [arr for arr in (ca_s, cb_s) if arr is not None]
                        if to_eval:
                            mx.eval(*to_eval)
                        if ca_s is not None:
                            sa += np.asarray(ca_s, dtype=np.float64)
                        if cb_s is not None:
                            sb += np.asarray(cb_s, dtype=np.float64)
                        del v_q_t, ca_s, cb_s
                    del ba_s, bb_s, v_q_s

            if self.na1 > 0 and xa_gpu is not None:
                sa -= _cis_exchange_gpu(
                    xa_gpu,
                    self.boo_a,
                    self.bvv_a,
                    self._boo_a_gpu,
                    self._bvv_a_gpu,
                    self._p_blk_exch_a,
                )
            if self.nb1 > 0 and xb_gpu is not None:
                sb -= _cis_exchange_gpu(
                    xb_gpu,
                    self.boo_b,
                    self.bvv_b,
                    self._boo_b_gpu,
                    self._bvv_b_gpu,
                    self._p_blk_exch_b,
                )
            del xa_gpu, xb_gpu

        return np.ascontiguousarray(np.concatenate([sa.ravel(), sb.ravel()]), dtype=np.float64)

    def close(self) -> None:
        """Release resident GPU buffers owned by this operator."""

        self._boo_a_gpu = None
        self._bvv_a_gpu = None
        self._bov_a_p_ia_gpu = None
        self._boo_b_gpu = None
        self._bvv_b_gpu = None
        self._bov_b_p_ia_gpu = None

    def __enter__(self) -> OpenShellUCISMetalOperator:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class ClosedShellADC2MetalOps:
    """Tiled Metal GPU contractions for closed-shell RI-CIS(D) and RI-ADC(2)."""

    def __init__(
        self,
        c_act: np.ndarray,
        c_vir: np.ndarray,
        eps_act: np.ndarray,
        eps_vir: np.ndarray,
        b_oo: np.ndarray,
        b_ov: np.ndarray,
        b_vv: np.ndarray,
        *,
        is_singlet: bool,
        b_oo_gpu: mx.array | None = None,
        b_vv_gpu: mx.array | None = None,
        cis_workspace_bytes: int = 0,
    ) -> None:
        """Initialize closed-shell Metal ADC(2) and CIS(D) contraction ops.

        Args:
            c_act: Active occupied MO coefficients of shape ``(n_ao, n_occ)``.
            c_vir: Virtual MO coefficients of shape ``(n_ao, n_virt)``.
            eps_act: Active occupied orbital energies of shape ``(n_occ,)``.
            eps_vir: Virtual orbital energies of shape ``(n_virt,)``.
            b_oo: Correlated occupied-occupied RI factor ``(n_aux, n_occ, n_occ)``.
            b_ov: Correlated occupied-virtual RI factor ``(n_aux, n_occ, n_virt)``.
            b_vv: Correlated virtual-virtual RI factor ``(n_aux, n_virt, n_virt)``.
            is_singlet: ``True`` for singlet states and ``False`` for triplet states.
            b_oo_gpu: Optional pre-uploaded FP32 ``b_oo`` GPU buffer to reuse.
            b_vv_gpu: Optional pre-uploaded FP32 ``b_vv`` GPU buffer to reuse.
            cis_workspace_bytes: Temporary workspace of a coexisting CIS operator.
        """

        self.c_act = c_act
        self.c_vir = c_vir
        self.eps_act = np.ascontiguousarray(eps_act, dtype=np.float64)
        self.eps_vir = np.ascontiguousarray(eps_vir, dtype=np.float64)
        self.b_oo = b_oo
        self.b_ov = b_ov
        self.b_vv = b_vv
        self.is_singlet = is_singlet
        self.spin_sign = 1.0 if is_singlet else -1.0

        self.no = int(eps_act.shape[0])
        self.nv = int(eps_vir.shape[0])
        self.n_aux = int(b_ov.shape[0])
        self.n_dim = self.no * self.nv

        self.bi_slab = max(
            1,
            min(self.no, _ADC2_SLAB_CAP_BYTES // max(1, 4 * self.no * self.nv * self.nv)),
        )
        self.bi_pair = max(
            1,
            min(self.no, int(math.sqrt(_ADC2_PAIR_CAP_BYTES // 4)) // max(1, self.nv)),
        )

        self.e_mp2_corr = 0.0
        self._precomputed = False

        oovv_bytes = 4 * self.n_aux * (self.no * self.no + self.nv * self.nv)
        shared = b_oo_gpu is not None and b_vv_gpu is not None
        self._resident_oovv = shared or oovv_bytes <= _CIS_RESIDENT_CAP_BYTES
        self._p_blk_oovv = _slab_size_for_oovv(
            self.n_aux,
            self.no,
            self.nv,
            resident=self._resident_oovv,
        )
        self._workspace_bytes, self._action_bytes, self._grant = _admit_metal_adc2(
            ((self.no, self.nv, self._p_blk_oovv, shared),),
            self.n_aux,
            resident_oovv=self._resident_oovv,
            slab_elements=self.bi_slab * self.no * self.nv**2,
            pair_elements=(self.bi_pair * self.nv)**2,
            accumulator_bytes=_folded_accumulator_bytes(
                self.n_dim * self.n_aux, self.no, self.bi_pair
            ),
            cis_workspace_bytes=cis_workspace_bytes,
        )
        self.sigma_oo = np.zeros((self.no, self.no), dtype=np.float64)
        self.sigma_vv = np.zeros((self.nv, self.nv), dtype=np.float64)
        self._m11_tiles: list[tuple[mx.array, mx.array]] | None = None

        b_ov_iap = np.ascontiguousarray(self.b_ov.transpose(1, 2, 0), dtype=np.float32)
        with bounded_qc_allocator(), mx.stream(mx.gpu):
            self._b_ov_iap_gpu: mx.array | None = mx.array(b_ov_iap, dtype=mx.float32)
            self._b_ov_2d_gpu: mx.array | None = self._b_ov_iap_gpu.reshape(self.n_dim, self.n_aux)
            self._eps_act_gpu: mx.array | None = mx.array(
                self.eps_act.astype(np.float32),
                dtype=mx.float32,
            )
            self._eps_vir_gpu: mx.array | None = mx.array(
                self.eps_vir.astype(np.float32),
                dtype=mx.float32,
            )
            self._eps_vv_gpu: mx.array | None = (
                self._eps_vir_gpu[:, None] + self._eps_vir_gpu[None, :]
            )
            to_eval: list[mx.array] = [
                self._b_ov_iap_gpu,
                self._eps_act_gpu,
                self._eps_vir_gpu,
                self._eps_vv_gpu,
            ]
            if b_oo_gpu is not None and b_vv_gpu is not None:
                self._b_oo_gpu: mx.array | None = b_oo_gpu
                self._b_vv_gpu: mx.array | None = b_vv_gpu
            elif self._resident_oovv:
                self._b_oo_gpu = mx.array(
                    np.ascontiguousarray(self.b_oo, dtype=np.float32),
                    dtype=mx.float32,
                )
                self._b_vv_gpu = mx.array(
                    np.ascontiguousarray(self.b_vv, dtype=np.float32),
                    dtype=mx.float32,
                )
                to_eval.extend([self._b_oo_gpu, self._b_vv_gpu])
            else:
                self._b_oo_gpu = None
                self._b_vv_gpu = None
            mx.eval(*to_eval)

    def precompute_mp2_and_self_energies(self) -> tuple[float, np.ndarray, np.ndarray]:
        """Compute RI-MP2 correlation energy and second-order self-energies on Metal GPU.

        Returns:
            Tuple ``(e_mp2_corr, sigma_oo, sigma_vv)`` in float64.
        """

        self._release_m11()
        assert self._b_ov_iap_gpu is not None and self._b_ov_2d_gpu is not None
        assert self._eps_act_gpu is not None and self._eps_vv_gpu is not None

        no, nv, n_aux = self.no, self.nv, self.n_aux
        s_oo = np.zeros((no, no), dtype=np.float64)
        s_vv = np.zeros((nv, nv), dtype=np.float64)
        e_mp2 = 0.0

        with bounded_qc_allocator(), mx.stream(mx.gpu):
            for i0, i1 in _block_ranges(no, self.bi_slab):
                bi = i1 - i0
                b_i = self._b_ov_iap_gpu[i0:i1].reshape(bi * nv, n_aux)
                g_flat = gpu_matmul_nt_fp32(b_i, self._b_ov_2d_gpu)
                g_i = mx.transpose(g_flat.reshape(bi, nv, no, nv), (0, 2, 1, 3))
                del g_flat
                d_i = (
                    self._eps_act_gpu[i0:i1, None, None, None]
                    + self._eps_act_gpu[None, :, None, None]
                    - self._eps_vv_gpu[None, None, :, :]
                )
                t_i = g_i / d_i
                del d_i
                tt_i = 2.0 * t_i - mx.swapaxes(t_i, 2, 3)
                del t_i

                e_tile = mx.sum(g_i * tt_i, axis=(2, 3))
                tt_no = mx.swapaxes(tt_i, 0, 1).reshape(no, bi * nv * nv)
                g_no = mx.swapaxes(g_i, 0, 1).reshape(no, bi * nv * nv)
                soo_s = _self_energy_product(tt_no, g_no)
                del tt_no, g_no

                tt_nv = mx.transpose(tt_i, (2, 0, 1, 3)).reshape(nv, bi * no * nv)
                g_nv = mx.transpose(g_i, (2, 0, 1, 3)).reshape(nv, bi * no * nv)
                svv_s = _self_energy_product(tt_nv, g_nv)
                del tt_nv, g_nv

                mx.eval(e_tile, soo_s, svv_s)
                e_mp2 += float(np.sum(np.asarray(e_tile, dtype=np.float64)))
                s_oo -= 0.5 * np.asarray(soo_s, dtype=np.float64)
                s_vv -= 0.5 * np.asarray(svv_s, dtype=np.float64)
                del b_i, g_i, tt_i, e_tile, soo_s, svv_s

        self.e_mp2_corr = e_mp2
        self.sigma_oo = np.ascontiguousarray(s_oo + s_oo.T, dtype=np.float64)
        self.sigma_vv = np.ascontiguousarray(s_vv + s_vv.T, dtype=np.float64)
        self._precomputed = True
        return self.e_mp2_corr, self.sigma_oo, self.sigma_vv

    def _m11_matrices(self, start: int, end: int) -> tuple[mx.array, mx.array]:
        """Build the two spin-adapted occupied slabs shared by both passes."""
        assert self._b_ov_iap_gpu is not None and self._b_ov_2d_gpu is not None
        assert self._eps_act_gpu is not None and self._eps_vv_gpu is not None
        rows = (end - start) * self.nv
        b = self._b_ov_iap_gpu[start:end].reshape(rows, self.n_aux)
        raw = gpu_matmul_nt_fp32(b, self._b_ov_2d_gpu)
        g = mx.swapaxes(raw.reshape(end - start, self.nv, self.no, self.nv), 1, 2)
        d = (
            self._eps_act_gpu[start:end, None, None, None]
            + self._eps_act_gpu[None, :, None, None]
            - self._eps_vv_gpu[None, None, :, :]
        )

        def adapt(tensor: mx.array) -> mx.array:
            if self.is_singlet:
                tensor = mx.swapaxes(2.0 * tensor - mx.swapaxes(tensor, 2, 3), 1, 2)
            else:
                tensor = mx.transpose(tensor, (0, 3, 1, 2))
            return tensor.reshape(rows, self.n_dim)

        return adapt(g), adapt(g / d)

    def _release_m11(self) -> None:
        if self._m11_tiles is not None:
            self._m11_tiles.clear()
            self._m11_tiles = None

    def _prepare_m11(self, *, solver_bytes: int) -> None:
        """Reuse fixed matrices during one iterative ADC(2) solve when they fit."""
        if self._m11_tiles is not None:
            return
        with bounded_qc_allocator(), mx.stream(mx.gpu):
            try:
                usage = _admission.process_usage(os.getpid())
                allocator = mx.get_active_memory() + mx.get_cache_memory()
                free = mx.get_memory_limit() - allocator
            except (RuntimeError, MemoryError, OSError):
                return
            if usage is None:
                return
            remaining = self._grant - max(usage[1], allocator)
            width = _m11_cache_slab(
                self.no,
                self.nv,
                self.n_aux,
                available=min(free, self._workspace_bytes, remaining),
                actions=self._action_bytes,
                solver=solver_bytes,
            )
            if not width:
                return
            tiles = []
            try:
                for start, end in _block_ranges(self.no, min(width, self.bi_slab)):
                    tiles.append(tuple(mx.contiguous(m) for m in self._m11_matrices(start, end)))
                    mx.eval(*tiles[-1])
            except BaseException:
                # A saved traceback must not hold every earlier slab alive.
                tiles.clear()
                raise
            self._m11_tiles = tiles

    def apply_m11_2(self, x_mat: np.ndarray) -> np.ndarray:
        """Apply the second-order closed-shell ADC(2) block ``M_11^{(2)}`` on Metal GPU.

        Args:
            x_mat: Singles amplitude matrix of shape ``(n_occ, n_virt)``.

        Returns:
            Contiguous float64 array of shape ``(n_occ, n_virt)``.
        """

        if not self._precomputed:
            self.precompute_mp2_and_self_energies()
        assert self._b_ov_iap_gpu is not None and self._b_ov_2d_gpu is not None
        assert self._eps_act_gpu is not None and self._eps_vv_gpu is not None

        sig = self.sigma_oo @ x_mat + x_mat @ self.sigma_vv
        with bounded_qc_allocator(), mx.stream(mx.gpu):
            x = mx.array(
                np.ascontiguousarray(x_mat, dtype=np.float32), dtype=mx.float32
            ).reshape(self.n_dim, 1)
            tiles = self._m11_tiles
            if tiles is None and self.bi_slab >= self.no:
                # The one-slab streaming path already shares both products
                # between passes, but drops them when this action returns.
                tiles = [self._m11_matrices(0, self.no)]
            if tiles is not None:

                def join_rows(vectors: list[mx.array]) -> mx.array:
                    return vectors[0] if len(vectors) == 1 else mx.concatenate(vectors, axis=0)

                y1 = y2 = correction = None
                try:
                    y1 = join_rows([gpu_matmul_fp32(g, x) for g, _ in tiles])
                    y2 = join_rows([gpu_matmul_fp32(t, x) for _, t in tiles])
                    correction = join_rows(
                        [
                            0.5 * (gpu_matmul_fp32(t, y1) + gpu_matmul_fp32(g, y2))
                            for g, t in tiles
                        ]
                    )
                    mx.eval(correction)
                    sig += np.asarray(correction.reshape(self.no, self.nv), dtype=np.float64)
                finally:
                    # Before eval, the lazy results also retain their input tiles.
                    del tiles, y1, y2, correction
                return np.ascontiguousarray(sig)

            # Bound the live graph to one slab on each streaming pass.
            ranges = _block_ranges(self.no, self.bi_slab)
            first, second = [], []
            for start, end in ranges:
                g, t = self._m11_matrices(start, end)
                y_g = gpu_matmul_fp32(g, x)
                y_t = gpu_matmul_fp32(t, x)
                mx.eval(y_g, y_t)
                first.append(y_g)
                second.append(y_t)
                del g, t
            y1 = mx.concatenate(first, axis=0)
            y2 = mx.concatenate(second, axis=0)
            mx.eval(y1, y2)
            del first, second, x, y_g, y_t
            for start, end in ranges:
                g, t = self._m11_matrices(start, end)
                block = 0.5 * (gpu_matmul_fp32(t, y1) + gpu_matmul_fp32(g, y2))
                mx.eval(block)
                sig[start:end] += np.asarray(block.reshape(end - start, self.nv), dtype=np.float64)
                del g, t, block
        return np.ascontiguousarray(sig)

    def apply_folded_doubles(
        self,
        x_mat: np.ndarray,
        omega: float,
        *,
        return_sigma: bool = True,
    ) -> tuple[np.ndarray | None, float, float]:
        """Apply folded closed-shell doubles coupling on Metal GPU.

        Args:
            x_mat: Singles amplitude matrix of shape ``(n_occ, n_virt)``.
            omega: Frequency parameter in Hartree.
            return_sigma: Whether to compute and return the folded sigma
                vector. Set to ``False`` for CIS(D) direct energy evaluation.

        Returns:
            Tuple ``(sigma, e_fold, x2_norm_sq)`` where ``sigma`` has shape
            ``(n_occ, n_virt)`` or is ``None`` when ``return_sigma`` is
            ``False``.
        """

        sigma, energy, norm = self._folded_action(
            x_mat, omega, return_sigma=return_sigma, reduce_scalars=True
        )
        assert energy is not None and norm is not None
        return sigma, energy, norm

    def _folded_action(
        self,
        x_mat: np.ndarray,
        omega: float,
        *,
        return_sigma: bool,
        reduce_scalars: bool,
    ) -> tuple[np.ndarray | None, float | None, float | None]:
        """Skip tile reductions and readbacks when Davidson needs only the action."""
        assert return_sigma or reduce_scalars
        assert self._b_ov_iap_gpu is not None
        assert self._eps_act_gpu is not None and self._eps_vv_gpu is not None

        no, nv, n_aux = self.no, self.nv, self.n_aux
        s_sign = float(self.spin_sign)
        omega_f32 = float(omega)
        ranges = _block_ranges(no, self.bi_pair)
        v_on_gpu = return_sigma and (4 * self.n_dim * n_aux <= _V_RESIDENT_CAP_BYTES)

        e_fold = 0.0
        x2_n2 = 0.0
        v_iap_host = (
            np.zeros((no, nv, n_aux), dtype=np.float64)
            if (return_sigma and not v_on_gpu)
            else None
        )

        with bounded_qc_allocator(), mx.stream(mx.gpu):
            x_gpu = mx.array(np.ascontiguousarray(x_mat, dtype=np.float32), dtype=mx.float32)
            bt_iap_gpu = _build_dressed_b_iap_gpu(
                x_gpu,
                self.b_oo,
                self.b_vv,
                self._b_oo_gpu,
                self._b_vv_gpu,
                self._p_blk_oovv,
            )
            del x_gpu

            v_blocks = (
                [mx.zeros((i1 - i0, nv, n_aux), dtype=mx.float32) for i0, i1 in ranges]
                if v_on_gpu
                else None
            )

            for ib, (i0, i1) in enumerate(ranges):
                bi = i1 - i0
                bt_i = bt_iap_gpu[i0:i1].reshape(bi * nv, n_aux)
                bo_i = self._b_ov_iap_gpu[i0:i1].reshape(bi * nv, n_aux)
                for jb in range(ib, len(ranges)):
                    j0, j1 = ranges[jb]
                    bj = j1 - j0
                    bt_j = bt_i if ib == jb else bt_iap_gpu[j0:j1].reshape(bj * nv, n_aux)
                    bo_j = bo_i if ib == jb else self._b_ov_iap_gpu[j0:j1].reshape(bj * nv, n_aux)

                    w_ij_flat = gpu_matmul_nt_fp32(bt_i, bo_j)
                    w_ij = mx.transpose(w_ij_flat.reshape(bi, nv, bj, nv), (0, 2, 1, 3))
                    del w_ij_flat
                    if ib == jb:
                        w_ji_aligned = mx.swapaxes(w_ij, 0, 1)
                    else:
                        w_ji_flat = gpu_matmul_nt_fp32(bt_j, bo_i)
                        w_ji_aligned = mx.transpose(
                            w_ji_flat.reshape(bj, nv, bi, nv),
                            (2, 0, 1, 3),
                        )
                        del w_ji_flat

                    diff_w = w_ij - w_ji_aligned
                    u_aa = diff_w - mx.swapaxes(diff_w, 2, 3)
                    del diff_w
                    u_ab = w_ij + s_sign * mx.swapaxes(w_ji_aligned, 2, 3)
                    del w_ij, w_ji_aligned

                    d_ij = (
                        self._eps_vv_gpu[None, None, :, :]
                        - self._eps_act_gpu[i0:i1, None, None, None]
                        - self._eps_act_gpu[None, j0:j1, None, None]
                        - omega_f32
                    )
                    inv_d = _safe_inv_denom_gpu(d_ij)
                    del d_ij

                    scalars = ()
                    if reduce_scalars:
                        u2 = 0.25 * (u_aa * u_aa) + 0.5 * (u_ab * u_ab)
                        scalars = (
                            mx.sum(u2 * inv_d, axis=(2, 3)),
                            mx.sum(u2 * (inv_d * inv_d), axis=(2, 3)),
                        )
                        del u2

                    if return_sigma:
                        z_ij = -(u_aa + u_ab) * inv_d
                        z_ij_2d = mx.swapaxes(z_ij, 1, 2).reshape(bi * nv, bj * nv)
                        dv_i = gpu_matmul_fp32(z_ij_2d, bo_j).reshape(bi, nv, n_aux)
                        del z_ij, z_ij_2d
                        if ib != jb:
                            z_ji_aligned = (u_aa - s_sign * mx.swapaxes(u_ab, 2, 3)) * inv_d
                            z_ji_2d = mx.transpose(z_ji_aligned, (1, 2, 0, 3)).reshape(
                                bj * nv, bi * nv
                            )
                            dv_j = gpu_matmul_fp32(z_ji_2d, bo_i).reshape(bj, nv, n_aux)
                            del z_ji_aligned, z_ji_2d
                        else:
                            dv_j = None
                        del u_aa, u_ab, inv_d

                        if v_blocks is not None:
                            v_blocks[ib] = v_blocks[ib] + dv_i
                            if dv_j is not None:
                                v_blocks[jb] = v_blocks[jb] + dv_j
                                mx.eval(*scalars, v_blocks[ib], v_blocks[jb])
                            else:
                                mx.eval(*scalars, v_blocks[ib])
                        else:
                            assert v_iap_host is not None
                            if dv_j is not None:
                                mx.eval(*scalars, dv_i, dv_j)
                                v_iap_host[j0:j1] += np.asarray(dv_j, dtype=np.float64)
                            else:
                                mx.eval(*scalars, dv_i)
                            v_iap_host[i0:i1] += np.asarray(dv_i, dtype=np.float64)
                        del dv_i, dv_j
                    else:
                        del u_aa, u_ab, inv_d
                        mx.eval(*scalars)

                    if scalars:
                        weight = 1.0 if ib == jb else 2.0
                        e_fold -= weight * float(np.sum(np.asarray(scalars[0], dtype=np.float64)))
                        x2_n2 += weight * float(np.sum(np.asarray(scalars[1], dtype=np.float64)))
                    del scalars
                    if ib != jb:
                        del bt_j, bo_j
                del bt_i, bo_i

            del bt_iap_gpu
            if not return_sigma:
                return None, e_fold, x2_n2

            v_iap_gpu: mx.array | None = None
            if v_blocks is not None:
                v_iap_gpu = v_blocks[0] if len(v_blocks) == 1 else mx.concatenate(v_blocks, axis=0)
                mx.eval(v_iap_gpu)
                v_blocks.clear()

            sig = _contract_v_to_sigma_gpu(
                v_iap_gpu,
                v_iap_host,
                self.b_oo,
                self.b_vv,
                self._b_oo_gpu,
                self._b_vv_gpu,
                self._p_blk_oovv,
            )
            del v_iap_gpu

        return (sig, e_fold, x2_n2) if reduce_scalars else (sig, None, None)

    def isr1_transition_dipole(
        self,
        x1_norm: np.ndarray,
        omega: float,
        dipole_ao: np.ndarray,
        *,
        dipole_mo: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Compute first-order ISR transition dipole for a closed-shell ADC(2) root.

        Args:
            x1_norm: Normalized singles amplitude matrix ``(n_occ, n_virt)``.
            omega: Root excitation energy in Hartree.
            dipole_ao: AO electric dipole integrals of shape ``(3, n_ao, n_ao)``.
            dipole_mo: Optional pre-transformed ``(r_oo, r_ov, r_vv)`` MO dipole
                blocks.

        Returns:
            Transition dipole vector of shape ``(3,)`` in atomic units.
        """

        if not self.is_singlet:
            return np.zeros(3, dtype=np.float64)
        assert self._b_ov_iap_gpu is not None and self._b_ov_2d_gpu is not None
        assert self._eps_act_gpu is not None and self._eps_vv_gpu is not None

        no, nv, n_aux = self.no, self.nv, self.n_aux
        if dipole_mo is None:
            r_oo, r_ov, r_vv = _transform_dipole_ao_blocks(dipole_ao, self.c_act, self.c_vir)
        else:
            r_oo, r_ov, r_vv = dipole_mo

        tdip = math.sqrt(2.0) * np.einsum("ia,xia->x", x1_norm, r_ov)
        vo_eff = np.zeros((no, nv), dtype=np.float64)
        d_oo = np.zeros((no, no), dtype=np.float64)
        d_vv = np.zeros((nv, nv), dtype=np.float64)
        sqrt2 = math.sqrt(2.0)
        omega_f32 = float(omega)

        with bounded_qc_allocator(), mx.stream(mx.gpu):
            x_gpu = mx.array(np.ascontiguousarray(x1_norm, dtype=np.float32), dtype=mx.float32)
            bt_iap_gpu = _build_dressed_b_iap_gpu(
                x_gpu,
                self.b_oo,
                self.b_vv,
                self._b_oo_gpu,
                self._b_vv_gpu,
                self._p_blk_oovv,
            )
            bt_2d_gpu = bt_iap_gpu.reshape(self.n_dim, n_aux)

            for i0, i1 in _block_ranges(no, self.bi_slab):
                bi = i1 - i0
                b_i = self._b_ov_iap_gpu[i0:i1].reshape(bi * nv, n_aux)
                bt_i = bt_iap_gpu[i0:i1].reshape(bi * nv, n_aux)

                g_flat = gpu_matmul_nt_fp32(b_i, self._b_ov_2d_gpu)
                g_i = mx.transpose(g_flat.reshape(bi, nv, no, nv), (0, 2, 1, 3))
                del g_flat
                d_mp2_i = (
                    self._eps_act_gpu[i0:i1, None, None, None]
                    + self._eps_act_gpu[None, :, None, None]
                    - self._eps_vv_gpu[None, None, :, :]
                )
                t_i = g_i / d_mp2_i
                del g_i, d_mp2_i
                tt_i = 2.0 * t_i - mx.swapaxes(t_i, 2, 3)
                del t_i

                x_i_row = x_gpu[i0:i1].reshape(1, bi * nv)
                tt_ia_jb = mx.swapaxes(tt_i, 1, 2).reshape(bi * nv, self.n_dim)
                vo_s = gpu_matmul_fp32(x_i_row, tt_ia_jb).reshape(no, nv)
                del x_i_row, tt_ia_jb

                w_i_flat = gpu_matmul_nt_fp32(bt_i, self._b_ov_2d_gpu)
                w_i = mx.transpose(w_i_flat.reshape(bi, nv, no, nv), (0, 2, 1, 3))
                del w_i_flat
                w_ji_flat = gpu_matmul_nt_fp32(bt_2d_gpu, b_i)
                w_ji_trans = mx.transpose(w_ji_flat.reshape(no, nv, bi, nv), (2, 0, 3, 1))
                del w_ji_flat
                u_ab_i = w_i + w_ji_trans
                del w_i, w_ji_trans

                d_ex_i = self._eps_vv_gpu[None, None, :, :] - (
                    self._eps_act_gpu[i0:i1, None, None, None]
                    + self._eps_act_gpu[None, :, None, None]
                    + omega_f32
                )
                y_ab_i = -u_ab_i * _safe_inv_denom_gpu(d_ex_i)
                del u_ab_i, d_ex_i

                y_no = mx.swapaxes(y_ab_i, 0, 1).reshape(no, bi * nv * nv)
                tt_no = mx.swapaxes(tt_i, 0, 1).reshape(no, bi * nv * nv)
                doo_s = gpu_matmul_nt_fp32(y_no, tt_no)
                del y_no, tt_no

                y_nv = mx.transpose(y_ab_i, (2, 0, 1, 3)).reshape(nv, bi * no * nv)
                tt_nv = mx.transpose(tt_i, (2, 0, 1, 3)).reshape(nv, bi * no * nv)
                dvv_s = gpu_matmul_nt_fp32(y_nv, tt_nv)
                del y_nv, tt_nv

                mx.eval(vo_s, doo_s, dvv_s)
                vo_eff += np.asarray(vo_s, dtype=np.float64)
                d_oo -= sqrt2 * np.asarray(doo_s, dtype=np.float64)
                d_vv += sqrt2 * np.asarray(dvv_s, dtype=np.float64)
                del b_i, bt_i, tt_i, y_ab_i, vo_s, doo_s, dvv_s

            del x_gpu, bt_iap_gpu, bt_2d_gpu

        tdip += sqrt2 * np.einsum("jb,xjb->x", vo_eff, r_ov)
        tdip += np.einsum("ij,xij->x", d_oo, r_oo) + np.einsum("ab,xab->x", d_vv, r_vv)
        return tdip

    def close(self) -> None:
        """Release resident GPU buffers owned by this instance."""

        self._release_m11()
        self._b_ov_iap_gpu = None
        self._b_ov_2d_gpu = None
        self._eps_act_gpu = None
        self._eps_vir_gpu = None
        self._eps_vv_gpu = None
        self._b_oo_gpu = None
        self._b_vv_gpu = None

    def __enter__(self) -> ClosedShellADC2MetalOps:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class OpenShellUADC2MetalOps:
    """Tiled Metal GPU contractions for spin-unrestricted strict RI-UADC(2)."""

    def __init__(
        self,
        c_oa: np.ndarray,
        c_va: np.ndarray,
        c_ob: np.ndarray,
        c_vb: np.ndarray,
        e_oa: np.ndarray,
        e_va: np.ndarray,
        e_ob: np.ndarray,
        e_vb: np.ndarray,
        boo_a: np.ndarray,
        bov_a: np.ndarray,
        bvv_a: np.ndarray,
        boo_b: np.ndarray,
        bov_b: np.ndarray,
        bvv_b: np.ndarray,
        *,
        boo_a_gpu: mx.array | None = None,
        bvv_a_gpu: mx.array | None = None,
        boo_b_gpu: mx.array | None = None,
        bvv_b_gpu: mx.array | None = None,
        cis_workspace_bytes: int = 0,
    ) -> None:
        """Initialize open-shell Metal UADC(2) contraction ops without dense 4D storage.

        Args:
            c_oa: Active alpha occupied MO coefficients ``(n_ao, noa)``.
            c_va: Alpha virtual MO coefficients ``(n_ao, nva)``.
            c_ob: Active beta occupied MO coefficients ``(n_ao, nob)``.
            c_vb: Beta virtual MO coefficients ``(n_ao, nvb)``.
            e_oa: Active alpha occupied orbital energies ``(noa,)``.
            e_va: Alpha virtual orbital energies ``(nva,)``.
            e_ob: Active beta occupied orbital energies ``(nob,)``.
            e_vb: Beta virtual orbital energies ``(nvb,)``.
            boo_a: Correlated alpha occupied-occupied RI factor ``(n_aux, noa, noa)``.
            bov_a: Correlated alpha occupied-virtual RI factor ``(n_aux, noa, nva)``.
            bvv_a: Correlated alpha virtual-virtual RI factor ``(n_aux, nva, nva)``.
            boo_b: Correlated beta occupied-occupied RI factor ``(n_aux, nob, nob)``.
            bov_b: Correlated beta occupied-virtual RI factor ``(n_aux, nob, nvb)``.
            bvv_b: Correlated beta virtual-virtual RI factor ``(n_aux, nvb, nvb)``.
            boo_a_gpu: Optional pre-uploaded FP32 ``boo_a`` GPU buffer to reuse.
            bvv_a_gpu: Optional pre-uploaded FP32 ``bvv_a`` GPU buffer to reuse.
            boo_b_gpu: Optional pre-uploaded FP32 ``boo_b`` GPU buffer to reuse.
            bvv_b_gpu: Optional pre-uploaded FP32 ``bvv_b`` GPU buffer to reuse.
            cis_workspace_bytes: Temporary workspace of a coexisting UCIS operator.
        """

        self.c_oa = c_oa
        self.c_va = c_va
        self.c_ob = c_ob
        self.c_vb = c_vb
        self.e_oa = np.ascontiguousarray(e_oa, dtype=np.float64)
        self.e_va = np.ascontiguousarray(e_va, dtype=np.float64)
        self.e_ob = np.ascontiguousarray(e_ob, dtype=np.float64)
        self.e_vb = np.ascontiguousarray(e_vb, dtype=np.float64)
        self.boo_a = boo_a
        self.bov_a = bov_a
        self.bvv_a = bvv_a
        self.boo_b = boo_b
        self.bov_b = bov_b
        self.bvv_b = bvv_b

        self.noa = int(e_oa.shape[0])
        self.nva = int(e_va.shape[0])
        self.nob = int(e_ob.shape[0])
        self.nvb = int(e_vb.shape[0])
        self.na1 = self.noa * self.nva
        self.nb1 = self.nob * self.nvb
        self.n_dim = self.na1 + self.nb1
        self.n_aux = int(bov_a.shape[0])

        self.bi_slab_a = (
            max(
                1,
                min(self.noa, _ADC2_SLAB_CAP_BYTES // max(1, 4 * self.noa * self.nva * self.nva)),
            )
            if self.noa > 0
            else 1
        )
        self.bi_slab_b = (
            max(
                1,
                min(self.nob, _ADC2_SLAB_CAP_BYTES // max(1, 4 * self.nob * self.nvb * self.nvb)),
            )
            if self.nob > 0
            else 1
        )
        self.bi_slab_ab = (
            max(
                1,
                min(self.noa, _ADC2_SLAB_CAP_BYTES // max(1, 4 * self.nob * self.nva * self.nvb)),
            )
            if self.noa > 0
            else 1
        )
        self.bj_slab_ab = (
            max(
                1,
                min(self.nob, _ADC2_SLAB_CAP_BYTES // max(1, 4 * self.noa * self.nva * self.nvb)),
            )
            if self.nob > 0
            else 1
        )
        self.bi_pair_a = (
            max(1, min(self.noa, int(math.sqrt(_ADC2_PAIR_CAP_BYTES // 4)) // max(1, self.nva)))
            if self.noa > 0
            else 1
        )
        self.bi_pair_b = (
            max(1, min(self.nob, int(math.sqrt(_ADC2_PAIR_CAP_BYTES // 4)) // max(1, self.nvb)))
            if self.nob > 0
            else 1
        )
        self.bi_pair_ab = (
            max(1, min(self.noa, int(math.sqrt(_ADC2_PAIR_CAP_BYTES // 4)) // max(1, self.nva)))
            if self.noa > 0
            else 1
        )
        self.bj_pair_ab = (
            max(
                1,
                min(
                    self.nob,
                    _ADC2_PAIR_CAP_BYTES // max(1, 4 * self.bi_pair_ab * self.nva * self.nvb),
                ),
            )
            if self.nob > 0
            else 1
        )

        self.e_ump2_corr = 0.0
        self._precomputed = False

        oovv_bytes = 4 * self.n_aux * (
            self.noa * self.noa + self.nva * self.nva + self.nob * self.nob + self.nvb * self.nvb
        )
        shared_a = boo_a_gpu is not None and bvv_a_gpu is not None
        shared_b = boo_b_gpu is not None and bvv_b_gpu is not None
        self._resident_oovv = (shared_a or self.na1 == 0) and (shared_b or self.nb1 == 0)
        if not self._resident_oovv:
            self._resident_oovv = oovv_bytes <= _CIS_RESIDENT_CAP_BYTES

        self._p_blk_oovv_a = _slab_size_for_oovv(
            self.n_aux,
            self.noa,
            self.nva,
            resident=self._resident_oovv,
        )
        self._p_blk_oovv_b = _slab_size_for_oovv(
            self.n_aux,
            self.nob,
            self.nvb,
            resident=self._resident_oovv,
        )
        mixed = bool(self.na1 and self.nb1)
        ab_bi = min(self.bi_pair_a, self.bi_pair_ab)
        ab_bj = min(self.bi_pair_b, self.bj_pair_ab)
        _admit_metal_adc2(
            (
                (self.noa, self.nva, self._p_blk_oovv_a, shared_a),
                (self.nob, self.nvb, self._p_blk_oovv_b, shared_b),
            ),
            self.n_aux,
            resident_oovv=self._resident_oovv,
            slab_elements=max(
                self.bi_slab_a * self.noa * self.nva**2,
                self.bi_slab_b * self.nob * self.nvb**2,
                self.bi_slab_ab * self.nob * self.nva * self.nvb if mixed else 0,
                self.bj_slab_ab * self.noa * self.nva * self.nvb if mixed else 0,
            ),
            pair_elements=max(
                (self.bi_pair_a * self.nva)**2 if self.na1 else 0,
                (self.bi_pair_b * self.nvb)**2 if self.nb1 else 0,
                ab_bi * ab_bj * self.nva * self.nvb if mixed else 0,
            ),
            accumulator_bytes=(
                _folded_accumulator_bytes(
                    self.na1 * self.n_aux, self.noa, self.bi_pair_a, ab_bi if mixed else None
                )
                + _folded_accumulator_bytes(
                    self.nb1 * self.n_aux, self.nob, self.bi_pair_b, ab_bj if mixed else None
                )
            ),
            cis_workspace_bytes=cis_workspace_bytes,
        )
        self.soo_a = np.zeros((self.noa, self.noa), dtype=np.float64)
        self.svv_a = np.zeros((self.nva, self.nva), dtype=np.float64)
        self.soo_b = np.zeros((self.nob, self.nob), dtype=np.float64)
        self.svv_b = np.zeros((self.nvb, self.nvb), dtype=np.float64)

        self._bov_a_iap_gpu: mx.array | None = None
        self._bov_a_2d_gpu: mx.array | None = None
        self._bov_b_iap_gpu: mx.array | None = None
        self._bov_b_2d_gpu: mx.array | None = None
        self._e_oa_gpu: mx.array | None = None
        self._e_va_gpu: mx.array | None = None
        self._eps_vv_a_gpu: mx.array | None = None
        self._e_ob_gpu: mx.array | None = None
        self._e_vb_gpu: mx.array | None = None
        self._eps_vv_b_gpu: mx.array | None = None
        self._eps_vv_ab_gpu: mx.array | None = None
        self._boo_a_gpu: mx.array | None = None
        self._bvv_a_gpu: mx.array | None = None
        self._boo_b_gpu: mx.array | None = None
        self._bvv_b_gpu: mx.array | None = None

        with bounded_qc_allocator(), mx.stream(mx.gpu):
            to_eval: list[mx.array] = []
            if self.na1 > 0:
                bov_a_iap = np.ascontiguousarray(self.bov_a.transpose(1, 2, 0), dtype=np.float32)
                self._bov_a_iap_gpu = mx.array(bov_a_iap, dtype=mx.float32)
                self._bov_a_2d_gpu = self._bov_a_iap_gpu.reshape(self.na1, self.n_aux)
                self._e_oa_gpu = mx.array(self.e_oa.astype(np.float32), dtype=mx.float32)
                self._e_va_gpu = mx.array(self.e_va.astype(np.float32), dtype=mx.float32)
                self._eps_vv_a_gpu = self._e_va_gpu[:, None] + self._e_va_gpu[None, :]
                to_eval.extend(
                    [self._bov_a_iap_gpu, self._e_oa_gpu, self._e_va_gpu, self._eps_vv_a_gpu]
                )
                if shared_a:
                    self._boo_a_gpu = boo_a_gpu
                    self._bvv_a_gpu = bvv_a_gpu
                elif self._resident_oovv:
                    self._boo_a_gpu = mx.array(
                        np.ascontiguousarray(self.boo_a, dtype=np.float32),
                        dtype=mx.float32,
                    )
                    self._bvv_a_gpu = mx.array(
                        np.ascontiguousarray(self.bvv_a, dtype=np.float32),
                        dtype=mx.float32,
                    )
                    to_eval.extend([self._boo_a_gpu, self._bvv_a_gpu])

            if self.nb1 > 0:
                bov_b_iap = np.ascontiguousarray(self.bov_b.transpose(1, 2, 0), dtype=np.float32)
                self._bov_b_iap_gpu = mx.array(bov_b_iap, dtype=mx.float32)
                self._bov_b_2d_gpu = self._bov_b_iap_gpu.reshape(self.nb1, self.n_aux)
                self._e_ob_gpu = mx.array(self.e_ob.astype(np.float32), dtype=mx.float32)
                self._e_vb_gpu = mx.array(self.e_vb.astype(np.float32), dtype=mx.float32)
                self._eps_vv_b_gpu = self._e_vb_gpu[:, None] + self._e_vb_gpu[None, :]
                to_eval.extend(
                    [self._bov_b_iap_gpu, self._e_ob_gpu, self._e_vb_gpu, self._eps_vv_b_gpu]
                )
                if shared_b:
                    self._boo_b_gpu = boo_b_gpu
                    self._bvv_b_gpu = bvv_b_gpu
                elif self._resident_oovv:
                    self._boo_b_gpu = mx.array(
                        np.ascontiguousarray(self.boo_b, dtype=np.float32),
                        dtype=mx.float32,
                    )
                    self._bvv_b_gpu = mx.array(
                        np.ascontiguousarray(self.bvv_b, dtype=np.float32),
                        dtype=mx.float32,
                    )
                    to_eval.extend([self._boo_b_gpu, self._bvv_b_gpu])

            if self.na1 > 0 and self.nb1 > 0:
                assert self._e_va_gpu is not None and self._e_vb_gpu is not None
                self._eps_vv_ab_gpu = self._e_va_gpu[:, None] + self._e_vb_gpu[None, :]
                to_eval.append(self._eps_vv_ab_gpu)

            if to_eval:
                mx.eval(*to_eval)

    def _accumulate_same_spin_ump2(
        self,
        bov_iap: mx.array,
        bov_2d: mx.array,
        e_o: mx.array,
        eps_vv: mx.array,
        no: int,
        nv: int,
        bi_slab: int,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        soo = np.zeros((no, no), dtype=np.float64)
        svv = np.zeros((nv, nv), dtype=np.float64)
        e_ss = 0.0
        n_aux = self.n_aux
        for i0, i1 in _block_ranges(no, bi_slab):
            bi = i1 - i0
            b_i = bov_iap[i0:i1].reshape(bi * nv, n_aux)
            g_flat = gpu_matmul_nt_fp32(b_i, bov_2d)
            g_i = mx.transpose(g_flat.reshape(bi, nv, no, nv), (0, 2, 1, 3))
            del g_flat
            g_as = g_i - mx.swapaxes(g_i, 2, 3)
            del g_i
            d_i = (
                eps_vv[None, None, :, :]
                - e_o[i0:i1, None, None, None]
                - e_o[None, :, None, None]
            )
            t_i = -g_as / d_i
            del d_i

            e_tile = mx.sum(g_as * t_i, axis=(2, 3))
            t_no = mx.swapaxes(t_i, 0, 1).reshape(no, bi * nv * nv)
            g_no = mx.swapaxes(g_as, 0, 1).reshape(no, bi * nv * nv)
            soo_s = _self_energy_product(t_no, g_no)
            del t_no, g_no

            t_nv = mx.transpose(t_i, (2, 0, 1, 3)).reshape(nv, bi * no * nv)
            g_nv = mx.transpose(g_as, (2, 0, 1, 3)).reshape(nv, bi * no * nv)
            svv_s = _self_energy_product(t_nv, g_nv)
            del t_nv, g_nv

            mx.eval(e_tile, soo_s, svv_s)
            e_ss += 0.25 * float(np.sum(np.asarray(e_tile, dtype=np.float64)))
            soo -= 0.25 * np.asarray(soo_s, dtype=np.float64)
            svv -= 0.25 * np.asarray(svv_s, dtype=np.float64)
            del b_i, g_as, t_i, e_tile, soo_s, svv_s
        return e_ss, soo, svv

    def precompute_ump2_and_self_energies(
        self,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute RI-UMP2 energy and spin-resolved self-energies on Metal GPU.

        Returns:
            Tuple ``(e_ump2_corr, soo_a, svv_a, soo_b, svv_b)`` in float64.
        """

        e_ump2 = 0.0
        soo_a = np.zeros((self.noa, self.noa), dtype=np.float64)
        svv_a = np.zeros((self.nva, self.nva), dtype=np.float64)
        soo_b = np.zeros((self.nob, self.nob), dtype=np.float64)
        svv_b = np.zeros((self.nvb, self.nvb), dtype=np.float64)

        with bounded_qc_allocator(), mx.stream(mx.gpu):
            if self.na1 > 0:
                assert (
                    self._bov_a_iap_gpu is not None
                    and self._bov_a_2d_gpu is not None
                    and self._e_oa_gpu is not None
                    and self._eps_vv_a_gpu is not None
                )
                e_aa, soo_aa, svv_aa = self._accumulate_same_spin_ump2(
                    self._bov_a_iap_gpu,
                    self._bov_a_2d_gpu,
                    self._e_oa_gpu,
                    self._eps_vv_a_gpu,
                    self.noa,
                    self.nva,
                    self.bi_slab_a,
                )
                e_ump2 += e_aa
                soo_a += soo_aa
                svv_a += svv_aa

            if self.nb1 > 0:
                assert (
                    self._bov_b_iap_gpu is not None
                    and self._bov_b_2d_gpu is not None
                    and self._e_ob_gpu is not None
                    and self._eps_vv_b_gpu is not None
                )
                e_bb, soo_bb, svv_bb = self._accumulate_same_spin_ump2(
                    self._bov_b_iap_gpu,
                    self._bov_b_2d_gpu,
                    self._e_ob_gpu,
                    self._eps_vv_b_gpu,
                    self.nob,
                    self.nvb,
                    self.bi_slab_b,
                )
                e_ump2 += e_bb
                soo_b += soo_bb
                svv_b += svv_bb

            if self.na1 > 0 and self.nb1 > 0:
                assert (
                    self._bov_a_iap_gpu is not None
                    and self._bov_a_2d_gpu is not None
                    and self._bov_b_iap_gpu is not None
                    and self._bov_b_2d_gpu is not None
                    and self._e_oa_gpu is not None
                    and self._e_ob_gpu is not None
                    and self._eps_vv_ab_gpu is not None
                )
                ab_ranges = _block_ranges(self.noa, self.bi_slab_ab)
                single_ab_slab = len(ab_ranges) == 1
                for i0, i1 in ab_ranges:
                    bi = i1 - i0
                    b_ai = self._bov_a_iap_gpu[i0:i1].reshape(bi * self.nva, self.n_aux)
                    g_flat = gpu_matmul_nt_fp32(b_ai, self._bov_b_2d_gpu)
                    g_ab_i = mx.transpose(
                        g_flat.reshape(bi, self.nva, self.nob, self.nvb),
                        (0, 2, 1, 3),
                    )
                    del g_flat
                    d_ab_i = (
                        self._eps_vv_ab_gpu[None, None, :, :]
                        - self._e_oa_gpu[i0:i1, None, None, None]
                        - self._e_ob_gpu[None, :, None, None]
                    )
                    t_ab_i = -g_ab_i / d_ab_i
                    del d_ab_i

                    e_tile = mx.sum(g_ab_i * t_ab_i, axis=(2, 3))
                    t_nb = mx.swapaxes(t_ab_i, 0, 1).reshape(self.nob, bi * self.nva * self.nvb)
                    g_nb = mx.swapaxes(g_ab_i, 0, 1).reshape(self.nob, bi * self.nva * self.nvb)
                    soob_s = _self_energy_product(t_nb, g_nb)
                    del t_nb, g_nb

                    t_nva = mx.transpose(t_ab_i, (2, 0, 1, 3)).reshape(
                        self.nva, bi * self.nob * self.nvb
                    )
                    g_nva = mx.transpose(g_ab_i, (2, 0, 1, 3)).reshape(
                        self.nva, bi * self.nob * self.nvb
                    )
                    svva_s = _self_energy_product(t_nva, g_nva)
                    del t_nva, g_nva

                    t_nvb = mx.transpose(t_ab_i, (3, 0, 1, 2)).reshape(
                        self.nvb, bi * self.nob * self.nva
                    )
                    g_nvb = mx.transpose(g_ab_i, (3, 0, 1, 2)).reshape(
                        self.nvb, bi * self.nob * self.nva
                    )
                    svvb_s = _self_energy_product(t_nvb, g_nvb)
                    del t_nvb, g_nvb

                    if single_ab_slab:
                        t_na = t_ab_i.reshape(self.noa, self.nob * self.nva * self.nvb)
                        g_na = g_ab_i.reshape(self.noa, self.nob * self.nva * self.nvb)
                        sooa_s = _self_energy_product(t_na, g_na)
                        del t_na, g_na
                        mx.eval(e_tile, sooa_s, soob_s, svva_s, svvb_s)
                        soo_a -= 0.5 * np.asarray(sooa_s, dtype=np.float64)
                        del sooa_s
                    else:
                        mx.eval(e_tile, soob_s, svva_s, svvb_s)

                    e_ump2 += float(np.sum(np.asarray(e_tile, dtype=np.float64)))
                    soo_b -= 0.5 * np.asarray(soob_s, dtype=np.float64)
                    svv_a -= 0.5 * np.asarray(svva_s, dtype=np.float64)
                    svv_b -= 0.5 * np.asarray(svvb_s, dtype=np.float64)
                    del b_ai, g_ab_i, t_ab_i, e_tile, soob_s, svva_s, svvb_s

                if not single_ab_slab:
                    for j0, j1 in _block_ranges(self.nob, self.bj_slab_ab):
                        bj = j1 - j0
                        b_bj = self._bov_b_iap_gpu[j0:j1].reshape(bj * self.nvb, self.n_aux)
                        g_flat = gpu_matmul_nt_fp32(self._bov_a_2d_gpu, b_bj)
                        g_ab_j = mx.transpose(
                            g_flat.reshape(self.noa, self.nva, bj, self.nvb),
                            (0, 2, 1, 3),
                        )
                        del g_flat
                        d_ab_j = (
                            self._eps_vv_ab_gpu[None, None, :, :]
                            - self._e_oa_gpu[:, None, None, None]
                            - self._e_ob_gpu[None, j0:j1, None, None]
                        )
                        t_ab_j = -g_ab_j / d_ab_j
                        del d_ab_j
                        t_na = t_ab_j.reshape(self.noa, bj * self.nva * self.nvb)
                        g_na = g_ab_j.reshape(self.noa, bj * self.nva * self.nvb)
                        sooa_s = _self_energy_product(t_na, g_na)
                        mx.eval(sooa_s)
                        soo_a -= 0.5 * np.asarray(sooa_s, dtype=np.float64)
                        del b_bj, g_ab_j, t_ab_j, t_na, g_na, sooa_s

        self.e_ump2_corr = e_ump2
        self.soo_a = np.ascontiguousarray(soo_a + soo_a.T, dtype=np.float64)
        self.svv_a = np.ascontiguousarray(svv_a + svv_a.T, dtype=np.float64)
        self.soo_b = np.ascontiguousarray(soo_b + soo_b.T, dtype=np.float64)
        self.svv_b = np.ascontiguousarray(svv_b + svv_b.T, dtype=np.float64)
        self._precomputed = True
        return self.e_ump2_corr, self.soo_a, self.svv_a, self.soo_b, self.svv_b

    def _same_spin_m11_2_pass1(
        self,
        x_vec: mx.array,
        bov_iap: mx.array,
        bov_2d: mx.array,
        e_o: mx.array,
        eps_vv: mx.array,
        no: int,
        nv: int,
        bi_slab: int,
    ) -> tuple[mx.array, mx.array]:
        n1 = no * nv
        yg_slices: list[mx.array] = []
        yt_slices: list[mx.array] = []
        for k0, k1 in _block_ranges(no, bi_slab):
            bk = k1 - k0
            b_k = bov_iap[k0:k1].reshape(bk * nv, self.n_aux)
            g_flat = gpu_matmul_nt_fp32(b_k, bov_2d)
            g_k = mx.transpose(g_flat.reshape(bk, nv, no, nv), (0, 2, 1, 3))
            del g_flat
            g_as = g_k - mx.swapaxes(g_k, 2, 3)
            del g_k
            d_k = eps_vv[None, None, :, :] - e_o[k0:k1, None, None, None] - e_o[None, :, None, None]
            t_k = -g_as / d_k
            del d_k
            m_g = mx.swapaxes(g_as, 1, 2).reshape(bk * nv, n1)
            yg_s = gpu_matmul_fp32(m_g, x_vec)
            del g_as, m_g
            m_t = mx.swapaxes(t_k, 1, 2).reshape(bk * nv, n1)
            yt_s = gpu_matmul_fp32(m_t, x_vec)
            del t_k, m_t
            mx.eval(yg_s, yt_s)
            yg_slices.append(yg_s.reshape(bk, nv))
            yt_slices.append(yt_s.reshape(bk, nv))
            del b_k
        yg_gpu = yg_slices[0] if len(yg_slices) == 1 else mx.concatenate(yg_slices, axis=0)
        yt_gpu = yt_slices[0] if len(yt_slices) == 1 else mx.concatenate(yt_slices, axis=0)
        mx.eval(yg_gpu, yt_gpu)
        yg_slices.clear()
        yt_slices.clear()
        return yg_gpu, yt_gpu

    def _same_spin_m11_2_pass2(
        self,
        yg_vec: mx.array,
        yt_vec: mx.array,
        bov_iap: mx.array,
        bov_2d: mx.array,
        e_o: mx.array,
        eps_vv: mx.array,
        no: int,
        nv: int,
        bi_slab: int,
    ) -> np.ndarray:
        n1 = no * nv
        out = np.zeros((no, nv), dtype=np.float64)
        for i0, i1 in _block_ranges(no, bi_slab):
            bi = i1 - i0
            b_i = bov_iap[i0:i1].reshape(bi * nv, self.n_aux)
            g_flat = gpu_matmul_nt_fp32(b_i, bov_2d)
            g_i = mx.transpose(g_flat.reshape(bi, nv, no, nv), (0, 2, 1, 3))
            del g_flat
            g_as = g_i - mx.swapaxes(g_i, 2, 3)
            del g_i
            d_i = eps_vv[None, None, :, :] - e_o[i0:i1, None, None, None] - e_o[None, :, None, None]
            t_i = -g_as / d_i
            del d_i
            m_g = mx.swapaxes(g_as, 1, 2).reshape(bi * nv, n1)
            s_g = gpu_matmul_fp32(m_g, yt_vec)
            del g_as, m_g
            m_t = mx.swapaxes(t_i, 1, 2).reshape(bi * nv, n1)
            s_t = gpu_matmul_fp32(m_t, yg_vec)
            del t_i, m_t
            s_blk = 0.5 * (s_t + s_g)
            mx.eval(s_blk)
            out[i0:i1] = np.asarray(s_blk.reshape(bi, nv), dtype=np.float64)
            del b_i, s_g, s_t, s_blk
        return out

    def apply_m11_2(self, xa: np.ndarray, xb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Apply the second-order open-shell UADC(2) block ``M_11^{(2)}`` on Metal GPU.

        Args:
            xa: Alpha singles amplitude matrix of shape ``(noa, nva)``.
            xb: Beta singles amplitude matrix of shape ``(nob, nvb)``.

        Returns:
            Tuple ``(sa, sb)`` of float64 arrays matching ``xa`` and ``xb``.
        """

        if not self._precomputed:
            self.precompute_ump2_and_self_energies()

        sa = (
            np.ascontiguousarray(self.soo_a @ xa + xa @ self.svv_a, dtype=np.float64)
            if self.na1 > 0
            else np.empty((self.noa, self.nva), dtype=np.float64)
        )
        sb = (
            np.ascontiguousarray(self.soo_b @ xb + xb @ self.svv_b, dtype=np.float64)
            if self.nb1 > 0
            else np.empty((self.nob, self.nvb), dtype=np.float64)
        )

        with bounded_qc_allocator(), mx.stream(mx.gpu):
            xa_gpu = (
                mx.array(np.ascontiguousarray(xa, dtype=np.float32), dtype=mx.float32)
                if self.na1 > 0
                else None
            )
            xb_gpu = (
                mx.array(np.ascontiguousarray(xb, dtype=np.float32), dtype=mx.float32)
                if self.nb1 > 0
                else None
            )

            yga_gpu: mx.array | None = None
            yta_gpu: mx.array | None = None
            ygb_gpu: mx.array | None = None
            ytb_gpu: mx.array | None = None

            if self.na1 > 0:
                assert (
                    xa_gpu is not None
                    and self._bov_a_iap_gpu is not None
                    and self._bov_a_2d_gpu is not None
                    and self._e_oa_gpu is not None
                    and self._eps_vv_a_gpu is not None
                )
                yga_gpu, yta_gpu = self._same_spin_m11_2_pass1(
                    xa_gpu.reshape(self.na1, 1),
                    self._bov_a_iap_gpu,
                    self._bov_a_2d_gpu,
                    self._e_oa_gpu,
                    self._eps_vv_a_gpu,
                    self.noa,
                    self.nva,
                    self.bi_slab_a,
                )

            if self.nb1 > 0:
                assert (
                    xb_gpu is not None
                    and self._bov_b_iap_gpu is not None
                    and self._bov_b_2d_gpu is not None
                    and self._e_ob_gpu is not None
                    and self._eps_vv_b_gpu is not None
                )
                ygb_gpu, ytb_gpu = self._same_spin_m11_2_pass1(
                    xb_gpu.reshape(self.nb1, 1),
                    self._bov_b_iap_gpu,
                    self._bov_b_2d_gpu,
                    self._e_ob_gpu,
                    self._eps_vv_b_gpu,
                    self.nob,
                    self.nvb,
                    self.bi_slab_b,
                )

            if self.na1 > 0 and self.nb1 > 0:
                assert (
                    xa_gpu is not None
                    and xb_gpu is not None
                    and yga_gpu is not None
                    and yta_gpu is not None
                    and ygb_gpu is not None
                    and ytb_gpu is not None
                    and self._bov_a_iap_gpu is not None
                    and self._bov_b_2d_gpu is not None
                    and self._e_oa_gpu is not None
                    and self._e_ob_gpu is not None
                    and self._eps_vv_ab_gpu is not None
                )
                xb_vec = xb_gpu.reshape(self.nb1, 1)
                yga_ab_slices: list[mx.array] = []
                yta_ab_slices: list[mx.array] = []
                for k0, k1 in _block_ranges(self.noa, self.bi_slab_ab):
                    bk = k1 - k0
                    b_ak = self._bov_a_iap_gpu[k0:k1].reshape(bk * self.nva, self.n_aux)
                    g_flat = gpu_matmul_nt_fp32(b_ak, self._bov_b_2d_gpu)
                    g_ab_k = mx.transpose(
                        g_flat.reshape(bk, self.nva, self.nob, self.nvb),
                        (0, 2, 1, 3),
                    )
                    del g_flat
                    d_ab_k = (
                        self._eps_vv_ab_gpu[None, None, :, :]
                        - self._e_oa_gpu[k0:k1, None, None, None]
                        - self._e_ob_gpu[None, :, None, None]
                    )
                    t_ab_k = -g_ab_k / d_ab_k
                    del d_ab_k

                    xa_k_row = xa_gpu[k0:k1].reshape(1, bk * self.nva)
                    g_2d = mx.swapaxes(g_ab_k, 1, 2).reshape(bk * self.nva, self.nb1)
                    yga_s = gpu_matmul_fp32(g_2d, xb_vec)
                    ygb_s = gpu_matmul_fp32(xa_k_row, g_2d)
                    del g_ab_k, g_2d

                    t_2d = mx.swapaxes(t_ab_k, 1, 2).reshape(bk * self.nva, self.nb1)
                    yta_s = gpu_matmul_fp32(t_2d, xb_vec)
                    ytb_s = gpu_matmul_fp32(xa_k_row, t_2d)
                    del t_ab_k, t_2d, xa_k_row

                    yga_sl = yga_s.reshape(bk, self.nva)
                    yta_sl = yta_s.reshape(bk, self.nva)
                    ygb_gpu = ygb_gpu + ygb_s.reshape(self.nob, self.nvb)
                    ytb_gpu = ytb_gpu + ytb_s.reshape(self.nob, self.nvb)
                    mx.eval(yga_sl, yta_sl, ygb_gpu, ytb_gpu)
                    yga_ab_slices.append(yga_sl)
                    yta_ab_slices.append(yta_sl)
                    del b_ak, yga_s, ygb_s, yta_s, ytb_s
                del xb_vec
                yga_ab = (
                    yga_ab_slices[0]
                    if len(yga_ab_slices) == 1
                    else mx.concatenate(yga_ab_slices, axis=0)
                )
                yta_ab = (
                    yta_ab_slices[0]
                    if len(yta_ab_slices) == 1
                    else mx.concatenate(yta_ab_slices, axis=0)
                )
                yga_gpu = yga_gpu + yga_ab
                yta_gpu = yta_gpu + yta_ab
                mx.eval(yga_gpu, yta_gpu)
                yga_ab_slices.clear()
                yta_ab_slices.clear()
                del yga_ab, yta_ab

            del xa_gpu, xb_gpu

            if self.na1 > 0:
                assert (
                    yga_gpu is not None
                    and yta_gpu is not None
                    and self._bov_a_iap_gpu is not None
                    and self._bov_a_2d_gpu is not None
                    and self._e_oa_gpu is not None
                    and self._eps_vv_a_gpu is not None
                )
                sa += self._same_spin_m11_2_pass2(
                    yga_gpu.reshape(self.na1, 1),
                    yta_gpu.reshape(self.na1, 1),
                    self._bov_a_iap_gpu,
                    self._bov_a_2d_gpu,
                    self._e_oa_gpu,
                    self._eps_vv_a_gpu,
                    self.noa,
                    self.nva,
                    self.bi_slab_a,
                )

            if self.nb1 > 0:
                assert (
                    ygb_gpu is not None
                    and ytb_gpu is not None
                    and self._bov_b_iap_gpu is not None
                    and self._bov_b_2d_gpu is not None
                    and self._e_ob_gpu is not None
                    and self._eps_vv_b_gpu is not None
                )
                sb += self._same_spin_m11_2_pass2(
                    ygb_gpu.reshape(self.nb1, 1),
                    ytb_gpu.reshape(self.nb1, 1),
                    self._bov_b_iap_gpu,
                    self._bov_b_2d_gpu,
                    self._e_ob_gpu,
                    self._eps_vv_b_gpu,
                    self.nob,
                    self.nvb,
                    self.bi_slab_b,
                )

            if self.na1 > 0 and self.nb1 > 0:
                assert (
                    yga_gpu is not None
                    and yta_gpu is not None
                    and ygb_gpu is not None
                    and ytb_gpu is not None
                    and self._bov_a_iap_gpu is not None
                    and self._bov_b_2d_gpu is not None
                    and self._e_oa_gpu is not None
                    and self._e_ob_gpu is not None
                    and self._eps_vv_ab_gpu is not None
                )
                ygb_vec = ygb_gpu.reshape(self.nb1, 1)
                ytb_vec = ytb_gpu.reshape(self.nb1, 1)
                for i0, i1 in _block_ranges(self.noa, self.bi_slab_ab):
                    bi = i1 - i0
                    b_ai = self._bov_a_iap_gpu[i0:i1].reshape(bi * self.nva, self.n_aux)
                    g_flat = gpu_matmul_nt_fp32(b_ai, self._bov_b_2d_gpu)
                    g_ab_i = mx.transpose(
                        g_flat.reshape(bi, self.nva, self.nob, self.nvb),
                        (0, 2, 1, 3),
                    )
                    del g_flat
                    d_ab_i = (
                        self._eps_vv_ab_gpu[None, None, :, :]
                        - self._e_oa_gpu[i0:i1, None, None, None]
                        - self._e_ob_gpu[None, :, None, None]
                    )
                    t_ab_i = -g_ab_i / d_ab_i
                    del d_ab_i

                    yga_row = yga_gpu[i0:i1].reshape(1, bi * self.nva)
                    yta_row = yta_gpu[i0:i1].reshape(1, bi * self.nva)

                    g_2d = mx.swapaxes(g_ab_i, 1, 2).reshape(bi * self.nva, self.nb1)
                    sa_g = gpu_matmul_fp32(g_2d, ytb_vec)
                    sb_g = gpu_matmul_fp32(yta_row, g_2d)
                    del g_ab_i, g_2d

                    t_2d = mx.swapaxes(t_ab_i, 1, 2).reshape(bi * self.nva, self.nb1)
                    sa_t = gpu_matmul_fp32(t_2d, ygb_vec)
                    sb_t = gpu_matmul_fp32(yga_row, t_2d)
                    del t_ab_i, t_2d, yga_row, yta_row

                    sa_blk = 0.5 * (sa_t + sa_g)
                    sb_blk = 0.5 * (sb_t + sb_g)
                    mx.eval(sa_blk, sb_blk)
                    sa[i0:i1] += np.asarray(sa_blk.reshape(bi, self.nva), dtype=np.float64)
                    sb += np.asarray(sb_blk.reshape(self.nob, self.nvb), dtype=np.float64)
                    del b_ai, sa_g, sb_g, sa_t, sb_t, sa_blk, sb_blk
                del ygb_vec, ytb_vec

            del yga_gpu, yta_gpu, ygb_gpu, ytb_gpu

        return sa, sb

    def _accumulate_same_spin_folded(
        self,
        bt_iap: mx.array,
        bov_iap: mx.array,
        e_o: mx.array,
        eps_vv: mx.array,
        nv: int,
        omega_f32: float,
        v_blocks: list[mx.array] | None,
        v_host: np.ndarray | None,
        ranges: list[tuple[int, int]],
    ) -> float:
        x2_ss = 0.0
        n_aux = self.n_aux
        for ib, (i0, i1) in enumerate(ranges):
            bi = i1 - i0
            bt_i = bt_iap[i0:i1].reshape(bi * nv, n_aux)
            bo_i = bov_iap[i0:i1].reshape(bi * nv, n_aux)
            for jb in range(ib, len(ranges)):
                j0, j1 = ranges[jb]
                bj = j1 - j0
                bt_j = bt_i if ib == jb else bt_iap[j0:j1].reshape(bj * nv, n_aux)
                bo_j = bo_i if ib == jb else bov_iap[j0:j1].reshape(bj * nv, n_aux)

                w_ij_flat = gpu_matmul_nt_fp32(bt_i, bo_j)
                w_ij = mx.transpose(w_ij_flat.reshape(bi, nv, bj, nv), (0, 2, 1, 3))
                del w_ij_flat
                if ib == jb:
                    w_ji_aligned = mx.swapaxes(w_ij, 0, 1)
                else:
                    w_ji_flat = gpu_matmul_nt_fp32(bt_j, bo_i)
                    w_ji_aligned = mx.transpose(
                        w_ji_flat.reshape(bj, nv, bi, nv),
                        (2, 0, 1, 3),
                    )
                    del w_ji_flat

                diff_w = w_ij - w_ji_aligned
                u_ss = diff_w - mx.swapaxes(diff_w, 2, 3)
                del w_ij, w_ji_aligned, diff_w

                d_ij = (
                    eps_vv[None, None, :, :]
                    - e_o[i0:i1, None, None, None]
                    - e_o[None, j0:j1, None, None]
                    - omega_f32
                )
                y_ss = -u_ss * _safe_inv_denom_gpu(d_ij)
                del u_ss, d_ij

                x2_tile = mx.sum(y_ss * y_ss, axis=(2, 3))
                y_ij_2d = mx.swapaxes(y_ss, 1, 2).reshape(bi * nv, bj * nv)
                dv_i = gpu_matmul_fp32(y_ij_2d, bo_j).reshape(bi, nv, n_aux)
                del y_ij_2d
                if ib != jb:
                    y_ji_2d = mx.transpose(y_ss, (1, 2, 0, 3)).reshape(bj * nv, bi * nv)
                    dv_j = -gpu_matmul_fp32(y_ji_2d, bo_i).reshape(bj, nv, n_aux)
                    del y_ji_2d
                else:
                    dv_j = None
                del y_ss

                if v_blocks is not None:
                    v_blocks[ib] = v_blocks[ib] + dv_i
                    if dv_j is not None:
                        v_blocks[jb] = v_blocks[jb] + dv_j
                        mx.eval(x2_tile, v_blocks[ib], v_blocks[jb])
                    else:
                        mx.eval(x2_tile, v_blocks[ib])
                else:
                    assert v_host is not None
                    if dv_j is not None:
                        mx.eval(x2_tile, dv_i, dv_j)
                        v_host[j0:j1] += np.asarray(dv_j, dtype=np.float64)
                    else:
                        mx.eval(x2_tile, dv_i)
                    v_host[i0:i1] += np.asarray(dv_i, dtype=np.float64)

                weight = 1.0 if ib == jb else 2.0
                x2_ss += 0.25 * weight * float(np.sum(np.asarray(x2_tile, dtype=np.float64)))
                del x2_tile, dv_i, dv_j
                if ib != jb:
                    del bt_j, bo_j
            del bt_i, bo_i
        return x2_ss

    def apply_folded_doubles(
        self,
        xa: np.ndarray,
        xb: np.ndarray,
        omega: float,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Apply tiled folded open-shell doubles coupling on Metal GPU.

        Args:
            xa: Alpha singles amplitude matrix of shape ``(noa, nva)``.
            xb: Beta singles amplitude matrix of shape ``(nob, nvb)``.
            omega: Frequency parameter in Hartree.

        Returns:
            Tuple ``(sa_fold, sb_fold, x2_norm_sq)`` in float64.
        """

        omega_f32 = float(omega)
        x2_n2 = 0.0

        va_on_gpu = self.na1 > 0 and (4 * self.na1 * self.n_aux <= _V_RESIDENT_CAP_BYTES)
        vb_on_gpu = self.nb1 > 0 and (4 * self.nb1 * self.n_aux <= _V_RESIDENT_CAP_BYTES)
        ranges_a = _block_ranges(self.noa, self.bi_pair_a) if self.na1 > 0 else []
        ranges_b = _block_ranges(self.nob, self.bi_pair_b) if self.nb1 > 0 else []
        va_host = (
            np.zeros((self.noa, self.nva, self.n_aux), dtype=np.float64)
            if (self.na1 > 0 and not va_on_gpu)
            else None
        )
        vb_host = (
            np.zeros((self.nob, self.nvb, self.n_aux), dtype=np.float64)
            if (self.nb1 > 0 and not vb_on_gpu)
            else None
        )

        with bounded_qc_allocator(), mx.stream(mx.gpu):
            bta_iap: mx.array | None = None
            btb_iap: mx.array | None = None
            if self.na1 > 0:
                xa_gpu = mx.array(np.ascontiguousarray(xa, dtype=np.float32), dtype=mx.float32)
                bta_iap = _build_dressed_b_iap_gpu(
                    xa_gpu,
                    self.boo_a,
                    self.bvv_a,
                    self._boo_a_gpu,
                    self._bvv_a_gpu,
                    self._p_blk_oovv_a,
                )
                del xa_gpu
            if self.nb1 > 0:
                xb_gpu = mx.array(np.ascontiguousarray(xb, dtype=np.float32), dtype=mx.float32)
                btb_iap = _build_dressed_b_iap_gpu(
                    xb_gpu,
                    self.boo_b,
                    self.bvv_b,
                    self._boo_b_gpu,
                    self._bvv_b_gpu,
                    self._p_blk_oovv_b,
                )
                del xb_gpu

            va_blocks = (
                [mx.zeros((i1 - i0, self.nva, self.n_aux), dtype=mx.float32) for i0, i1 in ranges_a]
                if va_on_gpu
                else None
            )
            vb_blocks = (
                [mx.zeros((j1 - j0, self.nvb, self.n_aux), dtype=mx.float32) for j0, j1 in ranges_b]
                if vb_on_gpu
                else None
            )

            if self.na1 > 0:
                assert (
                    bta_iap is not None
                    and self._bov_a_iap_gpu is not None
                    and self._e_oa_gpu is not None
                    and self._eps_vv_a_gpu is not None
                )
                x2_n2 += self._accumulate_same_spin_folded(
                    bta_iap,
                    self._bov_a_iap_gpu,
                    self._e_oa_gpu,
                    self._eps_vv_a_gpu,
                    self.nva,
                    omega_f32,
                    va_blocks,
                    va_host,
                    ranges_a,
                )

            if self.nb1 > 0:
                assert (
                    btb_iap is not None
                    and self._bov_b_iap_gpu is not None
                    and self._e_ob_gpu is not None
                    and self._eps_vv_b_gpu is not None
                )
                x2_n2 += self._accumulate_same_spin_folded(
                    btb_iap,
                    self._bov_b_iap_gpu,
                    self._e_ob_gpu,
                    self._eps_vv_b_gpu,
                    self.nvb,
                    omega_f32,
                    vb_blocks,
                    vb_host,
                    ranges_b,
                )

            if self.na1 > 0 and self.nb1 > 0:
                assert (
                    bta_iap is not None
                    and btb_iap is not None
                    and self._bov_a_iap_gpu is not None
                    and self._bov_b_iap_gpu is not None
                    and self._e_oa_gpu is not None
                    and self._e_ob_gpu is not None
                    and self._eps_vv_ab_gpu is not None
                )
                # Use ranges aligned with va_blocks / vb_blocks when resident so
                # updates stay local to each block, capped by the ab tile size.
                ab_bi = min(self.bi_pair_a, self.bi_pair_ab)
                ab_bj = min(self.bi_pair_b, self.bj_pair_ab)
                va_ab_host = (
                    np.zeros((self.noa, self.nva, self.n_aux), dtype=np.float64)
                    if (va_blocks is not None and ab_bi != self.bi_pair_a)
                    else None
                )
                vb_ab_host = (
                    np.zeros((self.nob, self.nvb, self.n_aux), dtype=np.float64)
                    if (vb_blocks is not None and ab_bj != self.bi_pair_b)
                    else None
                )
                ab_ranges_a = (
                    ranges_a
                    if (va_blocks is not None and ab_bi == self.bi_pair_a)
                    else _block_ranges(self.noa, ab_bi)
                )
                ab_ranges_b = (
                    ranges_b
                    if (vb_blocks is not None and ab_bj == self.bi_pair_b)
                    else _block_ranges(self.nob, ab_bj)
                )

                for ib, (i0, i1) in enumerate(ab_ranges_a):
                    bi = i1 - i0
                    bta_i = bta_iap[i0:i1].reshape(bi * self.nva, self.n_aux)
                    boa_i = self._bov_a_iap_gpu[i0:i1].reshape(bi * self.nva, self.n_aux)
                    for jb, (j0, j1) in enumerate(ab_ranges_b):
                        bj = j1 - j0
                        btb_j = btb_iap[j0:j1].reshape(bj * self.nvb, self.n_aux)
                        bob_j = self._bov_b_iap_gpu[j0:j1].reshape(bj * self.nvb, self.n_aux)

                        w_ab1 = mx.transpose(
                            gpu_matmul_nt_fp32(bta_i, bob_j).reshape(bi, self.nva, bj, self.nvb),
                            (0, 2, 1, 3),
                        )
                        w_ab2 = mx.transpose(
                            gpu_matmul_nt_fp32(boa_i, btb_j).reshape(bi, self.nva, bj, self.nvb),
                            (0, 2, 1, 3),
                        )
                        u_ab = w_ab1 + w_ab2
                        del w_ab1, w_ab2
                        d_ab = (
                            self._eps_vv_ab_gpu[None, None, :, :]
                            - self._e_oa_gpu[i0:i1, None, None, None]
                            - self._e_ob_gpu[None, j0:j1, None, None]
                            - omega_f32
                        )
                        y_ab = -u_ab * _safe_inv_denom_gpu(d_ab)
                        del u_ab, d_ab

                        x2_tile = mx.sum(y_ab * y_ab, axis=(2, 3))
                        y_ia_jb = mx.swapaxes(y_ab, 1, 2).reshape(bi * self.nva, bj * self.nvb)
                        dva_i = gpu_matmul_fp32(y_ia_jb, bob_j).reshape(bi, self.nva, self.n_aux)
                        del y_ia_jb
                        y_jb_ia = mx.transpose(y_ab, (1, 3, 0, 2)).reshape(
                            bj * self.nvb, bi * self.nva
                        )
                        dvb_j = gpu_matmul_fp32(y_jb_ia, boa_i).reshape(bj, self.nvb, self.n_aux)
                        del y_jb_ia, y_ab

                        eval_items: list[mx.array] = [x2_tile]
                        if va_blocks is not None and va_ab_host is None:
                            va_blocks[ib] = va_blocks[ib] + dva_i
                            eval_items.append(va_blocks[ib])
                        else:
                            eval_items.append(dva_i)
                        if vb_blocks is not None and vb_ab_host is None:
                            vb_blocks[jb] = vb_blocks[jb] + dvb_j
                            eval_items.append(vb_blocks[jb])
                        else:
                            eval_items.append(dvb_j)
                        mx.eval(*eval_items)

                        if va_ab_host is not None:
                            va_ab_host[i0:i1] += np.asarray(dva_i, dtype=np.float64)
                        elif va_host is not None:
                            va_host[i0:i1] += np.asarray(dva_i, dtype=np.float64)
                        if vb_ab_host is not None:
                            vb_ab_host[j0:j1] += np.asarray(dvb_j, dtype=np.float64)
                        elif vb_host is not None:
                            vb_host[j0:j1] += np.asarray(dvb_j, dtype=np.float64)

                        x2_n2 += float(np.sum(np.asarray(x2_tile, dtype=np.float64)))
                        del btb_j, bob_j, x2_tile, dva_i, dvb_j
                    del bta_i, boa_i

                if va_blocks is not None and va_ab_host is not None:
                    for ib, (i0, i1) in enumerate(ranges_a):
                        va_blocks[ib] = va_blocks[ib] + mx.array(
                            np.ascontiguousarray(va_ab_host[i0:i1], dtype=np.float32)
                        )
                        mx.eval(va_blocks[ib])
                    del va_ab_host
                if vb_blocks is not None and vb_ab_host is not None:
                    for jb, (j0, j1) in enumerate(ranges_b):
                        vb_blocks[jb] = vb_blocks[jb] + mx.array(
                            np.ascontiguousarray(vb_ab_host[j0:j1], dtype=np.float32)
                        )
                        mx.eval(vb_blocks[jb])
                    del vb_ab_host

            del bta_iap, btb_iap

            if self.na1 > 0:
                va_gpu: mx.array | None = None
                if va_blocks is not None:
                    va_gpu = (
                        va_blocks[0] if len(va_blocks) == 1 else mx.concatenate(va_blocks, axis=0)
                    )
                    mx.eval(va_gpu)
                    va_blocks.clear()
                sa_fold = _contract_v_to_sigma_gpu(
                    va_gpu,
                    va_host,
                    self.boo_a,
                    self.bvv_a,
                    self._boo_a_gpu,
                    self._bvv_a_gpu,
                    self._p_blk_oovv_a,
                )
                del va_gpu
            else:
                sa_fold = np.empty((self.noa, self.nva), dtype=np.float64)

            if self.nb1 > 0:
                vb_gpu: mx.array | None = None
                if vb_blocks is not None:
                    vb_gpu = (
                        vb_blocks[0] if len(vb_blocks) == 1 else mx.concatenate(vb_blocks, axis=0)
                    )
                    mx.eval(vb_gpu)
                    vb_blocks.clear()
                sb_fold = _contract_v_to_sigma_gpu(
                    vb_gpu,
                    vb_host,
                    self.boo_b,
                    self.bvv_b,
                    self._boo_b_gpu,
                    self._bvv_b_gpu,
                    self._p_blk_oovv_b,
                )
                del vb_gpu
            else:
                sb_fold = np.empty((self.nob, self.nvb), dtype=np.float64)

        return sa_fold, sb_fold, x2_n2

    def _same_spin_isr1(
        self,
        x_gpu: mx.array,
        bt_iap: mx.array,
        bov_iap: mx.array,
        bov_2d: mx.array,
        e_o: mx.array,
        eps_vv: mx.array,
        no: int,
        nv: int,
        bi_slab: int,
        omega_f32: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n1 = no * nv
        n_aux = self.n_aux
        x_vec = x_gpu.reshape(n1, 1)
        bt_2d = bt_iap.reshape(n1, n_aux)
        ty_ov = np.zeros((no, nv), dtype=np.float64)
        d_oo = np.zeros((no, no), dtype=np.float64)
        d_vv = np.zeros((nv, nv), dtype=np.float64)

        for i0, i1 in _block_ranges(no, bi_slab):
            bi = i1 - i0
            bo_i = bov_iap[i0:i1].reshape(bi * nv, n_aux)
            bt_i = bt_iap[i0:i1].reshape(bi * nv, n_aux)

            g_flat = gpu_matmul_nt_fp32(bo_i, bov_2d)
            g_i = mx.transpose(g_flat.reshape(bi, nv, no, nv), (0, 2, 1, 3))
            del g_flat
            g_as = g_i - mx.swapaxes(g_i, 2, 3)
            del g_i
            d_mp2 = (
                eps_vv[None, None, :, :]
                - e_o[i0:i1, None, None, None]
                - e_o[None, :, None, None]
            )
            t_i = -g_as / d_mp2
            del g_as

            t_ia_jb = mx.swapaxes(t_i, 1, 2).reshape(bi * nv, n1)
            ty_s = gpu_matmul_fp32(t_ia_jb, x_vec).reshape(bi, nv)
            del t_ia_jb

            w_i = mx.transpose(
                gpu_matmul_nt_fp32(bt_i, bov_2d).reshape(bi, nv, no, nv),
                (0, 2, 1, 3),
            )
            w_ki = mx.transpose(
                gpu_matmul_nt_fp32(bt_2d, bo_i).reshape(no, nv, bi, nv),
                (2, 0, 1, 3),
            )
            diff_w = w_i - w_ki
            del w_i, w_ki
            u_ss = diff_w - mx.swapaxes(diff_w, 2, 3)
            del diff_w
            y_ss = -u_ss * _safe_inv_denom_gpu(d_mp2 - omega_f32)
            del u_ss, d_mp2

            y_no = mx.swapaxes(y_ss, 0, 1).reshape(no, bi * nv * nv)
            t_no = mx.swapaxes(t_i, 0, 1).reshape(no, bi * nv * nv)
            doo_s = gpu_matmul_nt_fp32(y_no, t_no)
            del y_no, t_no

            y_nv = mx.transpose(y_ss, (2, 0, 1, 3)).reshape(nv, bi * no * nv)
            t_nv = mx.transpose(t_i, (2, 0, 1, 3)).reshape(nv, bi * no * nv)
            dvv_s = gpu_matmul_nt_fp32(y_nv, t_nv)
            del y_nv, t_nv

            mx.eval(ty_s, doo_s, dvv_s)
            ty_ov[i0:i1] += np.asarray(ty_s, dtype=np.float64)
            d_oo -= 0.5 * np.asarray(doo_s, dtype=np.float64)
            d_vv += 0.5 * np.asarray(dvv_s, dtype=np.float64)
            del bo_i, bt_i, t_i, y_ss, ty_s, doo_s, dvv_s

        del x_vec, bt_2d
        return ty_ov, d_oo, d_vv

    def isr1_transition_dipole(
        self,
        xa_norm: np.ndarray,
        xb_norm: np.ndarray,
        omega: float,
        dipole_ao: np.ndarray,
        *,
        dipole_mo_alpha: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        dipole_mo_beta: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Compute first-order ISR transition dipole for an open-shell UADC(2) root.

        Args:
            xa_norm: Normalized alpha singles matrix ``(noa, nva)``.
            xb_norm: Normalized beta singles matrix ``(nob, nvb)``.
            omega: Root excitation energy in Hartree.
            dipole_ao: AO electric dipole integrals of shape ``(3, n_ao, n_ao)``.
            dipole_mo_alpha: Optional pre-transformed alpha ``(r_oo, r_ov, r_vv)``
                MO dipole blocks.
            dipole_mo_beta: Optional pre-transformed beta ``(r_oo, r_ov, r_vv)``
                MO dipole blocks.

        Returns:
            Transition dipole vector of shape ``(3,)`` in atomic units.
        """

        tdip = np.zeros(3, dtype=np.float64)
        ty_ov_a = np.zeros((self.noa, self.nva), dtype=np.float64)
        d_oo_a = np.zeros((self.noa, self.noa), dtype=np.float64)
        d_vv_a = np.zeros((self.nva, self.nva), dtype=np.float64)
        ty_ov_b = np.zeros((self.nob, self.nvb), dtype=np.float64)
        d_oo_b = np.zeros((self.nob, self.nob), dtype=np.float64)
        d_vv_b = np.zeros((self.nvb, self.nvb), dtype=np.float64)
        omega_f32 = float(omega)

        with bounded_qc_allocator(), mx.stream(mx.gpu):
            xa_gpu = (
                mx.array(np.ascontiguousarray(xa_norm, dtype=np.float32), dtype=mx.float32)
                if self.na1 > 0
                else None
            )
            xb_gpu = (
                mx.array(np.ascontiguousarray(xb_norm, dtype=np.float32), dtype=mx.float32)
                if self.nb1 > 0
                else None
            )
            bta_iap = (
                _build_dressed_b_iap_gpu(
                    xa_gpu,
                    self.boo_a,
                    self.bvv_a,
                    self._boo_a_gpu,
                    self._bvv_a_gpu,
                    self._p_blk_oovv_a,
                )
                if (self.na1 > 0 and xa_gpu is not None)
                else None
            )
            btb_iap = (
                _build_dressed_b_iap_gpu(
                    xb_gpu,
                    self.boo_b,
                    self.bvv_b,
                    self._boo_b_gpu,
                    self._bvv_b_gpu,
                    self._p_blk_oovv_b,
                )
                if (self.nb1 > 0 and xb_gpu is not None)
                else None
            )

            if self.na1 > 0:
                assert (
                    xa_gpu is not None
                    and bta_iap is not None
                    and self._bov_a_iap_gpu is not None
                    and self._bov_a_2d_gpu is not None
                    and self._e_oa_gpu is not None
                    and self._eps_vv_a_gpu is not None
                )
                ty_a, doo_a, dvv_a = self._same_spin_isr1(
                    xa_gpu,
                    bta_iap,
                    self._bov_a_iap_gpu,
                    self._bov_a_2d_gpu,
                    self._e_oa_gpu,
                    self._eps_vv_a_gpu,
                    self.noa,
                    self.nva,
                    self.bi_slab_a,
                    omega_f32,
                )
                ty_ov_a += ty_a
                d_oo_a += doo_a
                d_vv_a += dvv_a

            if self.nb1 > 0:
                assert (
                    xb_gpu is not None
                    and btb_iap is not None
                    and self._bov_b_iap_gpu is not None
                    and self._bov_b_2d_gpu is not None
                    and self._e_ob_gpu is not None
                    and self._eps_vv_b_gpu is not None
                )
                ty_b, doo_b, dvv_b = self._same_spin_isr1(
                    xb_gpu,
                    btb_iap,
                    self._bov_b_iap_gpu,
                    self._bov_b_2d_gpu,
                    self._e_ob_gpu,
                    self._eps_vv_b_gpu,
                    self.nob,
                    self.nvb,
                    self.bi_slab_b,
                    omega_f32,
                )
                ty_ov_b += ty_b
                d_oo_b += doo_b
                d_vv_b += dvv_b

            if self.na1 > 0 and self.nb1 > 0:
                assert (
                    xa_gpu is not None
                    and xb_gpu is not None
                    and bta_iap is not None
                    and btb_iap is not None
                    and self._bov_a_iap_gpu is not None
                    and self._bov_a_2d_gpu is not None
                    and self._bov_b_iap_gpu is not None
                    and self._bov_b_2d_gpu is not None
                    and self._e_oa_gpu is not None
                    and self._e_ob_gpu is not None
                    and self._eps_vv_ab_gpu is not None
                )
                xb_vec = xb_gpu.reshape(self.nb1, 1)
                btb_2d = btb_iap.reshape(self.nb1, self.n_aux)
                ab_ranges = _block_ranges(self.noa, self.bi_slab_ab)
                single_ab_slab = len(ab_ranges) == 1

                for i0, i1 in ab_ranges:
                    bi = i1 - i0
                    boa_i = self._bov_a_iap_gpu[i0:i1].reshape(bi * self.nva, self.n_aux)
                    bta_i = bta_iap[i0:i1].reshape(bi * self.nva, self.n_aux)

                    g_ab_i = mx.transpose(
                        gpu_matmul_nt_fp32(boa_i, self._bov_b_2d_gpu).reshape(
                            bi, self.nva, self.nob, self.nvb
                        ),
                        (0, 2, 1, 3),
                    )
                    d_ab_i = (
                        self._eps_vv_ab_gpu[None, None, :, :]
                        - self._e_oa_gpu[i0:i1, None, None, None]
                        - self._e_ob_gpu[None, :, None, None]
                    )
                    t_ab_i = -g_ab_i / d_ab_i
                    del g_ab_i

                    t_ia_jb = mx.swapaxes(t_ab_i, 1, 2).reshape(bi * self.nva, self.nb1)
                    tya_s = gpu_matmul_fp32(t_ia_jb, xb_vec).reshape(bi, self.nva)
                    xa_row = xa_gpu[i0:i1].reshape(1, bi * self.nva)
                    tyb_s = gpu_matmul_fp32(xa_row, t_ia_jb).reshape(self.nob, self.nvb)
                    del t_ia_jb, xa_row

                    w_ab1 = mx.transpose(
                        gpu_matmul_nt_fp32(bta_i, self._bov_b_2d_gpu).reshape(
                            bi, self.nva, self.nob, self.nvb
                        ),
                        (0, 2, 1, 3),
                    )
                    w_ab2 = mx.transpose(
                        gpu_matmul_nt_fp32(boa_i, btb_2d).reshape(
                            bi, self.nva, self.nob, self.nvb
                        ),
                        (0, 2, 1, 3),
                    )
                    y_ab_i = -(w_ab1 + w_ab2) * _safe_inv_denom_gpu(d_ab_i - omega_f32)
                    del w_ab1, w_ab2, d_ab_i

                    y_nb = mx.swapaxes(y_ab_i, 0, 1).reshape(self.nob, bi * self.nva * self.nvb)
                    t_nb = mx.swapaxes(t_ab_i, 0, 1).reshape(self.nob, bi * self.nva * self.nvb)
                    doob_s = gpu_matmul_nt_fp32(y_nb, t_nb)
                    del y_nb, t_nb

                    y_nva = mx.transpose(y_ab_i, (2, 0, 1, 3)).reshape(
                        self.nva, bi * self.nob * self.nvb
                    )
                    t_nva = mx.transpose(t_ab_i, (2, 0, 1, 3)).reshape(
                        self.nva, bi * self.nob * self.nvb
                    )
                    dvva_s = gpu_matmul_nt_fp32(y_nva, t_nva)
                    del y_nva, t_nva

                    y_nvb = mx.transpose(y_ab_i, (3, 0, 1, 2)).reshape(
                        self.nvb, bi * self.nob * self.nva
                    )
                    t_nvb = mx.transpose(t_ab_i, (3, 0, 1, 2)).reshape(
                        self.nvb, bi * self.nob * self.nva
                    )
                    dvvb_s = gpu_matmul_nt_fp32(y_nvb, t_nvb)
                    del y_nvb, t_nvb

                    if single_ab_slab:
                        y_na = y_ab_i.reshape(self.noa, self.nob * self.nva * self.nvb)
                        t_na = t_ab_i.reshape(self.noa, self.nob * self.nva * self.nvb)
                        dooa_s = gpu_matmul_nt_fp32(y_na, t_na)
                        del y_na, t_na
                        mx.eval(tya_s, tyb_s, dooa_s, doob_s, dvva_s, dvvb_s)
                        d_oo_a -= np.asarray(dooa_s, dtype=np.float64)
                        del dooa_s
                    else:
                        mx.eval(tya_s, tyb_s, doob_s, dvva_s, dvvb_s)

                    ty_ov_a[i0:i1] += np.asarray(tya_s, dtype=np.float64)
                    ty_ov_b += np.asarray(tyb_s, dtype=np.float64)
                    d_oo_b -= np.asarray(doob_s, dtype=np.float64)
                    d_vv_a += np.asarray(dvva_s, dtype=np.float64)
                    d_vv_b += np.asarray(dvvb_s, dtype=np.float64)
                    del boa_i, bta_i, t_ab_i, y_ab_i, tya_s, tyb_s, doob_s, dvva_s, dvvb_s

                del xb_vec, btb_2d

                if not single_ab_slab:
                    bta_2d = bta_iap.reshape(self.na1, self.n_aux)
                    for j0, j1 in _block_ranges(self.nob, self.bj_slab_ab):
                        bj = j1 - j0
                        bob_j = self._bov_b_iap_gpu[j0:j1].reshape(bj * self.nvb, self.n_aux)
                        btb_j = btb_iap[j0:j1].reshape(bj * self.nvb, self.n_aux)
                        g_ab_j = mx.transpose(
                            gpu_matmul_nt_fp32(self._bov_a_2d_gpu, bob_j).reshape(
                                self.noa, self.nva, bj, self.nvb
                            ),
                            (0, 2, 1, 3),
                        )
                        d_ab_j = (
                            self._eps_vv_ab_gpu[None, None, :, :]
                            - self._e_oa_gpu[:, None, None, None]
                            - self._e_ob_gpu[None, j0:j1, None, None]
                        )
                        t_ab_j = -g_ab_j / d_ab_j
                        del g_ab_j
                        w_ab1 = mx.transpose(
                            gpu_matmul_nt_fp32(bta_2d, bob_j).reshape(
                                self.noa, self.nva, bj, self.nvb
                            ),
                            (0, 2, 1, 3),
                        )
                        w_ab2 = mx.transpose(
                            gpu_matmul_nt_fp32(self._bov_a_2d_gpu, btb_j).reshape(
                                self.noa, self.nva, bj, self.nvb
                            ),
                            (0, 2, 1, 3),
                        )
                        y_ab_j = -(w_ab1 + w_ab2) * _safe_inv_denom_gpu(d_ab_j - omega_f32)
                        del w_ab1, w_ab2, d_ab_j
                        y_na = y_ab_j.reshape(self.noa, bj * self.nva * self.nvb)
                        t_na = t_ab_j.reshape(self.noa, bj * self.nva * self.nvb)
                        dooa_s = gpu_matmul_nt_fp32(y_na, t_na)
                        mx.eval(dooa_s)
                        d_oo_a -= np.asarray(dooa_s, dtype=np.float64)
                        del bob_j, btb_j, t_ab_j, y_ab_j, y_na, t_na, dooa_s
                    del bta_2d

            del xa_gpu, xb_gpu, bta_iap, btb_iap

        if self.na1 > 0:
            if dipole_mo_alpha is None:
                r_oo_a, r_ov_a, r_vv_a = _transform_dipole_ao_blocks(
                    dipole_ao, self.c_oa, self.c_va
                )
            else:
                r_oo_a, r_ov_a, r_vv_a = dipole_mo_alpha
            tdip += np.einsum("ia,xia->x", xa_norm + ty_ov_a, r_ov_a)
            tdip += np.einsum("ij,xij->x", d_oo_a, r_oo_a) + np.einsum("ab,xab->x", d_vv_a, r_vv_a)

        if self.nb1 > 0:
            if dipole_mo_beta is None:
                r_oo_b, r_ov_b, r_vv_b = _transform_dipole_ao_blocks(
                    dipole_ao, self.c_ob, self.c_vb
                )
            else:
                r_oo_b, r_ov_b, r_vv_b = dipole_mo_beta
            tdip += np.einsum("ia,xia->x", xb_norm + ty_ov_b, r_ov_b)
            tdip += np.einsum("ij,xij->x", d_oo_b, r_oo_b) + np.einsum("ab,xab->x", d_vv_b, r_vv_b)

        return tdip

    def close(self) -> None:
        """Release resident GPU buffers owned by this instance."""

        self._bov_a_iap_gpu = None
        self._bov_a_2d_gpu = None
        self._bov_b_iap_gpu = None
        self._bov_b_2d_gpu = None
        self._e_oa_gpu = None
        self._e_va_gpu = None
        self._eps_vv_a_gpu = None
        self._e_ob_gpu = None
        self._e_vb_gpu = None
        self._eps_vv_b_gpu = None
        self._eps_vv_ab_gpu = None
        self._boo_a_gpu = None
        self._bvv_a_gpu = None
        self._boo_b_gpu = None
        self._bvv_b_gpu = None

    def __enter__(self) -> OpenShellUADC2MetalOps:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
