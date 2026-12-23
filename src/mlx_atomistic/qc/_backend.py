"""Private BLAS and Ozaki-II Metal 4 GEMM dispatch for quantum chemistry."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic._ozaki import GemmInfo
from mlx_atomistic._ozaki import gemm as ozaki_gemm
from mlx_atomistic._ozaki import metal as _ozaki_metal
from mlx_atomistic._ozaki.packing import shared_transpose
from mlx_atomistic._ozaki.policy import HEADROOM, MAX_WORKSPACE, Hardware, blas_provider
from mlx_atomistic._ozaki.tiles import Geometry
from mlx_atomistic.core import _bounded_metal_limit_bytes, _metal_working_set_bytes

QCGemmBackend = Literal["cpu", "ozaki"]

_QC_MEMORY_LIMIT_BYTES = 40_000_000_000
_QC_MIN_MEMORY_LIMIT_BYTES = 2_000_000_000
_QC_MEMORY_WORKING_SET_FRACTION = 0.80
_QC_CACHE_LIMIT_BYTES = 2_000_000_000
_QC_MIN_CACHE_LIMIT_BYTES = 256_000_000
_QC_CACHE_WORKING_SET_FRACTION = 0.125


def _effective_qc_allocator_limits() -> tuple[int, int]:
    """Compute physical-RAM-aware Metal memory and cache limits for QC."""

    with mx.stream(mx.gpu):
        working_set = _metal_working_set_bytes()
    memory_limit = _bounded_metal_limit_bytes(
        cap_bytes=_QC_MEMORY_LIMIT_BYTES,
        fraction=_QC_MEMORY_WORKING_SET_FRACTION,
        floor_bytes=_QC_MIN_MEMORY_LIMIT_BYTES,
        working_set_bytes=working_set,
    )
    cache_limit = _bounded_metal_limit_bytes(
        cap_bytes=_QC_CACHE_LIMIT_BYTES,
        fraction=_QC_CACHE_WORKING_SET_FRACTION,
        floor_bytes=_QC_MIN_CACHE_LIMIT_BYTES,
        working_set_bytes=working_set,
    )
    return memory_limit, cache_limit


@contextmanager
def bounded_qc_allocator() -> Iterator[None]:
    """Bound Metal allocator memory and cache during QC GPU work and restore them."""

    if not mx.metal.is_available():
        yield
        return
    try:
        mx.get_active_memory()
    except RuntimeError:
        yield
        return
    memory_limit, cache_limit = _effective_qc_allocator_limits()
    previous_memory = mx.set_memory_limit(memory_limit)
    try:
        previous_cache = mx.set_cache_limit(cache_limit)
    except Exception:
        mx.set_memory_limit(previous_memory)
        raise
    try:
        yield
    finally:
        mx.set_cache_limit(previous_cache)
        mx.set_memory_limit(previous_memory)


def _require_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be a nonnegative integer, got {value!r}"
        raise ValueError(msg)
    out = int(value)
    if out < 0:
        msg = f"{name} must be nonnegative, got {out}"
        raise ValueError(msg)
    return out


def ensure_metal_fp32_available() -> int | None:
    """Validate that a Metal GPU device is available for FP32 RI-MP2."""

    if not mx.metal.is_available():
        msg = "RI-MP2 backend='mlx_fp32' requires Apple Silicon Metal GPU"
        raise RuntimeError(msg)
    with mx.stream(mx.gpu):
        return _metal_working_set_bytes()


def ensure_ozaki_available(*, workspace: int = MAX_WORKSPACE) -> Hardware:
    """Validate that an Apple10 Metal 4 device can run Ozaki-II GPU GEMMs."""

    workspace_val = _require_nonneg_int(workspace, "workspace")
    if not mx.metal.is_available():
        msg = "Ozaki-II GPU backend requires Apple Silicon Metal 4 (Apple10)"
        raise RuntimeError(msg)
    with mx.stream(mx.gpu):
        host = _ozaki_metal.hardware()
        Geometry(1, 1, 1, 16).admit(host, workspace_val)
        return host


def max_width_for_ozaki(k: int, *, target_prefix: Literal[16, 18] = 18) -> int:
    """Return the certified per-row bit width bound for a dot of length ``k``."""

    k_val = _require_nonneg_int(k, "k")
    if target_prefix not in (16, 18):
        msg = f"target_prefix must be 16 or 18, got {target_prefix!r}"
        raise ValueError(msg)
    max_width = (HEADROOM[target_prefix] - max(0, k_val - 1).bit_length()) // 2
    if max_width < 2:
        msg = f"dot length k={k_val} exceeds headroom for target_prefix={target_prefix}"
        raise ValueError(msg)
    return max_width


def round_rows_for_ozaki(matrix: np.ndarray, *, max_width: int) -> np.ndarray:
    """Round each row to a fixed binary grid so CRT bit width stays bounded.

    Each nonzero row with leading exponent ``e_max`` is rounded to multiples of
    ``2**(e_max - w)``. When ``max_width >= 53``, ``w = max_width - 1`` keeps
    every value in the dominant binade exact on the grid so carry-up cannot
    occur. When ``max_width < 53``, ``w = max_width - 2`` reserves one extra
    bit for carry-up rounding near binade boundaries.
    """

    max_width_val = _require_nonneg_int(max_width, "max_width")
    if max_width_val < 2 or max_width_val > HEADROOM[22]:
        msg = f"max_width must lie in [2, {HEADROOM[22]}], got {max_width_val}"
        raise ValueError(msg)

    arr = np.asarray(matrix)
    if np.iscomplexobj(arr):
        msg = "round_rows_for_ozaki expects a real-valued matrix"
        raise TypeError(msg)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        msg = "round_rows_for_ozaki expects a real numeric matrix"
        raise TypeError(msg)
    if arr.ndim != 2:
        msg = f"round_rows_for_ozaki expects a 2D matrix, got shape {arr.shape}"
        raise ValueError(msg)
    arr_f64 = np.asarray(arr, dtype=np.float64)
    if arr_f64.size == 0:
        return np.empty(arr_f64.shape, dtype=np.float64)
    if not np.all(np.isfinite(arr_f64)):
        msg = "round_rows_for_ozaki expects finite values"
        raise ValueError(msg)

    w = max_width_val - 1 if max_width_val >= 53 else max_width_val - 2
    row_max = np.max(np.abs(arr_f64), axis=1)
    nonzero = row_max > 0.0
    out = np.zeros(arr_f64.shape, dtype=np.float64)
    if np.any(nonzero):
        _, exp1 = np.frexp(row_max[nonzero])
        e_max = exp1 - 1
        shift = np.maximum(e_max - w, -1074)[:, None]
        src = arr_f64[nonzero]
        with np.errstate(over="ignore"):
            tmp = np.ldexp(src, -shift)
            np.rint(tmp, out=tmp)
            np.ldexp(tmp, shift, out=tmp)
            if w < 52 and not np.all(np.isfinite(tmp)):
                bad = ~np.isfinite(tmp)
                shift_full = np.broadcast_to(shift, src.shape)
                trunc_bad = np.ldexp(
                    np.trunc(np.ldexp(src[bad], -shift_full[bad])),
                    shift_full[bad],
                )
                tmp[bad] = trunc_bad
        out[nonzero] = tmp
    return out


def qc_gemm(
    a: np.ndarray,
    b: np.ndarray,
    *,
    op_a: str = "N",
    op_b: str = "N",
    backend: QCGemmBackend = "cpu",
    workspace: int = MAX_WORKSPACE,
    target_prefix: Literal[16, 18] = 18,
    min_dim: int = 256,
    min_ops: int = 2**31,
    allow_cpu_fallback_for_small: bool = True,
    pre_rounded: bool = False,
) -> tuple[np.ndarray, GemmInfo]:
    """Dispatch a real float64 GEMM to NumPy BLAS or Ozaki-II Metal 4."""

    if backend not in ("cpu", "ozaki"):
        msg = f"backend must be 'cpu' or 'ozaki', got {backend!r}"
        raise ValueError(msg)
    if op_a not in ("N", "T") or op_b not in ("N", "T"):
        msg = f"op_a and op_b must be 'N' or 'T', got op_a={op_a!r}, op_b={op_b!r}"
        raise ValueError(msg)
    if target_prefix not in (16, 18):
        msg = f"target_prefix must be 16 or 18, got {target_prefix!r}"
        raise ValueError(msg)
    workspace_val = _require_nonneg_int(workspace, "workspace")
    min_dim_val = _require_nonneg_int(min_dim, "min_dim")
    min_ops_val = _require_nonneg_int(min_ops, "min_ops")

    if np.iscomplexobj(a) or np.iscomplexobj(b):
        msg = "qc_gemm supports real-valued operands only"
        raise TypeError(msg)
    a_raw = np.asarray(a)
    b_raw = np.asarray(b)
    if (
        a_raw.dtype == np.bool_
        or b_raw.dtype == np.bool_
        or not np.issubdtype(a_raw.dtype, np.number)
        or not np.issubdtype(b_raw.dtype, np.number)
    ):
        msg = "qc_gemm expects real numeric operands"
        raise TypeError(msg)
    a_arr = np.asarray(a_raw, dtype=np.float64)
    b_arr = np.asarray(b_raw, dtype=np.float64)
    if a_arr.ndim != 2 or b_arr.ndim != 2:
        msg = f"qc_gemm expects 2D operands, got shapes {a_arr.shape} and {b_arr.shape}"
        raise ValueError(msg)

    left = a_arr if op_a == "N" else a_arr.T
    right = b_arr if op_b == "N" else b_arr.T
    if left.shape[1] != right.shape[0]:
        msg = f"incompatible shapes for qc_gemm: {left.shape} and {right.shape}"
        raise ValueError(msg)

    if backend == "ozaki":
        ensure_ozaki_available(workspace=workspace_val)

    m, k = left.shape
    n = right.shape[1]
    if m == 0 or n == 0 or k == 0:
        return np.zeros((m, n), dtype=np.float64), GemmInfo("empty", "zero dimension")

    if backend == "cpu":
        result = np.asarray(left @ right, dtype=np.float64)
        return result, GemmInfo("blas", "explicit CPU", blas=blas_provider())

    if allow_cpu_fallback_for_small and (min(m, n, k) < min_dim_val or 2 * m * n * k < min_ops_val):
        result = np.asarray(left @ right, dtype=np.float64)
        return result, GemmInfo("blas", "below ozaki crossover", blas=blas_provider())

    shared = shared_transpose(left, right)
    max_width = max_width_for_ozaki(k, target_prefix=target_prefix)
    if shared:
        lhs_arg = (
            np.ascontiguousarray(left, dtype=np.float64)
            if pre_rounded
            else round_rows_for_ozaki(left, max_width=max_width)
        )
        with mx.stream(mx.gpu):
            result, info = ozaki_gemm(
                lhs_arg,
                lhs_arg,
                op_a="N",
                op_b="T",
                backend="gpu",
                workspace=workspace_val,
                return_info=True,
            )
    else:
        lhs_arg = (
            np.ascontiguousarray(left, dtype=np.float64)
            if pre_rounded
            else round_rows_for_ozaki(left, max_width=max_width)
        )
        rhs_t_arg = (
            np.ascontiguousarray(right.T, dtype=np.float64)
            if pre_rounded
            else round_rows_for_ozaki(right.T, max_width=max_width)
        )
        with mx.stream(mx.gpu):
            result, info = ozaki_gemm(
                lhs_arg,
                rhs_t_arg,
                op_a="N",
                op_b="T",
                backend="gpu",
                workspace=workspace_val,
                return_info=True,
            )
    return np.asarray(result, dtype=np.float64), info
