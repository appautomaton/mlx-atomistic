"""Private BLAS and Ozaki-II Metal 4 GEMM dispatch for quantum chemistry."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic._ozaki import GemmInfo
from mlx_atomistic._ozaki import gemm as ozaki_gemm
from mlx_atomistic._ozaki import metal as _ozaki_metal
from mlx_atomistic._ozaki.packing import gram_source
from mlx_atomistic._ozaki.policy import HEADROOM, MAX_WORKSPACE, Hardware, blas_provider
from mlx_atomistic._ozaki.tiles import TILE_M, TILE_N, Geometry
from mlx_atomistic._ozaki.workspace import input_usage, tile_usage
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
    # Reduce each row before taking magnitudes. Both extrema propagate NaNs
    # and together they catch either sign of infinity without a matrix mask.
    row_max = np.maximum(np.max(arr_f64, axis=1), -np.min(arr_f64, axis=1))
    if not np.all(np.isfinite(row_max)):
        msg = "round_rows_for_ozaki expects finite values"
        raise ValueError(msg)

    w = max_width_val - 1 if max_width_val >= 53 else max_width_val - 2
    _, exp1 = np.frexp(row_max)
    shift = np.maximum(exp1 - 1 - w, -1074)[:, None]
    # Round directly into the contiguous panel consumed by Metal. Boolean
    # row indexing would make another full operand when every row is nonzero.
    out = np.empty(arr_f64.shape, dtype=np.float64)
    with np.errstate(over="ignore"):
        np.ldexp(arr_f64, -shift, out=out)
        np.rint(out, out=out)
        np.ldexp(out, shift, out=out)
        if w < 52 and not np.all(np.isfinite(out)):
            bad = ~np.isfinite(out)
            powers = np.broadcast_to(shift, out.shape)[bad]
            out[bad] = np.ldexp(np.trunc(np.ldexp(arr_f64[bad], -powers)), powers)
    out[row_max == 0.0] = 0.0
    return out


def ozaki_effective_budget(
    workspace: int,
    recommended_bytes: int | None = None,
) -> int:
    """Return the effective Metal workspace cap for one Ozaki-II GEMM."""

    cap = min(int(workspace), MAX_WORKSPACE)
    if recommended_bytes is not None and recommended_bytes > 0:
        cap = min(cap, int(recommended_bytes) // 10)
    return max(0, cap)


def ozaki_gemm_fits(
    m: int,
    n: int,
    k: int,
    *,
    budget: int,
    prefix: int,
    shared: bool = False,
) -> bool:
    """Return True when ``(m, k) @ (k, n)`` fits inside the Ozaki-II workspace."""

    if min(m, n, k) < 1 or budget <= 0:
        return False
    try:
        geom = Geometry(1, 1, k, prefix)
        if geom.scratch_bytes > MAX_WORKSPACE:
            return False
        inputs = input_usage(m, n, k, False, shared=shared)
        if inputs.peak_bytes >= budget:
            return False
        minimum = tile_usage(1, 1, k, (prefix,))
    except (ValueError, OverflowError):
        return False
    return inputs.peak_bytes + minimum.peak_bytes <= budget


def ozaki_tile_dims(
    m: int,
    n: int,
    k: int,
    *,
    budget: int,
    prefix: int,
    max_m: int | None = None,
    max_n: int | None = None,
) -> tuple[int, int] | None:
    """Choose balanced ``(m_blk, n_blk)`` tile dimensions fitting Ozaki-II workspace.

    Returns ``None`` when even a ``(1, 1, k)`` tile exceeds ``budget``.
    """

    if min(m, n, k) < 1 or budget <= 0:
        return None
    m_lim = m if max_m is None else min(m, max(1, int(max_m)))
    n_lim = n if max_n is None else min(n, max(1, int(max_n)))
    if not ozaki_gemm_fits(1, 1, k, budget=budget, prefix=prefix, shared=False):
        return None
    if ozaki_gemm_fits(m_lim, n_lim, k, budget=budget, prefix=prefix, shared=False):
        return m_lim, n_lim

    r, c = m_lim, n_lim
    while not ozaki_gemm_fits(r, c, k, budget=budget, prefix=prefix, shared=False):
        if r >= c and r > 1:
            r = max(1, r // 2)
        elif c > 1:
            c = max(1, c // 2)
        else:
            return None

    # Expand rows then columns up to the limits within budget.
    lo, hi = r, m_lim
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ozaki_gemm_fits(mid, c, k, budget=budget, prefix=prefix, shared=False):
            lo = mid
        else:
            hi = mid - 1
    r = lo

    lo, hi = c, n_lim
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ozaki_gemm_fits(r, mid, k, budget=budget, prefix=prefix, shared=False):
            lo = mid
        else:
            hi = mid - 1
    c = lo

    def _balance(length: int, span: int, quantum: int) -> int:
        count = (length + span - 1) // span
        even = (length + count - 1) // count
        aligned = ((even + quantum - 1) // quantum) * quantum
        return min(length, aligned if aligned <= span else even)

    m_blk = _balance(m, r, TILE_M)
    n_blk = _balance(n, c, TILE_N)
    if ozaki_gemm_fits(m_blk, n_blk, k, budget=budget, prefix=prefix, shared=False):
        return m_blk, n_blk
    return r, c


def _chunked_col_max_abs(matrix: np.ndarray) -> np.ndarray:
    m, k = matrix.shape
    out = np.zeros(k, dtype=np.float64)
    if m == 0 or k == 0:
        return out
    row_chunk = max(1, (8 << 20) // max(1, 8 * k))
    for r0 in range(0, m, row_chunk):
        blk = matrix[r0 : min(m, r0 + row_chunk)]
        cmax = np.maximum(np.max(blk, axis=0), -np.min(blk, axis=0))
        np.maximum(out, cmax, out=out)
    return out


def _chunked_row_max_abs(matrix: np.ndarray) -> np.ndarray:
    k, n = matrix.shape
    out = np.zeros(k, dtype=np.float64)
    if k == 0 or n == 0:
        return out
    col_chunk = max(1, (8 << 20) // max(1, 8 * k))
    for c0 in range(0, n, col_chunk):
        blk = matrix[:, c0 : min(n, c0 + col_chunk)]
        rmax = np.maximum(np.max(blk, axis=1), -np.min(blk, axis=1))
        np.maximum(out, rmax, out=out)
    return out


def _ozaki_rows_safe_against(
    rows: np.ndarray,
    partner: np.ndarray,
    col_weights: np.ndarray,
    col_max_abs: np.ndarray,
    *,
    max_width: int,
    rel_tol: float = 1e-12,
    transpose_rows: bool = False,
) -> bool:
    """Verify row pre-rounding stays accurate under weighted, span, and probe bounds.

    Checks three complementary conditions before Ozaki-II pre-rounding:

    1. Weighted contraction bound comparing ``min(|A[r, :]|, 0.5 * grid[r]) @ w``
       against ``|A[r, :]| @ w`` where ``w[l] = max_j |B[l, j]|``.
    2. Raw unweighted intra-row dynamic span ``max_abs / min_nonzero_abs``
       against the certified ``max_width`` headroom ``tol * 2**(w + 1)`` (so
       every entry satisfies ``0.5 * grid <= tol * |x|`` on the fast path).
       Rows exceeding that span are rejected immediately if ``0.5 * grid``
       exceeds ``8 * col_max`` on any active column, or verified via a
       4-column deterministic Freivalds probe with exact Shewchuk summation
       (``math.fsum``) whenever cancellation is detected.
    """

    if transpose_rows:
        k, m = rows.shape
        ncols = partner.shape[0]
    else:
        m, k = rows.shape
        ncols = partner.shape[1]
    if m == 0 or k == 0 or ncols == 0:
        return True
    if not (np.all(np.isfinite(col_weights)) and np.all(np.isfinite(col_max_abs))):
        return False
    w_sum = float(np.sum(col_weights))
    if not np.isfinite(w_sum):
        return False
    if w_sum == 0.0:
        return True

    w = max_width - 1 if max_width >= 53 else max_width - 2
    tol = max(rel_tol, float(k) * math.ldexp(1.0, -(w - 2)))
    probe_tol = max(1e-10, tol)
    row_chunk = max(1, (8 << 20) // max(1, 8 * k))
    active_col_mask = col_weights > 0.0
    suspect_rows: list[int] = []

    with np.errstate(over="ignore", invalid="ignore"):
        for r0 in range(0, m, row_chunk):
            r1 = min(m, r0 + row_chunk)
            blk = np.abs(rows[:, r0:r1].T if transpose_rows else rows[r0:r1])
            rmax = np.max(blk, axis=1)
            if not np.all(np.isfinite(rmax)):
                return False
            _, exp1 = np.frexp(rmax)
            half_grid = np.where(
                rmax > 0.0,
                np.ldexp(0.5, np.maximum(exp1 - 1 - w, -1074)),
                0.0,
            )
            eff = blk @ col_weights
            if not np.all(np.isfinite(eff)):
                return False
            nz = eff > 0.0
            if np.any(nz):
                # Fast upper bound avoids allocating the clipped block on well-scaled rows.
                suspect = (half_grid[nz] * w_sum) > (tol * eff[nz])
                if np.any(suspect):
                    nz_idx = np.flatnonzero(nz)[suspect]
                    pert = np.minimum(blk[nz_idx], half_grid[nz_idx, None]) @ col_weights
                    if not np.all(np.isfinite(pert)) or bool(np.any(pert > tol * eff[nz_idx])):
                        return False

            # Check raw unweighted intra-row dynamic span against certified headroom.
            rmin_nz = np.where(blk > 0.0, blk, np.inf).min(axis=1)
            wide = (rmax > 0.0) & np.isfinite(rmin_nz) & (half_grid > tol * rmin_nz)
            if np.any(wide):
                wide_idx = np.flatnonzero(wide)
                if ncols > 1:
                    blk_w = blk[wide_idx]
                    act_w = (blk_w > 0.0) & active_col_mask[None, :]
                    col_collapsed = half_grid[wide_idx, None] > 8.0 * col_max_abs[None, :]
                    if bool(np.any(act_w & col_collapsed)):
                        return False
                suspect_rows.extend((r0 + wide_idx).tolist())

        if not suspect_rows:
            return True

        s_arr = np.asarray(suspect_rows, dtype=np.intp)
        if ncols == 1:
            b_vec = np.abs(partner[0, :] if transpose_rows else partner[:, 0])
            for s0 in range(0, s_arr.size, row_chunk):
                idx = s_arr[s0 : min(s_arr.size, s0 + row_chunk)]
                sub_abs = np.abs(rows[:, idx].T if transpose_rows else rows[idx])
                rmax_s = np.max(sub_abs, axis=1)
                _, exp1_s = np.frexp(rmax_s)
                hg_s = np.where(
                    rmax_s > 0.0,
                    np.ldexp(0.5, np.maximum(exp1_s - 1 - w, -1074)),
                    0.0,
                )
                ref_v = sub_abs @ b_vec
                pert_v = np.minimum(sub_abs, hg_s[:, None]) @ b_vec
                nz_v = ref_v > 0.0
                if np.any(nz_v) and bool(np.any(pert_v[nz_v] > tol * ref_v[nz_v])):
                    return False
            return True

        # Deterministic 4-column Freivalds probe catches cancelling outliers (such as
        # [1, 2**90, -2**90] against orthonormal columns) even when |A| @ w is inflated.
        j_idx = np.arange(ncols, dtype=np.float64)
        z_probe = np.column_stack(
            [
                np.cos(1.0 + 0.7 * j_idx),
                np.sin(2.0 + 1.3 * j_idx),
                np.cos(3.0 + 2.1 * j_idx),
                np.sin(4.0 + 2.9 * j_idx),
            ]
        )
        v_probe = np.zeros((k, 4), dtype=np.float64)
        b_chunk = max(1, (8 << 20) // max(1, 8 * k))
        for c0 in range(0, ncols, b_chunk):
            c1 = min(ncols, c0 + b_chunk)
            b_blk = partner[c0:c1, :].T if transpose_rows else partner[:, c0:c1]
            v_probe += b_blk @ z_probe[c0:c1]
        if not np.all(np.isfinite(v_probe)):
            return False
        abs_v = np.abs(v_probe)
        for s0 in range(0, s_arr.size, row_chunk):
            idx = s_arr[s0 : min(s_arr.size, s0 + row_chunk)]
            sub = np.ascontiguousarray(
                rows[:, idx].T if transpose_rows else rows[idx],
                dtype=np.float64,
            )
            sub_r = round_rows_for_ozaki(sub, max_width=max_width)
            delta = sub_r - sub
            y_delta = delta @ v_probe
            y_blas = sub @ v_probe
            row_bound = np.abs(sub) @ abs_v
            abs_yd = np.abs(y_delta)
            abs_yb = np.abs(y_blas)
            need_check = (abs_yd > 0.0) & (
                (abs_yd > probe_tol * abs_yb) | (abs_yb < 1e-4 * row_bound)
            )
            if not np.any(need_check):
                continue
            chk_r, chk_c = np.nonzero(need_check)
            for ii, col_p in zip(chk_r.tolist(), chk_c.tolist(), strict=True):
                yb = float(abs_yb[ii, col_p])
                rb = float(row_bound[ii, col_p])
                if yb < 1e-4 * rb:
                    ye = abs(math.fsum((sub[ii] * v_probe[:, col_p]).tolist()))
                    yd_ex = abs(math.fsum((delta[ii] * v_probe[:, col_p]).tolist()))
                else:
                    ye = yb
                    yd_ex = float(abs_yd[ii, col_p])
                if yd_ex > 0.0 and (ye == 0.0 or yd_ex > probe_tol * ye):
                    return False
    return True


def ozaki_operands_safe(
    left: np.ndarray,
    right: np.ndarray,
    *,
    max_width: int,
    shared: bool = False,
    rel_tol: float = 1e-12,
) -> bool:
    """Return True when Ozaki-II row pre-rounding stays accurate for ``left @ right``."""

    if left.size == 0 or right.size == 0:
        return True
    if shared:
        col_weights = _chunked_col_max_abs(left)
        return _ozaki_rows_safe_against(
            left,
            right,
            col_weights,
            col_weights,
            max_width=max_width,
            rel_tol=rel_tol,
            transpose_rows=False,
        )
    a_col_max = _chunked_col_max_abs(left)
    b_row_max = _chunked_row_max_abs(right)
    if not _ozaki_rows_safe_against(
        left,
        right,
        b_row_max,
        a_col_max,
        max_width=max_width,
        rel_tol=rel_tol,
        transpose_rows=False,
    ):
        return False
    return _ozaki_rows_safe_against(
        right,
        left,
        a_col_max,
        b_row_max,
        max_width=max_width,
        rel_tol=rel_tol,
        transpose_rows=True,
    )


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

    host: Hardware | None = None
    if backend == "ozaki":
        host = ensure_ozaki_available(workspace=workspace_val)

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

    gram = gram_source(left, right)
    try:
        max_width = max_width_for_ozaki(k, target_prefix=target_prefix)
    except ValueError:
        result = np.asarray(left @ right, dtype=np.float64)
        return result, GemmInfo("blas", "dot length exceeds ozaki headroom", blas=blas_provider())

    if not pre_rounded and not ozaki_operands_safe(
        left,
        right,
        max_width=max_width,
        shared=gram is not None,
    ):
        result = np.asarray(left @ right, dtype=np.float64)
        return result, GemmInfo(
            "blas",
            "dynamic range exceeds ozaki headroom",
            blas=blas_provider(),
        )

    assert host is not None
    eff_budget = ozaki_effective_budget(workspace_val, host.recommended_bytes)

    def prepare_rows(rows: np.ndarray) -> np.ndarray:
        if pre_rounded:
            return np.ascontiguousarray(rows, dtype=np.float64)
        # Only freeze the private result. Never change a caller's array flags.
        rounded = round_rows_for_ozaki(rows, max_width=max_width)
        rounded.flags.writeable = False
        return rounded

    if ozaki_gemm_fits(
        m,
        n,
        k,
        budget=eff_budget,
        prefix=target_prefix,
        shared=gram is not None,
    ):
        lhs_arg = prepare_rows(gram if gram is not None else left)
        rhs_t_arg = lhs_arg if gram is not None else prepare_rows(right.T)
        with mx.stream(mx.gpu):
            result, info = ozaki_gemm(
                lhs_arg,
                rhs_t_arg,
                op_b="T",
                backend="gpu",
                workspace=workspace_val,
                return_info=True,
            )
        return np.asarray(result, dtype=np.float64), info

    tiled = ozaki_tile_dims(m, n, k, budget=eff_budget, prefix=target_prefix)
    if tiled is None:
        result = np.asarray(left @ right, dtype=np.float64)
        return result, GemmInfo("blas", "exceeds ozaki workspace", blas=blas_provider())

    m_blk, n_blk = tiled
    if allow_cpu_fallback_for_small and (
        min(m_blk, n_blk, k) < min_dim_val or 2 * m_blk * n_blk * k < min_ops_val
    ):
        result = np.asarray(left @ right, dtype=np.float64)
        return result, GemmInfo(
            "blas",
            "tiled block below ozaki crossover",
            blas=blas_provider(),
        )

    out = np.empty((m, n), dtype=np.float64, order="C")
    total_tiles = 0
    max_peak = 0
    total_copy = 0
    slabs_seen = 0
    prefixes_seen: tuple[int, ...] = ()
    with mx.stream(mx.gpu):
        for r0 in range(0, m, m_blk):
            r1 = min(m, r0 + m_blk)
            lhs_tile = prepare_rows(left[r0:r1])
            for c0 in range(0, n, n_blk):
                c1 = min(n, c0 + n_blk)
                if gram is not None and r0 == c0 and r1 == c1:
                    rhs_tile_t = lhs_tile
                else:
                    rhs_tile_t = prepare_rows(right[:, c0:c1].T)
                tile_res, tile_info = ozaki_gemm(
                    lhs_tile,
                    rhs_tile_t,
                    op_b="T",
                    backend="gpu",
                    workspace=workspace_val,
                    return_info=True,
                )
                out[r0:r1, c0:c1] = tile_res
                total_tiles += max(1, int(tile_info.tiles))
                max_peak = max(max_peak, int(tile_info.peak_bytes))
                total_copy += int(tile_info.copy_bytes)
                slabs_seen = max(slabs_seen, int(tile_info.slabs))
                if tile_info.prefixes:
                    prefixes_seen = tile_info.prefixes
                del tile_res, rhs_tile_t
            del lhs_tile

    combined = GemmInfo(
        "gpu",
        "tiled Ozaki-II Metal 4",
        prefixes=prefixes_seen,
        slabs=slabs_seen,
        tiles=total_tiles,
        peak_bytes=max_peak,
        copy_bytes=total_copy,
    )
    return out, combined
