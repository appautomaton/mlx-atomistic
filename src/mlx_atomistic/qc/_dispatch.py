"""Choose a concrete QC backend once, before any lossy input preparation."""

from __future__ import annotations

import os
from math import isqrt
from typing import TYPE_CHECKING, Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic._ozaki import metal
from mlx_atomistic._ozaki.policy import SLAB_K, Hardware
from mlx_atomistic._ozaki.tiles import TILE_K, Geometry, _padded
from mlx_atomistic._ozaki.workspace import input_usage, tile_usage
from mlx_atomistic.qc._backend import (
    _effective_qc_allocator_limits,
    ensure_metal_fp32_available,
    ensure_ozaki_available,
    max_width_for_ozaki,
    ozaki_effective_budget,
    ozaki_gemm_fits,
    ozaki_operands_safe,
)
from mlx_atomistic.qc._mp2_metal import (
    _PACK_CAP_BYTES,
    _ozaki_padded_extent,
    _ozaki_single_tile_fits,
)

if TYPE_CHECKING:
    from mlx_atomistic.qc.integrals import RIIntegrals
    from mlx_atomistic.qc.mp2 import RIMP2Config
    from mlx_atomistic.qc.rhf import RHFConfig
    from mlx_atomistic.qc.uhf import UHFConfig
    from mlx_atomistic.qc.ump2 import RIUMP2Config

# Exchange pays for a fresh Gram panel on every iteration. MP2 reuses packed
# factors across occupied pairs and reduces the products on the device.
_MIN_EXCHANGE_ROWS = 1024
_MIN_CORRELATION_ROWS = 1536
_EXCHANGE_PANEL_BYTES = 128 << 20
_CORRELATION_TILE_BYTES = 128 << 20
_MAX_SAFE_PRODUCT_SCALE = 4096.0


def resident_factor_bytes(integrals: RIIntegrals | None, selected: np.ndarray) -> int:
    """Count each resident host factor once, including a separate MP2 basis."""
    if integrals is None:
        return selected.nbytes
    sizes = {}
    for a in (integrals.b_tensor, integrals.b_tensor_mp2, selected):
        if a is not None:
            sizes[a.ctypes.data] = max(sizes.get(a.ctypes.data, 0), a.nbytes)
    return sum(sizes.values())


def _auto_host(workspace: int) -> tuple[Hardware, int] | None:
    """Respect the current device, including an explicit CPU stream."""
    if os.environ.get("MLX_ATOMISTIC_DEVICE", "").strip().lower() == "cpu" or not workspace:
        return None
    try:
        host = metal.hardware()
        Geometry(1, 1, 1, 16).admit(host, workspace)
        limit, _ = _effective_qc_allocator_limits()
        limit = min(limit, host.recommended_bytes, mx.get_memory_limit())
        free = limit - mx.get_active_memory() - mx.get_cache_memory()
    except (RuntimeError, MemoryError):
        # Unsupported hardware or unavailable allocator telemetry. No kernel
        # has run yet. Numerical and execution failures must still propagate.
        return None
    return (host, free) if free > 0 else None


def _exchange_block(n_ao: int, n_occ: int, n_aux: int, *, budget: int | None, prefix: int) -> int:
    if not n_occ:
        return 1
    max_k = min(SLAB_K, _EXCHANGE_PANEL_BYTES // max(1, 8 * n_ao))
    upper = max(1, min(n_aux, max_k // n_occ))
    if budget is None:
        return upper

    lo, hi = 1, upper
    while lo <= hi:
        mid = (lo + hi) // 2
        k = mid * n_occ
        inputs = input_usage(n_ao, n_ao, k, False, shared=True)
        tile = tile_usage(n_ao, n_ao, k, (prefix,))
        if (
            ozaki_gemm_fits(n_ao, n_ao, k, budget=budget, prefix=prefix, shared=True)
            and inputs.peak_bytes + tile.peak_bytes <= budget
        ):
            lo = mid + 1
        else:
            hi = mid - 1
    return hi


def _half_transform_block(
    n_ao: int,
    n_occ: int,
    n_aux: int,
    *,
    budget: int | None,
    prefix: int,
    host_cap_bytes: int = _EXCHANGE_PANEL_BYTES,
) -> int:
    """Return the largest aux slab ``bp`` fitting ``(bp*n_ao, n_ao) @ (n_ao, n_occ)``."""

    if n_ao < 1 or n_aux < 1 or n_occ < 1:
        return 1
    upper = max(1, min(n_aux, host_cap_bytes // max(1, 8 * n_ao * n_ao)))
    if budget is None:
        return upper
    lo, hi = 1, upper
    while lo <= hi:
        mid = (lo + hi) // 2
        if ozaki_gemm_fits(mid * n_ao, n_occ, n_ao, budget=budget, prefix=prefix, shared=False):
            lo = mid + 1
        else:
            hi = mid - 1
    return hi


def _density_exchange_block(
    n_ao: int,
    n_aux: int,
    *,
    budget: int | None,
    prefix: int,
    host_cap_bytes: int = _EXCHANGE_PANEL_BYTES,
) -> int:
    """Return the largest aux slab ``bp`` fitting both density-exchange Ozaki GEMMs.

    Checks both ``(bp*n_ao, n_ao) @ (n_ao, n_ao)`` and
    ``(n_ao, bp*n_ao) @ (bp*n_ao, n_ao)`` against ``budget``.
    """

    if n_ao < 1 or n_aux < 1:
        return 1
    upper = max(1, min(n_aux, host_cap_bytes // max(1, 16 * n_ao * n_ao)))
    if budget is None:
        return upper
    lo, hi = 1, upper
    while lo <= hi:
        mid = (lo + hi) // 2
        m1 = mid * n_ao
        fits_first = ozaki_gemm_fits(m1, n_ao, n_ao, budget=budget, prefix=prefix, shared=False)
        fits_second = ozaki_gemm_fits(n_ao, n_ao, m1, budget=budget, prefix=prefix, shared=False)
        if fits_first and fits_second:
            lo = mid + 1
        else:
            hi = mid - 1
    return hi


def plan_exchange(
    config: RHFConfig | UHFConfig,
    n_ao: int,
    n_aux: int,
    occupied: tuple[int, ...],
    *,
    extra_factors: np.ndarray | None = None,
    resident_bytes: int | None = None,
    has_initial_density: bool = False,
) -> tuple[Literal["cpu", "ozaki", "mlx_fp32"], tuple[int, ...]]:
    """Choose spin-specific exchange blocks without changing a caller's config."""
    workspace = config.ozaki_workspace_bytes
    prefix = config.ozaki_target_prefix

    def blocks(budget: int | None) -> tuple[int, ...]:
        return tuple(
            _exchange_block(n_ao, n, n_aux, budget=budget, prefix=prefix) for n in occupied
        )

    if config.backend == "cpu":
        return "cpu", blocks(None)
    if config.backend == "mlx_fp32":
        ensure_metal_fp32_available()
        return "mlx_fp32", blocks(None)
    if config.backend == "ozaki":
        host = ensure_ozaki_available(workspace=workspace)
        budget = ozaki_effective_budget(workspace, host.recommended_bytes)
        return "ozaki", tuple(max(1, b) for b in blocks(budget))

    # Tight gradient and excited-state reference solves keep the CPU path.
    if (
        not any(occupied)
        or n_ao < max(_MIN_EXCHANGE_ROWS, config.ozaki_min_dim)
        or config.energy_tol < 1e-10
        or min(config.density_tol, config.grad_tol) < 1e-8
    ):
        return "cpu", blocks(None)
    candidate = _auto_host(workspace)
    if candidate is None:
        return "cpu", blocks(None)
    host, free = candidate
    # Host NumPy factors occupy unified memory outside MLX's allocator.
    if resident_bytes is None:
        resident_bytes = 8 * n_aux * n_ao**2
        if extra_factors is not None:
            resident_bytes += extra_factors.nbytes
    free -= resident_bytes
    budget = min(ozaki_effective_budget(workspace, host.recommended_bytes), free)
    if budget <= 0:
        return "cpu", blocks(None)
    sizes = blocks(budget)
    for n, size in zip(occupied, sizes, strict=True):
        if not n:
            continue
        k = n * size
        if (
            not size
            or k > SLAB_K
            or k < config.ozaki_min_dim
            or 2 * n_ao**2 * k < config.ozaki_min_ops
        ):
            return "cpu", blocks(None)
        if (
            _half_transform_block(n_ao, n, size, budget=budget, prefix=prefix) < 1
            and min(n_ao, n) >= config.ozaki_min_dim
            and 2 * n_ao * n_ao * n >= config.ozaki_min_ops
        ):
            return "cpu", blocks(None)
    if (
        has_initial_density
        and _density_exchange_block(n_ao, n_aux, budget=budget, prefix=prefix) < 1
    ):
        return "cpu", blocks(None)
    return "ozaki", sizes


def ozaki_correlation_channel_safe(
    factors: np.ndarray,
    occupied: np.ndarray,
    virtual: np.ndarray,
    *,
    target_prefix: Literal[16, 18] = 18,
    allow_zero: bool = False,
) -> bool:
    """Screen extreme magnitudes, product scale, and row dynamic range for Ozaki MP2."""

    if factors.size == 0 or occupied.size == 0 or virtual.size == 0:
        return True
    if not (np.all(np.isfinite(occupied)) and np.all(np.isfinite(virtual))):
        return False
    scale = max(1.0, float(np.max(np.abs(occupied))), float(np.max(np.abs(virtual))))
    gap = float(virtual.min()) - float(occupied.max())
    # Keep at least 36 of about 48 significand bits after subtraction. The
    # reduction has an FP32 exponent range, unlike the reconstructed products.
    if scale > 2**24 or gap < scale * 2**-12:
        return False
    largest = max(abs(float(factors.min())), abs(float(factors.max())))
    if not np.isfinite(largest):
        return False
    if largest == 0.0:
        return allow_zero
    if not (2**-20 <= largest <= 2**8):
        return False

    flat = factors.reshape(-1, factors.shape[-1])
    n_rows, n_aux = flat.shape
    row_chunk = max(1, (8 << 20) // max(1, 8 * n_aux))
    with np.errstate(over="ignore", invalid="ignore"):
        for r0 in range(0, n_rows, row_chunk):
            blk = np.asarray(flat[r0 : min(n_rows, r0 + row_chunk)], dtype=np.float64)
            norms_sq = np.einsum("ij,ij->i", blk, blk)
            chunk_max = float(np.max(norms_sq)) if norms_sq.size else 0.0
            if not np.isfinite(chunk_max) or chunk_max > _MAX_SAFE_PRODUCT_SCALE:
                return False

    try:
        max_width = max_width_for_ozaki(n_aux, target_prefix=target_prefix)
    except ValueError:
        return False
    return ozaki_operands_safe(flat, flat.T, max_width=max_width, shared=True)


def ozaki_opposite_spin_safe(
    b_a: np.ndarray,
    b_b: np.ndarray,
    *,
    target_prefix: Literal[16, 18] = 18,
) -> bool:
    """Screen cross-channel ``b_a @ b_b.T`` dynamic range before opposite-spin Ozaki MP2.

    Args:
        b_a: Alpha transformed three-center factors with trailing auxiliary axis.
        b_b: Beta transformed three-center factors with trailing auxiliary axis.
        target_prefix: CRT modulus prefix target, ``16`` or ``18``.

    Returns:
        ``True`` when row pre-rounding stays accurate for opposite-spin
        contractions across both spin channels.
    """

    if b_a.size == 0 or b_b.size == 0:
        return True
    flat_a = b_a.reshape(-1, b_a.shape[-1])
    flat_b = b_b.reshape(-1, b_b.shape[-1])
    n_aux = flat_a.shape[1]
    if flat_b.shape[1] != n_aux:
        return False
    try:
        max_width = max_width_for_ozaki(n_aux, target_prefix=target_prefix)
    except ValueError:
        return False
    return ozaki_operands_safe(flat_a, flat_b.T, max_width=max_width, shared=False)


def _safe_reduction(
    factors: np.ndarray,
    occupied: np.ndarray,
    virtual: np.ndarray,
    *,
    target_prefix: Literal[16, 18] = 18,
) -> bool:
    """Screen extreme magnitudes and cancellation before double-float reduction."""
    return ozaki_correlation_channel_safe(
        factors,
        occupied,
        virtual,
        target_prefix=target_prefix,
        allow_zero=False,
    )


def plan_auto_correlation(
    config: RIMP2Config | RIUMP2Config,
    n_aux: int,
    channels: tuple[tuple[np.ndarray | None, np.ndarray, np.ndarray], ...],
    *,
    resident_bytes: int = 0,
) -> tuple[Hardware | None, int | None]:
    """Admit all active spin channels and their tail blocks or keep full CPU inputs.

    Callers rely on a returned host as proof of safety. It means that every
    active channel passed `ozaki_correlation_channel_safe` with
    ``allow_zero=False`` and every pair of active channels passed
    `ozaki_opposite_spin_safe`, both for ``config.ozaki_target_prefix``. The
    proof covers the factors and energies as passed in, so it ends once a caller
    changes them.
    """
    active = [(b, o, v) for b, o, v in channels if b is not None and o.size and v.size]
    cpu = (None, config.block_size)
    if not active or not config.ozaki_min_dim <= n_aux <= SLAB_K:
        return cpu
    if min(o.size * v.size for _, o, v in active) < _MIN_CORRELATION_ROWS:
        return cpu
    candidate = _auto_host(config.ozaki_workspace_bytes)
    if candidate is None:
        return cpu
    host, free = candidate
    budget = ozaki_effective_budget(config.ozaki_workspace_bytes, host.recommended_bytes)
    prefix = config.ozaki_target_prefix
    # A square bounding the largest spin block covers AA, BB, and rectangular
    # AB products. Select one block size so execution uses this exact plan.
    max_occ = max(o.size for _, o, _ in active)
    max_virt = max(v.size for _, _, v in active)
    upper = min(max_occ, isqrt(_CORRELATION_TILE_BYTES // 8) // max_virt)
    candidates = range(upper, 0, -1)
    if config.block_size is not None:
        requested = min(max_occ, config.block_size)
        if requested > upper:
            return cpu
        candidates = range(requested, requested + 1)

    free -= resident_bytes + sum(b.nbytes for b, _, _ in active)
    depth = _padded(n_aux, TILE_K)
    cap = max(budget, min(_PACK_CAP_BYTES, host.recommended_bytes // 4))
    for block in candidates:
        smallest = min((o.size % block or block) * v.size for _, o, v in active)
        if smallest < config.ozaki_min_dim or 2 * smallest**2 * n_aux < config.ozaki_min_ops:
            continue
        side = block * max_virt
        padded = _ozaki_padded_extent(side, depth)
        stripe = max(
            ((o.size + block - 1) // block) * padded * depth * prefix for _, o, _ in active
        )
        tile_budget = min(budget, free - min(stripe, cap))
        if not _ozaki_single_tile_fits(side, side, n_aux, prefix, tile_budget):
            continue
        if not all(_safe_reduction(b, o, v, target_prefix=prefix) for b, o, v in active):
            return cpu
        for idx_a in range(len(active)):
            for idx_b in range(idx_a + 1, len(active)):
                if not ozaki_opposite_spin_safe(
                    active[idx_a][0], active[idx_b][0], target_prefix=prefix
                ):
                    return cpu
        return host, block
    return cpu
