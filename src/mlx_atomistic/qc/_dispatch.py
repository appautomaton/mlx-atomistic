"""Choose a concrete QC backend once, before any lossy input preparation."""

from __future__ import annotations

import os
from math import isqrt
from typing import TYPE_CHECKING, Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic._ozaki import metal
from mlx_atomistic._ozaki.policy import MAX_WORKSPACE, SLAB_K, Hardware
from mlx_atomistic._ozaki.tiles import TILE_K, Geometry, _padded
from mlx_atomistic._ozaki.workspace import input_usage, tile_usage
from mlx_atomistic.qc._backend import (
    _effective_qc_allocator_limits,
    ensure_metal_fp32_available,
    ensure_ozaki_available,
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
        free = min(limit, host.recommended_bytes) - mx.get_active_memory() - mx.get_cache_memory()
    except (RuntimeError, MemoryError):
        # Unsupported hardware or unavailable allocator telemetry. No kernel
        # has run yet. Numerical and execution failures must still propagate.
        return None
    return (host, free) if free > 0 else None


def _exchange_block(n_ao: int, n_occ: int, n_aux: int, *, budget: int | None, prefix: int) -> int:
    if not n_occ:
        return 1
    max_k = min(SLAB_K, _EXCHANGE_PANEL_BYTES // (8 * n_ao))
    upper = max(1, min(n_aux, max_k // n_occ))
    if budget is None:
        return upper

    lo, hi = 1, upper
    while lo <= hi:
        mid = (lo + hi) // 2
        k = mid * n_occ
        inputs = input_usage(n_ao, n_ao, k, False, shared=True)
        tile = tile_usage(n_ao, n_ao, k, (prefix,))
        if inputs.peak_bytes + tile.peak_bytes <= budget:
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
        budget = min(workspace, MAX_WORKSPACE, host.recommended_bytes // 10)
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
    free -= 8 * n_aux * n_ao**2
    if extra_factors is not None:
        free -= extra_factors.nbytes
    budget = min(workspace, MAX_WORKSPACE, host.recommended_bytes // 10, free)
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
    return "ozaki", sizes


def _safe_reduction(factors: np.ndarray, occupied: np.ndarray, virtual: np.ndarray) -> bool:
    """Screen extreme magnitudes and cancellation before double-float reduction."""
    scale = max(1.0, float(np.max(np.abs(occupied))), float(np.max(np.abs(virtual))))
    gap = float(virtual.min()) - float(occupied.max())
    # Keep at least 36 of about 48 significand bits after subtraction. The
    # reduction has an FP32 exponent range, unlike the reconstructed products.
    if scale > 2**24 or gap < scale * 2**-12:
        return False
    largest = max(abs(float(factors.min())), abs(float(factors.max())))
    return 2**-20 <= largest <= 2**8


def plan_auto_correlation(
    config: RIMP2Config | RIUMP2Config,
    n_aux: int,
    channels: tuple[tuple[np.ndarray | None, np.ndarray, np.ndarray], ...],
    *,
    resident_bytes: int = 0,
) -> tuple[Hardware | None, int | None]:
    """Admit all active spin channels and their tail blocks or keep full CPU inputs."""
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
    budget = min(MAX_WORKSPACE, config.ozaki_workspace_bytes, host.recommended_bytes // 10)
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
        if not all(_safe_reduction(b, o, v) for b, o, v in active):
            return cpu
        return host, block
    return cpu
