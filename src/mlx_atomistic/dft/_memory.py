"""Solve-boundary MLX allocator policy for periodic DFT."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from math import ceil, hypot, pi, prod, sqrt
from typing import TYPE_CHECKING

import mlx.core as mx

from mlx_atomistic.core import (
    _bounded_metal_limit_bytes,
    _metal_working_set_bytes,
    _stricter_limit,
)

if TYPE_CHECKING:
    from mlx_atomistic.dft.grids import RealSpaceGrid
    from mlx_atomistic.dft.pseudopotentials import PseudopotentialData

_DFT_MEMORY_LIMIT_BYTES = 40_000_000_000
_DFT_MIN_MEMORY_LIMIT_BYTES = 2_000_000_000
_DFT_MEMORY_WORKING_SET_FRACTION = 0.80
_DFT_CACHE_LIMIT_BYTES = 4_000_000_000
_DFT_MIN_CACHE_LIMIT_BYTES = 256_000_000
_DFT_CACHE_WORKING_SET_FRACTION = 0.125


def _effective_dft_allocator_limits() -> tuple[int, int]:
    """Compute physical-RAM-aware Metal memory and cache limits for DFT."""

    working_set = _metal_working_set_bytes()
    memory_limit = _bounded_metal_limit_bytes(
        cap_bytes=_DFT_MEMORY_LIMIT_BYTES,
        fraction=_DFT_MEMORY_WORKING_SET_FRACTION,
        floor_bytes=_DFT_MIN_MEMORY_LIMIT_BYTES,
        working_set_bytes=working_set,
    )
    cache_limit = _bounded_metal_limit_bytes(
        cap_bytes=_DFT_CACHE_LIMIT_BYTES,
        fraction=_DFT_CACHE_WORKING_SET_FRACTION,
        floor_bytes=_DFT_MIN_CACHE_LIMIT_BYTES,
        working_set_bytes=working_set,
    )
    return memory_limit, cache_limit


def _active_plane_wave_bound(grid: RealSpaceGrid, cutoff_hartree: float) -> int:
    """Bound compact basis size before allocating an FFT grid or lane layout."""
    # Project the cutoff sphere onto each direct-lattice axis. The number of
    # possible integers along an axis is independent of the k-point shift.
    radius = sqrt(2.0) * sqrt(cutoff_hartree + 1e-12)
    return prod(
        ceil(min(dim, radius * hypot(*row) / pi + 1))
        for dim, row in zip(grid.shape, grid.cell.matrix.tolist(), strict=True)
    )


def _compact_davidson_bytes(
    grid_size: int,
    active_counts: tuple[int, ...],
    *,
    n_bands: int,
    max_subspace_size: int,
    batch_cap: int,
    max_transient_bytes: int,
) -> int:
    """Estimate paired compact states, Ritz work and one physical Hpsi batch."""
    # Every caller has loaded the planner. Lighter users of this module have not.
    from mlx_atomistic.dft._periodic_davidson_planner import _finite_lane_capacity

    subspaces = tuple(min(max_subspace_size, active) for active in active_counts)
    complex64 = 8
    # V and H(V) persist per lane. Trial, Ritz and residual stacks add a few
    # band-sized copies, and the projected eigensolve uses complex128.
    states = sum(
        complex64 * active * (2 * width + 4 * n_bands) + 3 * 16 * width**2
        for active, width in zip(active_counts, subspaces, strict=True)
    )
    # Match the compact planner's grid buffers and padded coefficient work.
    # The scheduler pads a batch to its lane bucket and splits larger submissions,
    # so count one bounded batch at its padded width.
    lanes = _finite_lane_capacity(min(batch_cap, len(active_counts)), batch_cap)
    width = max(subspaces)
    active = min(grid_size, ceil(4 * max(active_counts) / 3))
    fft = lanes * (4 * width * grid_size + 6 * width * active + active) * complex64
    return states + min(max_transient_bytes, fft)


def _dense_hamiltonian_bytes(grid_size: int) -> int:
    """Estimate NumPy column construction and dense Hermitian eigensolve work."""
    return 4 * 16 * grid_size**2


def _compact_projector_bytes(
    pseudopotentials: tuple[PseudopotentialData, ...],
    active_counts: tuple[int, ...],
    cache_budget: int,
    *,
    cached_active_total: int | None = None,
) -> int:
    """Estimate live compact projectors and dense nonlocal couplings."""
    angular_count = sum(
        sum(
            channel.projector_count * (2 * channel.angular_momentum + 1)
            for channel in pseudo.gth_channels
        )
        + sum(2 * projector.angular_momentum + 1 for projector in pseudo.nonlocal_projectors)
        for pseudo in pseudopotentials
    )
    if not angular_count:
        return 0
    row_bytes = 8 * angular_count
    cached_active = sum(active_counts) if cached_active_total is None else cached_active_total
    return (
        min(cache_budget, row_bytes * cached_active)
        + row_bytes * max(active_counts)
        + 4 * angular_count**2 * len(active_counts)
    )


@contextmanager
def _bounded_dft_allocator() -> Iterator[None]:
    """Bound Metal allocations for one periodic DFT operation and restore caller policy."""

    if "gpu" not in str(mx.default_device()).lower():
        yield
        return
    try:
        mx.get_active_memory()
    except RuntimeError:
        yield
        return
    memory_limit, cache_limit = _effective_dft_allocator_limits()
    with (
        _stricter_limit(mx.set_memory_limit, memory_limit),
        _stricter_limit(mx.set_cache_limit, cache_limit),
    ):
        yield
