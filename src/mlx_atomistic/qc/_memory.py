"""Forecast large molecular allocations at solve boundaries, never in an iteration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mlx_atomistic import _admission
from mlx_atomistic.qc._dispatch import _EXCHANGE_PANEL_BYTES, resident_factor_bytes
from mlx_atomistic.qc._mp2_metal import _fp32_padded_extent

if TYPE_CHECKING:
    from mlx_atomistic.qc.integrals import RIIntegrals
    from mlx_atomistic.qc.mol_grids import _GridAOPlan


def ri_build_bytes(n_ao: int, n_aux: int) -> int:
    """Allow for raw, projected and packed FP64 three-center factors and metric work."""
    return 8 * (3 * n_aux * n_ao**2 + 4 * n_aux**2)


def admit_integrals(n_ao: int, scf_aux: int, mp2_aux: int = 0) -> None:
    """Two auxiliary sets run in sequence. The first factor lives through the second."""
    peak = ri_build_bytes(n_ao, scf_aux)
    if mp2_aux:
        peak = max(peak, 8 * scf_aux * n_ao**2 + ri_build_bytes(n_ao, mp2_aux))
    _admission.admit(additional_bytes=int(peak + 3 * 8 * n_ao**2))
    _admission.cover_workspace(peak)


def _xc_workspace_bytes(
    n: int, points: int, *, channels: int, gga: bool, metal: bool
) -> int:
    """Estimate a live XC batch separately from the cache's FP64 AO payload."""

    # Symmetric densities, accumulators, results and a matrix product. The
    # two spins use the same panel workspace in sequence. In a GGA, weighted
    # AO values and one gradient product coexist in _chunk_vxc_cpu.
    matrices = (3 * channels + 1) * n**2
    panels = points * n * (2 if gga else 1)
    # Allow 64 vectors for both spins' densities, weights and XC outputs
    # across a batch boundary, plus masked functional work (LYP/PBE or LDA).
    pointwise = points * (64 + (96 if gga else 32))
    host = 8 * (matrices + panels + pointwise)
    if not metal or not points:
        return host

    # Previous, staged and current FP32 AO panels, transpose and GEMM work,
    # density uploads and padded results. Pointwise XC still runs on the host.
    pn = _fp32_padded_extent(n) if n >= 64 else n
    pg = _fp32_padded_extent(points) if min(n, points) >= 64 else points
    components = 4 if gga else 1
    return host + 4 * ((2 * channels + 3) * pn**2 + (3 * components + 6) * pn * pg + 24 * pg)


def admit_scf(
    integrals: RIIntegrals,
    *,
    channels: int,
    history: int,
    exchange_columns: int,
    lr_bytes: int = 0,
    response_bytes: int = 0,
    after_bytes: int = 0,
    fock_bytes: int = 0,
    grid_plan: _GridAOPlan | None = None,
    grid_fp32: bool = False,
) -> None:
    """Count shared inputs once and forecast dense orbital and DIIS storage.

    ``response_bytes`` is what an environment that relaxes with the density
    holds in addition. ``fock_bytes`` covers the joint Metal workspace of
    full- and long-range factors. A molecular grid adds retained and streamed AO arrays
    as well as the workspace used to form the XC potentials. ``after_bytes`` belongs to
    a stage that follows the iterations, such as a curvature search. It reuses the
    storage of the DIIS records, and its exchange panels are no larger than those
    of a Fock build.
    """
    # Overlap, its eigenvectors, orthogonalizer, core and total matrices. Each
    # spin channel holds the last two densities and Fock matrices, orbitals,
    # error, projections and products, and a Fock/error pair per DIIS record.
    # Traced peaks of RHF, UHF and ROHF set these counts.
    n = integrals.n_ao
    records = 8 * n**2 * channels * 2 * history
    scratch = int(8 * n**2 * (6 + channels * 11) + max(records, after_bytes))
    # The half transform and its contiguous transpose coexist. Spin and
    # long-range exchange run serially. A density guess uses all AO columns.
    row = 8 * n * exchange_columns
    n_aux = max(integrals.n_aux, lr_bytes // (8 * n**2))
    scratch += 2 * min(n_aux * row, max(row, _EXCHANGE_PANEL_BYTES))
    scratch += response_bytes + fock_bytes
    if grid_plan is not None:
        scratch += grid_plan.peak_bytes + grid_plan.device_bytes + _xc_workspace_bytes(
            n, min(grid_plan.chunk_size, grid_plan.grid.n_grid),
            channels=channels, gga=grid_plan.deriv == 1, metal=grid_fp32,
        )
    resident = resident_factor_bytes(integrals, integrals.b_tensor) + lr_bytes
    _admission.admit(int(resident) + scratch, additional_bytes=scratch)


def _fp32_fock_storage(
    n_aux: int, n_ao: int, *, slab_cap: int, resident_cap: int
) -> tuple[int, int, int]:
    """Return the slab width, retained bytes and peak bytes for one factor."""
    row = 4 * n_ao**2
    width = max(1, min(n_aux, slab_cap // (5 * row)))
    resident = n_aux * row <= resident_cap
    held = row * (n_aux if resident else width)
    # Converting a resident tensor overlaps its upload. A streamed slab
    # keeps host staging alive during the exchange products instead.
    staging = 0 if resident else held
    # The anchored Fock update can keep two half transforms, their
    # transposes and two packed operands. Bound MPP copies by full padded
    # shapes, including a tail that would require padding on its own.
    rows = width * n_ao
    padded = (
        4 * _fp32_padded_extent(rows) * _fp32_padded_extent(n_ao)
        if n_ao >= 64 else width * row
    )
    work = staging + 6 * padded + 8 * width + 64 * n_ao**2
    return width, held if resident else 0, int(held + max(held, work))


def admit_fp32_fock(
    n_aux: int, n_ao: int, *, slab_cap: int, resident_cap: int
) -> tuple[int, bool]:
    """Use the same slab width and residency decision for the forecast and the builder."""
    width, retained, peak = _fp32_fock_storage(
        n_aux, n_ao, slab_cap=slab_cap, resident_cap=resident_cap
    )
    _admission.admit(additional_bytes=peak)
    return width, bool(retained)


def plan_fp32_ks_fock(
    n_aux: int, n_lr: int, n_ao: int, *, slab_cap: int, resident_cap: int
) -> tuple[int, tuple[int, bool], tuple[int, bool] | None]:
    """Share one resident cap across full and long-range factors used in sequence."""
    width, full, full_peak = _fp32_fock_storage(
        n_aux, n_ao, slab_cap=slab_cap, resident_cap=resident_cap
    )
    if not n_lr:
        return full_peak, (width, bool(full)), None
    lr_width, lr, lr_peak = _fp32_fock_storage(
        n_lr, n_ao, slab_cap=slab_cap, resident_cap=resident_cap - full
    )
    # Both retained copies survive every iteration. Only one factor needs
    # staging, exchange panels and GEMM work at a time.
    peak = max(full_peak + lr, lr_peak + full)
    return peak, (width, bool(full)), (lr_width, bool(lr))


def admit_mo_blocks(
    channels: tuple[tuple[int, int], ...],
    *,
    exchange_aux: int,
    transition_aux: int,
    itemsize: int = 8,
    extra_bytes: int = 0,
) -> None:
    """Count held oo/vv and ov factors for precisely the requested spin channels.

    Exchange and transition blocks can use different combinations of the
    full and long-range factors. A missing channel contributes no blocks.
    """
    size = sum(
        exchange_aux * (occ**2 + virt**2) + transition_aux * occ * virt for occ, virt in channels
    )
    _admission.admit(additional_bytes=int(itemsize * size + extra_bytes), refresh=not size)


def admit_mp2(
    channels: tuple[tuple[int, int], ...],
    n_aux: int,
    block_size: int | None,
    *,
    max_tile_bytes: int,
) -> None:
    """Count transformed factors and a pair tile, without materializing the full pair space."""
    # Mixed-spin tiles are no larger than the larger same-spin rectangle.
    # An explicit block size overrides the normal automatic tile cap.
    width = max(min(occ, block_size or occ) * virt for occ, virt in channels)
    tile = 8 * width**2
    if block_size is None:
        single = 8 * max(virt for _, virt in channels) ** 2
        tile = min(tile, max(single, max_tile_bytes))
    admit_mo_blocks(channels, exchange_aux=0, transition_aux=n_aux, extra_bytes=tile)
