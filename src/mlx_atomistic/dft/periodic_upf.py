"""Periodic local and nonlocal operators for numerical UPF data."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import ceil, pi, sqrt

import mlx.core as mx
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import erf, spherical_jn

from mlx_atomistic import _admission
from mlx_atomistic.dft._compact import _CompactBatch, _CompactBatchPlan, _CompactLaneState
from mlx_atomistic.dft._periodic_pseudopotential import (
    _periodic_positions,
    _periodic_pseudopotentials,
    _periodic_structure_factor,
)
from mlx_atomistic.dft._pseudopotential_identity import _pseudopotential_fingerprint
from mlx_atomistic.dft.gga import (
    PBEExchangeCorrelation,
    ProductionPBEExchangeCorrelation,
)
from mlx_atomistic.dft.periodic_gth import (
    _LOCAL_FORCE_ION_CHUNK_SIZE,
    PeriodicGTHNonlocalOperator,
    _nonlocal_forces_from_flattened_projectors,
    _ProjectorCache,
    _real_spherical_harmonics,
)
from mlx_atomistic.dft.plane_wave import PlaneWaveBasis
from mlx_atomistic.dft.pseudopotentials import (
    NonlocalProjectorData,
    PseudopotentialData,
    PseudopotentialFormat,
    RadialGrid,
)
from mlx_atomistic.dft.spin_gga import ProductionSpinPBEExchangeCorrelation
from mlx_atomistic.dft.xc import LDAExchangeCorrelation

_RADIAL_TRANSFORM_CHUNK_SIZE = 1024
_UPF_SPLINE_DQ = 1.0 / 128.0
_UPF_SPLINE_INV_DQ = 128.0
_UPF_SPLINE_CACHE_LIMIT = 64


def _spline_q_max_bucket(q_max: float) -> float:
    """Round a requested maximum wavevector magnitude up to a cached bucket."""

    if not np.isfinite(q_max) or q_max < 0.0:
        raise ValueError("UPF spline q_max must be finite and non-negative")
    return max(8.0, float(ceil((float(q_max) + 1.0) / 4.0) * 4.0))


def _upf_local_short_range_radial_transform(
    pseudopotential: PseudopotentialData,
    q: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return unit-volume short-range local transform and exact G=0 value."""

    grid = pseudopotential.local_grid
    if grid is None:
        raise ValueError("UPF local transform requires a radial local potential")
    q_values = np.asarray(q, dtype=np.float64)
    if q_values.ndim != 1 or not np.isfinite(q_values).all() or np.any(q_values < 0.0):
        raise ValueError("UPF local transform magnitudes must be finite and non-negative")
    radius = grid.radii
    local = grid.values
    charge = float(pseudopotential.valence_charge)
    compensated = radius * local + charge * erf(radius)
    zero_limit = float(4.0 * pi * _simpson_radial(radius * (radius * local + charge), grid))
    short_range = np.empty_like(q_values)
    zero = q_values <= 1.0e-14
    if np.any(zero):
        short_range[zero] = 4.0 * pi * _simpson_radial(radius * compensated, grid)
    positive_indices = np.flatnonzero(~zero)
    for start in range(0, positive_indices.size, _RADIAL_TRANSFORM_CHUNK_SIZE):
        indices = positive_indices[start : start + _RADIAL_TRANSFORM_CHUNK_SIZE]
        selected = q_values[indices]
        qr = selected[:, None] * radius[None, :]
        short_range[indices] = 4.0 * pi * _simpson_radial(
            compensated[None, :] * np.sin(qr) / selected[:, None],
            grid,
        )
    return short_range, zero_limit


@dataclass(frozen=True)
class _UPFRadialSplineTable:
    """Uniform 1D cubic spline tables for one UPF pseudopotential species."""

    fingerprint: str
    q_max: float
    dq: float
    inv_dq: float
    n_intervals: int
    valence_charge: float
    local_zero: float | None = None
    local_c0_np: np.ndarray | None = None
    local_c1_np: np.ndarray | None = None
    local_c2_np: np.ndarray | None = None
    local_c3_np: np.ndarray | None = None
    local_c0_mx: mx.array | None = None
    local_c1_mx: mx.array | None = None
    local_c2_mx: mx.array | None = None
    local_c3_mx: mx.array | None = None
    proj_c0_np: np.ndarray | None = None
    proj_c1_np: np.ndarray | None = None
    proj_c2_np: np.ndarray | None = None
    proj_c3_np: np.ndarray | None = None
    proj_c0_mx: mx.array | None = None
    proj_c1_mx: mx.array | None = None
    proj_c2_mx: mx.array | None = None
    proj_c3_mx: mx.array | None = None
    core_c0_mx: mx.array | None = None
    core_c1_mx: mx.array | None = None
    core_c2_mx: mx.array | None = None
    core_c3_mx: mx.array | None = None

    @property
    def has_local(self) -> bool:
        """Whether local-potential short-range spline coefficients are populated."""

        return self.local_c0_np is not None

    @property
    def has_nonlocal(self) -> bool:
        """Whether nonlocal projector spline coefficients are populated."""

        return self.proj_c0_np is not None

    @property
    def has_core(self) -> bool:
        """Whether nonlinear core-charge spline coefficients are populated."""

        return self.core_c0_mx is not None

    def evaluate_local_np(self, q: np.ndarray, *, volume: float) -> np.ndarray:
        """Evaluate local reciprocal coefficients in float64 using Horner's rule."""

        if (
            self.local_zero is None
            or self.local_c0_np is None
            or self.local_c1_np is None
            or self.local_c2_np is None
            or self.local_c3_np is None
        ):
            raise RuntimeError("UPF local spline table is not initialized")
        q_values = np.asarray(q, dtype=np.float64)
        if q_values.size and float(np.max(q_values)) > self.q_max + 1.0e-12:
            raise ValueError("requested q exceeds UPF local spline domain")
        idx = np.clip(
            np.floor(q_values * self.inv_dq).astype(np.int64),
            0,
            self.n_intervals - 1,
        )
        t = q_values - idx * self.dq
        sr = self.local_c0_np[idx] + t * (
            self.local_c1_np[idx]
            + t * (self.local_c2_np[idx] + t * self.local_c3_np[idx])
        )
        zero = q_values <= 1.0e-14
        safe_q = np.where(zero, 1.0, q_values)
        coulomb = (
            4.0 * pi * self.valence_charge * np.exp(-0.25 * safe_q * safe_q) / (safe_q * safe_q)
        )
        return np.where(zero, self.local_zero / volume, (sr - coulomb) / volume)

    def evaluate_local_mx(self, g2: mx.array, volume: mx.array) -> mx.array:
        """Evaluate differentiable MLX local reciprocal coefficients from |G|^2."""

        if (
            self.local_zero is None
            or self.local_c0_mx is None
            or self.local_c1_mx is None
            or self.local_c2_mx is None
            or self.local_c3_mx is None
        ):
            raise RuntimeError("UPF local spline table is not initialized")
        nonzero = g2 > 1.0e-14
        safe_g2 = mx.where(nonzero, g2, mx.ones_like(g2))
        safe_q = mx.sqrt(safe_g2)
        q = mx.where(nonzero, safe_q, mx.zeros_like(safe_q))
        idx = mx.stop_gradient(
            mx.clip(
                mx.floor(q * self.inv_dq).astype(mx.int32),
                0,
                self.n_intervals - 1,
            )
        )
        t = q - idx.astype(mx.float32) * self.dq
        sr = mx.take(self.local_c0_mx, idx) + t * (
            mx.take(self.local_c1_mx, idx)
            + t * (mx.take(self.local_c2_mx, idx) + t * mx.take(self.local_c3_mx, idx))
        )
        coulomb = (
            (4.0 * pi * self.valence_charge)
            * mx.exp(-0.25 * safe_g2)
            / safe_g2
        )
        nonzero_values = (sr - coulomb) / volume
        zero_values = self.local_zero / volume
        return mx.where(nonzero, nonzero_values, zero_values)

    def evaluate_projectors_np(
        self,
        q: np.ndarray,
        *,
        volume: float,
    ) -> tuple[np.ndarray, ...]:
        """Evaluate all radial projectors in float64 using Horner's rule."""

        if (
            self.proj_c0_np is None
            or self.proj_c1_np is None
            or self.proj_c2_np is None
            or self.proj_c3_np is None
        ):
            raise RuntimeError("UPF nonlocal spline table is not initialized")
        q_values = np.asarray(q, dtype=np.float64)
        if q_values.size and float(np.max(q_values)) > self.q_max + 1.0e-12:
            raise ValueError("requested q exceeds UPF nonlocal spline domain")
        idx = np.clip(
            np.floor(q_values * self.inv_dq).astype(np.int64),
            0,
            self.n_intervals - 1,
        )
        t = q_values - idx * self.dq
        inv_sqrt_vol = 1.0 / sqrt(volume)
        evaluated = (
            self.proj_c0_np[:, idx]
            + t[None, ...]
            * (
                self.proj_c1_np[:, idx]
                + t[None, ...]
                * (self.proj_c2_np[:, idx] + t[None, ...] * self.proj_c3_np[:, idx])
            )
        ) * inv_sqrt_vol
        return tuple(evaluated[row] for row in range(evaluated.shape[0]))

    def evaluate_projectors_mx(self, q: mx.array, volume: mx.array) -> mx.array:
        """Evaluate differentiable MLX radial projectors for arbitrary |k+G|."""

        if (
            self.proj_c0_mx is None
            or self.proj_c1_mx is None
            or self.proj_c2_mx is None
            or self.proj_c3_mx is None
        ):
            raise RuntimeError("UPF nonlocal spline table is not initialized")
        idx = mx.stop_gradient(
            mx.clip(
                mx.floor(q * self.inv_dq).astype(mx.int32),
                0,
                self.n_intervals - 1,
            )
        )
        t = q - idx.astype(mx.float32) * self.dq
        c0 = mx.take(self.proj_c0_mx, idx, axis=1)
        c1 = mx.take(self.proj_c1_mx, idx, axis=1)
        c2 = mx.take(self.proj_c2_mx, idx, axis=1)
        c3 = mx.take(self.proj_c3_mx, idx, axis=1)
        values = c0 + t[None, ...] * (
            c1 + t[None, ...] * (c2 + t[None, ...] * c3)
        )
        return values / mx.sqrt(volume)

    def evaluate_core_mx(self, g2: mx.array, volume: mx.array) -> mx.array:
        """Evaluate differentiable MLX core-density coefficients from |G|^2."""

        if (
            self.core_c0_mx is None
            or self.core_c1_mx is None
            or self.core_c2_mx is None
            or self.core_c3_mx is None
        ):
            raise RuntimeError("UPF core spline table is not initialized")
        nonzero = g2 > 1.0e-14
        safe_g2 = mx.where(nonzero, g2, mx.ones_like(g2))
        safe_q = mx.sqrt(safe_g2)
        q = mx.where(nonzero, safe_q, mx.zeros_like(safe_q))
        idx = mx.stop_gradient(
            mx.clip(
                mx.floor(q * self.inv_dq).astype(mx.int32),
                0,
                self.n_intervals - 1,
            )
        )
        t = q - idx.astype(mx.float32) * self.dq
        values = mx.take(self.core_c0_mx, idx) + t * (
            mx.take(self.core_c1_mx, idx)
            + t * (mx.take(self.core_c2_mx, idx) + t * mx.take(self.core_c3_mx, idx))
        )
        return values / volume


_UPF_SPLINE_CACHE: OrderedDict[str, _UPFRadialSplineTable] = OrderedDict()


def _upf_max_q_bound(cell_matrix: np.ndarray, grid_shape: tuple[int, int, int]) -> float:
    """Return an O(1) upper bound on full-grid |G| from the 3x3 cell matrix."""

    reciprocal_rows = 2.0 * pi * np.linalg.inv(np.asarray(cell_matrix, dtype=np.float64)).T
    half_shape = np.asarray(grid_shape, dtype=np.float64) * 0.5
    return float(np.sum(half_shape * np.linalg.norm(reciprocal_rows, axis=1)))


def _upf_spline_workspace_bytes(
    pseudopotentials: Sequence[PseudopotentialData],
    *,
    cell_matrix: np.ndarray,
    grid_shape: tuple[int, int, int],
    q_scale: float = 1.0,
    q_margin: float = 0.0,
    need_nonlocal: bool = True,
    need_core: bool = False,
) -> tuple[int, int]:
    """Return ``(persistent_table_bytes, peak_transform_scratch_bytes)`` for UPF splines.

    Counts unique UPF species only (never per-ion or per-perturbation) and includes
    ``local_grid``, every ``nonlocal_projectors`` ``radial_grid``, and ``core_charge_grid``
    in the cold radial transform slab bound.
    """

    unique_species: dict[str, PseudopotentialData] = {}
    for pseudo in pseudopotentials:
        if pseudo.format == PseudopotentialFormat.UPF:
            unique_species.setdefault(_pseudopotential_fingerprint(pseudo), pseudo)
    if not unique_species:
        return 0, 0
    q_max_estimate = _upf_max_q_bound(cell_matrix, grid_shape) * float(q_scale) + float(q_margin)
    bucket_q_max = _spline_q_max_bucket(q_max_estimate)
    n_intervals = int(round(bucket_q_max * _UPF_SPLINE_INV_DQ))
    # Persistent cubic spline arrays per species: 4 float64 + 4 float32 (= 48 B/interval)
    # for local and each projector, plus 4 float32 (= 16 B/interval) for core when requested.
    persistent_bytes = 0
    max_radial = 0
    max_group_projectors = 1
    for pseudo in unique_species.values():
        persistent_bytes += 48 * n_intervals
        if pseudo.local_grid is not None:
            max_radial = max(max_radial, int(pseudo.local_grid.size))
        if need_nonlocal:
            persistent_bytes += len(pseudo.nonlocal_projectors) * 48 * n_intervals
            by_l: dict[int, int] = {}
            for proj in pseudo.nonlocal_projectors:
                by_l[int(proj.angular_momentum)] = by_l.get(int(proj.angular_momentum), 0) + 1
                if proj.radial_grid is not None:
                    max_radial = max(max_radial, int(proj.radial_grid.size))
            if by_l:
                max_group_projectors = max(max_group_projectors, max(by_l.values()))
        if need_core and pseudo.core_charge_grid is not None:
            persistent_bytes += 16 * n_intervals
            max_radial = max(max_radial, int(pseudo.core_charge_grid.size))
    # Cold transform slab is bounded by _RADIAL_TRANSFORM_CHUNK_SIZE (1024) q-nodes
    # times the largest radial grid across local, projector, and core tables.
    # Local/core chunks allocate ~64 B/(q*r), and grouped projector chunks allocate
    # (3 + max_group_projectors) * 8 B/(q*r) for qr, bessel, integrand, and products.
    bytes_per_qr = max(64, (3 + max_group_projectors) * 8)
    transform_scratch_bytes = (
        bytes_per_qr * min(n_intervals + 1, _RADIAL_TRANSFORM_CHUNK_SIZE) * max_radial
        if max_radial > 0
        else 0
    )
    return persistent_bytes, transform_scratch_bytes


def _clear_upf_spline_cache() -> None:
    """Clear the process-level UPF radial spline cache."""

    _UPF_SPLINE_CACHE.clear()


def _fit_local_spline_coefficients(
    pseudopotential: PseudopotentialData,
    q_nodes: np.ndarray,
) -> tuple[
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    mx.array,
    mx.array,
    mx.array,
    mx.array,
]:
    short_range, local_zero = _upf_local_short_range_radial_transform(
        pseudopotential,
        q_nodes,
    )
    spline = CubicSpline(q_nodes, short_range, bc_type=((1, 0.0), "not-a-knot"))
    c0_np = np.ascontiguousarray(spline.c[3], dtype=np.float64)
    c1_np = np.ascontiguousarray(spline.c[2], dtype=np.float64)
    c2_np = np.ascontiguousarray(spline.c[1], dtype=np.float64)
    c3_np = np.ascontiguousarray(spline.c[0], dtype=np.float64)
    c0_mx = mx.array(c0_np.astype(np.float32))
    c1_mx = mx.array(c1_np.astype(np.float32))
    c2_mx = mx.array(c2_np.astype(np.float32))
    c3_mx = mx.array(c3_np.astype(np.float32))
    mx.eval(c0_mx, c1_mx, c2_mx, c3_mx)
    return (
        local_zero,
        c0_np,
        c1_np,
        c2_np,
        c3_np,
        c0_mx,
        c1_mx,
        c2_mx,
        c3_mx,
    )


def _fit_projector_spline_coefficients(
    pseudopotential: PseudopotentialData,
    q_nodes: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    mx.array,
    mx.array,
    mx.array,
    mx.array,
]:
    transformed = _upf_projector_radial_transforms(
        pseudopotential.nonlocal_projectors,
        q_nodes,
        volume=1.0,
    )
    c0_rows = []
    c1_rows = []
    c2_rows = []
    c3_rows = []
    for projector, values in zip(
        pseudopotential.nonlocal_projectors,
        transformed,
        strict=True,
    ):
        bc_left = (2, 0.0) if projector.angular_momentum == 1 else (1, 0.0)
        spline = CubicSpline(q_nodes, values, bc_type=(bc_left, "not-a-knot"))
        c0_rows.append(spline.c[3])
        c1_rows.append(spline.c[2])
        c2_rows.append(spline.c[1])
        c3_rows.append(spline.c[0])
    c0_np = np.ascontiguousarray(np.stack(c0_rows, axis=0), dtype=np.float64)
    c1_np = np.ascontiguousarray(np.stack(c1_rows, axis=0), dtype=np.float64)
    c2_np = np.ascontiguousarray(np.stack(c2_rows, axis=0), dtype=np.float64)
    c3_np = np.ascontiguousarray(np.stack(c3_rows, axis=0), dtype=np.float64)
    c0_mx = mx.array(c0_np.astype(np.float32))
    c1_mx = mx.array(c1_np.astype(np.float32))
    c2_mx = mx.array(c2_np.astype(np.float32))
    c3_mx = mx.array(c3_np.astype(np.float32))
    mx.eval(c0_mx, c1_mx, c2_mx, c3_mx)
    return c0_np, c1_np, c2_np, c3_np, c0_mx, c1_mx, c2_mx, c3_mx


def _fit_core_spline_coefficients(
    pseudopotential: PseudopotentialData,
    q_nodes: np.ndarray,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    core_grid = pseudopotential.core_charge_grid
    if core_grid is None:
        raise ValueError("UPF core spline requires a PP_NLCC radial grid")
    transformed = _upf_core_charge_radial_transform(
        core_grid,
        q_nodes,
        volume=1.0,
    )
    spline = CubicSpline(q_nodes, transformed, bc_type=((1, 0.0), "not-a-knot"))
    c0_mx = mx.array(np.ascontiguousarray(spline.c[3], dtype=np.float32))
    c1_mx = mx.array(np.ascontiguousarray(spline.c[2], dtype=np.float32))
    c2_mx = mx.array(np.ascontiguousarray(spline.c[1], dtype=np.float32))
    c3_mx = mx.array(np.ascontiguousarray(spline.c[0], dtype=np.float32))
    mx.eval(c0_mx, c1_mx, c2_mx, c3_mx)
    return c0_mx, c1_mx, c2_mx, c3_mx


def _get_upf_radial_spline_table(
    pseudopotential: PseudopotentialData,
    q_max: float,
    *,
    need_local: bool = False,
    need_nonlocal: bool = False,
    need_core: bool = False,
) -> _UPFRadialSplineTable:
    """Return a cached 1D cubic spline table covering at least ``q_max``."""

    fingerprint = _pseudopotential_fingerprint(pseudopotential)
    cached = _UPF_SPLINE_CACHE.get(fingerprint)
    if (
        cached is not None
        and cached.q_max >= float(q_max)
        and (not need_local or cached.has_local)
        and (not need_nonlocal or cached.has_nonlocal)
        and (not need_core or cached.has_core)
    ):
        _UPF_SPLINE_CACHE.move_to_end(fingerprint)
        return cached
    target_q_max = max(
        _spline_q_max_bucket(float(q_max)),
        0.0 if cached is None else cached.q_max,
    )
    n_intervals = int(round(target_q_max * _UPF_SPLINE_INV_DQ))
    q_nodes = np.arange(n_intervals + 1, dtype=np.float64) * _UPF_SPLINE_DQ
    grew = cached is None or target_q_max > cached.q_max
    build_local = need_local or (cached is not None and cached.has_local)
    build_nonlocal = need_nonlocal or (cached is not None and cached.has_nonlocal)
    build_core = need_core or (cached is not None and cached.has_core)
    if build_local and (grew or cached is None or not cached.has_local):
        (
            local_zero,
            local_c0_np,
            local_c1_np,
            local_c2_np,
            local_c3_np,
            local_c0_mx,
            local_c1_mx,
            local_c2_mx,
            local_c3_mx,
        ) = _fit_local_spline_coefficients(pseudopotential, q_nodes)
    elif cached is not None and cached.has_local:
        local_zero = cached.local_zero
        local_c0_np = cached.local_c0_np
        local_c1_np = cached.local_c1_np
        local_c2_np = cached.local_c2_np
        local_c3_np = cached.local_c3_np
        local_c0_mx = cached.local_c0_mx
        local_c1_mx = cached.local_c1_mx
        local_c2_mx = cached.local_c2_mx
        local_c3_mx = cached.local_c3_mx
    else:
        local_zero = None
        local_c0_np = local_c1_np = local_c2_np = local_c3_np = None
        local_c0_mx = local_c1_mx = local_c2_mx = local_c3_mx = None

    if build_nonlocal and (grew or cached is None or not cached.has_nonlocal):
        (
            proj_c0_np,
            proj_c1_np,
            proj_c2_np,
            proj_c3_np,
            proj_c0_mx,
            proj_c1_mx,
            proj_c2_mx,
            proj_c3_mx,
        ) = _fit_projector_spline_coefficients(pseudopotential, q_nodes)
    elif cached is not None and cached.has_nonlocal:
        proj_c0_np = cached.proj_c0_np
        proj_c1_np = cached.proj_c1_np
        proj_c2_np = cached.proj_c2_np
        proj_c3_np = cached.proj_c3_np
        proj_c0_mx = cached.proj_c0_mx
        proj_c1_mx = cached.proj_c1_mx
        proj_c2_mx = cached.proj_c2_mx
        proj_c3_mx = cached.proj_c3_mx
    else:
        proj_c0_np = proj_c1_np = proj_c2_np = proj_c3_np = None
        proj_c0_mx = proj_c1_mx = proj_c2_mx = proj_c3_mx = None

    if build_core and (grew or cached is None or not cached.has_core):
        core_c0_mx, core_c1_mx, core_c2_mx, core_c3_mx = (
            _fit_core_spline_coefficients(pseudopotential, q_nodes)
        )
    elif cached is not None and cached.has_core:
        core_c0_mx = cached.core_c0_mx
        core_c1_mx = cached.core_c1_mx
        core_c2_mx = cached.core_c2_mx
        core_c3_mx = cached.core_c3_mx
    else:
        core_c0_mx = core_c1_mx = core_c2_mx = core_c3_mx = None

    table = _UPFRadialSplineTable(
        fingerprint=fingerprint,
        q_max=target_q_max,
        dq=_UPF_SPLINE_DQ,
        inv_dq=_UPF_SPLINE_INV_DQ,
        n_intervals=n_intervals,
        valence_charge=float(pseudopotential.valence_charge),
        local_zero=local_zero,
        local_c0_np=local_c0_np,
        local_c1_np=local_c1_np,
        local_c2_np=local_c2_np,
        local_c3_np=local_c3_np,
        local_c0_mx=local_c0_mx,
        local_c1_mx=local_c1_mx,
        local_c2_mx=local_c2_mx,
        local_c3_mx=local_c3_mx,
        proj_c0_np=proj_c0_np,
        proj_c1_np=proj_c1_np,
        proj_c2_np=proj_c2_np,
        proj_c3_np=proj_c3_np,
        proj_c0_mx=proj_c0_mx,
        proj_c1_mx=proj_c1_mx,
        proj_c2_mx=proj_c2_mx,
        proj_c3_mx=proj_c3_mx,
        core_c0_mx=core_c0_mx,
        core_c1_mx=core_c1_mx,
        core_c2_mx=core_c2_mx,
        core_c3_mx=core_c3_mx,
    )
    _UPF_SPLINE_CACHE[fingerprint] = table
    _UPF_SPLINE_CACHE.move_to_end(fingerprint)
    while len(_UPF_SPLINE_CACHE) > _UPF_SPLINE_CACHE_LIMIT:
        _UPF_SPLINE_CACHE.popitem(last=False)
    return table


def _simpson_radial(values: np.ndarray, grid: RadialGrid) -> np.ndarray:
    """Integrate along the final axis with Quantum ESPRESSO's Simpson rule."""

    samples = np.asarray(values, dtype=np.float64)
    if samples.shape[-1] != grid.size:
        raise ValueError("radial integrand size must match its grid")
    if grid.size < 3:
        raise ValueError("periodic UPF transforms require at least three radial samples")
    weights = grid.integration_weights
    if weights is None:
        raise ValueError("periodic UPF transforms require PP_RAB weights")
    coefficients = np.full(grid.size, 2.0 / 3.0, dtype=np.float64)
    coefficients[1:-1:2] = 4.0 / 3.0
    coefficients[0] = 1.0 / 3.0
    coefficients[-1] = 1.0 / 3.0
    if grid.size % 2 == 0:
        coefficients[-3] -= 1.0 / 12.0
        coefficients[-2] += 1.0 / 3.0
        coefficients[-1] += 1.0 / 12.0
    return np.sum(samples * (coefficients * weights), axis=-1, dtype=np.float64)


def _upf_local_radial_transform(
    pseudopotential: PseudopotentialData,
    q: np.ndarray,
    *,
    volume: float,
) -> np.ndarray:
    grid = pseudopotential.local_grid
    if grid is None:
        raise ValueError("UPF local transform requires a radial local potential")
    q_values = np.asarray(q, dtype=np.float64)
    if q_values.ndim != 1 or not np.isfinite(q_values).all() or np.any(q_values < 0.0):
        raise ValueError("UPF local transform magnitudes must be finite and non-negative")
    radius = grid.radii
    local = grid.values
    charge = float(pseudopotential.valence_charge)
    compensated = radius * local + charge * erf(radius)
    transformed = np.empty_like(q_values)
    zero = q_values <= 1.0e-14
    if np.any(zero):
        transformed[zero] = (
            4.0
            * pi
            / volume
            * _simpson_radial(radius * (radius * local + charge), grid)
        )
    positive_indices = np.flatnonzero(~zero)
    for start in range(0, positive_indices.size, _RADIAL_TRANSFORM_CHUNK_SIZE):
        indices = positive_indices[start : start + _RADIAL_TRANSFORM_CHUNK_SIZE]
        selected = q_values[indices]
        qr = selected[:, None] * radius[None, :]
        short_range = _simpson_radial(
            compensated[None, :] * np.sin(qr) / selected[:, None],
            grid,
        )
        coulomb = charge * np.exp(-(selected**2) / 4.0) / selected**2
        transformed[indices] = 4.0 * pi / volume * (short_range - coulomb)
    return transformed


def _single_upf_local_coefficients(
    pseudopotential: PseudopotentialData,
    basis: PlaneWaveBasis,
    vectors: np.ndarray,
) -> np.ndarray:
    q = np.sqrt(np.sum(vectors * vectors, axis=-1))
    q_max = float(np.max(q)) if q.size else 0.0
    table = _get_upf_radial_spline_table(
        pseudopotential,
        q_max,
        need_local=True,
    )
    return table.evaluate_local_np(q, volume=basis.volume)


def _upf_projector_radial_transforms(
    projectors: Sequence[NonlocalProjectorData],
    q: np.ndarray,
    *,
    volume: float,
) -> tuple[np.ndarray, ...]:
    """Transform radial projectors while sharing angular Bessel work."""

    q_values = np.asarray(q, dtype=np.float64)
    if q_values.ndim != 1 or not np.isfinite(q_values).all() or np.any(q_values < 0.0):
        raise ValueError("UPF projector magnitudes must be finite and non-negative")
    validated = []
    groups: dict[tuple[int, int], list[int]] = {}
    for index, projector in enumerate(projectors):
        radial_grid = projector.radial_grid
        if not isinstance(radial_grid, RadialGrid):
            raise ValueError("UPF projector transform requires a radial grid")
        values = np.asarray(projector.values, dtype=np.float64)
        if values.shape != radial_grid.radii.shape:
            raise ValueError("UPF projector samples must match their radial grid")
        validated.append((projector.angular_momentum, radial_grid, values))
        groups.setdefault(
            (projector.angular_momentum, id(radial_grid)),
            [],
        ).append(index)
    transformed = [np.empty_like(q_values) for _projector in projectors]
    prefactor = 4.0 * pi / sqrt(volume)
    for indices in groups.values():
        angular_momentum, radial_grid, _values = validated[indices[0]]
        radius = radial_grid.radii
        values = np.stack([validated[index][2] for index in indices], axis=0)
        for start in range(0, q_values.size, _RADIAL_TRANSFORM_CHUNK_SIZE):
            selected = q_values[start : start + _RADIAL_TRANSFORM_CHUNK_SIZE]
            bessel = spherical_jn(
                angular_momentum,
                selected[:, None] * radius[None, :],
            )
            observed = prefactor * _simpson_radial(
                values[:, None, :] * bessel[None, :, :] * radius[None, None, :],
                radial_grid,
            )
            for local_index, projector_index in enumerate(indices):
                transformed[projector_index][start : start + selected.size] = (
                    observed[local_index]
                )
    return tuple(transformed)


def _upf_projector_radial_transform(
    projector: NonlocalProjectorData,
    q: np.ndarray,
    *,
    volume: float,
) -> np.ndarray:
    """Transform one UPF radial projector for source-oracle diagnostics."""

    return _upf_projector_radial_transforms(
        (projector,),
        q,
        volume=volume,
    )[0]


def _upf_angular_blocks(
    pseudopotential: PseudopotentialData,
) -> tuple[tuple[int, tuple[int, ...], np.ndarray], ...]:
    projectors = pseudopotential.nonlocal_projectors
    coupling = np.asarray(
        pseudopotential.nonlocal_coupling_matrix,
        dtype=np.float64,
    )
    count = len(projectors)
    if coupling.shape != (count, count):
        raise ValueError("UPF coupling matrix must match its projector count")
    angular = np.asarray(
        [projector.angular_momentum for projector in projectors],
        dtype=np.int64,
    )
    if np.any((angular < 0) | (angular > 3)):
        raise ValueError("periodic UPF nonlocal projectors require 0 <= l <= 3")
    cross_channel = angular[:, None] != angular[None, :]
    if np.any(np.abs(coupling[cross_channel]) > 1.0e-12):
        raise ValueError("scalar UPF PP_DIJ cannot couple different angular channels")
    blocks = []
    for l_value in sorted(set(int(value) for value in angular)):
        indices = np.flatnonzero(angular == l_value)
        blocks.append(
            (
                l_value,
                tuple(int(index) for index in indices),
                coupling[np.ix_(indices, indices)],
            )
        )
    return tuple(blocks)


def _flattened_upf_coupling(
    pseudopotentials: Sequence[PseudopotentialData],
) -> tuple[mx.array, int, int]:
    blocks = [
        np.asarray(block, dtype=np.float32)
        for pseudo in pseudopotentials
        for l_value, _indices, block in _upf_angular_blocks(pseudo)
        for _harmonic in range(2 * l_value + 1)
    ]
    projector_count = sum(int(block.shape[0]) for block in blocks)
    coupling = np.zeros((projector_count, projector_count), dtype=np.float32)
    offset = 0
    for block in blocks:
        width = int(block.shape[0])
        coupling[offset : offset + width, offset : offset + width] = block
        offset += width
    return mx.array(coupling), projector_count, len(blocks)


def _upf_projector_context_identity(
    pseudopotentials: Sequence[PseudopotentialData],
    basis: PlaneWaveBasis,
    positions: np.ndarray,
) -> str:
    digest = sha256()
    digest.update(b"mlx-atomistic.upf-projector-context.v1\0")
    for pseudo in pseudopotentials:
        digest.update(_pseudopotential_fingerprint(pseudo).encode("ascii"))
        digest.update(b"\0")
    digest.update(basis.reciprocal_grid.fingerprint.encode("ascii"))
    digest.update(np.asarray(positions, dtype=np.float64).tobytes())
    digest.update(b"complex64-float32\0")
    return digest.hexdigest()


def _upf_local_reciprocal_coefficients_cached(
    pseudopotential: PseudopotentialData | Sequence[PseudopotentialData],
    basis: PlaneWaveBasis,
    positions: Sequence[Sequence[float]],
    *,
    species_local_cache: dict[str, np.ndarray] | None = None,
) -> mx.array:
    centers = _periodic_positions(positions)
    per_ion = _periodic_pseudopotentials(
        pseudopotential,
        int(centers.shape[0]),
        expected_format=PseudopotentialFormat.UPF,
    )
    vectors = np.asarray(basis.reciprocal_vectors, dtype=np.float64)
    grouped: dict[str, tuple[PseudopotentialData, list[np.ndarray]]] = {}
    for pseudo, center in zip(per_ion, centers, strict=True):
        fingerprint = _pseudopotential_fingerprint(pseudo)
        if fingerprint not in grouped:
            grouped[fingerprint] = (pseudo, [])
        grouped[fingerprint][1].append(center)
    values = np.zeros(basis.grid.shape, dtype=np.complex128)
    for fingerprint, (pseudo, species_centers) in grouped.items():
        single = (
            None
            if species_local_cache is None
            else species_local_cache.get(fingerprint)
        )
        if single is None:
            single = _single_upf_local_coefficients(
                pseudo,
                basis,
                vectors,
            )
            if species_local_cache is not None:
                species_local_cache[fingerprint] = single
        values += single * _periodic_structure_factor(
            vectors,
            np.asarray(species_centers, dtype=np.float64),
        )
    return mx.array(values.astype(np.complex64))


def _upf_local_potential_grid_cached(
    pseudopotential: PseudopotentialData | Sequence[PseudopotentialData],
    basis: PlaneWaveBasis,
    positions: Sequence[Sequence[float]],
    *,
    species_local_cache: dict[str, np.ndarray] | None = None,
) -> mx.array:
    coefficients = _upf_local_reciprocal_coefficients_cached(
        pseudopotential,
        basis,
        positions,
        species_local_cache=species_local_cache,
    )
    return mx.real(mx.fft.ifftn(coefficients) * basis.grid.size)


def upf_local_reciprocal_coefficients(
    pseudopotential: PseudopotentialData | Sequence[PseudopotentialData],
    basis: PlaneWaveBasis,
    positions: Sequence[Sequence[float]],
) -> mx.array:
    """Return periodic UPF local-potential Fourier coefficients.

    The numerical transform follows Quantum ESPRESSO's compensated ``vloc``
    convention. It removes ``erf(r) / r`` before radial integration, restores
    the analytic reciprocal-space Coulomb tail, and uses the finite ``G=0``
    alpha term.

    Args:
        pseudopotential: One shared or one-per-ion parsed UPF pseudopotential.
        basis: Plane-wave basis supplying reciprocal vectors and volume.
        positions: Ionic Cartesian positions in bohr.

    Returns:
        Complex local-potential coefficients with shape ``basis.grid.shape``.
    """

    return _upf_local_reciprocal_coefficients_cached(
        pseudopotential,
        basis,
        positions,
    )


def upf_local_potential_grid(
    pseudopotential: PseudopotentialData | Sequence[PseudopotentialData],
    basis: PlaneWaveBasis,
    positions: Sequence[Sequence[float]],
) -> mx.array:
    """Return the real periodic UPF local potential on the FFT grid.

    Args:
        pseudopotential: One shared or one-per-ion parsed UPF pseudopotential.
        basis: Plane-wave basis supplying the FFT grid.
        positions: Ionic Cartesian positions in bohr.

    Returns:
        Real local potential with shape ``basis.grid.shape``.
    """

    coefficients = upf_local_reciprocal_coefficients(
        pseudopotential,
        basis,
        positions,
    )
    return mx.real(mx.fft.ifftn(coefficients) * basis.grid.size)


def periodic_upf_local_forces(
    density: mx.array,
    pseudopotential: PseudopotentialData | Sequence[PseudopotentialData],
    basis: PlaneWaveBasis,
    positions: Sequence[Sequence[float]],
) -> mx.array:
    """Return analytic fixed-cell local-UPF Hellmann--Feynman forces.

    Args:
        density: Positive electron density on ``basis.grid``.
        pseudopotential: One shared or one-per-ion parsed UPF pseudopotential.
        basis: Plane-wave basis supplying reciprocal vectors and volume.
        positions: Ionic Cartesian positions in bohr.

    Returns:
        Local electron-ion forces with shape ``(n_ions, 3)`` in Hartree/bohr.
    """

    centers = _periodic_positions(positions)
    ion_count = int(centers.shape[0])
    per_ion = _periodic_pseudopotentials(
        pseudopotential,
        ion_count,
        expected_format=PseudopotentialFormat.UPF,
    )
    density_array = mx.real(mx.array(density)).astype(mx.float32)
    if density_array.shape != basis.grid.shape:
        raise ValueError("density shape must match the periodic FFT grid")
    finite = mx.all(mx.isfinite(density_array))
    mx.eval(finite)
    if not bool(finite):
        raise ValueError("density must contain only finite values")
    density_reciprocal = mx.conjugate(mx.fft.fftn(density_array))
    vectors_np = np.asarray(basis.reciprocal_vectors, dtype=np.float64)
    vectors_flat_np = vectors_np.reshape(-1, 3)
    vectors = mx.array(vectors_np.astype(np.float32))
    imaginary = mx.array(1j, dtype=mx.complex64)
    density_vec = density_reciprocal[..., None] * imaginary * vectors * basis.grid.dv

    grouped: dict[str, tuple[PseudopotentialData, list[int]]] = {}
    for ion_index, pseudo in enumerate(per_ion):
        fingerprint = _pseudopotential_fingerprint(pseudo)
        if fingerprint not in grouped:
            grouped[fingerprint] = (pseudo, [])
        grouped[fingerprint][1].append(ion_index)

    forces_by_ion: list[mx.array | None] = [None] * ion_count
    for pseudo, ion_indices in grouped.values():
        single = _single_upf_local_coefficients(
            pseudo,
            basis,
            vectors_np,
        )
        species_kernel = mx.reshape(
            density_vec * mx.array(single.astype(np.float32))[..., None],
            (-1, 3),
        )
        for start in range(0, len(ion_indices), _LOCAL_FORCE_ION_CHUNK_SIZE):
            chunk_indices = ion_indices[start : start + _LOCAL_FORCE_ION_CHUNK_SIZE]
            chunk_centers = centers[chunk_indices]
            dot_products = chunk_centers @ vectors_flat_np.T
            phases = mx.array(np.exp(-1j * dot_products).astype(np.complex64))
            chunk_forces = mx.real(mx.matmul(phases, species_kernel))
            for local_index, ion_index in enumerate(chunk_indices):
                forces_by_ion[ion_index] = chunk_forces[local_index]

    result = mx.stack(
        [force for force in forces_by_ion if force is not None],
        axis=0,
    ).astype(mx.float32)
    mx.eval(result)
    return result


@dataclass(frozen=True)
class PeriodicUPFNonlocalOperator:
    """Compact separable scalar norm-conserving UPF operator."""

    pseudopotentials: tuple[PseudopotentialData, ...]
    basis: PlaneWaveBasis
    positions: np.ndarray
    _cache: _ProjectorCache
    _context_identity: str
    _owns_cache: bool
    _flattened_coupling: mx.array
    _projector_count: int
    _projector_group_count: int
    _harmonic_width: int
    _radial_projectors_by_ion: tuple[tuple[mx.array, ...], ...]
    _angular_blocks_by_ion: tuple[
        tuple[tuple[int, tuple[int, ...], np.ndarray], ...],
        ...,
    ]
    _coupling_by_ion: tuple[mx.array, ...]
    _per_ion_projector_counts: tuple[int, ...]
    _species_base_projectors: dict[str, mx.array] | None

    def __init__(
        self,
        pseudopotential: PseudopotentialData | Sequence[PseudopotentialData],
        basis: PlaneWaveBasis,
        positions: Sequence[Sequence[float]],
        *,
        cache: _ProjectorCache | None = None,
        cache_budget_bytes: int = _ProjectorCache.DEFAULT_BUDGET_BYTES,
    ):
        self._initialize_operator(
            pseudopotential,
            basis,
            positions,
            cache=cache,
            cache_budget_bytes=cache_budget_bytes,
            species_radial_cache=None,
            species_base_projectors=None,
        )

    def _initialize_operator(
        self,
        pseudopotential: PseudopotentialData | Sequence[PseudopotentialData],
        basis: PlaneWaveBasis,
        positions: Sequence[Sequence[float]],
        *,
        cache: _ProjectorCache | None,
        cache_budget_bytes: int,
        species_radial_cache: dict[
            str,
            tuple[
                tuple[mx.array, ...],
                tuple[tuple[int, tuple[int, ...], np.ndarray], ...],
                mx.array,
            ],
        ]
        | None,
        species_base_projectors: dict[str, mx.array] | None,
    ) -> None:
        centers = _periodic_positions(positions)
        per_ion = _periodic_pseudopotentials(
            pseudopotential,
            int(centers.shape[0]),
            expected_format=PseudopotentialFormat.UPF,
        )
        has_nlcc = any(
            (pseudo.metadata or {}).get("core_correction") is True
            or pseudo.core_charge_grid is not None
            for pseudo in per_ion
        )
        if any(
            not (pseudo.periodic_upf_compatible or pseudo.periodic_upf_nlcc_compatible)
            for pseudo in per_ion
        ):
            raise ValueError(
                "periodic UPF nonlocal execution requires scalar norm-conserving "
                "input without augmentation or SOC and a matching PP_NLCC grid "
                "when core_correction is enabled"
            )
        if has_nlcc and mx.default_device().type not in (
            mx.DeviceType.cpu,
            mx.DeviceType.gpu,
        ):
            raise ValueError(
                "periodic UPF nonlinear core correction supports CPU and Metal execution only"
            )
        flattened_coupling, projector_count, group_count = (
            _flattened_upf_coupling(per_ion)
        )
        projector_cache = (
            _ProjectorCache(cache_budget_bytes) if cache is None else cache
        )
        context_identity = _upf_projector_context_identity(
            per_ion,
            basis,
            centers,
        )
        projector_cache.bind(context_identity)
        q: np.ndarray | None = None
        q_max = 0.0
        radial_by_species: dict[str, tuple[mx.array, ...]] = {}
        blocks_by_species: dict[
            str,
            tuple[tuple[int, tuple[int, ...], np.ndarray], ...],
        ] = {}
        coupling_by_species: dict[str, mx.array] = {}
        to_eval: list[mx.array] = [flattened_coupling]
        radial_by_ion = []
        angular_blocks_by_ion = []
        coupling_by_ion = []
        for pseudo in per_ion:
            fingerprint = _pseudopotential_fingerprint(pseudo)
            cached_species = (
                None
                if species_radial_cache is None
                else species_radial_cache.get(fingerprint)
            )
            if cached_species is not None:
                radials, blocks, coupling = cached_species
                radial_by_species[fingerprint] = radials
                blocks_by_species[fingerprint] = blocks
                coupling_by_species[fingerprint] = coupling
            else:
                radials = radial_by_species.get(fingerprint)
                if radials is None:
                    if q is None:
                        vectors = np.asarray(
                            basis._layout._active_shifted_vectors,
                            dtype=np.float64,
                        )
                        q = np.sqrt(np.sum(vectors * vectors, axis=-1))
                        q_max = float(np.max(q)) if q.size else 0.0
                    table = _get_upf_radial_spline_table(
                        pseudo,
                        q_max,
                        need_nonlocal=True,
                    )
                    evaluated = table.evaluate_projectors_np(q, volume=basis.volume)
                    radials = tuple(
                        mx.array(values.astype(np.float32))
                        for values in evaluated
                    )
                    radial_by_species[fingerprint] = radials
                    to_eval.extend(radials)
                blocks = blocks_by_species.get(fingerprint)
                coupling = coupling_by_species.get(fingerprint)
                if blocks is None or coupling is None:
                    blocks = _upf_angular_blocks(pseudo)
                    coupling, _projector_count, _group_count = (
                        _flattened_upf_coupling((pseudo,))
                    )
                    blocks_by_species[fingerprint] = blocks
                    coupling_by_species[fingerprint] = coupling
                    to_eval.append(coupling)
                if species_radial_cache is not None:
                    species_radial_cache[fingerprint] = (radials, blocks, coupling)
            radial_by_ion.append(radials)
            angular_blocks_by_ion.append(blocks)
            coupling_by_ion.append(coupling)
        mx.eval(*to_eval)
        per_ion_counts = tuple(int(coupling.shape[0]) for coupling in coupling_by_ion)
        object.__setattr__(self, "pseudopotentials", per_ion)
        object.__setattr__(self, "basis", basis)
        object.__setattr__(self, "positions", centers)
        object.__setattr__(self, "_cache", projector_cache)
        object.__setattr__(self, "_context_identity", context_identity)
        object.__setattr__(self, "_owns_cache", cache is None)
        object.__setattr__(self, "_flattened_coupling", flattened_coupling)
        object.__setattr__(self, "_projector_count", projector_count)
        object.__setattr__(self, "_projector_group_count", group_count)
        object.__setattr__(
            self,
            "_harmonic_width",
            sum(
                2 * l_value + 1
                for l_value in {
                    projector.angular_momentum
                    for pseudo in per_ion
                    for projector in pseudo.nonlocal_projectors
                }
            ),
        )
        object.__setattr__(self, "_radial_projectors_by_ion", tuple(radial_by_ion))
        object.__setattr__(self, "_angular_blocks_by_ion", tuple(angular_blocks_by_ion))
        object.__setattr__(self, "_coupling_by_ion", tuple(coupling_by_ion))
        object.__setattr__(self, "_per_ion_projector_counts", per_ion_counts)
        object.__setattr__(self, "_species_base_projectors", species_base_projectors)

    @classmethod
    def _from_fixed_cell_cache(
        cls,
        pseudopotential: PseudopotentialData | Sequence[PseudopotentialData],
        basis: PlaneWaveBasis,
        positions: Sequence[Sequence[float]],
        *,
        cache: _ProjectorCache,
        species_radial_cache: dict[
            str,
            tuple[
                tuple[mx.array, ...],
                tuple[tuple[int, tuple[int, ...], np.ndarray], ...],
                mx.array,
            ],
        ],
        species_base_projectors: dict[str, mx.array],
    ) -> PeriodicUPFNonlocalOperator:
        operator = object.__new__(cls)
        operator._initialize_operator(
            pseudopotential,
            basis,
            positions,
            cache=cache,
            cache_budget_bytes=cache.byte_budget,
            species_radial_cache=species_radial_cache,
            species_base_projectors=species_base_projectors,
        )
        return operator

    def _rebind_cache(
        self,
        cache: _ProjectorCache,
    ) -> PeriodicUPFNonlocalOperator:
        """Bind this operator to a replacement live projector cache."""

        rebound = object.__new__(type(self))
        object.__setattr__(rebound, "pseudopotentials", self.pseudopotentials)
        object.__setattr__(rebound, "basis", self.basis)
        object.__setattr__(rebound, "positions", self.positions)
        object.__setattr__(rebound, "_cache", cache)
        object.__setattr__(rebound, "_context_identity", self._context_identity)
        object.__setattr__(rebound, "_owns_cache", False)
        object.__setattr__(rebound, "_flattened_coupling", self._flattened_coupling)
        object.__setattr__(rebound, "_projector_count", self._projector_count)
        object.__setattr__(
            rebound,
            "_projector_group_count",
            self._projector_group_count,
        )
        object.__setattr__(rebound, "_harmonic_width", self._harmonic_width)
        object.__setattr__(
            rebound,
            "_radial_projectors_by_ion",
            self._radial_projectors_by_ion,
        )
        object.__setattr__(
            rebound,
            "_angular_blocks_by_ion",
            self._angular_blocks_by_ion,
        )
        object.__setattr__(rebound, "_coupling_by_ion", self._coupling_by_ion)
        object.__setattr__(
            rebound,
            "_per_ion_projector_counts",
            self._per_ion_projector_counts,
        )
        object.__setattr__(
            rebound,
            "_species_base_projectors",
            self._species_base_projectors,
        )
        return rebound

    def _rebind_identical_basis(
        self,
        basis: PlaneWaveBasis,
    ) -> PeriodicUPFNonlocalOperator:
        """Bind precomputed radial transforms to a peer lane with the same basis."""

        if (
            basis.basis_fingerprint != self.basis.basis_fingerprint
            or basis.order_fingerprint != self.basis.order_fingerprint
        ):
            msg = "shared UPF nonlocal operator requires an identical plane-wave basis"
            raise ValueError(msg)
        rebound = object.__new__(type(self))
        object.__setattr__(rebound, "pseudopotentials", self.pseudopotentials)
        object.__setattr__(rebound, "basis", basis)
        object.__setattr__(rebound, "positions", self.positions)
        object.__setattr__(rebound, "_cache", self._cache)
        object.__setattr__(rebound, "_context_identity", self._context_identity)
        object.__setattr__(rebound, "_owns_cache", False)
        object.__setattr__(rebound, "_flattened_coupling", self._flattened_coupling)
        object.__setattr__(rebound, "_projector_count", self._projector_count)
        object.__setattr__(
            rebound,
            "_projector_group_count",
            self._projector_group_count,
        )
        object.__setattr__(rebound, "_harmonic_width", self._harmonic_width)
        object.__setattr__(
            rebound,
            "_radial_projectors_by_ion",
            self._radial_projectors_by_ion,
        )
        object.__setattr__(
            rebound,
            "_angular_blocks_by_ion",
            self._angular_blocks_by_ion,
        )
        object.__setattr__(rebound, "_coupling_by_ion", self._coupling_by_ion)
        object.__setattr__(
            rebound,
            "_per_ion_projector_counts",
            self._per_ion_projector_counts,
        )
        object.__setattr__(
            rebound,
            "_species_base_projectors",
            self._species_base_projectors,
        )
        return rebound

    def _flattened_cache_key(self) -> tuple[object, ...]:
        return (
            self._context_identity,
            self.basis.basis_fingerprint,
            self.basis.order_fingerprint,
            "flattened-projectors",
            "complex64",
        )

    @staticmethod
    def _estimated_batch_transient_bytes(
        operators: Sequence[PeriodicUPFNonlocalOperator],
        batch: _CompactBatch | _CompactBatchPlan,
    ) -> int:
        """Return a conservative logical workspace bound for batched UPF."""

        return PeriodicGTHNonlocalOperator._estimated_batch_transient_bytes(
            operators,
            batch,
        )

    @staticmethod
    def _apply_compact_batch_padded(
        operators: Sequence[PeriodicUPFNonlocalOperator],
        coefficients: Sequence[_CompactLaneState],
        *,
        batch: _CompactBatch,
        evaluate: bool = True,
    ) -> tuple[mx.array, tuple[dict[str, int], ...]]:
        """Apply UPF projectors and keep the bucket-padded batch shape."""

        return PeriodicGTHNonlocalOperator._apply_compact_batch_padded(
            operators,
            coefficients,
            batch=batch,
            evaluate=evaluate,
        )

    @staticmethod
    def _apply_compact_batch(
        operators: Sequence[PeriodicUPFNonlocalOperator],
        coefficients: Sequence[_CompactLaneState],
        *,
        batch: _CompactBatch,
        evaluate: bool = True,
    ) -> tuple[tuple[_CompactLaneState, ...], tuple[dict[str, int], ...]]:
        """Apply UPF projectors through the shared compensated batch backend."""

        return PeriodicGTHNonlocalOperator._apply_compact_batch(
            operators,
            coefficients,
            batch=batch,
            evaluate=evaluate,
        )

    def _ion_projectors(
        self,
        position: np.ndarray,
        radials: tuple[mx.array, ...],
        angular_blocks: tuple[tuple[int, tuple[int, ...], np.ndarray], ...],
        harmonics: dict[int, tuple[mx.array, ...]],
        vectors: mx.array,
    ) -> mx.array:
        center = mx.array(np.asarray(position, dtype=np.float32))
        phase = mx.exp(
            mx.array(-1j, dtype=mx.complex64)
            * mx.sum(vectors * center[None, :], axis=-1)
        )
        rows = []
        for l_value, indices, _block in angular_blocks:
            radial = mx.stack([radials[index] for index in indices], axis=0)
            angular_phase = (-1j) ** l_value
            for harmonic in harmonics[l_value]:
                rows.append(
                    (
                        radial
                        * harmonic[None, :]
                        * phase[None, :]
                        * angular_phase
                    ).astype(mx.complex64)
                )
        return mx.concatenate(rows, axis=0)

    @staticmethod
    def _species_base_projector_matrix(
        radials: tuple[mx.array, ...],
        angular_blocks: tuple[tuple[int, tuple[int, ...], np.ndarray], ...],
        harmonics: dict[int, tuple[mx.array, ...]],
    ) -> mx.array:
        rows = []
        for l_value, indices, _block in angular_blocks:
            radial = mx.stack([radials[index] for index in indices], axis=0)
            angular_phase = (-1j) ** l_value
            for harmonic in harmonics[l_value]:
                rows.append(
                    (radial * harmonic[None, :] * angular_phase).astype(mx.complex64)
                )
        return mx.concatenate(rows, axis=0)

    def _generate_flattened_projectors(self, vectors: mx.array) -> mx.array:
        base_cache: dict[str, mx.array] = (
            {}
            if self._species_base_projectors is None
            else self._species_base_projectors
        )
        missing_species = [
            (fingerprint, radials, angular_blocks)
            for pseudo, radials, angular_blocks in zip(
                self.pseudopotentials,
                self._radial_projectors_by_ion,
                self._angular_blocks_by_ion,
                strict=True,
            )
            for fingerprint in (_pseudopotential_fingerprint(pseudo),)
            if fingerprint not in base_cache
        ]
        if missing_species:
            q = mx.sqrt(mx.sum(vectors * vectors, axis=-1))
            harmonics = {
                l_value: _real_spherical_harmonics(l_value, vectors, q)
                for _fingerprint, _radials, angular_blocks in missing_species
                for l_value, _indices, _block in angular_blocks
            }
            seen_missing: set[str] = set()
            newly_cached: list[mx.array] = []
            for fingerprint, radials, angular_blocks in missing_species:
                if fingerprint in seen_missing:
                    continue
                seen_missing.add(fingerprint)
                base_matrix = self._species_base_projector_matrix(
                    radials,
                    angular_blocks,
                    harmonics,
                )
                base_cache[fingerprint] = base_matrix
                newly_cached.append(base_matrix)
            if self._species_base_projectors is not None and newly_cached:
                mx.eval(*newly_cached)
        centers = mx.array(np.asarray(self.positions, dtype=np.float32))
        phases = mx.exp(
            mx.array(-1j, dtype=mx.complex64)
            * mx.sum(vectors[None, :, :] * centers[:, None, :], axis=-1)
        )
        rows = [
            (
                base_cache[_pseudopotential_fingerprint(pseudo)]
                * phases[ion_index : ion_index + 1, :]
            ).astype(mx.complex64)
            for ion_index, pseudo in enumerate(self.pseudopotentials)
        ]
        beta = mx.concatenate(rows, axis=0)
        if int(beta.shape[0]) != self._projector_count:
            raise RuntimeError("flattened UPF projector count is inconsistent")
        return beta

    def _apply_compact(
        self,
        coefficients: _CompactLaneState,
        *,
        evaluate: bool = True,
    ) -> tuple[_CompactLaneState, dict[str, int]]:
        batch = _CompactBatch.from_states((coefficients,))
        actions, metrics = self._apply_compact_batch(
            (self,),
            (coefficients,),
            batch=batch,
            evaluate=evaluate,
        )
        return actions[0], metrics[0]

    def apply(self, coefficients: mx.array) -> mx.array:
        """Apply the nonlocal UPF operator to one orbital or a stack.

        Args:
            coefficients: One admitted coefficient grid or a stack.

        Returns:
            Nonlocal operator action with the same shape.
        """

        state, was_single = self.basis._state_from_full(coefficients)
        applied, _metrics = self._apply_compact(state)
        return self.basis._layout.unpack_fresh(applied.values, single=was_single)

    def energy(
        self,
        coefficients: mx.array,
        *,
        occupations: Sequence[float],
    ) -> mx.array:
        """Return occupied nonlocal UPF energy in Hartree.

        Args:
            coefficients: Orbital stack in the admitted basis.
            occupations: One occupation per orbital.

        Returns:
            Real occupied nonlocal energy.
        """

        state, _was_single = self.basis._state_from_full(coefficients)
        if len(occupations) != state.vector_count:
            raise ValueError("occupations length must match the orbital count")
        applied, _metrics = self._apply_compact(state)
        expectations = mx.real(
            mx.sum(mx.conjugate(state.values) * applied.values, axis=1)
        )
        return mx.sum(
            expectations * mx.array(np.asarray(occupations, dtype=np.float32))
        )

    def _projectors_compact(self) -> mx.array:
        """Return cached or freshly built flattened projectors for this lane."""

        self._cache.bind(self._context_identity)
        key = self._flattened_cache_key()
        beta = self._cache.get(key)
        if beta is None:
            vectors = self.basis._layout._active_shifted_vectors
            beta = self._generate_flattened_projectors(vectors)
            self._cache.put(key, beta)
        if int(beta.shape[0]) != self._projector_count:
            raise RuntimeError("flattened UPF projector count is inconsistent")
        return beta

    def _forces_compact(
        self,
        coefficients: _CompactLaneState,
        *,
        occupations: Sequence[float],
        evaluate: bool = True,
    ) -> mx.array:
        self.basis._validate_state(coefficients)
        if coefficients.kind != "coefficients":
            raise ValueError("UPF force input must be coefficient state")
        occupation_values = np.asarray(occupations, dtype=np.float32)
        if occupation_values.shape != (coefficients.vector_count,):
            raise ValueError("occupations length must match the orbital count")
        if not np.all(np.isfinite(occupation_values)):
            raise ValueError("occupations must contain only finite values")
        vectors = self.basis._layout._active_shifted_vectors
        beta = self._projectors_compact()
        result = _nonlocal_forces_from_flattened_projectors(
            beta,
            self._flattened_coupling,
            vectors,
            coefficients,
            mx.array(occupation_values),
            self._per_ion_projector_counts,
        )
        if evaluate:
            mx.eval(result)
        return result

    def forces(
        self,
        coefficients: mx.array,
        *,
        occupations: Sequence[float],
    ) -> mx.array:
        """Return analytic nonlocal-UPF Hellmann--Feynman forces.

        Args:
            coefficients: Orbital stack in the admitted basis.
            occupations: One occupation per orbital.

        Returns:
            Nonlocal forces with shape ``(n_ions, 3)`` in Hartree/bohr.
        """

        state, _was_single = self.basis._state_from_full(coefficients)
        return self._forces_compact(state, occupations=occupations)

    def cache_info(self) -> dict[str, int]:
        """Return bounded projector-cache accounting."""

        return {
            "byte_budget": self._cache.byte_budget,
            "current_bytes": self._cache.current_bytes,
            "peak_bytes": self._cache.peak_bytes,
            "entry_count": self._cache.entry_count,
            "evictions": self._cache.evictions,
            "invalidations": self._cache.invalidations,
        }

    def close(self) -> None:
        """Release an operator-owned projector cache context."""

        if self._owns_cache:
            self._cache.close()

    def to_dict(self) -> dict[str, object]:
        """Return JSON-safe nonlocal UPF metadata."""

        fingerprints = [
            _pseudopotential_fingerprint(pseudo)
            for pseudo in self.pseudopotentials
        ]
        radial_by_ion = [
            len(pseudo.nonlocal_projectors)
            for pseudo in self.pseudopotentials
        ]
        angular_by_ion = [
            sum(
                2 * projector.angular_momentum + 1
                for projector in pseudo.nonlocal_projectors
            )
            for pseudo in self.pseudopotentials
        ]
        homogeneous = len(set(fingerprints)) == 1
        return {
            "format": "upf",
            "ion_count": int(self.positions.shape[0]),
            "species_count": len(set(fingerprints)),
            "radial_projector_count_per_ion": (
                radial_by_ion[0] if homogeneous else radial_by_ion
            ),
            "angular_projector_count_per_ion": (
                angular_by_ion[0] if homogeneous else angular_by_ion
            ),
            "angular_projector_count_total": sum(angular_by_ion),
            "kpoint_cartesian_bohr_inverse": list(self.basis.kpoint_cartesian),
        }


PeriodicUPFNonlocalOperator._apply_compact_batch._supports_padded_fast_path = True

_SUPPORTED_UNPOLARIZED_NLCC_XC = (
    LDAExchangeCorrelation,
    PBEExchangeCorrelation,
    ProductionPBEExchangeCorrelation,
)
_SUPPORTED_SPIN_NLCC_XC = (ProductionSpinPBEExchangeCorrelation,)


@dataclass(frozen=True)
class PeriodicNLCCXCResult:
    """CPU exchange-correlation evaluation at valence plus frozen core density.

    Attributes:
        core_density: Read-only float64 frozen periodic core density in
            bohr^-3, shape ``grid.shape``. Never included in valence electron
            count, Hartree charge, or ionic Ewald charge.
        total_density: Read-only float64 ``valence_density + core_density`` in
            bohr^-3, shape ``grid.shape``.
        xc_energy: Integrated exchange-correlation energy ``E_xc[rho_v + rho_c]``
            in Hartree.
        xc_potential: Read-only float64 local XC potential in Hartree
            (unpolarized ``v_xc`` or spin-averaged ``0.5 * (v_up + v_down)``
            matching the NLCC force and stress contractions).
        spin_potentials: Optional ``(v_up, v_down)`` read-only float64
            potentials for collinear spin-polarized evaluation, or ``None``.
        valence_xc_potential_energy: Double-counting integral using the valence
            density only (``int rho_v * v_xc dr`` or spin sum) in Hartree.
        core_electron_count: Integrated frozen core charge ``int rho_c dr``.
        valence_electron_count: Integrated valence electron count
            ``int rho_v dr``.
        functional_name: Name reported by the verified XC functional.
        spin_polarized: Whether collinear spin channels were evaluated.
    """

    core_density: np.ndarray
    total_density: np.ndarray
    xc_energy: float
    xc_potential: np.ndarray
    spin_potentials: tuple[np.ndarray, np.ndarray] | None
    valence_xc_potential_energy: float
    core_electron_count: float
    valence_electron_count: float
    functional_name: str
    spin_polarized: bool


def _validated_upf_nlcc_ions(
    pseudopotential: PseudopotentialData | Sequence[PseudopotentialData],
    positions: Sequence[Sequence[float]],
) -> tuple[np.ndarray, tuple[PseudopotentialData, ...], tuple[RadialGrid | None, ...]]:
    centers = _periodic_positions(positions)
    per_ion = _periodic_pseudopotentials(
        pseudopotential,
        int(centers.shape[0]),
        expected_format=PseudopotentialFormat.UPF,
    )
    core_grids: list[RadialGrid | None] = []
    for pseudo in per_ion:
        metadata = pseudo.metadata or {}
        has_flag = metadata.get("core_correction") is True
        if has_flag or pseudo.core_charge_grid is not None:
            if not pseudo.periodic_upf_nlcc_compatible:
                raise ValueError(
                    "periodic UPF NLCC requires scalar norm-conserving input "
                    "without augmentation or SOC and a matching PP_NLCC grid"
                )
            core_grids.append(pseudo.core_charge_grid)
        else:
            if not pseudo.periodic_upf_compatible:
                raise ValueError(
                    "periodic UPF NLCC rejects non-scalar, ultrasoft, PAW, or SOC UPF input"
                )
            core_grids.append(None)
    return centers, per_ion, tuple(core_grids)


def _upf_core_charge_radial_transform(
    core_grid: RadialGrid,
    q: np.ndarray,
    *,
    volume: float,
) -> np.ndarray:
    """Return QE-convention core transform ``4*pi/V * int dr r^2 rho_c(r) j0(qr)``."""

    q_values = np.asarray(q, dtype=np.float64)
    if q_values.ndim != 1 or not np.isfinite(q_values).all() or np.any(q_values < 0.0):
        raise ValueError("UPF NLCC wavevector magnitudes must be finite and non-negative")
    radius = core_grid.radii
    r2_rho = radius * radius * core_grid.values
    prefactor = 4.0 * pi / float(volume)
    result = np.empty_like(q_values)
    for start in range(0, q_values.size, _RADIAL_TRANSFORM_CHUNK_SIZE):
        selected = q_values[start : start + _RADIAL_TRANSFORM_CHUNK_SIZE]
        qr = selected[:, None] * radius[None, :]
        # np.sinc(x) = sin(pi * x) / (pi * x), so np.sinc(qr / pi) = j0(qr).
        j0 = np.sinc(qr / pi)
        result[start : start + selected.size] = prefactor * _simpson_radial(
            r2_rho[None, :] * j0,
            core_grid,
        )
    return result


def _upf_core_charge_radial_derivative(
    core_grid: RadialGrid,
    q: np.ndarray,
    *,
    volume: float,
) -> np.ndarray:
    """Return ``d(rhoc(q, V))/dq = -4*pi/V * int dr r^3 rho_c(r) j1(qr)``."""

    q_values = np.asarray(q, dtype=np.float64)
    if q_values.ndim != 1 or not np.isfinite(q_values).all() or np.any(q_values < 0.0):
        raise ValueError("UPF NLCC wavevector magnitudes must be finite and non-negative")
    radius = core_grid.radii
    r3_rho = radius * radius * radius * core_grid.values
    prefactor = -4.0 * pi / float(volume)
    result = np.empty_like(q_values)
    for start in range(0, q_values.size, _RADIAL_TRANSFORM_CHUNK_SIZE):
        selected = q_values[start : start + _RADIAL_TRANSFORM_CHUNK_SIZE]
        qr = selected[:, None] * radius[None, :]
        j1 = spherical_jn(1, qr)
        result[start : start + selected.size] = prefactor * _simpson_radial(
            r3_rho[None, :] * j1,
            core_grid,
        )
    return result


def _upf_core_species_groups(
    per_ion: tuple[PseudopotentialData, ...],
    core_grids: tuple[RadialGrid | None, ...],
    centers: np.ndarray,
) -> list[tuple[RadialGrid, list[int], np.ndarray]]:
    grouped: dict[str, tuple[RadialGrid, list[int]]] = {}
    for ion_index, (pseudo, core_grid) in enumerate(zip(per_ion, core_grids, strict=True)):
        if core_grid is None:
            continue
        fingerprint = _pseudopotential_fingerprint(pseudo)
        if fingerprint not in grouped:
            grouped[fingerprint] = (core_grid, [])
        grouped[fingerprint][1].append(ion_index)
    return [
        (core_grid, indices, centers[indices])
        for core_grid, indices in grouped.values()
    ]


def _nlcc_workspace_bytes(
    *,
    n_grid: int,
    groups: Sequence[tuple[RadialGrid, list[int], np.ndarray]],
    mode: str,
    spin_polarized: bool = False,
) -> int:
    """Return conservative simultaneous peak bytes for one top-level NLCC call."""

    max_radial = max((core_grid.size for core_grid, _, _ in groups), default=0)
    max_species_ions = max((len(indices) for _, indices, _ in groups), default=0)
    ion_chunk = min(max_species_ions, _LOCAL_FORCE_ION_CHUNK_SIZE)
    radial_slab = (
        64 * min(n_grid, _RADIAL_TRANSFORM_CHUNK_SIZE) * max_radial
        if max_radial > 0
        else 0
    )
    phase_slab = (24 * ion_chunk + 32) * n_grid if ion_chunk > 0 else 0
    # vectors (24) + q/unique/inverse/sort (56) + coefficients (16) + radial (8)
    # + radial*strf product (16) + bounded ion-phase slab + radial transform slab.
    coeff_peak = 120 * n_grid + phase_slab + radial_slab if groups else 16 * n_grid
    if mode == "coefficients":
        return coeff_peak
    # coefficients + ifftn complex128 work/output (32) + float64 real density (8).
    density_peak = coeff_peak + 40 * n_grid if groups else 8 * n_grid
    if mode == "density":
        return density_peak
    if mode == "xc":
        input_and_total = (32 if spin_polarized else 16) * n_grid
        xc_stage = (200 if spin_polarized else 112) * n_grid
        return input_and_total + max(density_peak, 8 * n_grid + xc_stage)
    if mode == "forces":
        vxc_bytes = (24 if spin_polarized else 8) * n_grid
        if not groups:
            return vxc_bytes
        # vectors (24) + q/unique (56) + fftn/vxc_conj_g (32) + vxc_vec (48)
        # + radial (8) + species_kernel (48) + reusable phase slab (24 * ion_chunk).
        return vxc_bytes + (264 + 24 * ion_chunk) * n_grid + radial_slab
    if mode == "stress":
        vxc_bytes = (24 if spin_polarized else 8) * n_grid
        if not groups:
            return vxc_bytes
        # vectors (24) + q/unique/mask (72) + fftn/vxc_hat_conj (32) + weight/rhoc/drhoc (56)
        # + bounded ion-phase slab + radial transform slab.
        return vxc_bytes + 184 * n_grid + phase_slab + radial_slab
    raise ValueError(f"unknown NLCC workspace mode {mode!r}")


def _fill_nlcc_ion_phases(
    chunk_centers: np.ndarray,
    vectors_flat: np.ndarray,
    phase_real: np.ndarray,
    phase_complex: np.ndarray,
) -> np.ndarray:
    """Fill ``exp(-i * chunk_centers @ vectors_flat.T)`` in place using slab buffers."""

    width = int(chunk_centers.shape[0])
    real_view = phase_real[:width]
    complex_view = phase_complex[:width]
    np.matmul(chunk_centers, vectors_flat.T, out=real_view)
    np.cos(real_view, out=complex_view.real)
    np.sin(real_view, out=complex_view.imag)
    np.negative(complex_view.imag, out=complex_view.imag)
    return complex_view


def _nlcc_structure_factor(
    vectors_flat: np.ndarray,
    species_centers: np.ndarray,
    grid_shape: tuple[int, int, int],
    phase_real: np.ndarray,
    phase_complex: np.ndarray,
) -> np.ndarray:
    """Accumulate ``sum_I exp(-i G . R_I)`` over bounded ion slabs."""

    n_grid = int(vectors_flat.shape[0])
    strf = np.zeros(n_grid, dtype=np.complex128)
    slab_sum = np.empty(n_grid, dtype=np.complex128)
    chunk = int(phase_real.shape[0])
    for start in range(0, int(species_centers.shape[0]), chunk):
        slab = _fill_nlcc_ion_phases(
            species_centers[start : start + chunk],
            vectors_flat,
            phase_real,
            phase_complex,
        )
        np.sum(slab, axis=0, out=slab_sum)
        strf += slab_sum
    return strf.reshape(grid_shape)


def _upf_core_charge_reciprocal_coefficients_impl(
    groups: Sequence[tuple[RadialGrid, list[int], np.ndarray]],
    basis: PlaneWaveBasis,
) -> np.ndarray:
    coefficients = np.zeros(basis.grid.shape, dtype=np.complex128)
    if not groups:
        return coefficients
    vectors = np.asarray(basis.reciprocal_vectors, dtype=np.float64)
    vectors_flat = vectors.reshape(-1, 3)
    n_grid = int(vectors_flat.shape[0])
    q_flat = np.sqrt(np.sum(vectors_flat * vectors_flat, axis=-1))
    q_unique, inverse = np.unique(q_flat, return_inverse=True)
    max_species_ions = max(len(indices) for _, indices, _ in groups)
    ion_chunk = min(max_species_ions, _LOCAL_FORCE_ION_CHUNK_SIZE)
    phase_real = np.empty((ion_chunk, n_grid), dtype=np.float64)
    phase_complex = np.empty((ion_chunk, n_grid), dtype=np.complex128)
    for core_grid, _indices, species_centers in groups:
        radial = _upf_core_charge_radial_transform(
            core_grid,
            q_unique,
            volume=basis.volume,
        )[inverse].reshape(basis.grid.shape)
        strf = _nlcc_structure_factor(
            vectors_flat,
            species_centers,
            basis.grid.shape,
            phase_real,
            phase_complex,
        )
        coefficients += radial * strf
    return coefficients


def _upf_core_charge_density_grid_impl(
    groups: Sequence[tuple[RadialGrid, list[int], np.ndarray]],
    basis: PlaneWaveBasis,
) -> np.ndarray:
    if not groups:
        return np.zeros(basis.grid.shape, dtype=np.float64)
    coefficients = _upf_core_charge_reciprocal_coefficients_impl(groups, basis)
    if not np.any(coefficients):
        return np.zeros(basis.grid.shape, dtype=np.float64)
    return np.real(np.fft.ifftn(coefficients) * basis.grid.size).astype(np.float64)


def _nlcc_core_binding_key(
    pseudopotentials: Sequence[PseudopotentialData],
    *,
    cell_matrix: np.ndarray,
    grid_shape: tuple[int, int, int],
    positions: np.ndarray,
) -> tuple[object, ...]:
    """Return an exact identity key binding core content, cell, grid, and ions."""

    return (
        tuple(_pseudopotential_fingerprint(pseudo) for pseudo in pseudopotentials),
        np.ascontiguousarray(cell_matrix, dtype=np.float64).tobytes(),
        tuple(int(dim) for dim in grid_shape),
        np.ascontiguousarray(positions, dtype=np.float64).tobytes(),
    )


@dataclass(frozen=True)
class _FrozenNLCCCore:
    """Immutable frozen UPF core density bound to content, positions, cell, and grid.

    Host preprocessing builds ``core_density_f64`` in float64 via Simpson radial
    quadrature and complex128 FFTs. ``core_density_f32`` carries the float32
    view consumed by MLX exchange-correlation evaluation without re-transforming
    ionic cores per SCF iteration.
    """

    binding_key: tuple[object, ...]
    core_density_f64: np.ndarray
    core_density_f32: mx.array
    core_electron_count: float

    def matches(
        self,
        pseudopotentials: Sequence[PseudopotentialData],
        *,
        cell_matrix: np.ndarray,
        grid_shape: tuple[int, int, int],
        positions: np.ndarray,
    ) -> bool:
        """Return whether this frozen core matches exact content and geometry."""

        return self.binding_key == _nlcc_core_binding_key(
            pseudopotentials,
            cell_matrix=cell_matrix,
            grid_shape=grid_shape,
            positions=positions,
        )


def _nlcc_core_density_plan(
    pseudopotential: PseudopotentialData | Sequence[PseudopotentialData],
    positions: Sequence[Sequence[float]],
    *,
    grid_size: int,
) -> tuple[list[tuple[RadialGrid, list[int], np.ndarray]], int]:
    """Return validated NLCC species groups and resident-plus-scratch bytes."""

    centers, per_ion, core_grids = _validated_upf_nlcc_ions(pseudopotential, positions)
    groups = _upf_core_species_groups(per_ion, core_grids, centers)
    scratch_bytes = _nlcc_workspace_bytes(
        n_grid=int(grid_size),
        groups=groups,
        mode="density",
    )
    # Resident float64 core (8 B) + float32 MLX core (4 B) + staging copy (4 B).
    return groups, scratch_bytes + 16 * int(grid_size)


def _build_frozen_nlcc_core_admitted(
    pseudopotential: PseudopotentialData | Sequence[PseudopotentialData],
    basis: PlaneWaveBasis,
    positions: Sequence[Sequence[float]],
    *,
    groups: Sequence[tuple[RadialGrid, list[int], np.ndarray]] | None = None,
) -> _FrozenNLCCCore:
    """Build one immutable frozen core density after admission has been reserved."""

    centers, per_ion, core_grids = _validated_upf_nlcc_ions(pseudopotential, positions)
    resolved_groups = (
        _upf_core_species_groups(per_ion, core_grids, centers)
        if groups is None
        else groups
    )
    core_f64 = _upf_core_charge_density_grid_impl(resolved_groups, basis)
    if not np.isfinite(core_f64).all():
        raise ValueError("periodic UPF NLCC core density contains non-finite values")
    core_f64.setflags(write=False)
    core_count = float(np.sum(core_f64, dtype=np.float64) * float(basis.grid.dv))
    core_f32 = mx.array(core_f64.astype(np.float32), dtype=mx.float32)
    mx.eval(core_f32)
    binding_key = _nlcc_core_binding_key(
        per_ion,
        cell_matrix=np.asarray(basis.grid.cell.matrix, dtype=np.float64),
        grid_shape=basis.grid.shape,
        positions=centers,
    )
    return _FrozenNLCCCore(
        binding_key=binding_key,
        core_density_f64=core_f64,
        core_density_f32=core_f32,
        core_electron_count=core_count,
    )


def _build_frozen_nlcc_core(
    pseudopotential: PseudopotentialData | Sequence[PseudopotentialData],
    basis: PlaneWaveBasis,
    positions: Sequence[Sequence[float]],
) -> _FrozenNLCCCore:
    """Validate, reserve admission, and build one frozen NLCC core density."""

    groups, needed_bytes = _nlcc_core_density_plan(
        pseudopotential,
        positions,
        grid_size=int(basis.grid.size),
    )
    _admission.ensure_workspace(needed_bytes)
    return _build_frozen_nlcc_core_admitted(
        pseudopotential,
        basis,
        positions,
        groups=groups,
    )


def upf_core_charge_reciprocal_coefficients(
    pseudopotential: PseudopotentialData | Sequence[PseudopotentialData],
    basis: PlaneWaveBasis,
    positions: Sequence[Sequence[float]],
) -> np.ndarray:
    """Return CPU float64 Fourier coefficients of the frozen UPF NLCC density.

    Uses Quantum ESPRESSO's ``rhoc_mod`` convention:
    ``rhoc_s(q) = (4*pi / Omega) * integral dr r^2 rho_c(r) j0(q*r)`` with
    ``PP_RAB`` Simpson quadrature, multiplied by the ionic structure factor
    ``sum_I exp(-i G . R_I)``. Shared compute admission is checked once before
    materializing full-grid arrays.

    Args:
        pseudopotential: One shared or one-per-ion parsed UPF pseudopotential.
        basis: Plane-wave basis supplying reciprocal vectors and cell volume.
        positions: Ionic Cartesian positions in bohr.

    Returns:
        Complex128 Fourier coefficients with shape ``basis.grid.shape`` in
        bohr^-3. Exact zeros when no ion carries a nonlinear core correction.
    """

    centers, per_ion, core_grids = _validated_upf_nlcc_ions(pseudopotential, positions)
    groups = _upf_core_species_groups(per_ion, core_grids, centers)
    _admission.ensure_workspace(
        _nlcc_workspace_bytes(
            n_grid=int(basis.grid.size),
            groups=groups,
            mode="coefficients",
        )
    )
    return _upf_core_charge_reciprocal_coefficients_impl(groups, basis)


def upf_core_charge_density_grid(
    pseudopotential: PseudopotentialData | Sequence[PseudopotentialData],
    basis: PlaneWaveBasis,
    positions: Sequence[Sequence[float]],
) -> np.ndarray:
    """Return the CPU float64 real-space frozen UPF NLCC density in bohr^-3.

    Shared compute admission is checked once before materializing full-grid
    reciprocal or real-space arrays.

    Args:
        pseudopotential: One shared or one-per-ion parsed UPF pseudopotential.
        basis: Plane-wave basis supplying the FFT grid and cell volume.
        positions: Ionic Cartesian positions in bohr.

    Returns:
        Real float64 frozen core density with shape ``basis.grid.shape``.
    """

    centers, per_ion, core_grids = _validated_upf_nlcc_ions(pseudopotential, positions)
    groups = _upf_core_species_groups(per_ion, core_grids, centers)
    _admission.ensure_workspace(
        _nlcc_workspace_bytes(
            n_grid=int(basis.grid.size),
            groups=groups,
            mode="density",
        )
    )
    return _upf_core_charge_density_grid_impl(groups, basis)


def _check_nlcc_xc_potential_shapes(
    xc_potential: mx.array | np.ndarray | tuple[mx.array | np.ndarray, mx.array | np.ndarray],
    grid_shape: tuple[int, int, int],
) -> bool:
    """Validate potential container shapes without copying to float64."""

    if isinstance(xc_potential, tuple):
        if len(xc_potential) != 2:
            raise ValueError("spin xc_potential must be a (v_up, v_down) pair")
        if (
            tuple(np.shape(xc_potential[0])) != grid_shape
            or tuple(np.shape(xc_potential[1])) != grid_shape
        ):
            raise ValueError("spin xc_potential shapes must match the periodic FFT grid")
        return True
    if tuple(np.shape(xc_potential)) != grid_shape:
        raise ValueError("xc_potential shape must match the periodic FFT grid")
    return False


def _averaged_nlcc_xc_potential(
    xc_potential: mx.array | np.ndarray | tuple[mx.array | np.ndarray, mx.array | np.ndarray],
    grid_shape: tuple[int, int, int],
) -> np.ndarray:
    if isinstance(xc_potential, tuple):
        v_up = np.asarray(xc_potential[0], dtype=np.float64)
        v_down = np.asarray(xc_potential[1], dtype=np.float64)
        if not np.isfinite(v_up).all() or not np.isfinite(v_down).all():
            raise ValueError("spin xc_potential must contain only finite values")
        return 0.5 * (v_up + v_down)
    v_xc = np.asarray(xc_potential, dtype=np.float64)
    if not np.isfinite(v_xc).all():
        raise ValueError("xc_potential must contain only finite values")
    return v_xc


def periodic_upf_nlcc_xc(
    valence_density: mx.array | np.ndarray,
    pseudopotential: PseudopotentialData | Sequence[PseudopotentialData],
    basis: PlaneWaveBasis,
    positions: Sequence[Sequence[float]],
    *,
    xc_functional: object,
    spin_densities: tuple[mx.array | np.ndarray, mx.array | np.ndarray] | None = None,
) -> PeriodicNLCCXCResult:
    """Evaluate XC energy and potential at valence plus frozen core density on CPU.

    Restricted verified scope: CPU execution with scalar norm-conserving UPFs
    and native `LDAExchangeCorrelation`, `PBEExchangeCorrelation`,
    `ProductionPBEExchangeCorrelation` (unpolarized) or
    `ProductionSpinPBEExchangeCorrelation` (collinear spin, splitting the core
    density equally between spin channels). Host radial transforms, FFTs,
    density assembly, and energy reductions run in float64 while the native MLX
    exchange-correlation functional evaluates on float32 density arrays.
    Meta-GGA and unverified functionals are rejected. The core density is never
    added to the valence electron count, Hartree potential, or ionic charge.
    Shared compute admission is checked once before copying inputs or
    materializing full-grid scratch.

    Args:
        valence_density: Valence electron density on ``basis.grid`` in bohr^-3.
        pseudopotential: One shared or one-per-ion parsed UPF pseudopotential.
        basis: Plane-wave basis supplying ``grid`` and ``volume``.
        positions: Ionic Cartesian positions in bohr.
        xc_functional: Supported native LDA or PBE functional instance.
        spin_densities: Optional ``(rho_up, rho_down)`` valence spin densities
            summing to ``valence_density`` when ``xc_functional`` is
            `ProductionSpinPBEExchangeCorrelation`.

    Returns:
        `PeriodicNLCCXCResult` holding frozen core density, total density, XC
        energy, local potential(s), and valence-only double-counting energy.
    """

    grid = basis.grid
    if tuple(np.shape(valence_density)) != grid.shape:
        raise ValueError("valence_density must be finite with shape matching basis.grid")
    if spin_densities is None:
        if not isinstance(xc_functional, _SUPPORTED_UNPOLARIZED_NLCC_XC):
            raise TypeError(
                "unpolarized periodic_upf_nlcc_xc supports only LDAExchangeCorrelation, "
                "PBEExchangeCorrelation, and ProductionPBEExchangeCorrelation"
            )
    else:
        if not isinstance(xc_functional, _SUPPORTED_SPIN_NLCC_XC):
            raise TypeError(
                "spin-polarized periodic_upf_nlcc_xc supports only "
                "ProductionSpinPBEExchangeCorrelation"
            )
        if not isinstance(spin_densities, tuple) or len(spin_densities) != 2:
            raise ValueError("spin_densities must be a (rho_up, rho_down) pair")
        if (
            tuple(np.shape(spin_densities[0])) != grid.shape
            or tuple(np.shape(spin_densities[1])) != grid.shape
        ):
            raise ValueError("spin_densities must be finite with shapes matching basis.grid")

    centers, per_ion, core_grids = _validated_upf_nlcc_ions(pseudopotential, positions)
    groups = _upf_core_species_groups(per_ion, core_grids, centers)
    _admission.ensure_workspace(
        _nlcc_workspace_bytes(
            n_grid=int(grid.size),
            groups=groups,
            mode="xc",
            spin_polarized=spin_densities is not None,
        )
    )

    valence_np = np.asarray(valence_density, dtype=np.float64)
    if not np.isfinite(valence_np).all():
        raise ValueError("valence_density must be finite with shape matching basis.grid")

    core_np = _upf_core_charge_density_grid_impl(groups, basis)
    total_np = valence_np + core_np
    dv = float(grid.dv)
    core_count = float(np.sum(core_np, dtype=np.float64) * dv)
    valence_count = float(np.sum(valence_np, dtype=np.float64) * dv)

    if spin_densities is None:
        with mx.stream(mx.cpu):
            xc_res = xc_functional.evaluate(mx.array(total_np.astype(np.float32)), grid)
            mx.eval(xc_res.energy_density, xc_res.potential, xc_res.total_energy)
        pot_np = np.asarray(xc_res.potential, dtype=np.float64)
        xc_energy = float(xc_res.total_energy_float64(dv))
        valence_vxc = float(np.sum(valence_np * pot_np, dtype=np.float64) * dv)
        spin_pots: tuple[np.ndarray, np.ndarray] | None = None
        spin_polarized = False
    else:
        up_np = np.asarray(spin_densities[0], dtype=np.float64)
        down_np = np.asarray(spin_densities[1], dtype=np.float64)
        if not np.isfinite(up_np).all() or not np.isfinite(down_np).all():
            raise ValueError("spin_densities must be finite with shapes matching basis.grid")
        if not np.allclose(up_np + down_np, valence_np, rtol=1.0e-5, atol=1.0e-6):
            raise ValueError("spin_densities must sum to valence_density")
        half_core = 0.5 * core_np
        with mx.stream(mx.cpu):
            xc_res = xc_functional.evaluate(
                mx.array((up_np + half_core).astype(np.float32)),
                mx.array((down_np + half_core).astype(np.float32)),
                grid,
            )
            mx.eval(xc_res.energy_density, xc_res.potentials, xc_res.total_energy)
        v_up = np.asarray(xc_res.up_potential, dtype=np.float64)
        v_down = np.asarray(xc_res.down_potential, dtype=np.float64)
        pot_np = 0.5 * (v_up + v_down)
        xc_energy = float(xc_res.total_energy_float64(dv))
        valence_vxc = float(
            np.sum(up_np * v_up + down_np * v_down, dtype=np.float64) * dv
        )
        v_up.setflags(write=False)
        v_down.setflags(write=False)
        spin_pots = (v_up, v_down)
        spin_polarized = True

    if not (np.isfinite(xc_energy) and np.isfinite(pot_np).all() and np.isfinite(valence_vxc)):
        raise ValueError("periodic UPF NLCC XC evaluation produced a non-finite value")
    for arr in (core_np, total_np, pot_np):
        arr.setflags(write=False)
    return PeriodicNLCCXCResult(
        core_density=core_np,
        total_density=total_np,
        xc_energy=xc_energy,
        xc_potential=pot_np,
        spin_potentials=spin_pots,
        valence_xc_potential_energy=valence_vxc,
        core_electron_count=core_count,
        valence_electron_count=valence_count,
        functional_name=str(xc_res.name),
        spin_polarized=spin_polarized,
    )


def _periodic_upf_nlcc_forces_impl(
    vxc_avg: np.ndarray,
    groups: Sequence[tuple[RadialGrid, list[int], np.ndarray]],
    *,
    ion_count: int,
    basis: PlaneWaveBasis,
) -> np.ndarray:
    forces = np.zeros((ion_count, 3), dtype=np.float64)
    if not groups:
        return forces

    vectors = np.asarray(basis.reciprocal_vectors, dtype=np.float64)
    vectors_flat = vectors.reshape(-1, 3)
    n_grid = int(vectors_flat.shape[0])
    q_flat = np.sqrt(np.sum(vectors_flat * vectors_flat, axis=-1))
    q_unique, inverse = np.unique(q_flat, return_inverse=True)
    vxc_conj_g = np.conjugate(np.fft.fftn(vxc_avg))
    vxc_vec = (vxc_conj_g * (1j * float(basis.grid.dv)))[..., None] * vectors
    max_species_ions = max(len(indices) for _, indices, _ in groups)
    ion_chunk = min(max_species_ions, _LOCAL_FORCE_ION_CHUNK_SIZE)
    phase_real = np.empty((ion_chunk, n_grid), dtype=np.float64)
    phase_complex = np.empty((ion_chunk, n_grid), dtype=np.complex128)

    for core_grid, ion_indices, species_centers in groups:
        radial = _upf_core_charge_radial_transform(
            core_grid,
            q_unique,
            volume=basis.volume,
        )[inverse].reshape(basis.grid.shape)
        species_kernel = (vxc_vec * radial[..., None]).reshape(-1, 3)
        for start in range(0, len(ion_indices), ion_chunk):
            chunk_indices = ion_indices[start : start + ion_chunk]
            chunk_centers = species_centers[start : start + ion_chunk]
            slab = _fill_nlcc_ion_phases(
                chunk_centers,
                vectors_flat,
                phase_real,
                phase_complex,
            )
            forces[chunk_indices] = np.real(slab @ species_kernel)
    return forces


def periodic_upf_nlcc_forces(
    xc_potential: mx.array | np.ndarray | tuple[mx.array | np.ndarray, mx.array | np.ndarray],
    pseudopotential: PseudopotentialData | Sequence[PseudopotentialData],
    basis: PlaneWaveBasis,
    positions: Sequence[Sequence[float]],
) -> np.ndarray:
    """Return analytic CPU float64 NLCC Hellmann-Feynman forces in Hartree/bohr.

    Computes ``F_I = -dE_xc[rho_v + rho_c]/dR_I = -int v_xc(r) (drho_c/dR_I) dr``
    using Quantum ESPRESSO's ``force_cc`` sign and spin-averaging convention.
    Shared compute admission is checked once before copying potentials or
    allocating reciprocal-grid scratch.

    Args:
        xc_potential: Local XC potential ``v_xc[rho_v + rho_c]`` on
            ``basis.grid`` in Hartree, or ``(v_up, v_down)`` for collinear spin.
        pseudopotential: One shared or one-per-ion parsed UPF pseudopotential.
        basis: Plane-wave basis supplying reciprocal vectors and grid spacing.
        positions: Ionic Cartesian positions in bohr.

    Returns:
        Float64 NLCC force array with shape ``(n_ions, 3)`` in Hartree/bohr.
    """

    centers, per_ion, core_grids = _validated_upf_nlcc_ions(pseudopotential, positions)
    spin_polarized = _check_nlcc_xc_potential_shapes(xc_potential, basis.grid.shape)
    groups = _upf_core_species_groups(per_ion, core_grids, centers)
    _admission.ensure_workspace(
        _nlcc_workspace_bytes(
            n_grid=int(basis.grid.size),
            groups=groups,
            mode="forces",
            spin_polarized=spin_polarized,
        )
    )
    vxc_avg = _averaged_nlcc_xc_potential(xc_potential, basis.grid.shape)
    return _periodic_upf_nlcc_forces_impl(
        vxc_avg,
        groups,
        ion_count=int(centers.shape[0]),
        basis=basis,
    )


def periodic_upf_nlcc_stress(
    xc_potential: mx.array | np.ndarray | tuple[mx.array | np.ndarray, mx.array | np.ndarray],
    pseudopotential: PseudopotentialData | Sequence[PseudopotentialData],
    basis: PlaneWaveBasis,
    positions: Sequence[Sequence[float]],
) -> np.ndarray:
    """Return CPU float64 compression-positive NLCC stress in Hartree/bohr^3.

    Computes the full core-charge strain contribution matching Quantum
    ESPRESSO's ``stres_cc``: both the diagonal volume normalization term
    ``delta_ab * (1/Omega) * int v_xc(r) rho_c(r) dr`` and the reciprocal radial
    derivative term ``sum_{G != 0} Re[v_xc*(G) * sum_I (drhoc_I/dq) e^{-iG.R_I}]
    * G_a G_b / |G|``. Shared compute admission is checked once before copying
    potentials or allocating reciprocal-grid scratch.

    Args:
        xc_potential: Local XC potential ``v_xc[rho_v + rho_c]`` on
            ``basis.grid`` in Hartree, or ``(v_up, v_down)`` for collinear spin.
        pseudopotential: One shared or one-per-ion parsed UPF pseudopotential.
        basis: Plane-wave basis supplying reciprocal vectors and cell volume.
        positions: Ionic Cartesian positions in bohr.

    Returns:
        Symmetric float64 compression-positive stress tensor with shape
        ``(3, 3)`` in Hartree/bohr^3.
    """

    centers, per_ion, core_grids = _validated_upf_nlcc_ions(pseudopotential, positions)
    spin_polarized = _check_nlcc_xc_potential_shapes(xc_potential, basis.grid.shape)
    groups = _upf_core_species_groups(per_ion, core_grids, centers)
    _admission.ensure_workspace(
        _nlcc_workspace_bytes(
            n_grid=int(basis.grid.size),
            groups=groups,
            mode="stress",
            spin_polarized=spin_polarized,
        )
    )
    vxc_avg = _averaged_nlcc_xc_potential(xc_potential, basis.grid.shape)
    sigma = np.zeros((3, 3), dtype=np.float64)
    if not groups:
        return sigma

    vectors = np.asarray(basis.reciprocal_vectors, dtype=np.float64)
    vectors_flat = vectors.reshape(-1, 3)
    n_grid = int(vectors_flat.shape[0])
    q = np.sqrt(np.sum(vectors * vectors, axis=-1))
    q_unique, inverse = np.unique(q.ravel(), return_inverse=True)
    nonzero = q > 1.0e-14
    safe_q = np.where(nonzero, q, 1.0)
    vxc_hat_conj = np.conjugate(np.fft.fftn(vxc_avg)) / float(basis.grid.size)
    max_species_ions = max(len(indices) for _, indices, _ in groups)
    ion_chunk = min(max_species_ions, _LOCAL_FORCE_ION_CHUNK_SIZE)
    phase_real = np.empty((ion_chunk, n_grid), dtype=np.float64)
    phase_complex = np.empty((ion_chunk, n_grid), dtype=np.complex128)
    sigmadiag = 0.0

    for core_grid, _indices, species_centers in groups:
        strf = _nlcc_structure_factor(
            vectors_flat,
            species_centers,
            basis.grid.shape,
            phase_real,
            phase_complex,
        )
        weight_g = np.real(vxc_hat_conj * strf)
        rhoc_g = _upf_core_charge_radial_transform(
            core_grid,
            q_unique,
            volume=basis.volume,
        )[inverse].reshape(basis.grid.shape)
        sigmadiag += float(np.sum(weight_g * rhoc_g, dtype=np.float64))

        drhoc_g = _upf_core_charge_radial_derivative(
            core_grid,
            q_unique,
            volume=basis.volume,
        )[inverse].reshape(basis.grid.shape)
        radial_factor = np.where(nonzero, weight_g * drhoc_g / safe_q, 0.0)
        sigma += np.einsum("abc,abci,abcj->ij", radial_factor, vectors, vectors)

    sigma += sigmadiag * np.eye(3, dtype=np.float64)
    return 0.5 * (sigma + sigma.T)
