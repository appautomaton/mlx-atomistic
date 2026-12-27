"""Differentiable frozen-energy graph for periodic analytic stress."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import pi, sqrt
from typing import TYPE_CHECKING, NamedTuple

import mlx.core as mx
import numpy as np

from mlx_atomistic.dft._compact import _CompactLaneState
from mlx_atomistic.dft._periodic_density import _density_from_kpoints
from mlx_atomistic.dft._periodic_models import (
    PeriodicDFTSystem,
    PeriodicKPointResult,
    PeriodicSCFResult,
)
from mlx_atomistic.dft._periodic_pseudopotential import _periodic_pseudopotentials
from mlx_atomistic.dft._periodic_pseudopotential_runtime import (
    _has_upf_nlcc,
    _periodic_pseudopotential_format,
    _validate_periodic_upf_nlcc_execution,
)
from mlx_atomistic.dft._pseudopotential_identity import _pseudopotential_fingerprint
from mlx_atomistic.dft.gga import (
    PBEExchangeCorrelation,
    ProductionPBEExchangeCorrelation,
)
from mlx_atomistic.dft.grids import ReciprocalGrid
from mlx_atomistic.dft.periodic_electrostatics import (
    periodic_ewald_energy,
    periodic_ewald_stress,
)
from mlx_atomistic.dft.periodic_gth import (
    _GTH_OVERLAP_CHUNK_SIZE,
    _flattened_gth_coupling,
    _gth_radial,
    _per_ion_pseudopotentials,
    _real_spherical_harmonics,
)
from mlx_atomistic.dft.periodic_upf import (
    _flattened_upf_coupling,
    _get_upf_radial_spline_table,
    _upf_angular_blocks,
    _upf_spline_workspace_bytes,
    _UPFRadialSplineTable,
)
from mlx_atomistic.dft.pseudopotentials import (
    PseudopotentialData,
    PseudopotentialFormat,
)
from mlx_atomistic.dft.spin_gga import (
    _FLOAT32_SPIN_DENSITY_FLOOR,
    ProductionSpinPBEExchangeCorrelation,
)
from mlx_atomistic.dft.xc import (
    ExchangeCorrelationFunctional,
    _df_add,
    _df_reduce_pair,
    _df_two_prod,
    _float64_grid_integral,
)

if TYPE_CHECKING:
    from mlx_atomistic.dft._periodic_frozen_energy import _PeriodicFrozenEnergyResult

_ENERGY_TERM_NAMES_GTH = (
    "kinetic",
    "local_gth",
    "nonlocal_gth",
    "hartree",
    "xc",
    "ion_ewald",
    "entropy_correction",
    "total",
)
_ENERGY_TERM_NAMES_UPF = (
    "kinetic",
    "local_upf",
    "nonlocal_upf",
    "hartree",
    "xc",
    "ion_ewald",
    "entropy_correction",
    "total",
)
_MAX_STATIONARY_CALIBRATION_HARTREE_PER_ELECTRON = 1.0e-3
_KPOINT_AD_CHUNK_SIZE = 8
_STRAIN_Q_MARGIN_SCALE = 1.25
_STRAIN_Q_MARGIN_ADD = 2.0


class _EnergyTerms(NamedTuple):
    kinetic: mx.array
    local_potential: mx.array
    nonlocal_potential: mx.array
    hartree: mx.array
    xc: mx.array
    ion_ewald: mx.array
    entropy_correction: mx.array
    total: mx.array


@dataclass(frozen=True)
class _AnalyticKPoint:
    """Frozen compact state metadata shared across spin channels at one k."""

    base_vectors: mx.array
    channel_states: tuple[tuple[mx.array, mx.array], ...]
    integration_weight: float


@dataclass(frozen=True)
class _PeriodicAnalyticStressEvaluation:
    """Internal analytic stress values before public result assembly."""

    stress: np.ndarray
    pressure: float
    energy_by_term: dict[str, float]
    base_energy_error: float


def _determinant_3x3(matrix: mx.array) -> mx.array:
    """Return a differentiable determinant for one 3 by 3 matrix."""

    return (
        matrix[0, 0]
        * (matrix[1, 1] * matrix[2, 2] - matrix[1, 2] * matrix[2, 1])
        - matrix[0, 1]
        * (matrix[1, 0] * matrix[2, 2] - matrix[1, 2] * matrix[2, 0])
        + matrix[0, 2]
        * (matrix[1, 0] * matrix[2, 1] - matrix[1, 1] * matrix[2, 0])
    )


def _inverse_3x3(matrix: mx.array) -> mx.array:
    """Return a differentiable inverse for one nonsingular 3 by 3 matrix."""

    a, b, c = matrix[0, 0], matrix[0, 1], matrix[0, 2]
    d, e, f = matrix[1, 0], matrix[1, 1], matrix[1, 2]
    g, h, i = matrix[2, 0], matrix[2, 1], matrix[2, 2]
    adjugate = mx.stack(
        [
            mx.stack([e * i - f * h, c * h - b * i, b * f - c * e]),
            mx.stack([f * g - d * i, a * i - c * g, c * d - a * f]),
            mx.stack([d * h - e * g, b * g - a * h, a * e - b * d]),
        ]
    )
    return adjugate / _determinant_3x3(matrix)


def _df_sum_scalar(values: mx.array) -> mx.array:
    if values.size == 0:
        return mx.array(0.0, dtype=mx.float32)
    hi, lo = _df_reduce_pair(values, mx.zeros_like(values))
    return hi[0] + lo[0]


def _df_dot_scalar(a: mx.array, b: mx.array) -> mx.array:
    if a.size == 0:
        return mx.array(0.0, dtype=mx.float32)
    hi, lo = _df_reduce_pair(*_df_two_prod(a.reshape(-1), b.reshape(-1)))
    return hi[0] + lo[0]


@mx.custom_function
def _df_sum_metal(values: mx.array) -> mx.array:
    return _df_sum_scalar(values)


@_df_sum_metal.vjp
def _df_sum_metal_vjp(
    primals: mx.array,
    cotangent: mx.array,
    _output: mx.array,
) -> mx.array:
    return mx.broadcast_to(cotangent, primals.shape)


@mx.custom_function
def _df_scale_real_by_inv_volume_metal(
    field: mx.array,
    volume_scale: mx.array,
) -> mx.array:
    return field / volume_scale


@_df_scale_real_by_inv_volume_metal.vjp
def _df_scale_real_by_inv_volume_metal_vjp(
    primals: tuple[mx.array, mx.array],
    cotangent: mx.array,
    _output: mx.array,
) -> tuple[mx.array, mx.array]:
    field, volume_scale = primals
    grad_field = cotangent / volume_scale
    grad_scale = -_df_dot_scalar(cotangent, field) / (volume_scale * volume_scale)
    return (grad_field, grad_scale)


@mx.custom_function
def _df_scale_complex_by_inv_volume_metal(
    field: mx.array,
    volume_scale: mx.array,
) -> mx.array:
    return field / volume_scale


@_df_scale_complex_by_inv_volume_metal.vjp
def _df_scale_complex_by_inv_volume_metal_vjp(
    primals: tuple[mx.array, mx.array],
    cotangent: mx.array,
    _output: mx.array,
) -> tuple[mx.array, mx.array]:
    field, volume_scale = primals
    grad_field = cotangent / volume_scale
    if field.size == 0:
        total = mx.array(0.0, dtype=mx.float32)
    else:
        re_hi, re_lo = _df_two_prod(
            mx.real(cotangent).reshape(-1), mx.real(field).reshape(-1)
        )
        im_hi, im_lo = _df_two_prod(
            mx.imag(cotangent).reshape(-1), mx.imag(field).reshape(-1)
        )
        hi, lo = _df_reduce_pair(*_df_add(re_hi, re_lo, im_hi, im_lo))
        total = hi[0] + lo[0]
    grad_scale = -total / (volume_scale * volume_scale)
    return (grad_field, grad_scale)


def _apply_3x3_explicit(vectors: mx.array, matrix: mx.array) -> mx.array:
    x = vectors[..., 0]
    y = vectors[..., 1]
    z = vectors[..., 2]
    return mx.stack(
        [
            x * matrix[0, 0] + y * matrix[1, 0] + z * matrix[2, 0],
            x * matrix[0, 1] + y * matrix[1, 1] + z * matrix[2, 1],
            x * matrix[0, 2] + y * matrix[1, 2] + z * matrix[2, 2],
        ],
        axis=-1,
    )


@mx.custom_function
def _df_apply_3x3_metal(vectors: mx.array, matrix: mx.array) -> mx.array:
    return _apply_3x3_explicit(vectors, matrix)


@_df_apply_3x3_metal.vjp
def _df_apply_3x3_metal_vjp(
    primals: tuple[mx.array, mx.array],
    cotangent: mx.array,
    _output: mx.array,
) -> tuple[mx.array, mx.array]:
    vectors, matrix = primals
    grad_vectors = _apply_3x3_explicit(cotangent, mx.transpose(matrix))
    v = vectors.reshape(-1, 3)
    c = cotangent.reshape(-1, 3)
    entries = [
        _df_dot_scalar(v[:, i], c[:, j])
        for i in range(3)
        for j in range(3)
    ]
    grad_matrix = mx.stack(entries, axis=0).reshape(3, 3)
    return (grad_vectors, grad_matrix)


def _apply_3x3(vectors: mx.array, matrix: mx.array) -> mx.array:
    """Multiply trailing 3-vectors by a 3 by 3 matrix in full precision."""

    if (
        not _is_cpu_device()
        and vectors.dtype == mx.float32
        and matrix.dtype == mx.float32
    ):
        return _df_apply_3x3_metal(vectors, matrix)
    return _apply_3x3_explicit(vectors, matrix)


def _safe_norm(vectors: mx.array) -> tuple[mx.array, mx.array]:
    """Return ``(|v|^2, |v|)`` with finite zero derivative at ``v = 0``."""

    q2 = mx.sum(vectors * vectors, axis=-1)
    nonzero = q2 > 1.0e-20
    safe_q2 = mx.where(nonzero, q2, mx.ones_like(q2))
    q = mx.where(nonzero, mx.sqrt(safe_q2), mx.zeros_like(q2))
    return q2, q


def _occupations(point: PeriodicKPointResult, vector_count: int) -> mx.array:
    values = (
        np.full((vector_count,), 2.0, dtype=np.float32)
        if point.occupations is None
        else np.asarray(point.occupations, dtype=np.float32)
    )
    if values.shape != (vector_count,) or not np.all(np.isfinite(values)):
        raise ValueError("analytic stress requires one finite occupation per band")
    return mx.array(values)


def _local_single_gth_coefficients(
    pseudopotential: PseudopotentialData,
    g2: mx.array,
    volume: mx.array,
) -> mx.array:
    rloc = float(pseudopotential.gth_rloc)
    coefficients = list(pseudopotential.gth_coefficients) + [0.0] * 4
    c1, c2, c3, c4 = coefficients[:4]
    zion = float(pseudopotential.valence_charge)
    rq2 = g2 * rloc * rloc
    gaussian = mx.exp(-0.5 * rq2)
    polynomial = (
        c1
        + c2 * (3.0 - rq2)
        + c3 * (15.0 - 10.0 * rq2 + rq2 * rq2)
        + c4 * (105.0 - rq2 * (105.0 - rq2 * (21.0 - rq2)))
    )
    safe_g2 = mx.where(g2 > 1.0e-14, g2, 1.0)
    nonzero = (
        4.0
        * pi
        * gaussian
        * (
            -zion / safe_g2
            + sqrt(pi / 2.0) * rloc**3 * polynomial
        )
        / volume
    )
    zero = (
        2.0 * pi * rloc * rloc * zion
        + (2.0 * pi) ** 1.5
        * rloc**3
        * (c1 + 3.0 * c2 + 15.0 * c3 + 105.0 * c4)
    ) / volume
    return mx.where(g2 > 1.0e-14, nonzero, zero)


def _is_cpu_device() -> bool:
    return mx.default_device() == mx.cpu


def _scale_real_by_inv_volume(
    field: mx.array,
    volume_scale: mx.array,
) -> mx.array:
    """Scale a real grid field by ``1 / volume_scale`` with high-precision VJP."""

    if _is_cpu_device():
        return (field.astype(mx.float64) / volume_scale.astype(mx.float64)).astype(
            field.dtype
        )
    if field.dtype == mx.float32 and volume_scale.dtype == mx.float32:
        return _df_scale_real_by_inv_volume_metal(field, volume_scale)
    return field / volume_scale


def _scale_complex_by_inv_volume(
    field: mx.array,
    volume_scale: mx.array,
) -> mx.array:
    """Scale a complex grid field by ``1 / volume_scale`` with high-precision VJP."""

    if _is_cpu_device():
        scale_f64 = volume_scale.astype(mx.float64)
        real = (mx.real(field).astype(mx.float64) / scale_f64).astype(mx.float32)
        imag = (mx.imag(field).astype(mx.float64) / scale_f64).astype(mx.float32)
        return real + 1j * imag
    if field.dtype == mx.complex64 and volume_scale.dtype == mx.float32:
        return _df_scale_complex_by_inv_volume_metal(field, volume_scale)
    return field / volume_scale


def _stable_scaled_real_sum(
    terms: mx.array,
    scale: mx.array | float,
    *,
    factor: float = 1.0,
) -> mx.array:
    """Differentiably reduce a real grid array with high-precision accumulation."""

    if _is_cpu_device():
        scale_f64 = (
            scale.astype(mx.float64)
            if isinstance(scale, mx.array)
            else mx.array(scale, dtype=mx.float64)
        )
        return (mx.sum(terms.astype(mx.float64)) * scale_f64 * float(factor)).astype(terms.dtype)
    if terms.dtype == mx.float32:
        return _df_sum_metal(terms) * (scale * float(factor))
    return mx.sum(terms) * (scale * float(factor))


def _local_energy_parseval(
    base_density_g: mx.array,
    g2: mx.array,
    volume: mx.array,
    volume_scale: mx.array,
    base_volume: float,
    grid_size: int,
    *,
    pseudopotential_format: PseudopotentialFormat,
    species_pseudopotentials: tuple[PseudopotentialData, ...],
    species_phases: tuple[mx.array, ...],
    species_upf_tables: tuple[_UPFRadialSplineTable, ...],
) -> mx.array:
    ref_volume = mx.array(base_volume, dtype=mx.float32)
    density_re = mx.real(base_density_g)
    density_im = mx.imag(base_density_g)
    terms = mx.zeros(g2.shape, dtype=mx.float32)
    if pseudopotential_format == PseudopotentialFormat.GTH:
        for pseudopotential, phase in zip(
            species_pseudopotentials,
            species_phases,
            strict=True,
        ):
            single = _local_single_gth_coefficients(pseudopotential, g2, ref_volume)
            real_phase = density_re * mx.real(phase) + density_im * mx.imag(phase)
            terms = terms + single * real_phase
    else:
        for table, phase in zip(species_upf_tables, species_phases, strict=True):
            single = table.evaluate_local_mx(g2, ref_volume)
            real_phase = density_re * mx.real(phase) + density_im * mx.imag(phase)
            terms = terms + single * real_phase
    # Both density_g and local coefficients scale inversely with volume_scale,
    # while Parseval carries volume / grid_size. Keeping scalar volume factors
    # outside the grid sum avoids float32/complex64 backward reduction loss.
    scale = volume / (volume_scale * volume_scale)
    return _stable_scaled_real_sum(terms, scale, factor=1.0 / float(grid_size))


def _hartree_energy_parseval(
    base_density_g: mx.array,
    g2: mx.array,
    volume: mx.array,
    volume_scale: mx.array,
    grid_size: int,
) -> mx.array:
    safe_g2 = mx.where(g2 > 1.0e-14, g2, 1.0)
    density_g_sq = mx.real(base_density_g) ** 2 + mx.imag(base_density_g) ** 2
    terms = mx.where(g2 > 1.0e-14, density_g_sq / safe_g2, mx.zeros_like(g2))
    scale = volume / (volume_scale * volume_scale)
    return _stable_scaled_real_sum(
        terms,
        scale,
        factor=2.0 * pi / float(grid_size * grid_size),
    )


def _xc_energy_from_density_g(
    functional: ExchangeCorrelationFunctional,
    density: mx.array,
    density_g: mx.array,
    vectors: mx.array,
    volume: mx.array,
    grid_size: int,
) -> mx.array:
    if not isinstance(
        functional,
        (PBEExchangeCorrelation, ProductionPBEExchangeCorrelation),
    ):
        raise ValueError(
            "analytic periodic stress currently requires an MLX PBE functional"
        )
    gradient = mx.stack(
        [
            mx.real(mx.fft.ifftn(1j * vectors[..., axis] * density_g))
            for axis in range(3)
        ],
        axis=0,
    )
    energy_density = functional._energy_density_from_gradient(
        density,
        gradient,
        1.0e-12,
    )
    return _stable_scaled_real_sum(
        energy_density,
        volume,
        factor=1.0 / float(grid_size),
    )


def _spin_xc_energy(
    functional: ExchangeCorrelationFunctional | ProductionSpinPBEExchangeCorrelation,
    base_spin_densities: tuple[mx.array, mx.array],
    volume_scale: mx.array,
    vectors: mx.array,
    volume: mx.array,
    grid_size: int,
    *,
    half_core_scaled: mx.array | None = None,
) -> mx.array:
    if type(functional) is not ProductionSpinPBEExchangeCorrelation:
        raise ValueError(
            "collinear spin analytic stress supports "
            "ProductionSpinPBEExchangeCorrelation only"
        )
    up_scaled = _scale_real_by_inv_volume(base_spin_densities[0], volume_scale)
    down_scaled = _scale_real_by_inv_volume(base_spin_densities[1], volume_scale)
    if half_core_scaled is not None:
        up_scaled = up_scaled + half_core_scaled
        down_scaled = down_scaled + half_core_scaled
    # Apply the per-channel numerical floor after volume scaling and optional
    # half-core combination and before strained-vector gradients to match
    # ProductionSpinPBEExchangeCorrelation.evaluate.
    up = mx.maximum(up_scaled, _FLOAT32_SPIN_DENSITY_FLOOR)
    down = mx.maximum(down_scaled, _FLOAT32_SPIN_DENSITY_FLOOR)
    spin_density = mx.stack((up, down), axis=0)
    spin_g = mx.fft.fftn(spin_density, axes=(-3, -2, -1))
    vectors_axis_first = mx.transpose(vectors, (3, 0, 1, 2))
    gradients = mx.real(
        mx.fft.ifftn(
            1j * vectors_axis_first[None, ...] * spin_g[:, None, ...],
            axes=(-3, -2, -1),
        )
    )
    energy_density = functional._energy_density_from_gradients(
        up,
        down,
        gradients[0],
        gradients[1],
    )
    return _stable_scaled_real_sum(
        energy_density,
        volume,
        factor=1.0 / float(grid_size),
    )


def _analytic_graph_bytes(
    system: PeriodicDFTSystem,
    owned_active_counts: tuple[int, ...],
    *,
    channels: int,
    density_fields: int,
    grid_ad_bytes: int,
    band_count: int,
) -> int:
    """Estimate the live arrays of one analytic stress graph and its derivatives.

    ``density_fields`` counts the retained float32 densities, and ``grid_ad_bytes`` covers
    the single derivative pass over the real-space and reciprocal grids.
    """

    grid_size = int(system.grid.size)
    owned_active_total = sum(owned_active_counts)
    max_active = max(owned_active_counts)
    chunk_lanes = min(_KPOINT_AD_CHUNK_SIZE, len(owned_active_counts))
    n_ions = len(system.positions)
    has_nlcc = _has_upf_nlcc(system.pseudopotentials)
    pseudo_format = _periodic_pseudopotential_format(
        system.pseudopotentials,
        allow_nlcc=has_nlcc,
    )
    if pseudo_format == PseudopotentialFormat.GTH:
        per_ion = _per_ion_pseudopotentials(system.pseudopotentials, n_ions)
        projector_rows = sum(
            (2 * channel.angular_momentum + 1) * channel.projector_count
            for pseudo in per_ion
            for channel in pseudo.gth_channels
        )
        spline_persistent_bytes = 0
        spline_scratch_bytes = 0
    else:
        per_ion = _periodic_pseudopotentials(
            system.pseudopotentials,
            n_ions,
            expected_format=PseudopotentialFormat.UPF,
        )
        # Count projector rows from angular momenta directly without running
        # _upf_angular_blocks coupling/mask construction prior to admission.
        projector_rows = sum(
            2 * int(proj.angular_momentum) + 1
            for pseudo in per_ion
            for proj in pseudo.nonlocal_projectors
        )
        spline_persistent_bytes, spline_scratch_bytes = _upf_spline_workspace_bytes(
            per_ion,
            cell_matrix=np.asarray(system.grid.cell.matrix, dtype=np.float64),
            grid_shape=system.grid.shape,
            q_scale=_STRAIN_Q_MARGIN_SCALE,
            q_margin=_STRAIN_Q_MARGIN_ADD,
            need_nonlocal=True,
            need_core=has_nlcc,
        )
    species_count = len({_pseudopotential_fingerprint(pseudo) for pseudo in per_ion})
    # Retained densities, total FFT, reciprocal setup, species phases,
    # and persistent UPF radial spline tables.
    graph_setup_bytes = (
        (density_fields * 4 + 8 + 29 + 12 + species_count * 8) * grid_size
        + owned_active_total * 12
        + channels * len(owned_active_counts) * band_count * 4
        + spline_persistent_bytes
    )
    # One bounded k-point AD chunk: shared phases, shared projectors, and overlaps.
    # Each k-point holds its projectors and their cotangents. The products that build
    # them take about 56 B more per element, for one k-point at a time.
    chunk_phase_bytes = (
        chunk_lanes * n_ions * max_active * 8 if projector_rows > 0 else 0
    )
    chunk_projector_bytes = (
        chunk_lanes
        * (
            projector_rows * max_active * 16
            + channels * projector_rows * band_count * 16
            + projector_rows * projector_rows * 4
        )
        + projector_rows * max_active * 56
        if projector_rows > 0
        else 0
    )
    chunk_kinetic_bytes = chunk_lanes * (
        max_active * 32 + channels * band_count * max_active * 16
    )
    kpoint_ad_bytes = chunk_phase_bytes + chunk_projector_bytes + chunk_kinetic_bytes
    return graph_setup_bytes + max(
        spline_scratch_bytes,
        grid_ad_bytes,
        kpoint_ad_bytes,
    )


def _analytic_stress_workspace_bytes(
    system: PeriodicDFTSystem,
    source: PeriodicSCFResult,
    *,
    band_count: int,
) -> int:
    """Estimate live arrays for unpolarized GTH or UPF analytic stress."""

    grid_size = int(system.grid.size)
    has_nlcc = _has_upf_nlcc(system.pseudopotentials)
    # Measured near 375 B per grid point on the CPU, plus the strained core with NLCC.
    # Metal was not measured, so it takes the bound of the spin graph.
    grid_ad_bytes = (440 if _is_cpu_device() else 320 + 960) * grid_size
    return _analytic_graph_bytes(
        system,
        tuple(int(point.basis.active_count) for point in source.owned_kpoints),
        channels=1,
        density_fields=1,
        grid_ad_bytes=grid_ad_bytes + (384 * grid_size if has_nlcc else 0),
        band_count=band_count,
    )


def _spin_analytic_stress_workspace_bytes(
    system: PeriodicDFTSystem,
    owned_up: Sequence[PeriodicKPointResult],
    *,
    band_count: int,
) -> int:
    """Estimate live arrays for fixed-spin GTH or UPF analytic stress."""

    grid_size = int(system.grid.size)
    # Single-pass grid value_and_grad tape: strained reciprocal vectors, Parseval
    # local/Hartree reductions, batched 2-ch FFT / 6-ch IFFT, optional NLCC core
    # spline/IFFT/inverse-volume AD, and spin-PBE forward+VJP working grids.
    reduction_bytes = 104 * grid_size if _is_cpu_device() else 320 * grid_size
    nlcc_ad_bytes = 384 * grid_size if _has_upf_nlcc(system.pseudopotentials) else 0
    return _analytic_graph_bytes(
        system,
        tuple(int(point.basis.active_count) for point in owned_up),
        channels=2,
        # Total, up, and down.
        density_fields=3,
        grid_ad_bytes=reduction_bytes + (240 + 720) * grid_size + nlcc_ad_bytes,
        band_count=band_count,
    )


def _nonlocal_gth_projectors(
    phases: tuple[mx.array, ...],
    vectors: mx.array,
    q: mx.array,
    volume: mx.array,
    pseudopotentials: tuple[PseudopotentialData, ...],
) -> mx.array:
    harmonics_by_l = {
        channel.angular_momentum: _real_spherical_harmonics(
            channel.angular_momentum,
            vectors,
            q,
        )
        for pseudopotential in pseudopotentials
        for channel in pseudopotential.gth_channels
    }
    rows = []
    for ion_index, pseudopotential in enumerate(pseudopotentials):
        for channel in pseudopotential.gth_channels:
            harmonics = harmonics_by_l[channel.angular_momentum]
            angular_phase = (-1j) ** channel.angular_momentum
            prefactor = (
                4.0
                * pi
                * pi**0.25
                * mx.sqrt(
                    2.0 ** (channel.angular_momentum + 1)
                    * channel.radius ** (2 * channel.angular_momentum + 3)
                    / volume
                )
            )
            radials = [
                prefactor * _gth_radial(channel, index, q)
                for index in range(channel.projector_count)
            ]
            for harmonic in harmonics:
                rows.append(
                    mx.stack(
                        [
                            (
                                radial
                                * harmonic
                                * phases[ion_index]
                                * angular_phase
                            ).astype(mx.complex64)
                            for radial in radials
                        ],
                        axis=0,
                    )
                )
    return mx.concatenate(rows, axis=0)


def _nonlocal_upf_projectors(
    phases: tuple[mx.array, ...],
    vectors: mx.array,
    q: mx.array,
    volume: mx.array,
    *,
    ion_species_indices: tuple[int, ...],
    species_upf_tables: tuple[_UPFRadialSplineTable, ...],
    species_upf_blocks: tuple[
        tuple[tuple[int, tuple[int, ...], np.ndarray], ...],
        ...,
    ],
) -> mx.array:
    harmonics_by_l = {
        l_value: _real_spherical_harmonics(l_value, vectors, q)
        for blocks in species_upf_blocks
        for l_value, _indices, _matrix in blocks
    }
    species_radials = tuple(
        table.evaluate_projectors_mx(q, volume) for table in species_upf_tables
    )
    rows = []
    for ion_index, species_index in enumerate(ion_species_indices):
        radials = species_radials[species_index]
        blocks = species_upf_blocks[species_index]
        phase = phases[ion_index]
        for l_value, indices, _matrix in blocks:
            radial_block = mx.stack([radials[index] for index in indices], axis=0)
            angular_phase = (-1j) ** l_value
            for harmonic in harmonics_by_l[l_value]:
                rows.append(
                    (
                        radial_block
                        * harmonic[None, :]
                        * phase[None, :]
                        * angular_phase
                    ).astype(mx.complex64)
                )
    return mx.concatenate(rows, axis=0)


def _compensated_projector_overlaps(
    projectors: mx.array,
    coefficients: mx.array,
) -> mx.array:
    """Match the production nonlocal overlap accumulation for one k-point."""

    coefficient_matrix = mx.transpose(coefficients)
    overlaps = mx.zeros(
        (projectors.shape[0], coefficients.shape[0]),
        dtype=mx.complex64,
    )
    compensation = mx.zeros_like(overlaps)
    for start in range(0, int(projectors.shape[1]), _GTH_OVERLAP_CHUNK_SIZE):
        stop = min(start + _GTH_OVERLAP_CHUNK_SIZE, int(projectors.shape[1]))
        partial = mx.matmul(
            mx.conjugate(projectors[:, start:stop]),
            coefficient_matrix[start:stop],
        )
        adjusted = partial - compensation
        updated = overlaps + adjusted
        compensation = (updated - overlaps) - adjusted
        overlaps = updated
    return overlaps


class _PeriodicAnalyticStressGraph:
    """One immutable fixed-topology strain-energy graph.

    The public stress function reserves the memory for it before the frozen energy.
    """

    def __init__(
        self,
        system: PeriodicDFTSystem,
        result: PeriodicSCFResult,
        xc_functional: ExchangeCorrelationFunctional | ProductionSpinPBEExchangeCorrelation,
        *,
        frozen_reference: _PeriodicFrozenEnergyResult | None = None,
        spin_owned_by_channel: tuple[
            tuple[PeriodicKPointResult, ...],
            tuple[PeriodicKPointResult, ...],
        ]
        | None = None,
        spin_occupied_band_counts: tuple[int, int] | None = None,
    ) -> None:
        self.functional = xc_functional
        self.base_volume = float(system.grid.volume)
        self.grid_size = int(system.grid.size)
        self.is_spin = bool(result.spin_channels)
        self.base_spin_densities: tuple[mx.array, mx.array] | None = None

        if self.is_spin:
            if type(xc_functional) is not ProductionSpinPBEExchangeCorrelation:
                raise ValueError(
                    "collinear spin analytic stress supports "
                    "ProductionSpinPBEExchangeCorrelation only"
                )
            self.has_nlcc = _validate_periodic_upf_nlcc_execution(
                system.pseudopotentials,
                spin=True,
                smearing=result.smearing_width_hartree,
                xc_functional=xc_functional,
                xc_functional_name=result._xc_functional_name,
                require_xc_functional_name=True,
                hpsi_precision=result._hpsi_precision,
                point_group_symmetry_reduced=result.point_group_symmetry_reduced,
                allow_gpu=True,
                allow_fixed_collinear_spin=True,
            )
            self.pseudopotential_format = _periodic_pseudopotential_format(
                system.pseudopotentials,
                allow_nlcc=self.has_nlcc,
            )
            if (
                frozen_reference is None
                or frozen_reference.density is None
                or frozen_reference.spin_densities is None
                or spin_owned_by_channel is None
                or spin_occupied_band_counts is None
            ):
                raise ValueError(
                    "analytic spin stress requires validated spin metadata and "
                    "retained zero-strain densities"
                )
            owned_up, owned_down = spin_owned_by_channel
            if not owned_up or len(owned_up) != len(owned_down):
                raise ValueError("analytic spin stress requires matching owned k-points")
            self.base_density = frozen_reference.density
            self.base_spin_densities = frozen_reference.spin_densities
            self.ewald_energy = frozen_reference.energy_by_term["ion_ewald"]
        else:
            self.has_nlcc = _validate_periodic_upf_nlcc_execution(
                system.pseudopotentials,
                spin=False,
                smearing=result.smearing_width_hartree,
                xc_functional=xc_functional,
                xc_functional_name=result._xc_functional_name,
                require_xc_functional_name=True,
                point_group_symmetry_reduced=result.point_group_symmetry_reduced,
                allow_gpu=True,
            )
            self.pseudopotential_format = _periodic_pseudopotential_format(
                system.pseudopotentials,
                allow_nlcc=self.has_nlcc,
            )
            # Only the zero-strain orbital density and Ewald scalar are constant.
            # The graph still differentiates density scaling and reconstructs
            # strain-dependent projectors. The Ewald derivative is analytic.
            if frozen_reference is not None:
                self.base_density = frozen_reference.density
                self.ewald_energy = frozen_reference.energy_by_term["ion_ewald"]
            else:
                density = _density_from_kpoints(
                    result.owned_kpoints,
                    occupation=2.0 if result.smearing_width_hartree is None else None,
                )
                density_count = _float64_grid_integral(density, system.grid.dv)
                if not np.isfinite(density_count) or density_count <= 0.0:
                    raise ValueError(
                        "analytic stress orbital density is non-finite or empty"
                    )
                self.base_density = (
                    density * (system.electron_count / density_count)
                ).astype(mx.float32)
                self.ewald_energy = periodic_ewald_energy(
                    system.charges,
                    system.positions,
                    system.grid.cell,
                )
        self.base_density_g = mx.fft.fftn(self.base_density)
        mx.eval(self.base_density, self.base_density_g)
        reciprocal = ReciprocalGrid.from_real_space(system.grid)
        self.base_reciprocal_vectors = mx.array(reciprocal.vectors)
        if self.pseudopotential_format == PseudopotentialFormat.GTH:
            self.pseudopotentials = _per_ion_pseudopotentials(
                system.pseudopotentials,
                len(system.positions),
            )
        else:
            self.pseudopotentials = _periodic_pseudopotentials(
                system.pseudopotentials,
                len(system.positions),
                expected_format=PseudopotentialFormat.UPF,
            )
        positions = np.asarray(system.positions, dtype=np.float64)
        self._positions = positions
        full_vectors = np.asarray(reciprocal.vectors, dtype=np.float64)

        species_index_by_fp: dict[str, int] = {}
        species_pseudos: list[PseudopotentialData] = []
        species_phase_sums: list[np.ndarray] = []
        ion_species_indices: list[int] = []
        for pseudo, center in zip(self.pseudopotentials, positions, strict=True):
            fp = _pseudopotential_fingerprint(pseudo)
            phase_np = np.exp(-1j * np.sum(full_vectors * center, axis=-1))
            species_idx = species_index_by_fp.get(fp)
            if species_idx is None:
                species_idx = len(species_pseudos)
                species_index_by_fp[fp] = species_idx
                species_pseudos.append(pseudo)
                species_phase_sums.append(phase_np.copy())
            else:
                species_phase_sums[species_idx] = (
                    species_phase_sums[species_idx] + phase_np
                )
            ion_species_indices.append(species_idx)
        self.species_pseudopotentials = tuple(species_pseudos)
        self.species_phases = tuple(
            mx.array(phase.astype(np.complex64)) for phase in species_phase_sums
        )
        self.ion_species_indices = tuple(ion_species_indices)

        if self.is_spin:
            assert spin_owned_by_channel is not None
            assert spin_occupied_band_counts is not None
            point_groups: tuple[tuple[PeriodicKPointResult, ...], ...] = tuple(
                zip(spin_owned_by_channel[0], spin_owned_by_channel[1], strict=True)
            )
            channel_active = tuple(occ > 0 for occ in spin_occupied_band_counts)
        else:
            point_groups = tuple((point,) for point in result.owned_kpoints)
            channel_active = (True,)

        points: list[_AnalyticKPoint] = []
        max_k_q = 0.0
        for group in point_groups:
            lead = group[0]
            active_vectors = lead.basis.active_shifted_vectors
            base_vectors_mx = (
                active_vectors
                if active_vectors.dtype == mx.float32
                else active_vectors.astype(mx.float32)
            )
            if self.pseudopotential_format != PseudopotentialFormat.GTH:
                base_vectors = np.asarray(base_vectors_mx, dtype=np.float64)
                if base_vectors.size:
                    point_q = float(
                        np.max(np.sqrt(np.sum(base_vectors**2, axis=1)))
                    )
                    max_k_q = max(max_k_q, point_q)
            channel_states: list[tuple[mx.array, mx.array]] = []
            for ch_point, is_active in zip(group, channel_active, strict=True):
                if not is_active:
                    continue
                state = ch_point.eigen._compact_coefficients
                if not isinstance(state, _CompactLaneState):
                    raise ValueError(
                        "analytic stress requires retained compact orbitals"
                    )
                channel_states.append(
                    (state.values, _occupations(ch_point, state.vector_count))
                )
            points.append(
                _AnalyticKPoint(
                    base_vectors=base_vectors_mx,
                    channel_states=tuple(channel_states),
                    integration_weight=float(lead.integration_weight),
                )
            )
        if not points:
            raise ValueError("analytic stress requires at least one owned k-point")
        self.points = tuple(points)

        if self.pseudopotential_format == PseudopotentialFormat.GTH:
            self.nonlocal_coupling, _ = _flattened_gth_coupling(
                self.pseudopotentials
            )
            self.species_upf_tables: tuple[_UPFRadialSplineTable, ...] = ()
            self.species_upf_blocks: tuple[
                tuple[tuple[int, tuple[int, ...], np.ndarray], ...],
                ...,
            ] = ()
        else:
            full_q_max = float(
                np.max(np.sqrt(np.sum(full_vectors**2, axis=-1)))
            )
            spline_q_max = (
                max(full_q_max, max_k_q) * _STRAIN_Q_MARGIN_SCALE
                + _STRAIN_Q_MARGIN_ADD
            )
            self.nonlocal_coupling, _proj_count, _group_count = _flattened_upf_coupling(
                self.pseudopotentials
            )
            self.species_upf_tables = tuple(
                _get_upf_radial_spline_table(
                    pseudo,
                    spline_q_max,
                    need_local=True,
                    need_nonlocal=True,
                    need_core=pseudo.core_charge_grid is not None,
                )
                for pseudo in self.species_pseudopotentials
            )
            self.species_upf_blocks = tuple(
                _upf_angular_blocks(pseudo)
                for pseudo in self.species_pseudopotentials
            )
        self._has_nonlocal = int(self.nonlocal_coupling.shape[0]) > 0
        self.entropy_correction = -(
            0.0
            if result.smearing_width_hartree is None
            else result.smearing_width_hartree * result.electronic_entropy
        )

    @property
    def term_names(self) -> tuple[str, ...]:
        """Return format-specific energy-term labels."""

        if self.pseudopotential_format == PseudopotentialFormat.GTH:
            return _ENERGY_TERM_NAMES_GTH
        return _ENERGY_TERM_NAMES_UPF

    def _chunk_phases(
        self,
        start: int,
        stop: int,
    ) -> tuple[tuple[mx.array, ...], ...]:
        """Build per-ion structure phases for one bounded k-point chunk."""

        if not self._has_nonlocal:
            return ()
        chunk: list[tuple[mx.array, ...]] = []
        for point in self.points[start:stop]:
            base_vectors = np.asarray(point.base_vectors, dtype=np.float64)
            chunk.append(
                tuple(
                    mx.array(
                        np.exp(-1j * (base_vectors @ center)).astype(np.complex64)
                    )
                    for center in self._positions
                )
            )
        return tuple(chunk)

    def _strain_geometry(
        self,
        strain: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        deformation = mx.eye(3) + strain
        volume_scale = _determinant_3x3(deformation)
        volume = self.base_volume * volume_scale
        reciprocal_deformation = mx.transpose(_inverse_3x3(deformation))
        return volume_scale, volume, reciprocal_deformation

    def _kpoint_chunk_terms(
        self,
        strain: mx.array,
        start: int,
        stop: int,
        *,
        chunk_phases: tuple[tuple[mx.array, ...], ...] | None = None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        _volume_scale, volume, reciprocal_deformation = self._strain_geometry(strain)
        kinetic = mx.array(0.0, dtype=mx.float32)
        nonlocal_term = mx.array(0.0, dtype=mx.float32)
        phases_list = (
            self._chunk_phases(start, stop)
            if self._has_nonlocal and chunk_phases is None
            else chunk_phases
        )
        for offset, point in enumerate(self.points[start:stop]):
            if not point.channel_states:
                continue
            vectors = _apply_3x3(point.base_vectors, reciprocal_deformation)
            q2, q = _safe_norm(vectors)
            channel_norms: list[mx.array] = []
            for coefficients, occupations in point.channel_states:
                probabilities = mx.abs(coefficients) ** 2
                norms = mx.sum(probabilities, axis=1)
                channel_norms.append(norms)
                kinetic = kinetic + point.integration_weight * mx.sum(
                    occupations
                    * mx.sum(probabilities * (0.5 * q2)[None, :], axis=1)
                    / norms
                )
            if not self._has_nonlocal:
                continue
            assert phases_list is not None
            phases = phases_list[offset]
            if self.pseudopotential_format == PseudopotentialFormat.GTH:
                beta = _nonlocal_gth_projectors(
                    phases,
                    vectors,
                    q,
                    volume,
                    self.pseudopotentials,
                )
            else:
                beta = _nonlocal_upf_projectors(
                    phases,
                    vectors,
                    q,
                    volume,
                    ion_species_indices=self.ion_species_indices,
                    species_upf_tables=self.species_upf_tables,
                    species_upf_blocks=self.species_upf_blocks,
                )
            for (coefficients, occupations), norms in zip(
                point.channel_states,
                channel_norms,
                strict=True,
            ):
                overlaps = _compensated_projector_overlaps(
                    beta,
                    coefficients,
                )
                mixed = mx.matmul(self.nonlocal_coupling, overlaps)
                expectations = mx.real(mx.sum(mx.conjugate(overlaps) * mixed, axis=0))
                nonlocal_term = nonlocal_term + point.integration_weight * mx.sum(
                    occupations * expectations / norms
                )
        return kinetic + nonlocal_term, (kinetic, nonlocal_term)

    def _strained_core_density_ref(self, g2: mx.array) -> mx.array:
        """Transform the strained UPF nonlinear core density at reference volume."""

        ref_volume = mx.array(self.base_volume, dtype=mx.float32)
        core_coeff = mx.zeros(g2.shape, dtype=mx.complex64)
        for table, phase in zip(
            self.species_upf_tables,
            self.species_phases,
            strict=True,
        ):
            if table.has_core:
                core_coeff = (
                    core_coeff + table.evaluate_core_mx(g2, ref_volume) * phase
                )
        return mx.real(mx.fft.ifftn(core_coeff * float(self.grid_size)))

    def _grid_terms(
        self,
        strain: mx.array,
    ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array]]:
        if _is_cpu_device():
            deform = mx.eye(3, dtype=mx.float64) + strain.astype(mx.float64)
            volume_scale = _determinant_3x3(deform)
            volume = self.base_volume * volume_scale
            reciprocal_deformation = mx.transpose(_inverse_3x3(deform))
            reciprocal_vectors64 = _apply_3x3(
                self.base_reciprocal_vectors.astype(mx.float64),
                reciprocal_deformation,
            )
            g2 = mx.sum(reciprocal_vectors64 * reciprocal_vectors64, axis=-1).astype(
                mx.float32
            )
            reciprocal_vectors = reciprocal_vectors64.astype(mx.float32)
        else:
            volume_scale, volume, reciprocal_deformation = self._strain_geometry(strain)
            reciprocal_vectors = _apply_3x3(
                self.base_reciprocal_vectors,
                reciprocal_deformation,
            )
            g2 = mx.sum(reciprocal_vectors * reciprocal_vectors, axis=-1)
        local_term = _local_energy_parseval(
            self.base_density_g,
            g2,
            volume,
            volume_scale,
            self.base_volume,
            self.grid_size,
            pseudopotential_format=self.pseudopotential_format,
            species_pseudopotentials=self.species_pseudopotentials,
            species_phases=self.species_phases,
            species_upf_tables=self.species_upf_tables,
        )
        hartree = _hartree_energy_parseval(
            self.base_density_g,
            g2,
            volume,
            volume_scale,
            self.grid_size,
        )
        if self.is_spin:
            assert self.base_spin_densities is not None
            half_core_scaled = None
            if self.has_nlcc:
                core_density_ref = self._strained_core_density_ref(g2)
                half_core_scaled = 0.5 * _scale_real_by_inv_volume(
                    core_density_ref,
                    volume_scale,
                )
            xc = _spin_xc_energy(
                self.functional,
                self.base_spin_densities,
                volume_scale,
                reciprocal_vectors,
                volume,
                self.grid_size,
                half_core_scaled=half_core_scaled,
            )
        else:
            if self.has_nlcc:
                core_density_ref = self._strained_core_density_ref(g2)
                xc_density = _scale_real_by_inv_volume(
                    self.base_density + core_density_ref,
                    volume_scale,
                )
                xc_density_g = mx.fft.fftn(xc_density)
            else:
                xc_density = _scale_real_by_inv_volume(self.base_density, volume_scale)
                xc_density_g = _scale_complex_by_inv_volume(
                    self.base_density_g,
                    volume_scale,
                )
            xc = _xc_energy_from_density_g(
                self.functional,
                xc_density,
                xc_density_g,
                reciprocal_vectors,
                volume,
                self.grid_size,
            )
        return local_term + hartree + xc, (local_term, hartree, xc)

    def energy_terms(self, strain: mx.array) -> _EnergyTerms:
        """Evaluate every strain-dependent frozen energy term."""

        _k_total, (kinetic, nonlocal_term) = self._kpoint_chunk_terms(
            strain,
            0,
            len(self.points),
        )
        _grid_total, (local_term, hartree, xc) = self._grid_terms(strain)
        ion_ewald = mx.array(self.ewald_energy, dtype=mx.float32)
        entropy = mx.array(self.entropy_correction, dtype=mx.float32)
        total = kinetic + local_term + nonlocal_term + hartree + xc + ion_ewald + entropy
        return _EnergyTerms(
            kinetic,
            local_term,
            nonlocal_term,
            hartree,
            xc,
            ion_ewald,
            entropy,
            total,
        )


def _evaluate_periodic_analytic_stress(
    system: PeriodicDFTSystem,
    result: PeriodicSCFResult,
    *,
    xc_functional: ExchangeCorrelationFunctional | ProductionSpinPBEExchangeCorrelation,
    mode: str,
    variational_energy_tolerance: float,
    frozen_reference: _PeriodicFrozenEnergyResult,
    spin_owned_by_channel: tuple[
        tuple[PeriodicKPointResult, ...],
        tuple[PeriodicKPointResult, ...],
    ]
    | None = None,
    spin_occupied_band_counts: tuple[int, int] | None = None,
) -> _PeriodicAnalyticStressEvaluation:
    """Differentiate one converged fixed-topology periodic free energy."""

    graph = _PeriodicAnalyticStressGraph(
        system,
        result,
        xc_functional,
        frozen_reference=frozen_reference,
        spin_owned_by_channel=spin_owned_by_channel,
        spin_occupied_band_counts=spin_occupied_band_counts,
    )
    zero = mx.zeros((3, 3), dtype=mx.float32)

    (grid_total, (local_term, hartree_term, xc_term)), grid_grad = mx.value_and_grad(
        graph._grid_terms
    )(zero)
    mx.eval(grid_total, local_term, hartree_term, xc_term, grid_grad)
    derivative = np.asarray(grid_grad, dtype=np.float64)

    kinetic_total = 0.0
    nonlocal_total = 0.0
    for start in range(0, len(graph.points), _KPOINT_AD_CHUNK_SIZE):
        stop = min(len(graph.points), start + _KPOINT_AD_CHUNK_SIZE)
        chunk_phases = graph._chunk_phases(start, stop) if graph._has_nonlocal else None
        (chunk_total, (chunk_kinetic, chunk_nonlocal)), chunk_grad = mx.value_and_grad(
            lambda strain, s=start, e=stop, cp=chunk_phases: graph._kpoint_chunk_terms(
                strain,
                s,
                e,
                chunk_phases=cp,
            )
        )(zero)
        mx.eval(chunk_total, chunk_kinetic, chunk_nonlocal, chunk_grad)
        del chunk_phases
        kinetic_total += float(chunk_kinetic)
        nonlocal_total += float(chunk_nonlocal)
        derivative = derivative + np.asarray(chunk_grad, dtype=np.float64)

    local_value = float(local_term)
    hartree_value = float(hartree_term)
    xc_value = float(xc_term)
    base_total = (
        kinetic_total
        + local_value
        + nonlocal_total
        + hartree_value
        + xc_value
        + graph.ewald_energy
        + graph.entropy_correction
    )
    correction = float(frozen_reference.total_energy) - base_total
    correction_per_electron = abs(correction) / system.electron_count
    if correction_per_electron > _MAX_STATIONARY_CALIBRATION_HARTREE_PER_ELECTRON:
        raise ValueError(
            "analytic stationary reference correction is too large: "
            f"{correction_per_electron:.6g} Hartree/electron"
        )
    calibrated_energy = base_total + correction
    term_values = (
        kinetic_total,
        local_value,
        nonlocal_total,
        hartree_value,
        xc_value,
        graph.ewald_energy,
        graph.entropy_correction,
        calibrated_energy,
    )
    energy_by_term = {
        name: float(value)
        for name, value in zip(graph.term_names, term_values, strict=True)
    }
    energy_by_term["stationary_reference_correction"] = correction
    base_error = abs(calibrated_energy - float(result.total_energy))
    if base_error > variational_energy_tolerance:
        raise ValueError(
            "analytic frozen energy differs from the converged SCF by "
            f"{base_error:.6g} Hartree"
        )
    raw = -derivative / graph.base_volume
    raw += periodic_ewald_stress(
        system.charges,
        system.positions,
        system.grid.cell,
    )
    symmetric = 0.5 * (raw + raw.T)
    pressure = float(np.trace(symmetric) / 3.0)
    if mode == "isotropic":
        stress = np.eye(3, dtype=np.float64) * pressure
    elif mode == "diagonal":
        stress = np.diag(np.diag(symmetric))
    elif mode == "symmetric":
        stress = symmetric
    else:
        raise ValueError("stress mode must be 'isotropic', 'diagonal', or 'symmetric'")
    return _PeriodicAnalyticStressEvaluation(
        stress=stress,
        pressure=pressure,
        energy_by_term=energy_by_term,
        base_energy_error=base_error,
    )
