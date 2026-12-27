"""Shared collinear spin metadata and density validation for periodic DFT."""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from mlx_atomistic.dft._compact import _CompactLaneState
from mlx_atomistic.dft._periodic_models import (
    PeriodicDFTSystem,
    PeriodicKPointResult,
    PeriodicSCFResult,
)
from mlx_atomistic.dft.xc import _float64_grid_integral


@dataclass(frozen=True)
class _ValidatedSpinChannelMetadata:
    """Validated metadata shared by collinear periodic force and band consumers."""

    owned_kpoints: tuple[PeriodicKPointResult, ...]
    cutoff_hartree: float
    occupied_band_counts: tuple[int, int] | None


def _is_real_float32_mx(value: object) -> bool:
    return isinstance(value, mx.array) and value.dtype == mx.float32


def _validate_real_density_metadata(
    raw: object,
    *,
    expected_shape: tuple[int, int, int],
    label: str,
    context: str = "periodic force system",
) -> None:
    if isinstance(raw, mx.array):
        if tuple(raw.shape) != expected_shape:
            msg = f"{label} shape does not match the {context}"
            raise ValueError(msg)
        if mx.issubdtype(raw.dtype, mx.complexfloating) or raw.dtype == mx.bool_:
            msg = f"{label} must be real-valued"
            raise ValueError(msg)
        return
    if isinstance(raw, np.ndarray):
        if tuple(raw.shape) != expected_shape:
            msg = f"{label} shape does not match the {context}"
            raise ValueError(msg)
        if not (
            np.issubdtype(raw.dtype, np.floating)
            or np.issubdtype(raw.dtype, np.integer)
        ):
            msg = f"{label} must be real-valued"
            raise ValueError(msg)
        return
    msg = f"{label} must be a real-valued MLX or NumPy array"
    raise ValueError(msg)


def _validated_real_density_array(
    raw: mx.array | np.ndarray,
    *,
    expected_count: float,
    dv: float,
    label: str,
    count_message: str,
    min_density_tolerance: float | None = None,
    count_tolerance: float = 1.0e-4,
) -> tuple[mx.array, float]:
    arr = raw if isinstance(raw, mx.array) else mx.array(raw)
    if mx.issubdtype(arr.dtype, mx.complexfloating) or arr.dtype == mx.bool_:
        msg = f"{label} must be real-valued"
        raise ValueError(msg)
    density = arr if arr.dtype == mx.float32 else arr.astype(mx.float32)
    density_finite = mx.all(mx.isfinite(density))
    if min_density_tolerance is None:
        mx.eval(density, density_finite)
        minimum = None
    else:
        minimum = mx.min(density)
        mx.eval(density, density_finite, minimum)
    if not bool(density_finite):
        msg = f"{label} is non-finite"
        raise ValueError(msg)
    if minimum is not None and float(minimum) < min_density_tolerance:
        msg = f"{label} must be nonnegative within numerical tolerance"
        raise ValueError(msg)
    integrated = _float64_grid_integral(density, dv)
    if not np.isclose(integrated, expected_count, rtol=0.0, atol=count_tolerance):
        raise ValueError(count_message)
    return density, integrated


def _validated_spin_channel_metadata(
    system: PeriodicDFTSystem,
    result: PeriodicSCFResult,
    *,
    cell_matrix: np.ndarray,
    context: str = "periodic forces",
    system_context: str = "periodic force system",
    require_compact_states: bool = True,
    require_consistent_cutoff: bool = False,
    require_integrated_magnetization: bool = False,
) -> _ValidatedSpinChannelMetadata:
    channels = result.spin_channels
    if len(channels) != 2 or tuple(ch.label for ch in channels) != ("up", "down"):
        msg = f"spin-polarized {context} require up and down spin channels"
        raise ValueError(msg)
    up, down = channels
    if not up.kpoints or len(up.kpoints) != len(down.kpoints):
        msg = "spin channels must have matching non-empty k-point inventories"
        raise ValueError(msg)
    cutoffs: list[float] = []
    for p_up, p_down in zip(up.kpoints, down.kpoints, strict=True):
        if (
            p_up.eigen.is_time_reversal_view != p_down.eigen.is_time_reversal_view
            or p_up.ownership_role != p_down.ownership_role
            or p_up.explicit_index != p_down.explicit_index
            or not np.allclose(
                p_up.reduced_kpoint,
                p_down.reduced_kpoint,
                rtol=0.0,
                atol=1.0e-12,
            )
            or not np.isfinite(p_up.weight)
            or not np.isfinite(p_down.weight)
            or p_up.weight < 0.0
            or not np.isclose(p_up.weight, p_down.weight, rtol=0.0, atol=1.0e-12)
            or not np.isfinite(p_up.integration_weight)
            or not np.isfinite(p_down.integration_weight)
            or p_up.integration_weight < 0.0
            or not np.isclose(
                p_up.integration_weight,
                p_down.integration_weight,
                rtol=0.0,
                atol=1.0e-12,
            )
            or p_up.basis.basis_fingerprint != p_down.basis.basis_fingerprint
            or p_up.basis.order_fingerprint != p_down.basis.order_fingerprint
            or p_up.basis.grid.shape != system.grid.shape
            or p_down.basis.grid.shape != system.grid.shape
            or not np.array_equal(
                np.asarray(p_up.basis.grid.cell.matrix, dtype=np.float64),
                cell_matrix,
            )
            or not np.array_equal(
                np.asarray(p_down.basis.grid.cell.matrix, dtype=np.float64),
                cell_matrix,
            )
        ):
            msg = "spin channels must share matching k-point metadata and bases"
            raise ValueError(msg)
        up_cutoff = float(p_up.basis.cutoff_hartree)
        down_cutoff = float(p_down.basis.cutoff_hartree)
        if require_consistent_cutoff and (
            not np.isfinite(up_cutoff)
            or up_cutoff <= 0.0
            or not np.isclose(up_cutoff, down_cutoff, rtol=0.0, atol=1.0e-12)
        ):
            msg = "spin channels must share a valid consistent plane-wave cutoff"
            raise ValueError(msg)
        cutoffs.append(up_cutoff)
    cutoff_array = np.asarray(cutoffs, dtype=np.float64)
    if require_consistent_cutoff and not np.allclose(
        cutoff_array,
        cutoff_array[0],
        rtol=0.0,
        atol=1.0e-12,
    ):
        msg = "periodic SCF result contains inconsistent plane-wave cutoffs"
        raise ValueError(msg)

    for channel in channels:
        _validate_real_density_metadata(
            channel.density,
            expected_shape=system.grid.shape,
            label=f"spin {channel.label} density",
            context=system_context,
        )
        if not np.isfinite(channel.electron_count) or channel.electron_count < -1.0e-4:
            msg = "spin channel electron count must be finite and non-negative"
            raise ValueError(msg)
    if not np.isclose(
        up.electron_count + down.electron_count,
        system.electron_count,
        rtol=0.0,
        atol=1.0e-4,
    ):
        msg = f"spin channel electron counts do not sum to the {system_context} electron count"
        raise ValueError(msg)
    if require_integrated_magnetization and (
        result.integrated_magnetization is None
        or not np.isfinite(result.integrated_magnetization)
    ):
        msg = "collinear spin SCF result is missing finite integrated_magnetization"
        raise ValueError(msg)
    if result.integrated_magnetization is not None and not np.isclose(
        up.electron_count - down.electron_count,
        result.integrated_magnetization,
        rtol=0.0,
        atol=1.0e-4,
    ):
        msg = "spin channel electron counts do not match the reported integrated magnetization"
        raise ValueError(msg)

    fixed_occupations = result.smearing_width_hartree is None
    expected_band_count: int | None = None
    owned: list[PeriodicKPointResult] = []
    occupied_counts: list[int] = []
    for channel in channels:
        target_electrons = 0
        if fixed_occupations:
            target_electrons = int(round(channel.electron_count))
            if (
                not np.isclose(
                    channel.electron_count,
                    target_electrons,
                    rtol=0.0,
                    atol=1.0e-4,
                )
                or target_electrons < 0
            ):
                msg = (
                    f"spin-polarized {context} require fixed integer "
                    "channel occupations"
                )
                raise ValueError(msg)
            occupied_counts.append(target_electrons)
        owned_weight = 0.0
        owned_electrons = 0.0
        owned_count = 0
        for point in channel.kpoints:
            eig_shape = tuple(point.eigen.eigenvalues.shape)
            if len(eig_shape) != 1 or eig_shape[0] <= 0:
                msg = f"{context} eigenvalues must be non-empty 1D arrays"
                raise ValueError(msg)
            eig_count = int(eig_shape[0])
            if expected_band_count is None:
                expected_band_count = eig_count
            elif eig_count != expected_band_count:
                msg = "spin channels must share a consistent band count across k-points"
                raise ValueError(msg)
            if not point.eigen.is_time_reversal_view:
                if require_compact_states:
                    compact = point.eigen._compact_coefficients
                    if not isinstance(compact, _CompactLaneState):
                        msg = f"{context} require compact occupied k-point states"
                        raise ValueError(msg)
                    if compact.vector_count != eig_count:
                        msg = f"{context} compact state band count must match eigenvalues"
                        raise ValueError(msg)
                if point.integration_weight <= 0.0:
                    msg = "owned k-point integration weights must be positive"
                    raise ValueError(msg)
                owned_weight += float(point.integration_weight)
                owned_count += 1
                owned.append(point)
            if point.occupations is None:
                msg = f"spin-polarized {context} require resolved channel occupations"
                raise ValueError(msg)
            occ_raw = np.asarray(point.occupations)
            if occ_raw.ndim != 1 or not (
                np.issubdtype(occ_raw.dtype, np.floating)
                or np.issubdtype(occ_raw.dtype, np.integer)
            ):
                msg = "spin channel occupations must be real numeric 1D vectors"
                raise ValueError(msg)
            if occ_raw.size != eig_count:
                msg = f"{context} occupations must match the retained band count"
                raise ValueError(msg)
            occ = occ_raw.astype(np.float64, copy=False)
            if not np.all(np.isfinite(occ)):
                msg = "spin channel occupations must be finite"
                raise ValueError(msg)
            if fixed_occupations:
                if target_electrons > eig_count:
                    msg = "spin channel electron count exceeds its band capacity"
                    raise ValueError(msg)
                if not (
                    np.all(occ[:target_electrons] == 1.0)
                    and np.all(occ[target_electrons:] == 0.0)
                ):
                    msg = (
                        f"spin-polarized {context} require fixed integer "
                        "channel occupations"
                    )
                    raise ValueError(msg)
            elif not np.all((occ >= -1.0e-6) & (occ <= 1.0 + 1.0e-6)):
                msg = "spin channel occupations must lie in [0, 1]"
                raise ValueError(msg)
            if not point.eigen.is_time_reversal_view:
                owned_electrons += float(point.integration_weight) * float(np.sum(occ))
        if owned_count == 0:
            msg = f"{context} require retained occupied k-point states"
            raise ValueError(msg)
        if not np.isclose(owned_weight, 1.0, rtol=0.0, atol=1.0e-4):
            msg = "spin channel k-point integration weights must sum to 1.0"
            raise ValueError(msg)
        if not np.isclose(
            owned_electrons,
            channel.electron_count,
            rtol=0.0,
            atol=1.0e-4,
        ):
            msg = "spin channel occupations do not match channel electron count"
            raise ValueError(msg)
    return _ValidatedSpinChannelMetadata(
        owned_kpoints=tuple(owned),
        cutoff_hartree=float(cutoff_array[0]),
        occupied_band_counts=(
            (occupied_counts[0], occupied_counts[1]) if fixed_occupations else None
        ),
    )


def _validated_periodic_spin_densities(
    system: PeriodicDFTSystem,
    result: PeriodicSCFResult,
    total_density: mx.array,
    *,
    min_density_tolerance: float | None = None,
    count_tolerance: float = 1.0e-4,
    check_magnetization_density: bool = False,
    system_context: str = "periodic force system",
) -> tuple[mx.array, mx.array]:
    """Validate collinear spin channel density arrays after memory preflight."""

    densities: list[mx.array] = []
    counts: list[float] = []
    for channel in result.spin_channels:
        channel_density, integrated = _validated_real_density_array(
            channel.density,
            expected_count=channel.electron_count,
            dv=system.grid.dv,
            label=f"spin {channel.label} density",
            count_message="spin channel density integral does not match its electron count",
            min_density_tolerance=min_density_tolerance,
            count_tolerance=count_tolerance,
        )
        densities.append(channel_density)
        counts.append(integrated)
    if not np.isclose(
        counts[0] + counts[1],
        system.electron_count,
        rtol=0.0,
        atol=count_tolerance,
    ):
        msg = f"spin channel electron counts do not sum to the {system_context} electron count"
        raise ValueError(msg)
    if result.integrated_magnetization is not None and not np.isclose(
        counts[0] - counts[1],
        result.integrated_magnetization,
        rtol=0.0,
        atol=count_tolerance,
    ):
        msg = "spin channel densities do not match the reported integrated magnetization"
        raise ValueError(msg)

    sum_error = mx.max(mx.abs((densities[0] + densities[1]) - total_density))
    if not check_magnetization_density:
        mx.eval(sum_error)
        if float(sum_error) > 1.0e-4:
            msg = "spin channel densities do not sum to the total SCF valence density"
            raise ValueError(msg)
        return densities[0], densities[1]

    raw_mag = result.magnetization_density
    if raw_mag is None:
        msg = "collinear spin SCF result is missing magnetization_density"
        raise ValueError(msg)
    mag_arr = raw_mag if isinstance(raw_mag, mx.array) else mx.array(raw_mag)
    if mx.issubdtype(mag_arr.dtype, mx.complexfloating) or mag_arr.dtype == mx.bool_:
        msg = "spin magnetization density must be real-valued"
        raise ValueError(msg)
    mag_density = mag_arr if mag_arr.dtype == mx.float32 else mag_arr.astype(mx.float32)
    mag_finite = mx.all(mx.isfinite(mag_density))
    diff_error = mx.max(mx.abs((densities[0] - densities[1]) - mag_density))
    mx.eval(sum_error, mag_density, mag_finite, diff_error)
    if float(sum_error) > 1.0e-4:
        msg = "spin channel densities do not sum to the total SCF valence density"
        raise ValueError(msg)
    if not bool(mag_finite):
        msg = "spin magnetization density is non-finite"
        raise ValueError(msg)
    if float(diff_error) > 1.0e-4:
        msg = "spin channel density difference does not match magnetization_density"
        raise ValueError(msg)
    if result.integrated_magnetization is not None:
        mag_integral = _float64_grid_integral(mag_density, system.grid.dv)
        if not np.isclose(
            mag_integral,
            result.integrated_magnetization,
            rtol=0.0,
            atol=count_tolerance,
        ):
            msg = "spin magnetization density integral does not match integrated_magnetization"
            raise ValueError(msg)
    return densities[0], densities[1]
