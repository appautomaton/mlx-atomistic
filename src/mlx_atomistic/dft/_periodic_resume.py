"""Periodic SCF checkpoint capture and resume validation."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import mlx.core as mx
import numpy as np

from mlx_atomistic.dft._compact import _CompactLaneState
from mlx_atomistic.dft._periodic_models import PeriodicKPointResult
from mlx_atomistic.dft._periodic_state import _PeriodicSCFContinuationState
from mlx_atomistic.dft.grids import RealSpaceGrid
from mlx_atomistic.dft.kpoints import TimeReversalOwnership, _independent_pair
from mlx_atomistic.dft.mixing import LinearMixer, PulayDIISMixer
from mlx_atomistic.dft.plane_wave import PlaneWaveBasis
from mlx_atomistic.dft.xc import _float64_grid_integral, _float64_grid_reductions


def _owned_device_copy(values: mx.array, *, dtype: mx.Dtype) -> mx.array:
    source = mx.array(values).astype(dtype)
    copied = (source + mx.zeros_like(source)).astype(dtype)
    mx.eval(copied)
    return copied


def _transferred_array(values: mx.array, *, dtype: mx.Dtype) -> mx.array:
    """Hand over an accepted array itself, because ``mx.array(values)`` would copy it."""
    if values.dtype != dtype:
        msg = f"accepted SCF state has dtype {values.dtype}, expected {dtype}"
        raise RuntimeError(msg)
    mx.eval(values)
    return values


def _continuation_state_from_boundary(
    *,
    completed_iteration: int,
    density: mx.array,
    owned_results: Sequence[PeriodicKPointResult],
    previous_energy: float,
    energy_by_term: dict[str, float],
    history: Sequence[dict[str, float | int | str | None]],
    mixer: LinearMixer | PulayDIISMixer,
    ownership: TimeReversalOwnership,
    lineage: tuple[str, ...],
    spin_densities: tuple[mx.array, mx.array] | None = None,
    down_owned_results: Sequence[PeriodicKPointResult] = (),
    magnetization_mixer: LinearMixer | None = None,
    max_array_bytes: int | None = None,
    started_with_density_and_orbitals: bool = False,
    copy: bool = True,
) -> _PeriodicSCFContinuationState:
    own = _owned_device_copy if copy else _transferred_array
    if max_array_bytes is not None:
        array_bytes = (1 + len(spin_densities or ())) * density.size * 4
        array_bytes += sum(
            result.eigen.eigenvalues.size * result.basis.active_count * 8
            for result in (*owned_results, *down_owned_results)
        )
        if isinstance(mixer, PulayDIISMixer):
            array_bytes += mixer._checkpoint_array_bytes()
        if array_bytes > max_array_bytes:
            msg = (
                f"periodic SCF continuation requires {array_bytes} array bytes, "
                f"exceeding the {max_array_bytes}-byte limit"
            )
            raise MemoryError(msg)
    owned_coefficients, owned_lanes = _capture_owned_results(owned_results, own)
    if spin_densities is None:
        down_owned_coefficients: tuple[tuple[int, mx.array], ...] = ()
        down_owned_lanes: tuple[dict[str, object], ...] = ()
        magnetization_mixer_state = None
    else:
        if magnetization_mixer is None:
            raise RuntimeError("spin checkpoint requires a magnetization mixer")
        down_owned_coefficients, down_owned_lanes = _capture_owned_results(
            down_owned_results, own
        )
        magnetization_mixer_state = magnetization_mixer._checkpoint_state(copy=copy)
    return _PeriodicSCFContinuationState(
        completed_iteration=completed_iteration,
        density=own(density, dtype=mx.float32),
        owned_coefficients=owned_coefficients,
        owned_lanes=owned_lanes,
        previous_energy=float(previous_energy),
        energy_by_term=dict(energy_by_term),
        history=tuple(dict(row) for row in history),
        mixer_state=mixer._checkpoint_state(copy=copy),
        ownership=ownership.to_dict(),
        lineage=lineage,
        spin_densities=(
            None
            if spin_densities is None
            else (
                own(spin_densities[0], dtype=mx.float32),
                own(spin_densities[1], dtype=mx.float32),
            )
        ),
        down_owned_coefficients=down_owned_coefficients,
        down_owned_lanes=down_owned_lanes,
        magnetization_mixer_state=magnetization_mixer_state,
        started_with_density_and_orbitals=started_with_density_and_orbitals,
    )


def _capture_owned_results(
    owned_results: Sequence[PeriodicKPointResult],
    own: Callable[..., mx.array],
) -> tuple[tuple[tuple[int, mx.array], ...], tuple[dict[str, object], ...]]:
    owned_coefficients: list[tuple[int, mx.array]] = []
    owned_lanes: list[dict[str, object]] = []
    for result in owned_results:
        if result.explicit_index is None:
            msg = "checkpoint state requires explicit owner indices"
            raise RuntimeError(msg)
        compact = result.eigen._compact_coefficients
        if not isinstance(compact, _CompactLaneState):
            msg = "checkpoint state requires compact owner coefficients"
            raise RuntimeError(msg)
        owned_coefficients.append(
            (
                result.explicit_index,
                own(compact.values, dtype=mx.complex64),
            )
        )
        owned_lanes.append(
            {
                "owner_index": result.explicit_index,
                "reduced_kpoint": list(result.reduced_kpoint),
                "active_count": result.basis.active_count,
                "basis_fingerprint": result.basis.basis_fingerprint,
                "basis_order_fingerprint": result.basis.order_fingerprint,
                "lane_id": result.basis.lane_id,
            }
        )
    return tuple(owned_coefficients), tuple(owned_lanes)


def _resume_ownership(
    rebuilt: TimeReversalOwnership,
    stored: dict[str, object],
) -> TimeReversalOwnership:
    if rebuilt.to_dict() == stored:
        return rebuilt
    stored_entries = stored.get("entries")
    if not isinstance(stored_entries, list) or len(stored_entries) != len(rebuilt.entries):
        msg = "periodic resume ownership payload is malformed"
        raise ValueError(msg)
    candidate = rebuilt
    for index, rebuilt_entry in enumerate(rebuilt.entries):
        stored_entry = stored_entries[index]
        if not isinstance(stored_entry, dict):
            msg = "periodic resume ownership entry is malformed"
            raise ValueError(msg)
        if (
            rebuilt_entry.role in {"owner", "partner"}
            and stored_entry.get("role") == "independent"
            and stored_entry.get("fallback_reason") == "initial_coefficients_time_reversal_mismatch"
        ):
            candidate = _independent_pair(
                candidate,
                index,
                "initial_coefficients_time_reversal_mismatch",
            )
    if candidate.to_dict() != stored:
        msg = "periodic resume ownership is not a valid stored fallback refinement"
        raise ValueError(msg)
    return candidate


def _validate_resume_metadata(
    state: _PeriodicSCFContinuationState,
    ownership: TimeReversalOwnership,
) -> None:
    if state.completed_iteration <= 0:
        msg = "periodic resume iteration must be positive"
        raise ValueError(msg)
    if state.ownership != ownership.to_dict():
        msg = "periodic resume ownership does not match the rebuilt topology"
        raise ValueError(msg)
    if len(state.history) != state.completed_iteration or any(
        row.get("iteration") != index for index, row in enumerate(state.history, start=1)
    ):
        msg = "periodic resume history does not match its iteration cursor"
        raise ValueError(msg)
    if not np.isfinite(state.previous_energy):
        msg = "periodic resume energy must be finite"
        raise ValueError(msg)
    if (
        not state.history
        or not np.isclose(
            float(state.history[-1]["total_energy_hartree"]),
            state.previous_energy,
            rtol=0.0,
            atol=1e-12,
        )
        or not np.isclose(
            float(state.energy_by_term.get("total", float("nan"))),
            state.previous_energy,
            rtol=0.0,
            atol=1e-12,
        )
    ):
        msg = "periodic resume energy state is internally inconsistent"
        raise ValueError(msg)


def _has_exact_shape_and_dtype(
    values: object,
    *,
    expected_shape: tuple[int, ...],
    mlx_dtype: mx.Dtype,
    numpy_dtype: np.dtype[object] | type[np.floating] | type[np.complexfloating],
) -> bool:
    if isinstance(values, mx.array):
        return tuple(values.shape) == expected_shape and values.dtype == mlx_dtype
    if isinstance(values, np.ndarray):
        return tuple(values.shape) == expected_shape and values.dtype == np.dtype(numpy_dtype)
    return False


def _validate_spin_resume_arrays(
    state: _PeriodicSCFContinuationState,
    *,
    grid: RealSpaceGrid,
) -> tuple[mx.array | np.ndarray, mx.array | np.ndarray]:
    if state.spin_densities is None or state.magnetization_mixer_state is None:
        raise ValueError("periodic spin resume payload is incomplete")
    if (
        not isinstance(state.spin_densities, (tuple, list))
        or len(state.spin_densities) != 2
    ):
        raise ValueError("periodic spin resume densities must contain two channels")
    if not _has_exact_shape_and_dtype(
        state.density,
        expected_shape=grid.shape,
        mlx_dtype=mx.float32,
        numpy_dtype=np.float32,
    ):
        raise ValueError("periodic resume density has incompatible shape or dtype")
    up_raw, down_raw = state.spin_densities
    if not (
        _has_exact_shape_and_dtype(
            up_raw,
            expected_shape=grid.shape,
            mlx_dtype=mx.float32,
            numpy_dtype=np.float32,
        )
        and _has_exact_shape_and_dtype(
            down_raw,
            expected_shape=grid.shape,
            mlx_dtype=mx.float32,
            numpy_dtype=np.float32,
        )
    ):
        raise ValueError("periodic spin resume densities have incompatible shape or dtype")
    return up_raw, down_raw


def _validate_mixer_arrays(
    state: _PeriodicSCFContinuationState,
    expected_shape: tuple[int, ...],
) -> None:
    """Check every history array by its metadata before anything is copied."""

    for values in (*state.mixer_state.densities, *state.mixer_state.residuals):
        if not _has_exact_shape_and_dtype(
            values,
            expected_shape=expected_shape,
            mlx_dtype=mx.float32,
            numpy_dtype=np.float32,
        ):
            raise ValueError("DIIS checkpoint arrays have incompatible shape or dtype")


def _restore_density(
    state: _PeriodicSCFContinuationState,
    *,
    grid: RealSpaceGrid,
    electron_count: float,
) -> mx.array:
    if not _has_exact_shape_and_dtype(
        state.density,
        expected_shape=grid.shape,
        mlx_dtype=mx.float32,
        numpy_dtype=np.float32,
    ):
        msg = "periodic resume density has incompatible shape or dtype"
        raise ValueError(msg)
    density = (
        state.density if isinstance(state.density, mx.array) else mx.array(state.density)
    )
    density_finite = mx.all(mx.isfinite(density))
    density_minimum = mx.min(density)
    mx.eval(density, density_finite, density_minimum)
    if not bool(density_finite) or float(density_minimum) < -1e-7:
        msg = "periodic resume density is non-finite, negative, or misnormalized"
        raise ValueError(msg)
    density_count = _float64_grid_integral(density, grid.dv)
    if abs(density_count - electron_count) > 1e-4:
        msg = "periodic resume density is non-finite, negative, or misnormalized"
        raise ValueError(msg)
    return _owned_device_copy(density, dtype=mx.float32)


def _expected_lane_identity(
    owner_index: int,
    basis: PlaneWaveBasis,
    ownership: TimeReversalOwnership,
) -> dict[str, object]:
    return {
        "owner_index": owner_index,
        "reduced_kpoint": list(ownership.entry_for(owner_index).reduced_kpoint),
        "active_count": basis.active_count,
        "basis_fingerprint": basis.basis_fingerprint,
        "basis_order_fingerprint": basis.order_fingerprint,
        "lane_id": basis.lane_id,
    }


def _validate_owner_lanes(
    coefficient_map: dict[int, mx.array],
    raw_coefficients: Sequence[tuple[int, mx.array]],
    raw_lanes: Sequence[dict[str, object]],
    *,
    bases: Sequence[PlaneWaveBasis],
    ownership: TimeReversalOwnership,
    band_count: int,
    down_channel: bool,
) -> None:
    if len(coefficient_map) != len(raw_coefficients) or set(coefficient_map) != set(
        ownership.owned_indices
    ):
        msg = (
            "periodic spin resume down-channel inventory is inconsistent"
            if down_channel
            else "periodic resume owner coefficient inventory is inconsistent"
        )
        raise ValueError(msg)
    lane_map = {
        int(lane["owner_index"]): lane
        for lane in raw_lanes
        if isinstance(lane, dict) and "owner_index" in lane
    }
    if len(lane_map) != len(raw_lanes) or set(lane_map) != set(ownership.owned_indices):
        msg = (
            "periodic spin resume down-channel lanes are inconsistent"
            if down_channel
            else "periodic resume owner lane inventory is inconsistent"
        )
        raise ValueError(msg)
    for owner_index in ownership.owned_indices:
        basis = bases[owner_index]
        if lane_map[owner_index] != _expected_lane_identity(owner_index, basis, ownership):
            msg = (
                "periodic spin resume down-channel lane identity differs"
                if down_channel
                else "periodic resume owner lane identity does not match rebuilt bases"
            )
            raise ValueError(msg)
        if not _has_exact_shape_and_dtype(
            coefficient_map[owner_index],
            expected_shape=(band_count, basis.active_count),
            mlx_dtype=mx.complex64,
            numpy_dtype=np.complex64,
        ):
            msg = (
                "periodic spin resume down coefficients are incompatible"
                if down_channel
                else "periodic resume owner coefficients have incompatible shape or dtype"
            )
            raise ValueError(msg)


def _copy_owner_states(
    coefficient_map: dict[int, mx.array],
    *,
    bases: Sequence[PlaneWaveBasis],
    ownership: TimeReversalOwnership,
    error_message: str,
) -> dict[int, _CompactLaneState]:
    previous_states: dict[int, _CompactLaneState] = {}
    finite_checks: list[mx.array] = []
    for owner_index in ownership.owned_indices:
        basis = bases[owner_index]
        copied = _owned_device_copy(coefficient_map[owner_index], dtype=mx.complex64)
        finite_checks.append(mx.all(mx.isfinite(copied)))
        previous_states[owner_index] = basis._state_from_compact(copied)
    mx.eval(*finite_checks)
    if not all(bool(finite) for finite in finite_checks):
        raise ValueError(error_message)
    return previous_states


def _restore_owner_states(
    state: _PeriodicSCFContinuationState,
    *,
    bases: Sequence[PlaneWaveBasis],
    ownership: TimeReversalOwnership,
    band_count: int,
) -> dict[int, _CompactLaneState]:
    coefficient_map = state.coefficient_map
    _validate_owner_lanes(
        coefficient_map,
        state.owned_coefficients,
        state.owned_lanes,
        bases=bases,
        ownership=ownership,
        band_count=band_count,
        down_channel=False,
    )
    return _copy_owner_states(
        coefficient_map,
        bases=bases,
        ownership=ownership,
        error_message="periodic resume owner coefficients must be finite",
    )


def _restore_down_owner_states(
    state: _PeriodicSCFContinuationState,
    *,
    bases: Sequence[PlaneWaveBasis],
    ownership: TimeReversalOwnership,
    band_count: int,
) -> dict[int, _CompactLaneState]:
    coefficient_map = state.down_coefficient_map
    _validate_owner_lanes(
        coefficient_map,
        state.down_owned_coefficients,
        state.down_owned_lanes,
        bases=bases,
        ownership=ownership,
        band_count=band_count,
        down_channel=True,
    )
    return _copy_owner_states(
        coefficient_map,
        bases=bases,
        ownership=ownership,
        error_message="periodic spin resume down coefficients must be finite",
    )


def _restore_continuation_state(
    state: _PeriodicSCFContinuationState,
    *,
    bases: Sequence[PlaneWaveBasis],
    ownership: TimeReversalOwnership,
    band_count: int,
    grid: RealSpaceGrid,
    electron_count: float,
    mixer: LinearMixer | PulayDIISMixer,
    mixer_shape: tuple[int, ...] | None = None,
) -> tuple[
    mx.array,
    dict[int, _CompactLaneState],
    float,
    list[dict[str, float | int | str | None]],
    dict[str, float],
]:
    _validate_resume_metadata(state, ownership)
    _validate_owner_lanes(
        state.coefficient_map,
        state.owned_coefficients,
        state.owned_lanes,
        bases=bases,
        ownership=ownership,
        band_count=band_count,
        down_channel=False,
    )
    density = _restore_density(state, grid=grid, electron_count=electron_count)
    previous_states = _restore_owner_states(
        state,
        bases=bases,
        ownership=ownership,
        band_count=band_count,
    )
    mixer._restore_checkpoint_state(
        state.mixer_state,
        expected_shape=grid.shape if mixer_shape is None else mixer_shape,
    )
    return (
        density,
        previous_states,
        float(state.previous_energy),
        [dict(row) for row in state.history],
        dict(state.energy_by_term),
    )


def _restore_spin_continuation_state(
    state: _PeriodicSCFContinuationState,
    *,
    up_bases: Sequence[PlaneWaveBasis],
    down_bases: Sequence[PlaneWaveBasis],
    ownership: TimeReversalOwnership,
    band_count: int,
    grid: RealSpaceGrid,
    electron_count: float,
    expected_magnetization: float | None,
    mixer: LinearMixer | PulayDIISMixer,
    magnetization_mixer: LinearMixer,
    mixer_shape: tuple[int, ...] | None = None,
) -> tuple[
    mx.array,
    tuple[dict[int, _CompactLaneState], dict[int, _CompactLaneState]],
    tuple[mx.array, mx.array],
    float,
    list[dict[str, float | int | str | None]],
    dict[str, float],
]:
    up_raw, down_raw = _validate_spin_resume_arrays(state, grid=grid)
    if isinstance(state, _PeriodicSCFContinuationState):
        _validate_mixer_arrays(state, grid.shape if mixer_shape is None else mixer_shape)
        _validate_owner_lanes(
            state.down_coefficient_map,
            state.down_owned_coefficients,
            state.down_owned_lanes,
            bases=down_bases,
            ownership=ownership,
            band_count=band_count,
            down_channel=True,
        )
    density, up_states, previous_energy, history, energy_terms = (
        _restore_continuation_state(
            state,
            bases=up_bases,
            ownership=ownership,
            band_count=band_count,
            grid=grid,
            electron_count=electron_count,
            mixer=mixer,
            mixer_shape=mixer_shape,
        )
    )
    up = _owned_device_copy(up_raw, dtype=mx.float32)
    down = _owned_device_copy(down_raw, dtype=mx.float32)
    finite = (
        mx.all(mx.isfinite(up))
        & mx.all(mx.isfinite(down))
        & (mx.min(up) >= 0.0)
        & (mx.min(down) >= 0.0)
    )
    total_error = mx.max(mx.abs((up + down) - density))
    mx.eval(finite, total_error)
    if not bool(finite) or float(total_error) > 2.0e-6:
        raise ValueError("periodic spin resume densities violate charge or moment")
    up_count, down_count = _float64_grid_reductions(
        grid.dv,
        (up, None),
        (down, None),
    )
    observed_total = up_count + down_count
    observed_moment = up_count - down_count
    if abs(observed_total - electron_count) > 1.0e-4 or (
        expected_magnetization is not None
        and abs(observed_moment - expected_magnetization) > 1.0e-4
    ):
        raise ValueError("periodic spin resume densities violate charge or moment")
    down_states = _restore_down_owner_states(
        state,
        bases=down_bases,
        ownership=ownership,
        band_count=band_count,
    )
    magnetization_mixer._restore_checkpoint_state(
        state.magnetization_mixer_state,
        expected_shape=grid.shape,
    )
    return (
        density,
        (up_states, down_states),
        (up, down),
        previous_energy,
        history,
        energy_terms,
    )
