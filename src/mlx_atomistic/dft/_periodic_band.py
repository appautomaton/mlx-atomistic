"""Fixed-density periodic band-structure execution."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from time import perf_counter

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.dft._compact import (
    _CompactBatchPolicy,
    _CompactLaneState,
    _remap_initial_coefficients,
)
from mlx_atomistic.dft._memory import (
    _active_plane_wave_bound,
    _bounded_dft_allocator,
    _compact_davidson_bytes,
    _compact_projector_bytes,
)
from mlx_atomistic.dft._periodic_davidson import (
    _DavidsonEngine,
    _DavidsonEngineResult,
    _DavidsonLaneRequest,
    _initial_coefficients,
)
from mlx_atomistic.dft._periodic_davidson_scheduler import _DavidsonScheduler
from mlx_atomistic.dft._periodic_execution import _detached_failure
from mlx_atomistic.dft._periodic_hamiltonian import PeriodicKohnShamOperator
from mlx_atomistic.dft._periodic_models import (
    PeriodicBandPointResult,
    PeriodicBandStructureResult,
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicEigenResult,
    PeriodicFrozenDensity,
    PeriodicSCFResult,
    PeriodicSpinBandChannelEnergies,
    PeriodicSpinBandEnergiesResult,
)
from mlx_atomistic.dft._periodic_orthonormalization import _DAVIDSON_RANK_POLICY
from mlx_atomistic.dft._periodic_pseudopotential_runtime import (
    _has_upf_nlcc,
    _periodic_local_potential_grid,
    _periodic_nonlocal_operator,
    _validate_periodic_upf_nlcc_execution,
)
from mlx_atomistic.dft._periodic_spin_validation import (
    _validate_real_density_metadata,
    _validated_periodic_spin_densities,
    _validated_real_density_array,
    _validated_spin_channel_metadata,
)
from mlx_atomistic.dft._runtime_observer import RuntimeObserver
from mlx_atomistic.dft.gga import ProductionPBEExchangeCorrelation
from mlx_atomistic.dft.grids import ReciprocalGrid
from mlx_atomistic.dft.kpoints import BandPath, KPoint
from mlx_atomistic.dft.periodic_gth import _ProjectorCache
from mlx_atomistic.dft.periodic_upf import (
    _build_frozen_nlcc_core_admitted,
    _FrozenNLCCCore,
    _nlcc_core_density_plan,
)
from mlx_atomistic.dft.plane_wave import PlaneWaveBasis
from mlx_atomistic.dft.potentials import hartree_potential
from mlx_atomistic.dft.spin_gga import (
    _PRODUCTION_SPIN_PBE_CONTRACT_ID,
    ProductionSpinPBEExchangeCorrelation,
)
from mlx_atomistic.dft.xc import (
    ExchangeCorrelationFunctional,
    _float64_grid_integral,
)

_BAND_WAVE_SIZE = 8
_BAND_POLICY = _CompactBatchPolicy(batch_cap=_BAND_WAVE_SIZE, shape_policy="finite-buckets")
_BAND_WARM_START_MAX_DISTANCE = 0.15


@dataclass(frozen=True)
class _PeriodicBandSource:
    density: mx.array
    cutoff_hartree: float
    electron_count: float
    kind: str
    system_fingerprint: str | None


def _source_from_scf(
    system: PeriodicDFTSystem,
    source: PeriodicSCFResult,
) -> _PeriodicBandSource:
    if not source.converged:
        msg = "periodic band structure requires a converged SCF result"
        raise ValueError(msg)
    if not source.kpoints:
        msg = "periodic SCF result has no k-point basis metadata"
        raise ValueError(msg)
    if any(
        point.basis.grid.shape != system.grid.shape
        or not np.array_equal(
            np.asarray(point.basis.grid.cell.matrix, dtype=np.float64),
            np.asarray(system.grid.cell.matrix, dtype=np.float64),
        )
        for point in source.kpoints
    ):
        msg = "periodic SCF result basis grid and cell must match the system"
        raise ValueError(msg)
    cutoffs = np.asarray(
        [point.basis.cutoff_hartree for point in source.kpoints],
        dtype=np.float64,
    )
    if not np.allclose(cutoffs, cutoffs[0], rtol=0.0, atol=1e-12):
        msg = "periodic SCF result contains inconsistent plane-wave cutoffs"
        raise ValueError(msg)
    return _PeriodicBandSource(
        density=source.density,
        cutoff_hartree=float(cutoffs[0]),
        electron_count=float(source.electron_count),
        kind="scf_result",
        system_fingerprint=source.system_fingerprint,
    )


def _is_complex_density(value: object) -> bool:
    if isinstance(value, mx.array):
        return bool(mx.issubdtype(value.dtype, mx.complexfloating))
    return bool(np.iscomplexobj(value))


def _is_real_float32_mx(value: object) -> bool:
    return isinstance(value, mx.array) and value.dtype == mx.float32


def _normalized_band_source_metadata(
    system: PeriodicDFTSystem,
    source: PeriodicSCFResult | PeriodicFrozenDensity,
) -> _PeriodicBandSource:
    if isinstance(source, PeriodicSCFResult):
        normalized = _source_from_scf(system, source)
    elif isinstance(source, PeriodicFrozenDensity):
        normalized = _PeriodicBandSource(
            density=source.density,
            cutoff_hartree=source.cutoff_hartree,
            electron_count=source.electron_count,
            kind="frozen_density",
            system_fingerprint=source.system_fingerprint,
        )
    else:
        msg = "source must be PeriodicSCFResult or PeriodicFrozenDensity"
        raise TypeError(msg)
    return _validated_band_source_metadata(system, normalized)


def _validated_band_source_metadata(
    system: PeriodicDFTSystem,
    source: _PeriodicBandSource,
) -> _PeriodicBandSource:
    if source.system_fingerprint is None:
        if _has_upf_nlcc(system.pseudopotentials):
            msg = (
                "periodic UPF NLCC band structure requires an exact "
                "system_fingerprint on frozen density"
            )
            raise ValueError(msg)
        if not system.is_homogeneous:
            msg = "multi-element frozen density requires an exact system fingerprint"
            raise ValueError(msg)
    elif source.system_fingerprint != system.fingerprint:
        msg = "frozen density pseudopotential assignment must match the periodic system"
        raise ValueError(msg)
    if _is_complex_density(source.density):
        msg = "frozen density must be real-valued"
        raise ValueError(msg)
    if tuple(source.density.shape) != system.grid.shape:
        msg = "frozen density shape must match system.grid.shape"
        raise ValueError(msg)
    if not np.isclose(
        source.electron_count,
        system.electron_count,
        rtol=0.0,
        atol=1e-4,
    ):
        msg = "frozen density electron count must match the periodic system"
        raise ValueError(msg)
    return source


def _validated_band_density_array(
    system: PeriodicDFTSystem,
    source: _PeriodicBandSource,
) -> mx.array:
    if _is_complex_density(source.density):
        msg = "frozen density must be real-valued"
        raise ValueError(msg)
    density = (
        source.density
        if _is_real_float32_mx(source.density)
        else mx.array(source.density, dtype=mx.float32)
    )
    finite = mx.all(mx.isfinite(density))
    minimum = mx.min(density)
    mx.eval(density, finite, minimum)
    if not bool(finite):
        msg = "frozen density must contain only finite values"
        raise ValueError(msg)
    if float(minimum) < -1e-6:
        msg = "frozen density must be nonnegative within numerical tolerance"
        raise ValueError(msg)
    integrated = _float64_grid_integral(density, system.grid.dv)
    count_tolerance = max(1e-4, 1e-5 * source.electron_count)
    if not np.isclose(
        integrated,
        source.electron_count,
        rtol=0.0,
        atol=count_tolerance,
    ):
        msg = "frozen density integral does not match its electron count"
        raise ValueError(msg)
    return density


def _normalized_band_source(
    system: PeriodicDFTSystem,
    source: PeriodicSCFResult | PeriodicFrozenDensity,
) -> _PeriodicBandSource:
    normalized = _normalized_band_source_metadata(system, source)
    return _validated_band_source(system, normalized)


def _validated_band_source(
    system: PeriodicDFTSystem,
    source: _PeriodicBandSource,
) -> _PeriodicBandSource:
    checked = _validated_band_source_metadata(system, source)
    density = _validated_band_density_array(system, checked)
    return _PeriodicBandSource(
        density=density,
        cutoff_hartree=checked.cutoff_hartree,
        electron_count=checked.electron_count,
        kind=checked.kind,
        system_fingerprint=checked.system_fingerprint,
    )


def _periodic_band_density_source(
    system: PeriodicDFTSystem,
    source: PeriodicSCFResult | PeriodicFrozenDensity,
) -> tuple[mx.array, float, float, str]:
    """Validate and normalize one frozen-density source."""

    normalized = _normalized_band_source(system, source)
    return (
        normalized.density,
        normalized.cutoff_hartree,
        normalized.electron_count,
        normalized.kind,
    )


def _deduplicate_band_path(
    band_path: BandPath,
) -> tuple[list[int], dict[int, int]]:
    unique_indices: list[int] = []
    first_by_vector: dict[tuple[float, float, float], int] = {}
    reuse_source_by_index: dict[int, int] = {}
    for point_index, point in enumerate(band_path.points):
        first = first_by_vector.get(point.vector)
        if first is None:
            first_by_vector[point.vector] = point_index
            unique_indices.append(point_index)
        else:
            reuse_source_by_index[point_index] = first
    return unique_indices, reuse_source_by_index


def _matching_retained_nlcc_core(
    system: PeriodicDFTSystem,
    source: object,
    *,
    has_nlcc: bool,
) -> _FrozenNLCCCore | None:
    if (
        has_nlcc
        and isinstance(source, PeriodicSCFResult)
        and source._retained_nlcc_core is not None
        and source._retained_nlcc_core.matches(
            system.pseudopotentials,
            cell_matrix=np.asarray(system.grid.cell.matrix, dtype=np.float64),
            grid_shape=system.grid.shape,
            positions=system.positions,
        )
    ):
        return source._retained_nlcc_core
    return None


def _warm_start_trial_state(
    point: KPoint,
    basis: PlaneWaveBasis,
    previous_states: list[tuple[np.ndarray, _CompactLaneState]],
    *,
    solved_bands: int,
    max_subspace_size: int,
) -> _CompactLaneState:
    if previous_states:
        vector = np.asarray(point.vector, dtype=np.float64)
        nearest_distance, nearest_state = min(
            (
                float(np.linalg.norm(vector - prev_vector)),
                prev_state,
            )
            for prev_vector, prev_state in previous_states
        )
        if nearest_distance <= _BAND_WARM_START_MAX_DISTANCE:
            remapped = _remap_initial_coefficients(nearest_state, basis._layout)
            try:
                rank = _DAVIDSON_RANK_POLICY.orthonormalize(
                    remapped.values,
                    required_count=solved_bands,
                    max_count=min(
                        max_subspace_size,
                        basis.active_count,
                    ),
                )
            except ValueError:
                pass
            else:
                return basis._state_from_compact(rank.values)
    return _initial_coefficients(basis, solved_bands)


def _emit_band_kpoint_started(
    observer: RuntimeObserver | None,
    point_index: int,
    point: KPoint,
    *,
    point_count: int,
    channel: str | None = None,
) -> None:
    if observer is None:
        return
    fields: dict[str, object] = {
        "status": "started",
        "point_index": point_index,
        "point_count": point_count,
        "reduced_kpoint": list(point.vector),
    }
    if channel is not None:
        fields["channel"] = channel
    observer.emit("band_kpoint", **fields)


def _emit_band_kpoint_completed(
    observer: RuntimeObserver | None,
    point_index: int,
    *,
    iterations: int,
    worst_residual: float,
    reused_from_point_index: int | None = None,
    channel: str | None = None,
) -> None:
    if observer is None:
        return
    fields: dict[str, object] = {
        "status": "completed",
        "point_index": point_index,
        "iterations": iterations,
        "worst_residual": worst_residual,
    }
    if channel is not None:
        fields["channel"] = channel
    if reused_from_point_index is not None:
        fields["reused_from_point_index"] = reused_from_point_index
    observer.emit("band_kpoint", **fields)


def _build_shared_local_and_hartree(
    system: PeriodicDFTSystem,
    valence_density: mx.array,
    *,
    cutoff_hartree: float,
    has_nlcc: bool,
    retained_nlcc_core: _FrozenNLCCCore | None,
    nlcc_groups: list[tuple[object, list[int], np.ndarray]] | None,
    lane_label: str,
) -> tuple[ReciprocalGrid, mx.array, _FrozenNLCCCore | None]:
    reciprocal = ReciprocalGrid.from_real_space(system.grid)
    gamma_basis = PlaneWaveBasis(
        system.grid,
        cutoff_hartree,
        reciprocal_grid=reciprocal,
        lane_label=lane_label,
    )
    local_potential = _periodic_local_potential_grid(
        system.pseudopotentials,
        gamma_basis,
        system.positions,
        allow_nlcc=has_nlcc,
    )
    hartree = hartree_potential(valence_density, system.grid)
    shared_potential = local_potential + hartree
    core: _FrozenNLCCCore | None = None
    if has_nlcc:
        core = retained_nlcc_core
        if core is None:
            core = _build_frozen_nlcc_core_admitted(
                system.pseudopotentials,
                gamma_basis,
                system.positions,
                groups=nlcc_groups,
            )
    return reciprocal, shared_potential, core


def _build_wave_operators(
    system: PeriodicDFTSystem,
    band_path: BandPath,
    wave_indices: list[int],
    *,
    cutoff_hartree: float,
    solved_bands: int,
    reciprocal: ReciprocalGrid,
    projector_cache: _ProjectorCache,
    has_nlcc: bool,
    lane_prefix: str,
) -> tuple[dict[int, PlaneWaveBasis], dict[int, object]]:
    bases_by_index: dict[int, PlaneWaveBasis] = {}
    nonlocal_by_index: dict[int, object] = {}
    for point_index in wave_indices:
        point = band_path.points[point_index]
        basis = PlaneWaveBasis.from_reduced_kpoint(
            system.grid,
            cutoff_hartree,
            point.vector,
            reciprocal_grid=reciprocal,
            lane_label=f"{lane_prefix}:{point_index}",
        )
        if solved_bands > basis.active_count:
            msg = (
                f"n_bands plus guard_bands={solved_bands} exceeds active "
                f"basis size {basis.active_count} at path point {point_index}"
            )
            raise ValueError(msg)
        bases_by_index[point_index] = basis
        nonlocal_by_index[point_index] = _periodic_nonlocal_operator(
            system.pseudopotentials,
            basis,
            system.positions,
            cache=projector_cache,
            allow_nlcc=has_nlcc,
        )
    return bases_by_index, nonlocal_by_index


def _detached_channel_failure(
    error: Exception,
    *,
    channel: str,
    point_index: int,
) -> Exception:
    detached = _detached_failure(error)
    text = str(detached)
    if f"spin {channel}" in text:
        return detached
    prefixed = (
        f"periodic spin band eigensolve failed for spin {channel} "
        f"at path point {point_index}: {text}"
    )
    try:
        wrapped = type(detached)(prefixed)
    except Exception:
        wrapped = RuntimeError(prefixed)
    wrapped.__traceback__ = None
    wrapped.__context__ = None
    wrapped.__cause__ = None
    return wrapped


def _solve_channel_wave(
    band_path: BandPath,
    wave_indices: list[int],
    bases_by_index: dict[int, PlaneWaveBasis],
    nonlocal_by_index: dict[int, object],
    *,
    effective_potential: mx.array,
    solved_bands: int,
    solver_config: PeriodicDavidsonConfig,
    observer: RuntimeObserver | None,
    previous_states: list[tuple[np.ndarray, _CompactLaneState]],
    channel: str | None = None,
) -> tuple[_DavidsonEngineResult, dict[int, str], float]:
    requests: list[_DavidsonLaneRequest] = []
    lane_by_point: dict[int, str] = {}
    point_by_lane: dict[str, int] = {}
    point_count = len(band_path.points)
    for point_index in wave_indices:
        point = band_path.points[point_index]
        basis = bases_by_index[point_index]
        operator = PeriodicKohnShamOperator._from_shared_potential(
            basis,
            effective_potential,
            nonlocal_by_index[point_index],
            observer,
        )
        trial = _warm_start_trial_state(
            point,
            basis,
            previous_states,
            solved_bands=solved_bands,
            max_subspace_size=solver_config.max_subspace_size,
        )
        lane_id = (
            basis._layout.lane_id
            if channel is None
            else f"{basis._layout.lane_id}:{channel}"
        )
        lane_by_point[point_index] = lane_id
        point_by_lane[lane_id] = point_index
        _emit_band_kpoint_started(
            observer,
            point_index,
            point,
            point_count=point_count,
            channel=channel,
        )
        requests.append(
            _DavidsonLaneRequest(
                lane_id=lane_id,
                operator=operator,
                n_bands=solved_bands,
                config=solver_config,
                trial=trial,
                observer=observer,
                trial_is_orthonormal=True,
            )
        )
    engine = _DavidsonEngine(scheduler=_DavidsonScheduler(policy=_BAND_POLICY))
    previous_states.clear()
    start = perf_counter()
    outcome = engine.solve(requests)
    elapsed_ms = (perf_counter() - start) * 1000.0
    if outcome.failures:
        first_failed = next(
            lane_req.lane_id
            for lane_req in requests
            if lane_req.lane_id in outcome.failures
        )
        failure = outcome.failures[first_failed]
        if channel is None:
            raise _detached_failure(failure) from None
        raise _detached_channel_failure(
            failure,
            channel=channel,
            point_index=point_by_lane[first_failed],
        ) from None
    return outcome, lane_by_point, elapsed_ms


def _extract_and_validate_spin_energies(
    request: _PeriodicSpinBandRequest,
    channel_label: str,
    point_index: int,
    raw_eigen: PeriodicEigenResult,
) -> _SolvedChannelBandPoint:
    eigenvalues = mx.contiguous(raw_eigen.eigenvalues[: request.requested_bands])
    residuals = mx.contiguous(raw_eigen.residuals[: request.requested_bands])
    values_finite = mx.all(mx.isfinite(eigenvalues))
    residuals_finite = mx.all(mx.isfinite(residuals))
    worst_residual = mx.max(residuals)
    mx.eval(eigenvalues, residuals, values_finite, residuals_finite, worst_residual)
    if not bool(values_finite) or not bool(residuals_finite):
        msg = (
            "periodic spin band eigensolve is non-finite "
            f"for spin {channel_label} at path point {point_index}"
        )
        raise RuntimeError(msg)
    worst = float(worst_residual)
    converged = (
        raw_eigen.converged
        if not request.guard_bands
        else worst <= request.solver_config.tolerance
    )
    if not converged:
        msg = (
            "periodic spin band eigensolve did not converge "
            f"for spin {channel_label} at path point {point_index}, "
            f"worst residual={worst:.6e}"
        )
        raise RuntimeError(msg)
    return _SolvedChannelBandPoint(
        eigenvalues=eigenvalues,
        residuals=residuals,
        iterations=raw_eigen.iterations,
        worst_residual=worst,
    )


def _solve_spin_channel_wave(
    request: _PeriodicSpinBandRequest,
    wave_indices: list[int],
    bases_by_index: dict[int, PlaneWaveBasis],
    nonlocal_by_index: dict[int, object],
    *,
    channel_label: str,
    effective_potential: mx.array,
    previous_states: list[tuple[np.ndarray, _CompactLaneState]],
    keep_warm: bool,
) -> tuple[
    dict[int, _SolvedChannelBandPoint],
    list[tuple[np.ndarray, _CompactLaneState]],
    float,
]:
    outcome, lane_by_point, elapsed_ms = _solve_channel_wave(
        request.band_path,
        wave_indices,
        bases_by_index,
        nonlocal_by_index,
        effective_potential=effective_potential,
        solved_bands=request.solved_bands,
        solver_config=request.solver_config,
        observer=request.observer,
        previous_states=previous_states,
        channel=channel_label,
    )
    channel_results: dict[int, _SolvedChannelBandPoint] = {}
    next_warm_states: list[tuple[np.ndarray, _CompactLaneState]] = []
    for point_index in wave_indices:
        point = request.band_path.points[point_index]
        raw_eigen = outcome.result_for(lane_by_point[point_index])
        if keep_warm and isinstance(
            raw_eigen._compact_coefficients,
            _CompactLaneState,
        ):
            next_warm_states.append(
                (
                    np.asarray(point.vector, dtype=np.float64),
                    raw_eigen._compact_coefficients,
                )
            )
        channel_results[point_index] = _extract_and_validate_spin_energies(
            request,
            channel_label,
            point_index,
            raw_eigen,
        )
    return channel_results, next_warm_states, elapsed_ms


def _spin_band_workspace_bytes(
    request: _PeriodicSpinBandRequest,
    *,
    nlcc_plan_bytes: int,
) -> int:
    """Compute preflight admission bytes before O(path) staging or allocation."""

    grid = request.system.grid
    grid_size = grid.size
    point_count = len(request.band_path.points)
    active = _active_plane_wave_bound(grid, request.cutoff_hartree)
    wave_size = min(_BAND_WAVE_SIZE, point_count)
    wave = (active,) * wave_size

    # ReciprocalGrid stores float32 vectors (3), g2 (1), bool zero_mask (1 B),
    # and int32 integer_g (3).
    reciprocal_bytes = (3 * 4 + 4 + 1 + 3 * 4) * grid_size
    # Both spin effective potentials persist across waves.
    persistent_potential_bytes = 2 * 4 * grid_size

    raw_arrays = (
        request.source.density,
        request.source.spin_channels[0].density,
        request.source.spin_channels[1].density,
        request.source.magnetization_density,
    )
    density_copy_bytes = sum(
        0 if _is_real_float32_mx(raw) else 4 * grid_size for raw in raw_arrays
    )
    # Sum and difference consistency checks on the real-space grid.
    density_check_bytes = 2 * 4 * grid_size
    # Local potential, Hartree potential (with two complex64 FFT buffers), and sum.
    local_hartree_bytes = (3 * 4 + 2 * 8) * grid_size
    # Spin-PBE value_and_grad: stacked inputs (2), six spatial gradients plus
    # complex64 FFT scratch (10), energy density (1), potentials (2), and AD
    # pullback intermediates (16).
    spin_xc_bytes = (2 + 10 + 1 + 2 + 16) * 4 * grid_size
    # NLCC core build plus half-core and per-channel float32 XC inputs.
    nlcc_bytes = (nlcc_plan_bytes + 3 * 4 * grid_size) if request.has_nlcc else 0
    setup_peak_bytes = (
        reciprocal_bytes
        + persistent_potential_bytes
        + density_copy_bytes
        + density_check_bytes
        + local_hartree_bytes
        + spin_xc_bytes
        + nlcc_bytes
    )

    # Live per-point slices (including any transient guard-band backing before
    # final compaction) coexist with the four stacked channel outputs at finalization.
    per_point_output_bytes = 2 * 2 * 4 * point_count * request.solved_bands
    stacked_output_bytes = 2 * 2 * 4 * point_count * request.requested_bands
    retained_output_bytes = per_point_output_bytes + stacked_output_bytes
    # Bounded path deduplication tables and per-point metadata wrappers.
    path_bookkeeping_bytes = 128 * point_count
    # Separate channel warm starts are kept only when a subsequent wave exists.
    warm_state_bytes = (
        2 * wave_size * active * 8 * request.solved_bands
        if point_count > _BAND_WAVE_SIZE
        else 0
    )
    davidson_bytes = _compact_davidson_bytes(
        grid_size,
        wave,
        n_bands=request.solved_bands,
        max_subspace_size=request.solver_config.max_subspace_size,
        batch_cap=_BAND_POLICY.batch_cap,
        max_transient_bytes=_BAND_POLICY.max_transient_bytes,
    )
    projector_bytes = _compact_projector_bytes(
        request.system.pseudopotentials,
        wave,
        _ProjectorCache.DEFAULT_BUDGET_BYTES,
        cached_active_total=active * point_count,
    )
    wave_peak_bytes = (
        reciprocal_bytes
        + persistent_potential_bytes
        + per_point_output_bytes
        + path_bookkeeping_bytes
        + warm_state_bytes
        + davidson_bytes
        + projector_bytes
    )
    finalize_peak_bytes = retained_output_bytes + path_bookkeeping_bytes
    return max(setup_peak_bytes, wave_peak_bytes, finalize_peak_bytes)


@dataclass(frozen=True)
class _PeriodicBandRequest:
    system: PeriodicDFTSystem
    source: _PeriodicBandSource
    band_path: BandPath
    occupied_bands: int
    requested_bands: int
    guard_bands: int
    solved_bands: int
    solver_config: PeriodicDavidsonConfig
    xc: ExchangeCorrelationFunctional
    observer: RuntimeObserver | None
    has_nlcc: bool = False
    retained_nlcc_core: _FrozenNLCCCore | None = None


def _validated_band_request(
    system: PeriodicDFTSystem,
    source: PeriodicSCFResult | PeriodicFrozenDensity,
    band_path: BandPath,
    *,
    n_bands: int | None,
    guard_bands: int,
    config: PeriodicDavidsonConfig | None,
    xc_functional: ExchangeCorrelationFunctional | None,
    observer: RuntimeObserver | None,
) -> _PeriodicBandRequest:
    for point in band_path.points:
        if point.coordinate_system != "reduced":
            msg = "periodic band structure requires reduced-coordinate k-points"
            raise ValueError(msg)
    xc = ProductionPBEExchangeCorrelation() if xc_functional is None else xc_functional
    has_nlcc = _validate_periodic_upf_nlcc_execution(
        system.pseudopotentials,
        spin=isinstance(source, PeriodicSCFResult) and bool(source.spin_channels),
        smearing=(
            isinstance(source, PeriodicSCFResult)
            and source.smearing_width_hartree is not None
        ),
        xc_functional=xc,
        xc_functional_name=(
            source._xc_functional_name
            if isinstance(source, PeriodicSCFResult)
            else None
        ),
        require_xc_functional_name=isinstance(source, PeriodicSCFResult),
        point_group_symmetry_reduced=(
            isinstance(source, PeriodicSCFResult)
            and source.point_group_symmetry_reduced
        ),
        allow_gpu=True,
    )
    normalized = _normalized_band_source_metadata(system, source)
    physical_electron_count = float(system.electron_count)
    occupied_bands = int(round(physical_electron_count / 2.0))
    if occupied_bands <= 0 or abs(2.0 * occupied_bands - physical_electron_count) > 1e-8:
        msg = "periodic band structure requires two electrons per occupied band"
        raise ValueError(msg)
    requested_bands = occupied_bands + 8 if n_bands is None else n_bands
    if type(requested_bands) is not int or requested_bands < occupied_bands:
        msg = "n_bands must be an integer no smaller than the occupied band count"
        raise ValueError(msg)
    if type(guard_bands) is not int or guard_bands < 0:
        msg = "guard_bands must be a nonnegative integer"
        raise ValueError(msg)
    retained_core = _matching_retained_nlcc_core(system, source, has_nlcc=has_nlcc)
    return _PeriodicBandRequest(
        system=system,
        source=normalized,
        band_path=band_path,
        occupied_bands=occupied_bands,
        requested_bands=requested_bands,
        guard_bands=guard_bands,
        solved_bands=requested_bands + guard_bands,
        solver_config=PeriodicDavidsonConfig() if config is None else config,
        xc=xc,
        observer=observer,
        has_nlcc=has_nlcc,
        retained_nlcc_core=retained_core,
    )


@dataclass(frozen=True)
class _PeriodicSpinBandRequest:
    system: PeriodicDFTSystem
    source: PeriodicSCFResult
    band_path: BandPath
    cutoff_hartree: float
    occupied_band_counts: tuple[int, int]
    requested_bands: int
    guard_bands: int
    solved_bands: int
    solver_config: PeriodicDavidsonConfig
    xc: ProductionSpinPBEExchangeCorrelation
    observer: RuntimeObserver | None
    has_nlcc: bool = False
    retained_nlcc_core: _FrozenNLCCCore | None = None


@dataclass(frozen=True)
class _SolvedChannelBandPoint:
    eigenvalues: mx.array
    residuals: mx.array
    iterations: int
    worst_residual: float


def _validated_spin_band_request(
    system: PeriodicDFTSystem,
    source: PeriodicSCFResult,
    band_path: BandPath,
    *,
    n_bands: int | None,
    guard_bands: int,
    config: PeriodicDavidsonConfig | None,
    observer: RuntimeObserver | None,
) -> _PeriodicSpinBandRequest:
    if not isinstance(band_path, BandPath):
        msg = "band_path must be a BandPath"
        raise TypeError(msg)
    for point in band_path.points:
        if point.coordinate_system != "reduced":
            msg = "periodic spin band energies require reduced-coordinate k-points"
            raise ValueError(msg)
    if not isinstance(source, PeriodicSCFResult):
        msg = "source must be a converged collinear spin PeriodicSCFResult"
        raise TypeError(msg)
    if (
        not source.converged
        or source.status != "converged"
        or source.numerical_status != "converged"
        or source.continuation is not None
        or source._checkpoint_state is not None
    ):
        msg = (
            "periodic spin band energies require a converged SCF result "
            "without pending continuation state"
        )
        raise ValueError(msg)
    if source.point_group_symmetry_reduced:
        msg = "periodic spin band energies do not support point-group-reduced k-point meshes"
        raise ValueError(msg)
    if source.smearing_width_hartree is not None:
        msg = "periodic spin band energies require fixed occupations without smearing"
        raise ValueError(msg)
    if not source.spin_channels:
        msg = "periodic spin band energies require a collinear spin SCF result"
        raise ValueError(msg)
    if source.kpoints:
        msg = "collinear spin SCF result must store k-points on spin_channels"
        raise ValueError(msg)
    if source._spin_mode != "fixed_magnetization":
        msg = "periodic spin band energies require fixed_magnetization collinear spin"
        raise ValueError(msg)
    xc = ProductionSpinPBEExchangeCorrelation()
    if (
        source._xc_functional_name != xc.name
        or source._spin_xc_revision != _PRODUCTION_SPIN_PBE_CONTRACT_ID
    ):
        msg = (
            "periodic spin band energies require "
            f"{ProductionSpinPBEExchangeCorrelation.__name__} "
            f"({_PRODUCTION_SPIN_PBE_CONTRACT_ID})"
        )
        raise ValueError(msg)
    policy_precision = (
        source.batch_policy.get("hpsi_precision", "standard")
        if isinstance(source.batch_policy, Mapping)
        else None
    )
    if source._hpsi_precision != "standard" or policy_precision != "standard":
        msg = "periodic spin band energies require standard Hpsi precision"
        raise ValueError(msg)
    has_nlcc = _validate_periodic_upf_nlcc_execution(
        system.pseudopotentials,
        spin=True,
        smearing=False,
        xc_functional=xc,
        xc_functional_name=source._xc_functional_name,
        require_xc_functional_name=True,
        hpsi_precision="standard",
        point_group_symmetry_reduced=source.point_group_symmetry_reduced,
        allow_gpu=True,
        allow_fixed_collinear_spin=True,
    )
    if source.system_fingerprint is None or source.system_fingerprint != system.fingerprint:
        msg = "SCF result system_fingerprint must match the periodic system"
        raise ValueError(msg)
    _validate_real_density_metadata(
        source.density,
        expected_shape=system.grid.shape,
        label="SCF density",
        context="periodic spin band system",
    )
    if source.magnetization_density is None:
        msg = "collinear spin SCF result is missing magnetization_density"
        raise ValueError(msg)
    _validate_real_density_metadata(
        source.magnetization_density,
        expected_shape=system.grid.shape,
        label="spin magnetization density",
        context="periodic spin band system",
    )
    count_tolerance = max(1.0e-4, 1.0e-5 * system.electron_count)
    if not np.isfinite(source.electron_count) or not np.isclose(
        source.electron_count,
        system.electron_count,
        rtol=0.0,
        atol=count_tolerance,
    ):
        msg = "SCF electron count does not match the periodic spin band system"
        raise ValueError(msg)

    cell_matrix = np.asarray(system.grid.cell.matrix, dtype=np.float64)
    spin_meta = _validated_spin_channel_metadata(
        system,
        source,
        cell_matrix=cell_matrix,
        context="periodic spin band energies",
        system_context="periodic spin band system",
        require_compact_states=False,
        require_consistent_cutoff=True,
        require_integrated_magnetization=True,
    )
    if spin_meta.occupied_band_counts is None:
        msg = "periodic spin band energies require fixed integer channel occupations"
        raise ValueError(msg)
    up_occ, down_occ = spin_meta.occupied_band_counts
    min_bands = max(1, up_occ, down_occ)
    requested_bands = max(up_occ, down_occ) + 8 if n_bands is None else n_bands
    if type(requested_bands) is not int or requested_bands < min_bands:
        msg = (
            "n_bands must be an integer no smaller than "
            "max(1, up occupied bands, down occupied bands)"
        )
        raise ValueError(msg)
    if type(guard_bands) is not int or guard_bands < 0:
        msg = "guard_bands must be a nonnegative integer"
        raise ValueError(msg)
    if config is not None and not isinstance(config, PeriodicDavidsonConfig):
        msg = "config must be a PeriodicDavidsonConfig or None"
        raise TypeError(msg)
    retained_core = _matching_retained_nlcc_core(system, source, has_nlcc=has_nlcc)
    return _PeriodicSpinBandRequest(
        system=system,
        source=source,
        band_path=band_path,
        cutoff_hartree=spin_meta.cutoff_hartree,
        occupied_band_counts=(up_occ, down_occ),
        requested_bands=requested_bands,
        guard_bands=guard_bands,
        solved_bands=requested_bands + guard_bands,
        solver_config=PeriodicDavidsonConfig() if config is None else config,
        xc=xc,
        observer=observer,
        has_nlcc=has_nlcc,
        retained_nlcc_core=retained_core,
    )


@dataclass
class _PeriodicBandController:
    """Own fixed-potential setup, path-point solves, and result assembly."""

    request: _PeriodicBandRequest | _PeriodicSpinBandRequest
    timings: dict[str, float]

    @classmethod
    def create(
        cls,
        system: PeriodicDFTSystem,
        source: PeriodicSCFResult | PeriodicFrozenDensity,
        band_path: BandPath,
        *,
        n_bands: int | None,
        guard_bands: int,
        config: PeriodicDavidsonConfig | None,
        xc_functional: ExchangeCorrelationFunctional | None,
        observer: RuntimeObserver | None,
    ) -> _PeriodicBandController:
        return cls(
            request=_validated_band_request(
                system,
                source,
                band_path,
                n_bands=n_bands,
                guard_bands=guard_bands,
                config=config,
                xc_functional=xc_functional,
                observer=observer,
            ),
            timings={"setup": 0.0, "eigensolver": 0.0, "total": 0.0},
        )

    @classmethod
    def create_spin(
        cls,
        system: PeriodicDFTSystem,
        source: PeriodicSCFResult,
        band_path: BandPath,
        *,
        n_bands: int | None,
        guard_bands: int,
        config: PeriodicDavidsonConfig | None,
        observer: RuntimeObserver | None,
    ) -> _PeriodicBandController:
        return cls(
            request=_validated_spin_band_request(
                system,
                source,
                band_path,
                n_bands=n_bands,
                guard_bands=guard_bands,
                config=config,
                observer=observer,
            ),
            timings={"setup": 0.0, "eigensolver": 0.0, "total": 0.0},
        )

    def run(self) -> PeriodicBandStructureResult:
        request = self.request
        if not isinstance(request, _PeriodicBandRequest):
            msg = "scalar band execution requires a scalar band request"
            raise TypeError(msg)
        total_start = perf_counter()
        unique_indices, reuse_source_by_index = _deduplicate_band_path(
            request.band_path
        )

        grid = request.system.grid
        nlcc_groups: list[tuple[object, list[int], np.ndarray]] | None = None
        nlcc_bytes = 0
        if request.has_nlcc:
            if request.retained_nlcc_core is None:
                nlcc_groups, nlcc_bytes = _nlcc_core_density_plan(
                    request.system.pseudopotentials,
                    request.system.positions,
                    grid_size=grid.size,
                )
            nlcc_bytes += 4 * grid.size
        density_copy_bytes = (
            0 if _is_real_float32_mx(request.source.density) else 4 * grid.size
        )
        active = _active_plane_wave_bound(grid, request.source.cutoff_hartree)
        wave = (active,) * min(_BAND_WAVE_SIZE, len(unique_indices))
        retained_bytes = active * (56 + 8 * request.solved_bands) * len(unique_indices)
        workspace_bytes = (
            128 * grid.size
            + density_copy_bytes
            + nlcc_bytes
            + retained_bytes
            + _compact_davidson_bytes(
                grid.size,
                wave,
                n_bands=request.solved_bands,
                max_subspace_size=request.solver_config.max_subspace_size,
                batch_cap=_BAND_POLICY.batch_cap,
                max_transient_bytes=_BAND_POLICY.max_transient_bytes,
            )
            + _compact_projector_bytes(
                request.system.pseudopotentials,
                wave,
                _ProjectorCache.DEFAULT_BUDGET_BYTES,
                cached_active_total=active * len(unique_indices),
            )
        )
        _admission.admit(additional_bytes=workspace_bytes)
        with _bounded_dft_allocator(), _ProjectorCache() as projector_cache:
            density = _validated_band_density_array(request.system, request.source)
            reciprocal, effective_potential = self._build_effective_potential(
                request,
                density=density,
                nlcc_groups=nlcc_groups,
            )
            solved_by_index: dict[int, PeriodicBandPointResult] = {}
            warm_states: list[tuple[np.ndarray, _CompactLaneState]] = []
            for wave_start in range(0, len(unique_indices), _BAND_WAVE_SIZE):
                wave_indices = unique_indices[wave_start : wave_start + _BAND_WAVE_SIZE]
                previous = warm_states
                warm_states = []
                wave_results, wave_states = self._solve_scalar_wave(
                    request,
                    wave_indices,
                    reciprocal=reciprocal,
                    effective_potential=effective_potential,
                    projector_cache=projector_cache,
                    previous_states=previous,
                    keep_warm=wave_start + _BAND_WAVE_SIZE < len(unique_indices),
                )
                solved_by_index.update(wave_results)
                warm_states = wave_states
            warm_states.clear()

            points: list[PeriodicBandPointResult] = []
            for point_index, point in enumerate(request.band_path.points):
                source_index = reuse_source_by_index.get(point_index)
                if source_index is None:
                    result = solved_by_index[point_index]
                    _emit_band_kpoint_completed(
                        request.observer,
                        point_index,
                        iterations=result.eigen.iterations,
                        worst_residual=float(mx.max(result.eigen.residuals)),
                    )
                else:
                    result = self._reuse_point(
                        request,
                        point_index,
                        point,
                        source_index=source_index,
                        source=solved_by_index[source_index],
                    )
                points.append(result)
        return self._finalize_scalar(request, tuple(points), total_start=total_start)

    def run_spin(self) -> PeriodicSpinBandEnergiesResult:
        request = self.request
        if not isinstance(request, _PeriodicSpinBandRequest):
            msg = "spin band execution requires a spin band request"
            raise TypeError(msg)
        total_start = perf_counter()

        grid = request.system.grid
        nlcc_groups: list[tuple[object, list[int], np.ndarray]] | None = None
        nlcc_plan_bytes = 0
        if request.has_nlcc and request.retained_nlcc_core is None:
            nlcc_groups, nlcc_plan_bytes = _nlcc_core_density_plan(
                request.system.pseudopotentials,
                request.system.positions,
                grid_size=grid.size,
            )
        workspace_bytes = _spin_band_workspace_bytes(
            request,
            nlcc_plan_bytes=nlcc_plan_bytes,
        )
        _admission.admit(additional_bytes=workspace_bytes)

        with _bounded_dft_allocator():
            count_tolerance = max(1.0e-4, 1.0e-5 * request.system.electron_count)
            total_density, _ = _validated_real_density_array(
                request.source.density,
                expected_count=request.source.electron_count,
                dv=grid.dv,
                label="SCF density",
                count_message="SCF density integral does not match its electron count",
                min_density_tolerance=-1.0e-6,
                count_tolerance=count_tolerance,
            )
            up_density, down_density = _validated_periodic_spin_densities(
                request.system,
                request.source,
                total_density,
                min_density_tolerance=-1.0e-6,
                count_tolerance=count_tolerance,
                check_magnetization_density=True,
                system_context="periodic spin band system",
            )
            reciprocal, v_eff_up, v_eff_down = self._build_spin_effective_potentials(
                request,
                total_density=total_density,
                up_density=up_density,
                down_density=down_density,
                nlcc_groups=nlcc_groups,
            )
            del total_density, up_density, down_density

            # Delay O(path) deduplication until setup temporaries are released.
            unique_indices, reuse_source_by_index = _deduplicate_band_path(
                request.band_path
            )
            point_count = len(request.band_path.points)

            solved_by_channel: dict[str, dict[int, _SolvedChannelBandPoint]] = {
                "up": {},
                "down": {},
            }
            warm_states_by_channel: dict[str, list[tuple[np.ndarray, _CompactLaneState]]] = {
                "up": [],
                "down": [],
            }
            with _ProjectorCache() as projector_cache:
                for wave_start in range(0, len(unique_indices), _BAND_WAVE_SIZE):
                    wave_indices = unique_indices[wave_start : wave_start + _BAND_WAVE_SIZE]
                    keep_warm = wave_start + _BAND_WAVE_SIZE < len(unique_indices)
                    self._solve_spin_wave(
                        request,
                        wave_indices,
                        reciprocal=reciprocal,
                        potentials=(("up", v_eff_up), ("down", v_eff_down)),
                        projector_cache=projector_cache,
                        warm_states_by_channel=warm_states_by_channel,
                        solved_by_channel=solved_by_channel,
                        keep_warm=keep_warm,
                    )
            warm_states_by_channel.clear()
            del v_eff_up, v_eff_down, reciprocal

            ordered_by_channel: dict[str, list[_SolvedChannelBandPoint]] = {
                "up": [],
                "down": [],
            }
            for channel_label in ("up", "down"):
                channel_solved = solved_by_channel[channel_label]
                for point_index, point in enumerate(request.band_path.points):
                    source_index = reuse_source_by_index.get(point_index)
                    if source_index is None:
                        solved = channel_solved[point_index]
                        _emit_band_kpoint_completed(
                            request.observer,
                            point_index,
                            iterations=solved.iterations,
                            worst_residual=solved.worst_residual,
                            channel=channel_label,
                        )
                    else:
                        solved = channel_solved[source_index]
                        _emit_band_kpoint_started(
                            request.observer,
                            point_index,
                            point,
                            point_count=point_count,
                            channel=channel_label,
                        )
                        _emit_band_kpoint_completed(
                            request.observer,
                            point_index,
                            iterations=solved.iterations,
                            worst_residual=solved.worst_residual,
                            reused_from_point_index=source_index,
                            channel=channel_label,
                        )
                    ordered_by_channel[channel_label].append(solved)

            return self._finalize_spin(
                request,
                ordered_by_channel,
                total_start=total_start,
            )

    def _build_effective_potential(
        self,
        request: _PeriodicBandRequest,
        *,
        density: mx.array | None = None,
        nlcc_groups: list[tuple[object, list[int], np.ndarray]] | None = None,
    ) -> tuple[ReciprocalGrid, mx.array]:
        start = perf_counter()
        valence_density = request.source.density if density is None else density
        reciprocal, shared_potential, core = _build_shared_local_and_hartree(
            request.system,
            valence_density,
            cutoff_hartree=request.source.cutoff_hartree,
            has_nlcc=request.has_nlcc,
            retained_nlcc_core=request.retained_nlcc_core,
            nlcc_groups=nlcc_groups,
            lane_label="band:local-potential",
        )
        xc_density = valence_density
        if core is not None:
            xc_density = (valence_density + core.core_density_f32).astype(mx.float32)
            del core
        xc_result = request.xc.evaluate(xc_density, request.system.grid)
        effective = mx.array(shared_potential + xc_result.potential)
        finite = (
            mx.all(mx.isfinite(xc_result.energy_density))
            & mx.all(mx.isfinite(xc_result.potential))
            & mx.isfinite(xc_result.total_energy)
            & mx.all(mx.isfinite(effective))
        )
        mx.eval(effective, finite)
        del xc_density, xc_result, shared_potential
        if not bool(finite):
            msg = "frozen-density effective potential is non-finite"
            raise ValueError(msg)
        self.timings["setup"] = (perf_counter() - start) * 1000.0
        return reciprocal, effective

    def _build_spin_effective_potentials(
        self,
        request: _PeriodicSpinBandRequest,
        *,
        total_density: mx.array,
        up_density: mx.array,
        down_density: mx.array,
        nlcc_groups: list[tuple[object, list[int], np.ndarray]] | None,
    ) -> tuple[ReciprocalGrid, mx.array, mx.array]:
        start = perf_counter()
        reciprocal, shared_potential, core = _build_shared_local_and_hartree(
            request.system,
            total_density,
            cutoff_hartree=request.cutoff_hartree,
            has_nlcc=request.has_nlcc,
            retained_nlcc_core=request.retained_nlcc_core,
            nlcc_groups=nlcc_groups,
            lane_label="spin-band:local-potential",
        )
        xc_up = up_density
        xc_down = down_density
        if core is not None:
            half_core = mx.array(0.5, dtype=mx.float32) * core.core_density_f32
            xc_up = (up_density + half_core).astype(mx.float32)
            xc_down = (down_density + half_core).astype(mx.float32)
            del half_core, core

        xc_result = request.xc.evaluate(xc_up, xc_down, request.system.grid)
        v_eff_up = mx.array(shared_potential + xc_result.up_potential)
        v_eff_down = mx.array(shared_potential + xc_result.down_potential)
        xc_finite = (
            mx.all(mx.isfinite(xc_result.energy_density))
            & mx.all(mx.isfinite(xc_result.potentials))
            & mx.isfinite(xc_result.total_energy)
        )
        up_finite = mx.all(mx.isfinite(v_eff_up))
        down_finite = mx.all(mx.isfinite(v_eff_down))
        mx.eval(v_eff_up, v_eff_down, xc_finite, up_finite, down_finite)
        del xc_up, xc_down, xc_result, shared_potential

        if not bool(up_finite) or not bool(down_finite) or not bool(xc_finite):
            bad_channels = [
                label
                for label, ok in (("up", bool(up_finite)), ("down", bool(down_finite)))
                if not ok
            ]
            channel_note = ", ".join(bad_channels) if bad_channels else "up, down"
            msg = (
                "frozen-density spin effective potential is non-finite "
                f"for spin {channel_note}"
            )
            raise ValueError(msg)
        self.timings["setup"] = (perf_counter() - start) * 1000.0
        return reciprocal, v_eff_up, v_eff_down

    def _solve_scalar_wave(
        self,
        request: _PeriodicBandRequest,
        wave_indices: list[int],
        *,
        reciprocal: ReciprocalGrid,
        effective_potential: mx.array,
        projector_cache: _ProjectorCache,
        previous_states: list[tuple[np.ndarray, _CompactLaneState]],
        keep_warm: bool,
    ) -> tuple[
        dict[int, PeriodicBandPointResult],
        list[tuple[np.ndarray, _CompactLaneState]],
    ]:
        bases_by_index, nonlocal_by_index = _build_wave_operators(
            request.system,
            request.band_path,
            wave_indices,
            cutoff_hartree=request.source.cutoff_hartree,
            solved_bands=request.solved_bands,
            reciprocal=reciprocal,
            projector_cache=projector_cache,
            has_nlcc=request.has_nlcc,
            lane_prefix="band:kpoint",
        )
        outcome, lane_by_point, elapsed_ms = _solve_channel_wave(
            request.band_path,
            wave_indices,
            bases_by_index,
            nonlocal_by_index,
            effective_potential=effective_potential,
            solved_bands=request.solved_bands,
            solver_config=request.solver_config,
            observer=request.observer,
            previous_states=previous_states,
        )
        self.timings["eigensolver"] += elapsed_ms

        results: dict[int, PeriodicBandPointResult] = {}
        wave_states: list[tuple[np.ndarray, _CompactLaneState]] = []
        for point_index in wave_indices:
            point = request.band_path.points[point_index]
            basis = bases_by_index[point_index]
            raw_eigen = outcome.result_for(lane_by_point[point_index])
            compact = raw_eigen._compact_coefficients
            if keep_warm and isinstance(compact, _CompactLaneState):
                wave_states.append((np.asarray(point.vector, dtype=np.float64), compact))
            eigen = self._trim_guard_bands(request, raw_eigen, basis)
            self._validate_point_result(point_index, eigen)
            results[point_index] = PeriodicBandPointResult(
                requested_kpoint=point,
                basis=basis,
                eigen=eigen,
            )
        return results, wave_states

    def _solve_spin_wave(
        self,
        request: _PeriodicSpinBandRequest,
        wave_indices: list[int],
        *,
        reciprocal: ReciprocalGrid,
        potentials: tuple[tuple[str, mx.array], tuple[str, mx.array]],
        projector_cache: _ProjectorCache,
        warm_states_by_channel: dict[str, list[tuple[np.ndarray, _CompactLaneState]]],
        solved_by_channel: dict[str, dict[int, _SolvedChannelBandPoint]],
        keep_warm: bool,
    ) -> None:
        bases_by_index, nonlocal_by_index = _build_wave_operators(
            request.system,
            request.band_path,
            wave_indices,
            cutoff_hartree=request.cutoff_hartree,
            solved_bands=request.solved_bands,
            reciprocal=reciprocal,
            projector_cache=projector_cache,
            has_nlcc=request.has_nlcc,
            lane_prefix="spin-band:kpoint",
        )
        for channel_label, effective_potential in potentials:
            previous = warm_states_by_channel[channel_label]
            warm_states_by_channel[channel_label] = []
            channel_results, next_warm_states, elapsed_ms = _solve_spin_channel_wave(
                request,
                wave_indices,
                bases_by_index,
                nonlocal_by_index,
                channel_label=channel_label,
                effective_potential=effective_potential,
                previous_states=previous,
                keep_warm=keep_warm,
            )
            del previous
            self.timings["eigensolver"] += elapsed_ms
            solved_by_channel[channel_label].update(channel_results)
            warm_states_by_channel[channel_label] = next_warm_states

    @staticmethod
    def _trim_guard_bands(
        request: _PeriodicBandRequest,
        eigen: PeriodicEigenResult,
        basis: PlaneWaveBasis,
    ) -> PeriodicEigenResult:
        if not request.guard_bands:
            return eigen
        compact = eigen._compact_coefficients
        if not isinstance(compact, _CompactLaneState):
            msg = "guard-band trimming requires compact eigenvectors"
            raise RuntimeError(msg)
        residuals = eigen.residuals[: request.requested_bands]
        converged = bool(mx.all(residuals <= request.solver_config.tolerance))
        eig_f64 = (
            None
            if eigen._eigenvalues_float64 is None
            else eigen._eigenvalues_float64[: request.requested_bands]
        )
        return PeriodicEigenResult._from_compact(
            eigenvalues=eigen.eigenvalues[: request.requested_bands],
            compact_coefficients=basis._state_from_compact(
                compact.values[: request.requested_bands]
            ),
            basis=basis,
            residuals=residuals,
            orthonormality_error=eigen.orthonormality_error,
            iterations=eigen.iterations,
            converged=converged,
            subspace_size=eigen.subspace_size,
            restart_count=eigen.restart_count,
            eigenvalues_float64=eig_f64,
        )

    @staticmethod
    def _reuse_point(
        request: _PeriodicBandRequest,
        point_index: int,
        point: KPoint,
        *,
        source_index: int,
        source: PeriodicBandPointResult,
    ) -> PeriodicBandPointResult:
        """Reuse an exact earlier k-point eigenspace within this path."""

        _emit_band_kpoint_started(
            request.observer,
            point_index,
            point,
            point_count=len(request.band_path.points),
        )
        _emit_band_kpoint_completed(
            request.observer,
            point_index,
            iterations=source.eigen.iterations,
            worst_residual=float(mx.max(source.eigen.residuals)),
            reused_from_point_index=source_index,
        )
        return PeriodicBandPointResult(
            requested_kpoint=point,
            basis=source.basis,
            eigen=source.eigen,
        )

    @staticmethod
    def _validate_point_result(
        point_index: int,
        eigen: PeriodicEigenResult,
    ) -> None:
        values_finite = mx.all(mx.isfinite(eigen.eigenvalues))
        residuals_finite = mx.all(mx.isfinite(eigen.residuals))
        mx.eval(values_finite, residuals_finite)
        if not bool(values_finite) or not bool(residuals_finite):
            msg = f"periodic band eigensolve is non-finite at path point {point_index}"
            raise RuntimeError(msg)
        if not eigen.converged:
            worst = float(mx.max(eigen.residuals))
            msg = (
                f"periodic band eigensolve did not converge at path point "
                f"{point_index}; worst residual={worst:.6e}"
            )
            raise RuntimeError(msg)

    def _finalize_scalar(
        self,
        request: _PeriodicBandRequest,
        points: tuple[PeriodicBandPointResult, ...],
        *,
        total_start: float,
    ) -> PeriodicBandStructureResult:
        eigenvalues = mx.stack([point.eigen.eigenvalues for point in points])
        residuals = mx.stack([point.eigen.residuals for point in points])
        mx.eval(eigenvalues, residuals)
        self.timings["total"] = (perf_counter() - total_start) * 1000.0
        return PeriodicBandStructureResult(
            kpoints=request.band_path.points,
            eigenvalues=eigenvalues,
            residuals=residuals,
            points=points,
            occupied_band_count=request.occupied_bands,
            cutoff_hartree=request.source.cutoff_hartree,
            density_source=request.source.kind,
            timings=self.timings,
            guard_band_count=request.guard_bands,
        )

    def _finalize_spin(
        self,
        request: _PeriodicSpinBandRequest,
        ordered_by_channel: dict[str, list[_SolvedChannelBandPoint]],
        *,
        total_start: float,
    ) -> PeriodicSpinBandEnergiesResult:
        up_points = ordered_by_channel["up"]
        down_points = ordered_by_channel["down"]
        up_eigenvalues = mx.stack([point.eigenvalues for point in up_points])
        up_residuals = mx.stack([point.residuals for point in up_points])
        down_eigenvalues = mx.stack([point.eigenvalues for point in down_points])
        down_residuals = mx.stack([point.residuals for point in down_points])
        mx.eval(up_eigenvalues, up_residuals, down_eigenvalues, down_residuals)
        self.timings["total"] = (perf_counter() - total_start) * 1000.0
        up_occ, down_occ = request.occupied_band_counts
        channels = (
            PeriodicSpinBandChannelEnergies(
                label="up",
                eigenvalues=up_eigenvalues,
                residuals=up_residuals,
                occupied_band_count=up_occ,
            ),
            PeriodicSpinBandChannelEnergies(
                label="down",
                eigenvalues=down_eigenvalues,
                residuals=down_residuals,
                occupied_band_count=down_occ,
            ),
        )
        return PeriodicSpinBandEnergiesResult(
            kpoints=request.band_path.points,
            channels=channels,
            cutoff_hartree=request.cutoff_hartree,
            source_system_fingerprint=str(request.source.system_fingerprint),
            source_xc_functional=str(request.source._spin_xc_revision),
            source_spin_mode=str(request.source._spin_mode),
            source_magnetization=float(request.source.integrated_magnetization),
            timings=self.timings,
            guard_band_count=request.guard_bands,
        )


def run_periodic_band_structure(
    system: PeriodicDFTSystem,
    source: PeriodicSCFResult | PeriodicFrozenDensity,
    band_path: BandPath,
    *,
    n_bands: int | None = None,
    guard_bands: int = 0,
    config: PeriodicDavidsonConfig | None = None,
    xc_functional: ExchangeCorrelationFunctional | None = None,
    observer: RuntimeObserver | None = None,
) -> PeriodicBandStructureResult:
    """Run fixed-density periodic bands through the structured controller."""

    return _PeriodicBandController.create(
        system,
        source,
        band_path,
        n_bands=n_bands,
        guard_bands=guard_bands,
        config=config,
        xc_functional=xc_functional,
        observer=observer,
    ).run()


def run_periodic_spin_band_energies(
    system: PeriodicDFTSystem,
    source: PeriodicSCFResult,
    band_path: BandPath,
    *,
    n_bands: int | None = None,
    guard_bands: int = 0,
    config: PeriodicDavidsonConfig | None = None,
    observer: RuntimeObserver | None = None,
) -> PeriodicSpinBandEnergiesResult:
    """Run fixed-density collinear spin band energies through the shared controller."""

    return _PeriodicBandController.create_spin(
        system,
        source,
        band_path,
        n_bands=n_bands,
        guard_bands=guard_bands,
        config=config,
        observer=observer,
    ).run_spin()
