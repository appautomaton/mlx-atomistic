"""Fixed-density periodic band-structure execution."""

from __future__ import annotations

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
)
from mlx_atomistic.dft._periodic_orthonormalization import _DAVIDSON_RANK_POLICY
from mlx_atomistic.dft._periodic_pseudopotential_runtime import (
    _has_upf_nlcc,
    _periodic_local_potential_grid,
    _periodic_nonlocal_operator,
    _validate_periodic_upf_nlcc_execution,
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
    retained_core: _FrozenNLCCCore | None = None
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
        retained_core = source._retained_nlcc_core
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


@dataclass
class _PeriodicBandController:
    """Own fixed-potential setup, path-point solves, and result assembly."""

    request: _PeriodicBandRequest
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

    def run(self) -> PeriodicBandStructureResult:
        request = self.request
        total_start = perf_counter()
        unique_indices: list[int] = []
        first_by_vector: dict[tuple[float, float, float], int] = {}
        reuse_source_by_index: dict[int, int] = {}
        for point_index, point in enumerate(request.band_path.points):
            first = first_by_vector.get(point.vector)
            if first is None:
                first_by_vector[point.vector] = point_index
                unique_indices.append(point_index)
            else:
                reuse_source_by_index[point_index] = first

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
                density=density,
                nlcc_groups=nlcc_groups,
            )
            solved_by_index: dict[int, PeriodicBandPointResult] = {}
            warm_states: list[tuple[np.ndarray, _CompactLaneState]] = []
            for wave_start in range(0, len(unique_indices), _BAND_WAVE_SIZE):
                wave_indices = unique_indices[wave_start : wave_start + _BAND_WAVE_SIZE]
                wave_results, wave_states = self._solve_wave(
                    wave_indices,
                    reciprocal=reciprocal,
                    effective_potential=effective_potential,
                    projector_cache=projector_cache,
                    previous_states=warm_states,
                )
                solved_by_index.update(wave_results)
                warm_states = wave_states

            points: list[PeriodicBandPointResult] = []
            for point_index, point in enumerate(self.request.band_path.points):
                source_index = reuse_source_by_index.get(point_index)
                if source_index is None:
                    result = solved_by_index[point_index]
                    self._emit_point_completed(point_index, result.eigen)
                else:
                    result = self._reuse_point(
                        point_index,
                        point,
                        source_index=source_index,
                        source=solved_by_index[source_index],
                    )
                points.append(result)
        return self._finalize(tuple(points), total_start=total_start)

    def _build_effective_potential(
        self,
        *,
        density: mx.array | None = None,
        nlcc_groups: list[tuple[object, list[int], np.ndarray]] | None = None,
    ) -> tuple[ReciprocalGrid, mx.array]:
        start = perf_counter()
        request = self.request
        valence_density = request.source.density if density is None else density
        reciprocal = ReciprocalGrid.from_real_space(request.system.grid)
        gamma_basis = PlaneWaveBasis(
            request.system.grid,
            request.source.cutoff_hartree,
            reciprocal_grid=reciprocal,
            lane_label="band:local-potential",
        )
        local_potential = _periodic_local_potential_grid(
            request.system.pseudopotentials,
            gamma_basis,
            request.system.positions,
            allow_nlcc=request.has_nlcc,
        )
        hartree = hartree_potential(valence_density, request.system.grid)
        xc_density = valence_density
        if request.has_nlcc:
            core = request.retained_nlcc_core
            if core is None:
                core = _build_frozen_nlcc_core_admitted(
                    request.system.pseudopotentials,
                    gamma_basis,
                    request.system.positions,
                    groups=nlcc_groups,
                )
            xc_density = (valence_density + core.core_density_f32).astype(
                mx.float32
            )
        xc_result = request.xc.evaluate(xc_density, request.system.grid)
        effective = mx.array(local_potential + hartree + xc_result.potential)
        finite = (
            mx.all(mx.isfinite(xc_result.energy_density))
            & mx.all(mx.isfinite(xc_result.potential))
            & mx.isfinite(xc_result.total_energy)
            & mx.all(mx.isfinite(effective))
        )
        mx.eval(effective, finite)
        del xc_density, xc_result, hartree, local_potential
        if not bool(finite):
            msg = "frozen-density effective potential is non-finite"
            raise ValueError(msg)
        self.timings["setup"] = (perf_counter() - start) * 1000.0
        return reciprocal, effective

    def _warm_start_trial(
        self,
        point: KPoint,
        basis: PlaneWaveBasis,
        previous_states: list[tuple[np.ndarray, _CompactLaneState]],
    ) -> _CompactLaneState:
        request = self.request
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
                        required_count=request.solved_bands,
                        max_count=min(
                            request.solver_config.max_subspace_size,
                            basis.active_count,
                        ),
                    )
                except ValueError:
                    pass
                else:
                    return basis._state_from_compact(rank.values)
        return _initial_coefficients(basis, request.solved_bands)

    def _solve_wave(
        self,
        wave_indices: list[int],
        *,
        reciprocal: ReciprocalGrid,
        effective_potential: mx.array,
        projector_cache: _ProjectorCache,
        previous_states: list[tuple[np.ndarray, _CompactLaneState]],
    ) -> tuple[
        dict[int, PeriodicBandPointResult],
        list[tuple[np.ndarray, _CompactLaneState]],
    ]:
        request = self.request
        bases_by_index: dict[int, PlaneWaveBasis] = {}
        requests: list[_DavidsonLaneRequest] = []
        for point_index in wave_indices:
            point = request.band_path.points[point_index]
            basis = PlaneWaveBasis.from_reduced_kpoint(
                request.system.grid,
                request.source.cutoff_hartree,
                point.vector,
                reciprocal_grid=reciprocal,
                lane_label=f"band:kpoint:{point_index}",
            )
            if request.solved_bands > basis.active_count:
                msg = (
                    f"n_bands plus guard_bands={request.solved_bands} exceeds active "
                    f"basis size {basis.active_count} at path point {point_index}"
                )
                raise ValueError(msg)
            nonlocal_operator = _periodic_nonlocal_operator(
                request.system.pseudopotentials,
                basis,
                request.system.positions,
                cache=projector_cache,
                allow_nlcc=request.has_nlcc,
            )
            operator = PeriodicKohnShamOperator._from_shared_potential(
                basis,
                effective_potential,
                nonlocal_operator,
                request.observer,
            )
            trial = self._warm_start_trial(point, basis, previous_states)
            bases_by_index[point_index] = basis
            self._emit_point_started(point_index, point)
            requests.append(
                _DavidsonLaneRequest(
                    lane_id=basis._layout.lane_id,
                    operator=operator,
                    n_bands=request.solved_bands,
                    config=request.solver_config,
                    trial=trial,
                    observer=request.observer,
                    trial_is_orthonormal=True,
                )
            )
        engine = _DavidsonEngine(scheduler=_DavidsonScheduler(policy=_BAND_POLICY))
        start = perf_counter()
        outcome = engine.solve(requests)
        self.timings["eigensolver"] += (perf_counter() - start) * 1000.0
        if outcome.failures:
            first_failed = next(
                lane_req.lane_id
                for lane_req in requests
                if lane_req.lane_id in outcome.failures
            )
            raise _detached_failure(outcome.failures[first_failed]) from None

        results: dict[int, PeriodicBandPointResult] = {}
        wave_states: list[tuple[np.ndarray, _CompactLaneState]] = []
        for point_index in wave_indices:
            point = request.band_path.points[point_index]
            basis = bases_by_index[point_index]
            raw_eigen = outcome.result_for(basis._layout.lane_id)
            compact = raw_eigen._compact_coefficients
            if isinstance(compact, _CompactLaneState):
                wave_states.append((np.asarray(point.vector, dtype=np.float64), compact))
            eigen = self._trim_guard_bands(raw_eigen, basis)
            self._validate_point_result(point_index, eigen)
            results[point_index] = PeriodicBandPointResult(
                requested_kpoint=point,
                basis=basis,
                eigen=eigen,
            )
        return results, wave_states

    def _trim_guard_bands(
        self,
        eigen: PeriodicEigenResult,
        basis: PlaneWaveBasis,
    ) -> PeriodicEigenResult:
        request = self.request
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

    def _reuse_point(
        self,
        point_index: int,
        point: KPoint,
        *,
        source_index: int,
        source: PeriodicBandPointResult,
    ) -> PeriodicBandPointResult:
        """Reuse an exact earlier k-point eigenspace within this path."""

        self._emit_point_started(point_index, point)
        self._emit_point_completed(
            point_index,
            source.eigen,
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

    def _emit_point_started(self, point_index: int, point: KPoint) -> None:
        observer = self.request.observer
        if observer is not None:
            observer.emit(
                "band_kpoint",
                status="started",
                point_index=point_index,
                point_count=len(self.request.band_path.points),
                reduced_kpoint=list(point.vector),
            )

    def _emit_point_completed(
        self,
        point_index: int,
        eigen: PeriodicEigenResult,
        *,
        reused_from_point_index: int | None = None,
    ) -> None:
        observer = self.request.observer
        if observer is not None:
            fields: dict[str, object] = {
                "status": "completed",
                "point_index": point_index,
                "iterations": eigen.iterations,
                "worst_residual": float(mx.max(eigen.residuals)),
            }
            if reused_from_point_index is not None:
                fields["reused_from_point_index"] = reused_from_point_index
            observer.emit("band_kpoint", **fields)

    def _finalize(
        self,
        points: tuple[PeriodicBandPointResult, ...],
        *,
        total_start: float,
    ) -> PeriodicBandStructureResult:
        eigenvalues = mx.stack([point.eigen.eigenvalues for point in points])
        residuals = mx.stack([point.eigen.residuals for point in points])
        mx.eval(eigenvalues, residuals)
        self.timings["total"] = (perf_counter() - total_start) * 1000.0
        request = self.request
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
