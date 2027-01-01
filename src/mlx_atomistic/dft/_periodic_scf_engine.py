"""Self-consistent periodic DFT execution engine."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from time import monotonic, perf_counter

import mlx.core as mx
import numpy as np

import mlx_atomistic.dft._periodic_resume as _periodic_resume
from mlx_atomistic import _admission
from mlx_atomistic.dft._compact import (
    _compact_batch_plan,
    _CompactBatch,
    _CompactBatchPolicy,
    _CompactLaneState,
    _remap_initial_coefficients,
    _require_layout,
    _validate_kpoints_cutoff_grid_coverage,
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
    _initial_trial,
)
from mlx_atomistic.dft._periodic_davidson_scheduler import (
    _DavidsonApplicationTicket,
    _DavidsonScheduler,
)
from mlx_atomistic.dft._periodic_density import (
    _density_batch_bytes,
    _density_capacity_groups,
    _density_from_kpoints,
)
from mlx_atomistic.dft._periodic_density_symmetry import (
    _build_density_symmetry_plan,
    _DensitySymmetryPlan,
)
from mlx_atomistic.dft._periodic_execution import _detached_failure
from mlx_atomistic.dft._periodic_hamiltonian import PeriodicKohnShamOperator
from mlx_atomistic.dft._periodic_models import (
    PeriodicCollinearSpinConfig,
    PeriodicDFTSystem,
    PeriodicEigenResult,
    PeriodicKPointResult,
    PeriodicSCFConfig,
    PeriodicSCFResult,
    PeriodicSpinChannelResult,
    _is_finite_positive_control,
    _time_reversed_compact_values,
    _TimeReversalContinuationSeed,
)
from mlx_atomistic.dft._periodic_occupations import (
    _PeriodicOccupationResult,
    _resolve_periodic_occupations,
)
from mlx_atomistic.dft._periodic_pseudopotential import _local_workspace_bytes
from mlx_atomistic.dft._periodic_pseudopotential_runtime import (
    _periodic_local_potential_grid,
    _periodic_nonlocal_operator,
    _periodic_pseudopotential_format,
    _PeriodicNonlocalOperator,
    _validate_periodic_upf_nlcc_execution,
)
from mlx_atomistic.dft._periodic_spin_occupations import (
    _PeriodicSpinOccupationResult,
    _resolve_periodic_spin_occupations,
)
from mlx_atomistic.dft._periodic_state import (
    PeriodicSCFAdmissionError,
    PeriodicSCFContinuation,
    _PeriodicSCFContinuationState,
)
from mlx_atomistic.dft._pseudopotential_identity import _pseudopotential_fingerprint
from mlx_atomistic.dft._runtime_observer import (
    RuntimeObserver,
    add_observed_work,
    observed_phase,
)
from mlx_atomistic.dft.gga import ProductionPBEExchangeCorrelation
from mlx_atomistic.dft.grids import ReciprocalGrid
from mlx_atomistic.dft.kpoints import (
    KPointMesh,
    TimeReversalOwnership,
    TimeReversalOwnershipEntry,
    _independent_pair,
    admit_time_reversal_bases,
    build_time_reversal_ownership,
)
from mlx_atomistic.dft.mixing import LinearMixer, PulayDIISMixer
from mlx_atomistic.dft.periodic_electrostatics import periodic_ewald_energy
from mlx_atomistic.dft.periodic_gth import (
    PeriodicGTHNonlocalOperator,
    _gth_local_potential_grid_cached,
    _ProjectorCache,
)
from mlx_atomistic.dft.periodic_upf import (
    PeriodicUPFNonlocalOperator,
    _build_frozen_nlcc_core_admitted,
    _FrozenNLCCCore,
    _nlcc_core_density_plan,
    _upf_local_potential_grid_cached,
)
from mlx_atomistic.dft.plane_wave import PlaneWaveBasis
from mlx_atomistic.dft.potentials import hartree_potential
from mlx_atomistic.dft.pseudopotentials import PseudopotentialFormat
from mlx_atomistic.dft.spin_gga import (
    _PRODUCTION_SPIN_PBE_CONTRACT_ID,
    ProductionSpinPBEExchangeCorrelation,
    SpinXCResult,
)
from mlx_atomistic.dft.xc import (
    ExchangeCorrelationFunctional,
    XCResult,
    _float64_grid_dot,
    _float64_grid_integral,
    _float64_grid_reductions,
    _float64_scaled_diff_norm,
)

_ORIGINAL_NONLOCAL_BUILDER = _periodic_nonlocal_operator
_ORIGINAL_LOCAL_POTENTIAL_BUILDER = _periodic_local_potential_grid
_ORIGINAL_BUILD_TIME_REVERSAL = build_time_reversal_ownership
_ORIGINAL_ADMIT_TIME_REVERSAL = admit_time_reversal_bases
_ORIGINAL_BUILD_DENSITY_SYMMETRY_PLAN = _build_density_symmetry_plan
_FIXED_CELL_PLAN_CACHE_LIMIT = 2
_PRESSURE_CHECK_SECONDS = 1.0


@dataclass
class _FixedCellSCFPlan:
    """Reusable position-independent setup state for fixed-cell SCF moves."""

    shared_reciprocal: ReciprocalGrid
    bases: tuple[PlaneWaveBasis, ...]
    spin_bases: tuple[tuple[PlaneWaveBasis, ...], ...]
    gamma_basis: PlaneWaveBasis
    base_ownership: TimeReversalOwnership
    base_density_symmetry_plan: _DensitySymmetryPlan | None
    species_local_cache: dict[str, np.ndarray] = field(default_factory=dict)
    gth_species_base_projectors: dict[int, dict[str, mx.array]] = field(
        default_factory=dict
    )
    upf_species_radials: dict[
        int,
        dict[
            str,
            tuple[
                tuple[mx.array, ...],
                tuple[tuple[int, tuple[int, ...], np.ndarray], ...],
                mx.array,
            ],
        ],
    ] = field(default_factory=dict)
    upf_species_base_projectors: dict[int, dict[str, mx.array]] = field(
        default_factory=dict
    )


_FIXED_CELL_PLAN_CACHE: OrderedDict[tuple[object, ...], _FixedCellSCFPlan] = (
    OrderedDict()
)


def _clear_fixed_cell_plan_cache() -> None:
    """Clear the process-level fixed-cell SCF setup plan cache."""

    _FIXED_CELL_PLAN_CACHE.clear()


def _kpoint_mesh_cache_key(kpoint_mesh: KPointMesh) -> tuple[object, ...]:
    return (
        tuple(
            (point.vector, point.weight, point.coordinate_system)
            for point in kpoint_mesh.points
        ),
        kpoint_mesh._symmetry_reduction,
    )


def _basis_integer_g_cache_key(
    basis_integer_g: Sequence[np.ndarray] | None,
) -> tuple[tuple[tuple[int, ...], bytes], ...] | None:
    if basis_integer_g is None:
        return None
    entries = []
    for array in basis_integer_g:
        values = np.ascontiguousarray(array, dtype=np.int32)
        entries.append((values.shape, values.tobytes()))
    return tuple(entries)


def _get_or_build_fixed_cell_plan(
    system: PeriodicDFTSystem,
    *,
    cutoff_hartree: float,
    kpoint_mesh: KPointMesh,
    basis_integer_g: Sequence[np.ndarray] | None,
    spin_enabled: bool,
) -> _FixedCellSCFPlan:
    key: tuple[object, ...] = (
        np.asarray(system.grid.cell.matrix, dtype=np.float64).tobytes(),
        tuple(int(dim) for dim in system.grid.shape),
        float(cutoff_hartree),
        _kpoint_mesh_cache_key(kpoint_mesh),
        _basis_integer_g_cache_key(basis_integer_g),
        tuple(
            _pseudopotential_fingerprint(pseudo) for pseudo in system.pseudopotentials
        ),
        spin_enabled,
    )
    cached = _FIXED_CELL_PLAN_CACHE.get(key)
    if cached is not None:
        _FIXED_CELL_PLAN_CACHE.move_to_end(key)
        return cached

    ownership = build_time_reversal_ownership(kpoint_mesh)
    shared_reciprocal = ReciprocalGrid.from_real_space(system.grid)

    def build_bases(channel_label: str | None) -> tuple[PlaneWaveBasis, ...]:
        return tuple(
            PlaneWaveBasis.from_reduced_kpoint(
                system.grid,
                cutoff_hartree,
                point.vector,
                reciprocal_grid=shared_reciprocal,
                lane_label=(
                    f"kpoint:{point_index}"
                    if channel_label is None
                    else f"spin:{channel_label}:kpoint:{point_index}"
                ),
                active_integer_g=(
                    None
                    if basis_integer_g is None
                    else basis_integer_g[point_index]
                ),
            )
            for point_index, point in enumerate(kpoint_mesh.points)
        )

    if not spin_enabled:
        bases = build_bases(None)
        spin_bases: tuple[tuple[PlaneWaveBasis, ...], ...] = ()
    else:
        spin_bases = (build_bases("up"), build_bases("down"))
        bases = spin_bases[0]
    base_ownership = admit_time_reversal_bases(ownership, bases)
    base_density_symmetry_plan = _build_density_symmetry_plan(
        kpoint_mesh,
        base_ownership,
        system.grid.shape,
    )
    gamma_basis = PlaneWaveBasis(
        system.grid,
        cutoff_hartree,
        reciprocal_grid=shared_reciprocal,
        lane_label="gamma-local-potential",
    )
    plan = _FixedCellSCFPlan(
        shared_reciprocal=shared_reciprocal,
        bases=bases,
        spin_bases=spin_bases,
        gamma_basis=gamma_basis,
        base_ownership=base_ownership,
        base_density_symmetry_plan=base_density_symmetry_plan,
    )
    _FIXED_CELL_PLAN_CACHE[key] = plan
    _FIXED_CELL_PLAN_CACHE.move_to_end(key)
    while len(_FIXED_CELL_PLAN_CACHE) > _FIXED_CELL_PLAN_CACHE_LIMIT:
        _FIXED_CELL_PLAN_CACHE.popitem(last=False)
    return plan


def _scf_grid_energies(
    density: mx.array,
    hartree: mx.array,
    xc_result: XCResult | SpinXCResult,
    dv: float,
    *,
    spin_densities: tuple[mx.array, mx.array] | None = None,
) -> tuple[float, float, float]:
    """Compute Hartree, XC and density-potential energies at one fixed density."""
    if spin_densities is None:
        products = ((density, xc_result.potential),)
    else:
        products = (
            (spin_densities[0], xc_result.up_potential),
            (spin_densities[1], xc_result.down_potential),
        )
    if type(xc_result) in (XCResult, SpinXCResult):
        coulomb, xc_energy, *channels = _float64_grid_reductions(
            dv, (density, hartree), (xc_result.energy_density, None), *products
        )
    else:
        # A custom functional can define its own integration rule.
        coulomb = _float64_grid_dot(density, hartree, dv)
        xc_energy = (
            float(xc_result.total_energy_float64(dv))
            if hasattr(xc_result, "total_energy_float64")
            else _float64_grid_integral(xc_result.energy_density, dv)
        )
        channels = [_float64_grid_dot(left, right, dv) for left, right in products]
    density_xc = channels[0] if spin_densities is None else channels[0] + channels[1]
    return 0.5 * coulomb, xc_energy, density_xc


def _next_scf_eigensolver_tolerance(
    config: PeriodicSCFConfig,
    current_tolerance: float,
    density_residual: float,
    electron_count: float,
) -> float:
    if not config.adaptive_eigensolver_tolerance:
        return float(config.davidson.tolerance)
    return max(
        float(config.davidson.tolerance),
        min(
            float(current_tolerance),
            float(config.eigensolver_tolerance_scale)
            * float(density_residual)
            / max(1.0, float(electron_count)),
        ),
    )


def _scf_eigensolver_tolerance(
    config: PeriodicSCFConfig,
    history: Sequence[Mapping[str, object]],
    electron_count: float,
    *,
    started_with_density_and_orbitals: bool = False,
) -> float:
    if not config.adaptive_eigensolver_tolerance:
        return float(config.davidson.tolerance)
    tolerance = float(config.initial_eigensolver_tolerance)
    if started_with_density_and_orbitals:
        # Relax stale orbitals toward the new ionic potential before DIIS.
        # Replay the same initial cap on resume, then check every recorded step.
        tolerance = max(float(config.davidson.tolerance), min(tolerance, 1.0e-4))
    for row in history:
        recorded = row.get("eigensolver_tolerance")
        residual = row.get("density_residual")
        if not _is_finite_positive_control(recorded) or not (
            not isinstance(residual, (bool, np.bool_))
            and isinstance(residual, (int, float, np.integer, np.floating))
            and np.isfinite(float(residual))
            and float(residual) >= 0.0
        ):
            msg = "adaptive periodic resume history has a malformed tolerance schedule"
            raise ValueError(msg)
        if not np.isclose(float(recorded), tolerance, rtol=1e-12, atol=0.0):
            msg = "adaptive periodic resume history has an inconsistent tolerance schedule"
            raise ValueError(msg)
        tolerance = _next_scf_eigensolver_tolerance(
            config,
            tolerance,
            float(residual),
            electron_count,
        )
    return tolerance


def _default_periodic_band_count(
    system: PeriodicDFTSystem,
    config: PeriodicSCFConfig,
) -> int:
    """Return the smallest safe default band count for the active spin mode."""

    spin = config.spin
    if spin is None:
        return int(round(system.electron_count / 2.0))
    if spin.mode == "fixed_magnetization":
        moment = float(spin.magnetization)
        largest_channel = 0.5 * (system.electron_count + abs(moment))
        count = int(np.ceil(largest_channel - 1.0e-12))
    else:
        count = int(np.ceil(system.electron_count / 2.0 - 1.0e-12))
    return count + (1 if config.smearing is not None else 0)


def _pack_initial_states(
    bases: Sequence[PlaneWaveBasis],
    initial_coefficients: Sequence[mx.array],
) -> list[_CompactLaneState | _TimeReversalContinuationSeed]:
    states = []
    for basis, coefficients in zip(bases, initial_coefficients, strict=True):
        if isinstance(coefficients, _TimeReversalContinuationSeed):
            state = coefficients
        elif isinstance(coefficients, _CompactLaneState):
            try:
                _require_layout(coefficients, basis._layout)
                state = coefficients
            except ValueError:
                state = _remap_initial_coefficients(coefficients, basis._layout)
        else:
            state, _ = basis._state_from_full(coefficients)
        states.append(state)
    return states


def _time_reversal_subspaces_match(
    owner_state: _CompactLaneState,
    partner_state: _CompactLaneState,
    partner_basis: PlaneWaveBasis,
    permutation: np.ndarray,
    *,
    n_bands: int,
    atol: float = 3e-4,
) -> bool:
    if owner_state.vector_count < n_bands or partner_state.vector_count < n_bands:
        return False
    expected = _time_reversed_compact_values(
        owner_state.values[:n_bands],
        permutation,
    )
    partner_occupied = partner_state.values[:n_bands]
    try:
        expected_orthonormal = partner_basis._orthonormalize_compact(expected)
        partner_orthonormal = partner_basis._orthonormalize_compact(partner_occupied)
    except ValueError:
        return False
    overlap = expected_orthonormal @ mx.conjugate(mx.transpose(partner_orthonormal))
    singular_values = np.linalg.svd(
        np.asarray(overlap, dtype=np.complex128),
        compute_uv=False,
    )
    return bool(
        singular_values.shape == (n_bands,)
        and np.isfinite(singular_values).all()
        and np.all(np.abs(singular_values - 1.0) <= atol)
    )


def _admit_initial_time_reversal(
    ownership: TimeReversalOwnership,
    bases: Sequence[PlaneWaveBasis],
    initial_coefficients: Sequence[mx.array] | None,
    *,
    n_bands: int,
) -> tuple[TimeReversalOwnership, dict[int, _CompactLaneState | None]]:
    if initial_coefficients is None:
        return ownership, dict.fromkeys(ownership.owned_indices)
    states = _pack_initial_states(bases, initial_coefficients)
    admitted = ownership
    visited: set[int] = set()
    for entry in ownership.entries:
        if entry.explicit_index in visited or entry.role != "owner":
            continue
        partner_index = entry.partner_index
        if partner_index is None or partner_index == entry.explicit_index:
            visited.add(entry.explicit_index)
            continue
        owner_state = states[entry.explicit_index]
        partner_state = states[partner_index]
        descriptor_match = (
            isinstance(partner_state, _TimeReversalContinuationSeed)
            and partner_state.owner_index == entry.explicit_index
            and isinstance(owner_state, _CompactLaneState)
            and owner_state.vector_count >= n_bands
        )
        permutation = entry._time_reversal_permutation
        subspace_match = descriptor_match or (
            permutation is not None
            and isinstance(owner_state, _CompactLaneState)
            and isinstance(partner_state, _CompactLaneState)
            and _time_reversal_subspaces_match(
                owner_state,
                partner_state,
                bases[partner_index],
                permutation,
                n_bands=n_bands,
            )
        )
        if not subspace_match:
            admitted = _independent_pair(
                admitted,
                entry.explicit_index,
                "initial_coefficients_time_reversal_mismatch",
            )
        visited.update({entry.explicit_index, partner_index})
    return admitted, {
        index: (None if isinstance(states[index], _TimeReversalContinuationSeed) else states[index])
        for index in admitted.owned_indices
    }


def _owned_kpoint_result(
    *,
    entry: TimeReversalOwnershipEntry,
    basis: PlaneWaveBasis,
    eigen: PeriodicEigenResult,
) -> PeriodicKPointResult:
    return PeriodicKPointResult(
        reduced_kpoint=entry.reduced_kpoint,
        weight=entry.original_weight,
        basis=basis,
        eigen=eigen,
        explicit_index=entry.explicit_index,
        aggregated_weight=entry.aggregated_weight,
        ownership_role=entry.role,
        fallback_reason=entry.fallback_reason,
    )


def _publish_explicit_kpoints(
    ownership: TimeReversalOwnership,
    bases: Sequence[PlaneWaveBasis],
    owned_results: dict[int, PeriodicKPointResult],
    observer: RuntimeObserver | None,
) -> tuple[PeriodicKPointResult, ...]:
    explicit: list[PeriodicKPointResult] = []
    for entry, basis in zip(ownership.entries, bases, strict=True):
        if entry.owner_index == entry.explicit_index:
            explicit.append(owned_results[entry.explicit_index])
            continue
        owner_result = owned_results[entry.owner_index]
        owner_entry = ownership.entry_for(entry.owner_index)
        permutation = owner_entry._time_reversal_permutation
        if permutation is None:
            msg = "admitted time-reversal partner has no active-basis permutation"
            raise RuntimeError(msg)
        eigen = PeriodicEigenResult._from_time_reversal_owner(
            owner=owner_result.eigen,
            partner_basis=basis,
            permutation=permutation,
            observer=observer,
        )
        explicit.append(
            PeriodicKPointResult(
                reduced_kpoint=entry.reduced_kpoint,
                weight=entry.original_weight,
                basis=basis,
                eigen=eigen,
                explicit_index=entry.explicit_index,
                aggregated_weight=entry.aggregated_weight,
                ownership_role=entry.role,
                fallback_reason=entry.fallback_reason,
                occupations=owner_result.occupations,
            )
        )
    return tuple(explicit)


@dataclass(frozen=True)
class _PeriodicSCFSetup:
    """Immutable system and execution resources shared by every iteration."""

    system: PeriodicDFTSystem
    kpoint_mesh: KPointMesh
    config: PeriodicSCFConfig
    compact_policy: _CompactBatchPolicy
    xc: ExchangeCorrelationFunctional | None
    spin_xc: ProductionSpinPBEExchangeCorrelation | None
    spin: PeriodicCollinearSpinConfig | None
    band_count: int
    observer: RuntimeObserver | None
    ownership: TimeReversalOwnership
    density_symmetry_plan: _DensitySymmetryPlan | None
    bases: tuple[PlaneWaveBasis, ...]
    spin_bases: tuple[tuple[PlaneWaveBasis, ...], ...]
    owned_indices: tuple[int, ...]
    nonlocal_operators: dict[int, _PeriodicNonlocalOperator]
    spin_nonlocal_operators: tuple[dict[int, _PeriodicNonlocalOperator], ...]
    local_potential: mx.array
    nlcc_core: _FrozenNLCCCore | None
    mixer: LinearMixer | PulayDIISMixer
    magnetization_mixer: LinearMixer | None
    ewald_energy: float
    resumed: bool
    started_with_density_and_orbitals: bool
    projector_cache: _ProjectorCache


@dataclass
class _PeriodicSCFProgress:
    """Mutable accepted-iteration state owned by one SCF controller."""

    density: mx.array
    spin_densities: tuple[mx.array, mx.array] | None
    previous_states: dict[int, _CompactLaneState | None]
    spin_previous_states: tuple[
        dict[int, _CompactLaneState | None],
        dict[int, _CompactLaneState | None],
    ] | None
    previous_energy: float | None
    history: list[dict[str, float | int | str | None]]
    energy_terms: dict[str, float]
    iteration_start: int
    lineage: tuple[str, ...]
    eigensolver_tolerance: float
    final_owned_results: tuple[PeriodicKPointResult, ...] = ()
    final_spin_owned_results: tuple[
        tuple[PeriodicKPointResult, ...],
        tuple[PeriodicKPointResult, ...],
    ] | None = None
    converged: bool = False
    stopped_at_boundary: bool = False
    final_checkpoint_state: _PeriodicSCFContinuationState | None = None
    density_residual: float = float("inf")
    energy_delta: float | None = None
    timings: dict[str, float] = field(
        # Keep the independent Hartree/XC branches behind one synchronized
        # boundary so timing remains device-inclusive without serializing them.
        default_factory=lambda: {
            "effective_potential": 0.0,
            "eigensolver": 0.0,
            "total": 0.0,
        }
    )


@dataclass(frozen=True)
class _PeriodicSCFIterationResult:
    """One evaluated SCF iteration before convergence or mixing is accepted."""

    owned_results: tuple[PeriodicKPointResult, ...]
    spin_owned_results: tuple[
        tuple[PeriodicKPointResult, ...],
        tuple[PeriodicKPointResult, ...],
    ] | None
    target_density: mx.array
    target_spin_densities: tuple[mx.array, mx.array] | None
    target_count: float
    target_spin_counts: tuple[float, float] | None
    density_residual: float
    magnetization_residual: float | None
    max_orbital_residual: float
    energy_delta: float | None
    energy_terms: dict[str, float]
    occupations: _PeriodicOccupationResult | _PeriodicSpinOccupationResult
    all_eigen_converged: bool
    eigen_residuals_directly_validated: bool


@dataclass(frozen=True)
class _PeriodicSCFPause:
    iteration: int
    max_array_bytes: int | None
    capture: Callable[[_PeriodicSCFContinuationState], None]


_ContinuationHandoff = Callable[[_PeriodicSCFContinuationState], PeriodicSCFContinuation]


class _PeriodicSCFController:
    """Own setup, iteration transitions, continuation, and finalization."""

    def __init__(
        self,
        setup: _PeriodicSCFSetup,
        progress: _PeriodicSCFProgress,
        *,
        checkpoint_callback: Callable[[_PeriodicSCFContinuationState], bool] | None,
        checkpoint_iteration: int | None,
        pause: _PeriodicSCFPause | None,
        handoff: _ContinuationHandoff | None = None,
    ) -> None:
        self.setup = setup
        self.progress = progress
        self.checkpoint_callback = checkpoint_callback
        self.checkpoint_iteration = checkpoint_iteration
        self.pause = pause
        self.handoff = handoff
        self._pressure_check_at = 0.0

    @classmethod
    def create(
        cls,
        system: PeriodicDFTSystem,
        *,
        cutoff_hartree: float,
        kpoint_mesh: KPointMesh,
        n_bands: int | None,
        config: PeriodicSCFConfig | None,
        xc_functional: ExchangeCorrelationFunctional | None,
        initial_density: mx.array | None,
        initial_coefficients: Sequence[mx.array] | None,
        basis_integer_g: Sequence[np.ndarray] | None,
        observer: RuntimeObserver | None,
        projector_cache: _ProjectorCache,
        resume_state: _PeriodicSCFContinuationState | None,
        checkpoint_callback: Callable[[_PeriodicSCFContinuationState], bool] | None,
        checkpoint_iteration: int | None,
        pause: _PeriodicSCFPause | None,
        allow_in_process_resume: bool = False,
        initial_spin_densities: Sequence[mx.array] | None = None,
        handoff: _ContinuationHandoff | None = None,
    ) -> _PeriodicSCFController:
        scf_config = PeriodicSCFConfig() if config is None else config
        compact_policy = scf_config._compact_batch_policy()
        if compact_policy.hpsi_precision == "compensated" and (
            mx.default_device().type != mx.DeviceType.gpu or not mx.metal.is_available()
        ):
            raise RuntimeError("compensated Hpsi requires Metal")
        spin = scf_config.spin
        if spin is not None and xc_functional is not None:
            msg = "collinear spin does not accept an unpolarized xc_functional"
            raise ValueError(msg)
        xc = (
            ProductionPBEExchangeCorrelation() if xc_functional is None else xc_functional
        ) if spin is None else None
        spin_xc = ProductionSpinPBEExchangeCorrelation() if spin is not None else None
        band_count = (
            _default_periodic_band_count(system, scf_config)
            if n_bands is None
            else n_bands
        )
        has_nlcc = cls._validate_request(
            system,
            kpoint_mesh=kpoint_mesh,
            band_count=band_count,
            initial_density=initial_density,
            initial_coefficients=initial_coefficients,
            basis_integer_g=basis_integer_g,
            resume_state=resume_state,
            config=scf_config,
            xc_functional=xc,
            pause=pause,
            checkpoint_callback=checkpoint_callback,
            allow_in_process_resume=allow_in_process_resume,
            initial_spin_densities=initial_spin_densities,
        )
        if not np.isfinite(cutoff_hartree) or cutoff_hartree <= 0.0:
            raise ValueError("cutoff_hartree must be finite and positive")
        if basis_integer_g is None:
            _validate_kpoints_cutoff_grid_coverage(
                system.grid,
                cutoff_hartree,
                kpoint_mesh.points,
                context="periodic SCF",
            )
        grid_size = system.grid.size
        nlcc_groups: list[tuple[object, list[int], np.ndarray]] = []
        nlcc_build_bytes = 0
        if has_nlcc:
            nlcc_groups, nlcc_build_bytes = _nlcc_core_density_plan(
                system.pseudopotentials,
                system.positions,
                grid_size=grid_size,
            )
        active_bound = _active_plane_wave_bound(system.grid, cutoff_hartree)
        channels = 1 if spin is None else 2
        layout_elements = active_bound * len(kpoint_mesh.points)
        if basis_integer_g is not None:
            layout_elements = sum(len(values) for values in basis_integer_g)
        reduction = kpoint_mesh._symmetry_reduction
        # Both preflights cover the local setup peak. The second is based on
        # the actual layouts after the reciprocal grid has been constructed.
        local_bytes = _local_workspace_bytes(
            system.grid, system.pseudopotentials, cache_species=True
        )
        setup_grid_bytes = 64 * grid_size + nlcc_build_bytes + local_bytes
        if reduction is not None:
            operations = {
                member.reciprocal_operation
                for orbit in reduction.orbits
                for member in orbit.members
            }
            # Each permutation has a NumPy index array, its deduplication key,
            # and a device copy. Construct one full-grid coordinate map at a time.
            setup_grid_bytes += (96 + 12 * len(operations)) * grid_size
        # One shared reciprocal grid and its setup workspace, plus each
        # compact layout's host and device indices and kinetic metadata.
        setup_bytes = setup_grid_bytes + 56 * (active_bound + channels * layout_elements)
        _admission.admit(additional_bytes=setup_bytes)
        if observer is not None:
            observer.emit(
                "setup",
                status="started",
                kpoint_count=len(kpoint_mesh.points),
                grid_shape=list(system.grid.shape),
            )
        with observed_phase(observer, "setup"):
            fixed_plan = _get_or_build_fixed_cell_plan(
                system,
                cutoff_hartree=cutoff_hartree,
                kpoint_mesh=kpoint_mesh,
                basis_integer_g=basis_integer_g,
                spin_enabled=spin is not None,
            )
            bases = fixed_plan.bases
            spin_bases = fixed_plan.spin_bases
            if (
                admit_time_reversal_bases is _ORIGINAL_ADMIT_TIME_REVERSAL
                and build_time_reversal_ownership is _ORIGINAL_BUILD_TIME_REVERSAL
            ):
                ownership = fixed_plan.base_ownership
            else:
                ownership = admit_time_reversal_bases(
                    build_time_reversal_ownership(kpoint_mesh),
                    bases,
                )
            if resume_state is None:
                if spin is None:
                    ownership, previous_states = _admit_initial_time_reversal(
                        ownership,
                        bases,
                        initial_coefficients,
                        n_bands=band_count,
                    )
                    spin_previous_states = None
                else:
                    admitted_ownership: TimeReversalOwnership | None = None
                    channel_states = []
                    for channel_bases in spin_bases:
                        channel_ownership, states = _admit_initial_time_reversal(
                            ownership,
                            channel_bases,
                            initial_coefficients,
                            n_bands=band_count,
                        )
                        if admitted_ownership is None:
                            admitted_ownership = channel_ownership
                        elif (
                            channel_ownership is not admitted_ownership
                            and channel_ownership.to_dict()
                            != admitted_ownership.to_dict()
                        ):
                            msg = "spin channels produced inconsistent time-reversal ownership"
                            raise ValueError(msg)
                        channel_states.append(states)
                    if admitted_ownership is not None:
                        ownership = admitted_ownership
                    spin_previous_states = (channel_states[0], channel_states[1])
                    previous_states = channel_states[0]
            else:
                ownership = _periodic_resume._resume_ownership(
                    ownership,
                    resume_state.ownership,
                )
                spin_previous_states = None
            if (
                _build_density_symmetry_plan is _ORIGINAL_BUILD_DENSITY_SYMMETRY_PLAN
                and (
                    ownership is fixed_plan.base_ownership
                    or ownership.to_dict() == fixed_plan.base_ownership.to_dict()
                )
            ):
                density_symmetry_plan = fixed_plan.base_density_symmetry_plan
            else:
                density_symmetry_plan = _build_density_symmetry_plan(
                    kpoint_mesh,
                    ownership,
                    system.grid.shape,
                )
            owned_indices = ownership.owned_indices
            gamma_basis = fixed_plan.gamma_basis
            active_counts = tuple(bases[index].active_count for index in owned_indices)
            density_fields = 24 if spin is None else 40
            if has_nlcc:
                # Resident float64 + float32 frozen core, per-channel XC densities,
                # and host float64 integral overlap across both channels.
                density_fields += 4 if spin is None else 8
            pair_mixing = scf_config.mixer == "spin_diis"
            history_channels = {"linear": 0, "diis": 1, "spin_diis": 2}[scf_config.mixer]
            density_fields += 2 * history_channels * PulayDIISMixer.history_size
            if pair_mixing:
                # Work of one paired step beyond the kept history: the stacked history of
                # both channels, its weighted copy, and up to twelve intermediate pairs.
                density_fields += 4 * PulayDIISMixer.history_size + 24
            if density_symmetry_plan is not None:
                density_fields += density_symmetry_plan.bucket_count
            if scf_config.smearing is None:
                # Direct validation can keep one real density per solved lane.
                density_fields += channels * len(owned_indices)
            save_snapshot_fields = 0
            if pause is not None or checkpoint_callback is not None:
                # Owned boundary copies live simultaneously with active densities
                # and DIIS history during capture (an upper bound if DIIS restarts).
                save_snapshot_fields = 1 if spin is None else 3
                if history_channels:
                    diis_snapshot = (
                        PulayDIISMixer.history_size
                        if checkpoint_callback is not None
                        else min(PulayDIISMixer.history_size, pause.iteration)
                    )
                    save_snapshot_fields += 2 * history_channels * diis_snapshot
            restore_transient_fields = (
                history_channels
                * min(
                    PulayDIISMixer.history_size,
                    len(getattr(resume_state.mixer_state, "residuals", ())),
                )
                if resume_state is not None and history_channels
                else 0
            )
            # Restore completes before SCF iterations and boundary capture, so
            # only the larger of the two non-overlapping extra peaks is live.
            density_fields += max(save_snapshot_fields, restore_transient_fields)
            orbital_bytes = 8 * channels * band_count * sum(active_counts)
            if (
                pause is not None
                or checkpoint_callback is not None
                or resume_state is not None
            ):
                # Resumed previous eigenstates overlap with newly solved states,
                # and boundary capture overlaps active orbitals with owned copies.
                orbital_bytes *= 2
            workspace_bytes = (
                4 * density_fields * grid_size + nlcc_build_bytes + local_bytes + orbital_bytes
                + _compact_davidson_bytes(
                    grid_size,
                    active_counts,
                    n_bands=band_count,
                    max_subspace_size=scf_config.davidson.max_subspace_size,
                    batch_cap=compact_policy.batch_cap,
                    max_transient_bytes=compact_policy.max_transient_bytes,
                )
                + _compact_projector_bytes(
                    system.pseudopotentials, active_counts, projector_cache.byte_budget
                )
            )
            _admission.admit(additional_bytes=workspace_bytes)
            pseudopotential_format = _periodic_pseudopotential_format(
                system.pseudopotentials,
                allow_nlcc=has_nlcc,
            )

            def build_nonlocal(
                point_index: int,
                basis: PlaneWaveBasis,
            ) -> _PeriodicNonlocalOperator:
                if _periodic_nonlocal_operator is not _ORIGINAL_NONLOCAL_BUILDER:
                    if has_nlcc:
                        return _periodic_nonlocal_operator(
                            system.pseudopotentials,
                            basis,
                            system.positions,
                            cache=projector_cache,
                            allow_nlcc=True,
                        )
                    return _periodic_nonlocal_operator(
                        system.pseudopotentials,
                        basis,
                        system.positions,
                        cache=projector_cache,
                    )
                if pseudopotential_format == PseudopotentialFormat.GTH:
                    return PeriodicGTHNonlocalOperator._from_fixed_cell_cache(
                        system.pseudopotentials,
                        basis,
                        system.positions,
                        cache=projector_cache,
                        species_base_projectors=fixed_plan.gth_species_base_projectors.setdefault(
                            point_index,
                            {},
                        ),
                    )
                return PeriodicUPFNonlocalOperator._from_fixed_cell_cache(
                    system.pseudopotentials,
                    basis,
                    system.positions,
                    cache=projector_cache,
                    species_radial_cache=fixed_plan.upf_species_radials.setdefault(
                        point_index,
                        {},
                    ),
                    species_base_projectors=fixed_plan.upf_species_base_projectors.setdefault(
                        point_index,
                        {},
                    ),
                )

            if spin is None:
                nonlocal_operators = {
                    point_index: build_nonlocal(point_index, bases[point_index])
                    for point_index in owned_indices
                }
                spin_nonlocal_operators: tuple[
                    dict[int, _PeriodicNonlocalOperator],
                    ...,
                ] = ()
            else:
                nonlocal_operators = {}
                up_nonlocal_operators = {
                    point_index: build_nonlocal(point_index, spin_bases[0][point_index])
                    for point_index in owned_indices
                }
                down_nonlocal_operators = {
                    point_index: up_nonlocal_operators[
                        point_index
                    ]._rebind_identical_basis(spin_bases[1][point_index])
                    for point_index in owned_indices
                }
                spin_nonlocal_operators = (
                    up_nonlocal_operators,
                    down_nonlocal_operators,
                )
            if _periodic_local_potential_grid is not _ORIGINAL_LOCAL_POTENTIAL_BUILDER:
                if has_nlcc:
                    local_potential = _periodic_local_potential_grid(
                        system.pseudopotentials,
                        gamma_basis,
                        system.positions,
                        allow_nlcc=True,
                    )
                else:
                    local_potential = _periodic_local_potential_grid(
                        system.pseudopotentials,
                        gamma_basis,
                        system.positions,
                    )
            elif pseudopotential_format == PseudopotentialFormat.GTH:
                local_potential = _gth_local_potential_grid_cached(
                    system.pseudopotentials,
                    gamma_basis,
                    system.positions,
                    species_local_cache=fixed_plan.species_local_cache,
                )
            else:
                local_potential = _upf_local_potential_grid_cached(
                    system.pseudopotentials,
                    gamma_basis,
                    system.positions,
                    species_local_cache=fixed_plan.species_local_cache,
                )
            nlcc_core = (
                _build_frozen_nlcc_core_admitted(
                    system.pseudopotentials,
                    gamma_basis,
                    system.positions,
                    groups=nlcc_groups,
                )
                if has_nlcc
                else None
            )
            if pair_mixing:
                # The provisional densities are already damped, so the mixer adds nothing.
                mixer = PulayDIISMixer(beta=1.0, name="spin-pulay-diis")
            elif scf_config.mixer == "diis":
                mixer = PulayDIISMixer(beta=scf_config.mixing_beta)
            else:
                mixer = LinearMixer(beta=scf_config.mixing_beta)
            magnetization_mixer = (
                None
                if spin is None
                else LinearMixer(beta=spin.magnetization_mixing_beta)
            )
            if resume_state is None:
                if spin is not None and initial_spin_densities is not None:
                    spin_densities = cls._scaled_spin_densities(
                        system, initial_spin_densities, spin
                    )
                    density = spin_densities[0] + spin_densities[1]
                else:
                    density = cls._initial_density(system, initial_density)
                    spin_densities = cls._initial_spin_densities(system, density, spin)
                previous_energy: float | None = None
                history: list[dict[str, float | int | str | None]] = []
                energy_terms: dict[str, float] = {}
                iteration_start = 1
                lineage: tuple[str, ...] = ()
            else:
                if spin is None:
                    (
                        density,
                        previous_states,
                        restored_energy,
                        history,
                        energy_terms,
                    ) = _periodic_resume._restore_continuation_state(
                        resume_state,
                        bases=bases,
                        ownership=ownership,
                        band_count=band_count,
                        grid=system.grid,
                        electron_count=system.electron_count,
                        mixer=mixer,
                    )
                    spin_densities = None
                else:
                    if magnetization_mixer is None:
                        raise RuntimeError("spin resume requires a magnetization mixer")
                    (
                        density,
                        restored_spin_states,
                        spin_densities,
                        restored_energy,
                        history,
                        energy_terms,
                    ) = _periodic_resume._restore_spin_continuation_state(
                        resume_state,
                        up_bases=spin_bases[0],
                        down_bases=spin_bases[1],
                        ownership=ownership,
                        band_count=band_count,
                        grid=system.grid,
                        electron_count=system.electron_count,
                        expected_magnetization=(
                            float(spin.magnetization)
                            if spin.mode == "fixed_magnetization"
                            else None
                        ),
                        mixer=mixer,
                        magnetization_mixer=magnetization_mixer,
                        mixer_shape=(2, *system.grid.shape) if pair_mixing else None,
                    )
                    spin_previous_states = restored_spin_states
                    previous_states = restored_spin_states[0]
                previous_energy = restored_energy
                iteration_start = resume_state.completed_iteration + 1
                lineage = resume_state.lineage
            ewald = periodic_ewald_energy(
                system.charges,
                system.positions,
                system.grid.cell,
            )
            started_with_density_and_orbitals = (
                (initial_density is not None or initial_spin_densities is not None)
                and initial_coefficients is not None
                if resume_state is None
                else resume_state.started_with_density_and_orbitals
            )
            eigensolver_tolerance = _scf_eigensolver_tolerance(
                scf_config,
                history,
                system.electron_count,
                started_with_density_and_orbitals=started_with_density_and_orbitals,
            )
        setup = _PeriodicSCFSetup(
            system=system,
            kpoint_mesh=kpoint_mesh,
            config=scf_config,
            compact_policy=compact_policy,
            xc=xc,
            spin_xc=spin_xc,
            spin=spin,
            band_count=band_count,
            observer=observer,
            ownership=ownership,
            density_symmetry_plan=density_symmetry_plan,
            bases=bases,
            spin_bases=spin_bases,
            owned_indices=owned_indices,
            nonlocal_operators=nonlocal_operators,
            spin_nonlocal_operators=spin_nonlocal_operators,
            local_potential=local_potential,
            nlcc_core=nlcc_core,
            mixer=mixer,
            magnetization_mixer=magnetization_mixer,
            ewald_energy=ewald,
            resumed=resume_state is not None,
            started_with_density_and_orbitals=started_with_density_and_orbitals,
            projector_cache=projector_cache,
        )
        progress = _PeriodicSCFProgress(
            density=density,
            spin_densities=spin_densities,
            previous_states=previous_states,
            spin_previous_states=spin_previous_states,
            previous_energy=previous_energy,
            history=history,
            energy_terms=energy_terms,
            iteration_start=iteration_start,
            lineage=lineage,
            eigensolver_tolerance=eigensolver_tolerance,
        )
        cls._emit_setup_completed(setup, progress)
        return cls(
            setup,
            progress,
            checkpoint_callback=checkpoint_callback,
            checkpoint_iteration=checkpoint_iteration,
            pause=pause,
            handoff=handoff,
        )

    @staticmethod
    def _validate_request(
        system: PeriodicDFTSystem,
        *,
        kpoint_mesh: KPointMesh,
        band_count: int,
        initial_density: mx.array | None,
        initial_coefficients: Sequence[mx.array] | None,
        basis_integer_g: Sequence[np.ndarray] | None,
        resume_state: _PeriodicSCFContinuationState | None,
        config: PeriodicSCFConfig,
        xc_functional: ExchangeCorrelationFunctional | None = None,
        pause: _PeriodicSCFPause | None = None,
        checkpoint_callback: Callable[[_PeriodicSCFContinuationState], bool] | None = None,
        allow_in_process_resume: bool = False,
        initial_spin_densities: Sequence[mx.array] | None = None,
    ) -> bool:
        has_nlcc = _validate_periodic_upf_nlcc_execution(
            system.pseudopotentials,
            spin=config.spin,
            smearing=config.smearing,
            xc_functional=xc_functional,
            hpsi_precision=config.hpsi_precision,
            point_group_symmetry_reduced=kpoint_mesh.point_group_symmetry_reduced,
            allow_gpu=True,
            allow_fixed_collinear_spin=True,
        )
        if has_nlcc and (
            checkpoint_callback is not None
            or (resume_state is not None and not allow_in_process_resume)
        ):
            msg = (
                "periodic UPF nonlinear core correction does not support "
                "durable checkpoints"
            )
            raise ValueError(msg)
        if checkpoint_callback is not None or (
            resume_state is not None and not allow_in_process_resume
        ):
            config._require_durable_mixer()
        if type(band_count) is not int or band_count <= 0:
            msg = "n_bands must be a positive non-bool integer"
            raise ValueError(msg)
        capacity = 2.0 * band_count
        spin = config.spin
        if spin is None:
            if config.smearing is None:
                if abs(capacity - system.electron_count) > 1e-8:
                    msg = "fixed periodic occupations require two electrons per computed band"
                    raise ValueError(msg)
            elif capacity <= system.electron_count:
                msg = "Fermi-Dirac smearing requires at least one partially empty band"
                raise ValueError(msg)
        else:
            if spin.initial_magnetization is not None and abs(
                float(spin.initial_magnetization)
            ) > system.electron_count:
                msg = "initial magnetization must lie within the electron count"
                raise ValueError(msg)
            if spin.mode == "fixed_magnetization":
                moment = float(spin.magnetization)
                if abs(moment) > system.electron_count:
                    msg = "fixed magnetization must lie within the electron count"
                    raise ValueError(msg)
                targets = (
                    0.5 * (system.electron_count + moment),
                    0.5 * (system.electron_count - moment),
                )
                if config.smearing is None and any(
                    not np.isclose(target, round(target), atol=1.0e-10, rtol=0.0)
                    for target in targets
                ):
                    msg = "fixed spin occupations require integer channel electron counts"
                    raise ValueError(msg)
                if any(target > band_count for target in targets):
                    msg = "n_bands is smaller than a fixed spin-channel electron count"
                    raise ValueError(msg)
            elif capacity <= system.electron_count:
                msg = "unconstrained spin requires partially empty two-channel capacity"
                raise ValueError(msg)
        if any(point.coordinate_system != "reduced" for point in kpoint_mesh.points):
            msg = "periodic SCF requires reduced-coordinate k-points"
            raise ValueError(msg)
        if initial_coefficients is not None and len(initial_coefficients) != len(
            kpoint_mesh.points
        ):
            msg = "initial_coefficients length must match the k-point mesh"
            raise ValueError(msg)
        if basis_integer_g is not None and len(basis_integer_g) != len(
            kpoint_mesh.points
        ):
            msg = "basis_integer_g length must match the k-point mesh"
            raise ValueError(msg)
        if initial_spin_densities is not None:
            if spin is None:
                msg = "initial_spin_densities requires a collinear spin configuration"
                raise ValueError(msg)
            if initial_density is not None:
                msg = "initial_density and initial_spin_densities are mutually exclusive"
                raise ValueError(msg)
            if len(initial_spin_densities) != 2:
                msg = "initial_spin_densities must hold the up and down densities"
                raise ValueError(msg)
        if resume_state is not None and (
            initial_density is not None
            or initial_spin_densities is not None
            or initial_coefficients is not None
            or basis_integer_g is not None
        ):
            msg = "periodic resume state is mutually exclusive with public initial guesses"
            raise ValueError(msg)
        if resume_state is not None and resume_state.completed_iteration >= config.max_iterations:
            msg = "periodic resume state has no remaining SCF iteration"
            raise ValueError(msg)
        return has_nlcc

    @staticmethod
    def _initial_density(
        system: PeriodicDFTSystem,
        initial_density: mx.array | None,
    ) -> mx.array:
        if initial_density is None:
            return mx.full(
                system.grid.shape,
                system.electron_count / system.grid.volume,
            )
        density = mx.real(mx.array(initial_density))
        if density.shape != system.grid.shape:
            msg = "initial_density must have shape system.grid.shape"
            raise ValueError(msg)
        count = _float64_grid_integral(density, system.grid.dv)
        if count <= 0.0:
            msg = "initial_density must integrate to a positive count"
            raise ValueError(msg)
        return density * (system.electron_count / count)

    @staticmethod
    def _initial_spin_densities(
        system: PeriodicDFTSystem,
        total_density: mx.array,
        spin: PeriodicCollinearSpinConfig | None,
    ) -> tuple[mx.array, mx.array] | None:
        if spin is None:
            return None
        moment = (
            float(spin.initial_magnetization or 0.0)
            if spin.mode == "unconstrained"
            else float(spin.magnetization)
        )
        up_fraction = 0.5 * (1.0 + moment / system.electron_count)
        up = (total_density * up_fraction).astype(mx.float32)
        down = (total_density - up).astype(mx.float32)
        mx.eval(up, down)
        return up, down

    @staticmethod
    def _scaled_spin_densities(
        system: PeriodicDFTSystem,
        initial_spin_densities: Sequence[mx.array],
        spin: PeriodicCollinearSpinConfig,
    ) -> tuple[mx.array, mx.array]:
        """Scale supplied channel densities to the electron counts of this calculation.

        A fixed magnetization sets the count of each channel. An unconstrained run keeps
        the supplied ratio and only scales the total.
        """

        channels = [mx.real(mx.array(values)) for values in initial_spin_densities]
        if any(channel.shape != system.grid.shape for channel in channels):
            msg = "initial_spin_densities must have shape system.grid.shape"
            raise ValueError(msg)
        counts = [_float64_grid_integral(channel, system.grid.dv) for channel in channels]
        if not all(np.isfinite(count) and count >= 0.0 for count in counts) or sum(counts) <= 0.0:
            msg = "initial_spin_densities must integrate to a positive electron count"
            raise ValueError(msg)
        if spin.mode == "fixed_magnetization":
            moment = float(spin.magnetization)
            targets = (
                0.5 * (system.electron_count + moment),
                0.5 * (system.electron_count - moment),
            )
            if any(
                target > 0.0 and count <= 0.0
                for target, count in zip(targets, counts, strict=True)
            ):
                msg = "initial_spin_densities has an empty channel that must hold electrons"
                raise ValueError(msg)
            scales = [
                target / count if count > 0.0 else 0.0
                for target, count in zip(targets, counts, strict=True)
            ]
        else:
            scales = [system.electron_count / sum(counts)] * 2
        up, down = (
            (channel * scale).astype(mx.float32)
            for channel, scale in zip(channels, scales, strict=True)
        )
        mx.eval(up, down)
        return up, down

    @staticmethod
    def _static_grid_bytes(setup: _PeriodicSCFSetup) -> int:
        """Return the full-grid bytes a run keeps besides its mixing history."""

        symmetry_bytes = (
            0
            if setup.density_symmetry_plan is None
            else setup.density_symmetry_plan.persistent_bytes
        )
        core_bytes = 0 if setup.nlcc_core is None else setup.system.grid.size * 12
        return setup.system.grid.size * 4 * 4 + symmetry_bytes + core_bytes

    @staticmethod
    def _emit_setup_completed(
        setup: _PeriodicSCFSetup,
        progress: _PeriodicSCFProgress,
    ) -> None:
        observer = setup.observer
        if observer is None:
            return
        observer.record_memory(
            "shared_full_grid_bytes", _PeriodicSCFController._static_grid_bytes(setup)
        )
        observer.record_memory("persistent_projector_bytes", 0)
        observer.emit(
            "setup",
            status="completed",
            active_counts=[basis.active_count for basis in setup.bases],
            owned_indices=list(setup.owned_indices),
            owned_active_counts=[setup.bases[index].active_count for index in setup.owned_indices],
            representative_count=len(setup.ownership.representative_indices),
            fallback_reasons=setup.ownership.fallback_reasons,
            batch_policy=setup.config.batch_policy(),
            spin_channel_count=2 if setup.spin is not None else 1,
            resumed=setup.resumed,
            iteration_start=progress.iteration_start,
        )

    def run(self) -> PeriodicSCFResult:
        total_start = perf_counter()
        self._pressure_check_at = monotonic() + _PRESSURE_CHECK_SECONDS
        iteration = self.progress.iteration_start - 1
        for iteration in range(
            self.progress.iteration_start,
            self.setup.config.max_iterations + 1,
        ):
            self._emit_iteration_started(iteration)
            outcome = self._evaluate_iteration(iteration)
            self._record_iteration(iteration, outcome)
            if self._accept_converged(iteration, outcome):
                break
            self._advance_unconverged(outcome)
            if self._stop_at_boundary(iteration):
                self.progress.stopped_at_boundary = True
                break
            if iteration < self.setup.config.max_iterations:
                self._recheck_host_pressure(iteration)
        self.progress.timings["total"] = (perf_counter() - total_start) * 1000.0
        return self._finalize(iteration)

    def _emit_iteration_started(self, iteration: int) -> None:
        observer = self.setup.observer
        if observer is not None:
            observer.emit(
                "scf_iteration",
                status="started",
                iteration=iteration,
                total_iterations=self.setup.config.max_iterations,
                eigensolver_tolerance=self.progress.eigensolver_tolerance,
            )

    def _evaluate_iteration(self, iteration: int) -> _PeriodicSCFIterationResult:
        if self.setup.spin is not None:
            return self._evaluate_spin_iteration(iteration)
        hartree, xc_result, effective_snapshot = self._effective_potential()
        (
            owned_results,
            max_orbital_residual,
            orbital_densities,
            eigen_residuals_directly_validated,
        ) = self._solve_owned_kpoints(
            iteration,
            effective_snapshot,
        )
        with observed_phase(self.setup.observer, "density"):
            smearing = self.setup.config.smearing
            occupations = _resolve_periodic_occupations(
                [result.eigen._eigenvalues_f64 for result in owned_results],
                [result.integration_weight for result in owned_results],
                electron_count=self.setup.system.electron_count,
                smearing_width_hartree=(
                    None if smearing is None else smearing.width_hartree
                ),
            )
            owned_results = tuple(
                replace(result, occupations=values)
                for result, values in zip(
                    owned_results,
                    occupations.occupations,
                    strict=True,
                )
            )
            target_density = _density_from_kpoints(
                owned_results,
                occupation=2.0 if smearing is None else None,
                policy=self.setup.compact_policy,
                observer=self.setup.observer,
                orbital_densities=(
                    orbital_densities if smearing is None else None
                ),
                symmetry_plan=self.setup.density_symmetry_plan,
            )
            mx.eval(target_density, self.progress.density)
            dv = self.setup.system.grid.dv
            target_count = _float64_grid_integral(target_density, dv)
            scale = self.setup.system.electron_count / target_count
            density_residual = _float64_scaled_diff_norm(
                target_density, scale, self.progress.density, dv
            )
            target_density = target_density * scale
        band_energy = sum(
            result.integration_weight
            * float(
                np.dot(
                    np.asarray(result.occupations, dtype=np.float64),
                    result.eigen._eigenvalues_f64,
                )
            )
            for result in owned_results
        )
        hartree_energy, xc_energy, density_xc = _scf_grid_energies(
            self.progress.density, hartree, xc_result, dv
        )
        internal_energy = (
            band_energy - hartree_energy + xc_energy - density_xc + self.setup.ewald_energy
        )
        entropy_correction = -(
            0.0
            if smearing is None
            else smearing.width_hartree * occupations.electronic_entropy
        )
        total_energy = internal_energy + entropy_correction
        energy_delta = (
            None
            if self.progress.previous_energy is None
            else total_energy - self.progress.previous_energy
        )
        energy_terms = {
            "band": band_energy,
            "hartree": hartree_energy,
            "xc": xc_energy,
            "density_xc_potential": density_xc,
            "ion_ewald": self.setup.ewald_energy,
            "total": total_energy,
        }
        if smearing is not None:
            energy_terms.update(
                {
                    "internal_total": internal_energy,
                    "entropy_correction": entropy_correction,
                }
            )
        return _PeriodicSCFIterationResult(
            owned_results=owned_results,
            spin_owned_results=None,
            target_density=target_density,
            target_spin_densities=None,
            target_count=target_count,
            target_spin_counts=None,
            density_residual=density_residual,
            magnetization_residual=None,
            max_orbital_residual=max_orbital_residual,
            energy_delta=energy_delta,
            energy_terms=energy_terms,
            occupations=occupations,
            all_eigen_converged=all(result.eigen.converged for result in owned_results),
            eigen_residuals_directly_validated=eigen_residuals_directly_validated,
        )

    def _evaluate_spin_iteration(self, iteration: int) -> _PeriodicSCFIterationResult:
        hartree, xc_result, effective_snapshots = self._spin_effective_potentials()
        solved = tuple(
            self._solve_owned_kpoints(
                iteration,
                effective_snapshot,
                channel_index=channel_index,
            )
            for channel_index, effective_snapshot in enumerate(effective_snapshots)
        )
        owned_by_channel = (solved[0][0], solved[1][0])
        with observed_phase(self.setup.observer, "density"):
            smearing = self.setup.config.smearing
            spin = self.setup.spin
            if spin is None:
                raise RuntimeError("spin iteration requires a spin configuration")
            occupations = _resolve_periodic_spin_occupations(
                (
                    tuple(
                        result.eigen._eigenvalues_f64
                        for result in owned_by_channel[0]
                    ),
                    tuple(
                        result.eigen._eigenvalues_f64
                        for result in owned_by_channel[1]
                    ),
                ),
                tuple(result.integration_weight for result in owned_by_channel[0]),
                electron_count=self.setup.system.electron_count,
                smearing_width_hartree=(
                    None if smearing is None else smearing.width_hartree
                ),
                magnetization=(
                    float(spin.magnetization)
                    if spin.mode == "fixed_magnetization"
                    else None
                ),
            )
            resolved_channels = tuple(
                tuple(
                    replace(result, occupations=values)
                    for result, values in zip(results, channel_occupations, strict=True)
                )
                for results, channel_occupations in zip(
                    owned_by_channel,
                    occupations.occupations,
                    strict=True,
                )
            )
            dv = self.setup.system.grid.dv
            target_channels = []
            raw_counts = []
            for channel_index, results in enumerate(resolved_channels):
                orbital_densities = solved[channel_index][2]
                target = _density_from_kpoints(
                    results,
                    occupation=None if orbital_densities is None else 1.0,
                    policy=self.setup.compact_policy,
                    observer=self.setup.observer,
                    orbital_densities=orbital_densities,
                    symmetry_plan=self.setup.density_symmetry_plan,
                )
                raw_count = _float64_grid_integral(target, dv)
                expected_count = occupations.electron_counts[channel_index]
                if expected_count == 0.0:
                    target = mx.zeros_like(target)
                elif raw_count <= 0.0 or not np.isfinite(raw_count):
                    raise ValueError("spin density construction produced an empty channel")
                else:
                    target = target * (expected_count / raw_count)
                target_channels.append(target)
                raw_counts.append(raw_count)
            target_spin_densities = (target_channels[0], target_channels[1])
            target_density = target_channels[0] + target_channels[1]
            target_magnetization = target_channels[0] - target_channels[1]
            current_spin = self.progress.spin_densities
            if current_spin is None:
                raise RuntimeError("spin iteration has no accepted channel densities")
            current_magnetization = current_spin[0] - current_spin[1]
            mx.eval(
                target_channels[0],
                target_channels[1],
                target_density,
                target_magnetization,
                self.progress.density,
                current_magnetization,
            )
            charge_residual = _float64_scaled_diff_norm(
                target_density,
                1.0,
                self.progress.density,
                dv,
            )
            magnetization_residual = _float64_scaled_diff_norm(
                target_magnetization,
                1.0,
                current_magnetization,
                dv,
            )
            density_residual = max(charge_residual, magnetization_residual)

        band_energy = sum(
            result.integration_weight
            * float(
                np.dot(
                    np.asarray(result.occupations, dtype=np.float64),
                    result.eigen._eigenvalues_f64,
                )
            )
            for channel_results in resolved_channels
            for result in channel_results
        )
        hartree_energy, xc_energy, density_xc = _scf_grid_energies(
            self.progress.density, hartree, xc_result, dv, spin_densities=current_spin
        )
        internal_energy = (
            band_energy - hartree_energy + xc_energy - density_xc + self.setup.ewald_energy
        )
        entropy_correction = -(
            0.0
            if smearing is None
            else smearing.width_hartree * occupations.electronic_entropy
        )
        total_energy = internal_energy + entropy_correction
        energy_delta = (
            None
            if self.progress.previous_energy is None
            else total_energy - self.progress.previous_energy
        )
        energy_terms = {
            "band": band_energy,
            "hartree": hartree_energy,
            "xc": xc_energy,
            "density_xc_potential": density_xc,
            "ion_ewald": self.setup.ewald_energy,
            "total": total_energy,
        }
        if smearing is not None:
            energy_terms.update(
                {
                    "internal_total": internal_energy,
                    "entropy_correction": entropy_correction,
                }
            )
        all_results = resolved_channels[0] + resolved_channels[1]
        return _PeriodicSCFIterationResult(
            owned_results=(),
            spin_owned_results=(resolved_channels[0], resolved_channels[1]),
            target_density=target_density,
            target_spin_densities=target_spin_densities,
            target_count=sum(occupations.electron_counts),
            target_spin_counts=occupations.electron_counts,
            density_residual=density_residual,
            magnetization_residual=magnetization_residual,
            max_orbital_residual=max(solved[0][1], solved[1][1]),
            energy_delta=energy_delta,
            energy_terms=energy_terms,
            occupations=occupations,
            all_eigen_converged=all(result.eigen.converged for result in all_results),
            eigen_residuals_directly_validated=solved[0][3] and solved[1][3],
        )

    def _spin_effective_potentials(
        self,
    ) -> tuple[mx.array, SpinXCResult, tuple[mx.array, mx.array]]:
        start = perf_counter()
        spin_densities = self.progress.spin_densities
        spin_xc = self.setup.spin_xc
        if spin_densities is None or spin_xc is None:
            raise RuntimeError("spin effective potential requires two channel densities")
        hartree = hartree_potential(self.progress.density, self.setup.system.grid)
        if self.setup.nlcc_core is None:
            xc_up, xc_down = spin_densities
        else:
            half_core = (0.5 * self.setup.nlcc_core.core_density_f32).astype(mx.float32)
            xc_up = (spin_densities[0] + half_core).astype(mx.float32)
            xc_down = (spin_densities[1] + half_core).astype(mx.float32)
        xc_result = spin_xc.evaluate(
            xc_up,
            xc_down,
            self.setup.system.grid,
        )
        snapshots = (
            mx.array(self.setup.local_potential + hartree + xc_result.up_potential),
            mx.array(self.setup.local_potential + hartree + xc_result.down_potential),
        )
        finite = (
            mx.all(mx.isfinite(xc_result.energy_density))
            & mx.all(mx.isfinite(xc_result.potentials))
            & mx.isfinite(xc_result.total_energy)
            & mx.all(mx.isfinite(snapshots[0]))
            & mx.all(mx.isfinite(snapshots[1]))
        )
        mx.eval(
            snapshots[0],
            snapshots[1],
            hartree,
            xc_result.energy_density,
            xc_result.up_potential,
            xc_result.down_potential,
            finite,
        )
        self.progress.timings["effective_potential"] += (
            perf_counter() - start
        ) * 1000.0
        if not bool(finite):
            raise ValueError("spin SCF effective potential is non-finite")
        return hartree, xc_result, snapshots

    def _effective_potential(self) -> tuple[mx.array, XCResult, mx.array]:
        start = perf_counter()
        hartree = hartree_potential(self.progress.density, self.setup.system.grid)
        if self.setup.xc is None:
            raise RuntimeError("unpolarized effective potential requires an XC functional")
        xc_density = (
            self.progress.density
            if self.setup.nlcc_core is None
            else (
                self.progress.density + self.setup.nlcc_core.core_density_f32
            ).astype(mx.float32)
        )
        xc_result = self.setup.xc.evaluate(
            xc_density,
            self.setup.system.grid,
        )
        effective_snapshot = mx.array(self.setup.local_potential + hartree + xc_result.potential)
        xc_finite = (
            mx.all(mx.isfinite(xc_result.energy_density))
            & mx.all(mx.isfinite(xc_result.potential))
            & mx.isfinite(xc_result.total_energy)
        )
        effective_finite = mx.all(mx.isfinite(effective_snapshot))
        mx.eval(
            effective_snapshot,
            hartree,
            xc_result.energy_density,
            xc_result.potential,
            xc_finite,
            effective_finite,
        )
        self.progress.timings["effective_potential"] += (
            perf_counter() - start
        ) * 1000.0
        if not bool(xc_finite):
            msg = "SCF exchange-correlation result is non-finite"
            raise ValueError(msg)
        if not bool(effective_finite):
            msg = "SCF effective potential is non-finite"
            raise ValueError(msg)
        return hartree, xc_result, effective_snapshot

    def _fills_every_band(self, channel_index: int | None) -> bool:
        """Return whether each computed band is known to be occupied before the eigensolve.

        Direct validation rotates the bands after its inverse FFT. Only the density of all
        bands is unchanged by that rotation, so a partly filled channel cannot reuse it.
        Smearing sets the occupations after every k-point is solved.
        """

        if self.setup.config.smearing is not None:
            return False
        if channel_index is None:
            return True
        spin = self.setup.spin
        if spin is None or spin.magnetization is None:
            return False
        moment = float(spin.magnetization) * (1.0 if channel_index == 0 else -1.0)
        channel_count = 0.5 * (self.setup.system.electron_count + moment)
        return abs(channel_count - self.setup.band_count) <= 1.0e-10

    def _separate_density_fits(self, states: Sequence[_CompactLaneState]) -> bool:
        """Return whether the density step may run its own inverse FFT under the byte limit."""

        policy = self.setup.compact_policy
        for members, capacity in _density_capacity_groups(states, policy):
            # The last member has the largest active count of its group.
            widest = states[members[-1]]
            try:
                plan = _compact_batch_plan(
                    (widest,),
                    policy=policy,
                    lane_capacity=capacity.lanes,
                    vector_capacity=self.setup.band_count,
                    active_capacity=capacity.active,
                )
            except ValueError:
                return False
            required = _density_batch_bytes(plan)
            if self.setup.density_symmetry_plan is not None:
                # Symmetry adds at least one bucket and one result grid of float32 values.
                required += 8 * plan.grid_size
            if required > policy.max_transient_bytes:
                return False
        return True

    def _solve_owned_kpoints(
        self,
        iteration: int,
        effective_snapshot: mx.array,
        *,
        channel_index: int | None = None,
    ) -> tuple[
        tuple[PeriodicKPointResult, ...],
        float,
        tuple[mx.array, ...] | None,
        bool,
    ]:
        start = perf_counter()
        if channel_index is None:
            bases = self.setup.bases
            nonlocal_operators = self.setup.nonlocal_operators
            previous_states = self.progress.previous_states
        else:
            bases = self.setup.spin_bases[channel_index]
            nonlocal_operators = self.setup.spin_nonlocal_operators[channel_index]
            spin_previous_states = self.progress.spin_previous_states
            if spin_previous_states is None:
                raise RuntimeError("spin eigensolve has no previous channel states")
            previous_states = spin_previous_states[channel_index]
        operators_by_index = {
            point_index: PeriodicKohnShamOperator._from_shared_potential(
                bases[point_index],
                effective_snapshot,
                nonlocal_operators[point_index],
                self.setup.observer,
            )
            for point_index in self.setup.owned_indices
        }
        lane_to_index = {
            bases[point_index]._layout.lane_id: point_index
            for point_index in self.setup.owned_indices
        }
        iteration_davidson = replace(
            self.setup.config.davidson,
            tolerance=self.progress.eigensolver_tolerance,
        )
        require_direct_validation = (
            not self.setup.config.adaptive_eigensolver_tolerance
            or self.progress.eigensolver_tolerance
            <= float(self.setup.config.davidson.tolerance)
        )
        trials = {
            point_index: _initial_trial(
                bases[point_index],
                self.setup.band_count,
                previous_states.get(point_index),
            )
            for point_index in self.setup.owned_indices
        }
        scheduler = _DavidsonScheduler(
            policy=self.setup.compact_policy,
            submission_callback=self._submission_callback(
                iteration,
                lane_to_index,
            ),
        )
        capture_orbital_density = (
            require_direct_validation
            and self._fills_every_band(channel_index)
            and (
                scheduler.can_capture_densities(
                    tuple(operators_by_index.values()),
                    tuple(trials.values()),
                    self.setup.band_count,
                )
                # That estimate is an upper bound, so give up the capture only for a
                # separate FFT that fits.
                or not self._separate_density_fits(tuple(trials.values()))
            )
        )
        requests = tuple(
            _DavidsonLaneRequest(
                lane_id=bases[point_index]._layout.lane_id,
                operator=operators_by_index[point_index],
                n_bands=self.setup.band_count,
                config=iteration_davidson,
                trial=trials[point_index],
                observer=self.setup.observer,
                # Repeated complex64 rotations can leave a warm start within
                # the rank guard but outside the final residual tolerance.
                # Refresh its Gram matrix before direct validation.
                trial_is_orthonormal=(
                    previous_states.get(point_index) is None
                    or (
                        not require_direct_validation
                        and (self.setup.resumed or iteration > self.progress.iteration_start)
                    )
                ),
                require_direct_validation=require_direct_validation,
                capture_orbital_density=capture_orbital_density,
            )
            for point_index in self.setup.owned_indices
        )
        with observed_phase(
            self.setup.observer,
            "eigensolver_control",
            synchronize=False,
        ):
            eigen_outcome = _DavidsonEngine(scheduler=scheduler).solve(requests)
        if eigen_outcome.failures:
            self._raise_eigensolver_failure(
                iteration,
                requests,
                lane_to_index,
                eigen_outcome.failures,
            )
        owned_by_index: dict[int, PeriodicKPointResult] = {}
        orbital_density_by_index: dict[int, mx.array] | None = (
            {} if capture_orbital_density else None
        )
        max_orbital_residual = 0.0
        for point_index in self.setup.owned_indices:
            basis = bases[point_index]
            entry = self.setup.ownership.entry_for(point_index)
            eigen = eigen_outcome.result_for(basis._layout.lane_id)
            if orbital_density_by_index is not None:
                orbital_density_by_index[point_index] = (
                    eigen_outcome.orbital_density_for(basis._layout.lane_id)
                )
            add_observed_work(self.setup.observer, {"kpoint_lane_solves": 1})
            if entry.role == "owner":
                add_observed_work(
                    self.setup.observer,
                    {"representative_lane_solves": 1},
                )
            max_orbital_residual = max(
                max_orbital_residual,
                eigen_outcome.max_residual_for(basis._layout.lane_id),
            )
            owned_by_index[point_index] = _owned_kpoint_result(
                entry=entry,
                basis=basis,
                eigen=eigen,
            )
        self.progress.timings["eigensolver"] += (perf_counter() - start) * 1000.0
        return (
            tuple(owned_by_index[index] for index in self.setup.owned_indices),
            max_orbital_residual,
            (
                None
                if orbital_density_by_index is None
                else tuple(
                    orbital_density_by_index[index]
                    for index in self.setup.owned_indices
                )
            ),
            require_direct_validation,
        )

    def _submission_callback(
        self,
        iteration: int,
        lane_to_index: dict[str, int],
    ) -> Callable[
        [
            str,
            int,
            tuple[_DavidsonApplicationTicket, ...],
            _CompactBatch,
            dict[str, Exception],
        ],
        None,
    ]:
        def emit_submission(
            status: str,
            batch_index: int,
            tickets: tuple[_DavidsonApplicationTicket, ...],
            batch: _CompactBatch,
            failures: dict[str, Exception],
        ) -> None:
            observer = self.setup.observer
            if observer is None or not observer.detail_events:
                return
            explicit_indices = [lane_to_index[ticket.lane_id] for ticket in tickets]
            complete_transient_bytes = PeriodicKohnShamOperator._estimated_batch_transient_bytes(
                [ticket.operator for ticket in tickets],
                batch,
                captured_density_lanes=sum(ticket.capture_orbital_density for ticket in tickets),
            )
            fields: dict[str, object] = {
                "status": status,
                "scf_iteration": iteration,
                "batch_index": batch_index,
                "batch_size": len(tickets),
                "lane_capacity": batch.lane_capacity,
                "lane_ids": [ticket.lane_id for ticket in tickets],
                "purposes": [ticket.purpose for ticket in tickets],
                "reduced_kpoints": [
                    list(self.setup.kpoint_mesh.points[index].vector) for index in explicit_indices
                ],
                "explicit_indices": explicit_indices,
                "active_counts": list(batch.active_counts),
                "active_capacity": batch.bucket_size,
                "vector_count": batch.vector_count,
                "logical_vector_counts": list(batch.vector_counts),
                "padding_elements": batch.padding_elements,
                "lane_padding_elements": batch.lane_padding_elements,
                "vector_padding_elements": batch.vector_padding_elements,
                "estimated_transient_bytes": complete_transient_bytes,
                "compact_batch_transient_bytes": batch.estimated_transient_bytes,
                "batch_policy": self.setup.config.batch_policy(),
                "synchronized": observer.synchronize is not None,
            }
            if failures:
                fields["failed_explicit_indices"] = [lane_to_index[lane_id] for lane_id in failures]
                fields["failure_messages"] = {
                    lane_id: str(error) for lane_id, error in failures.items()
                }
            observer.emit("kpoint_batch", **fields)

        return emit_submission

    def _raise_eigensolver_failure(
        self,
        iteration: int,
        requests: Sequence[_DavidsonLaneRequest],
        lane_to_index: dict[str, int],
        failures: dict[str, Exception],
    ) -> None:
        observer = self.setup.observer
        if observer is not None:
            observer.emit(
                "failure",
                stage="eigensolver",
                scf_iteration=iteration,
                failed_explicit_indices=[lane_to_index[lane_id] for lane_id in failures],
                failure_messages={lane_id: str(error) for lane_id, error in failures.items()},
            )
        first_failed_lane = next(
            request.lane_id for request in requests if request.lane_id in failures
        )
        raise _detached_failure(failures[first_failed_lane]) from None

    def _record_iteration(
        self,
        iteration: int,
        outcome: _PeriodicSCFIterationResult,
    ) -> None:
        self.progress.final_owned_results = outcome.owned_results
        self.progress.final_spin_owned_results = outcome.spin_owned_results
        self.progress.density_residual = outcome.density_residual
        self.progress.energy_delta = outcome.energy_delta
        self.progress.energy_terms = outcome.energy_terms
        if isinstance(outcome.occupations, _PeriodicSpinOccupationResult):
            chemical_potential = outcome.occupations.shared_chemical_potential
            spin_counts = outcome.occupations.electron_counts
            spin_chemical_potentials = outcome.occupations.chemical_potentials
        else:
            chemical_potential = outcome.occupations.chemical_potential
            spin_counts = (None, None)
            spin_chemical_potentials = (None, None)
        record: dict[str, float | int | str | None] = {
            "iteration": iteration,
            "total_energy_hartree": outcome.energy_terms["total"],
            "energy_delta_hartree": outcome.energy_delta,
            "density_residual": outcome.density_residual,
            "magnetization_residual": outcome.magnetization_residual,
            "electron_count": outcome.target_count,
            "spin_up_electron_count": spin_counts[0],
            "spin_down_electron_count": spin_counts[1],
            "integrated_magnetization": (
                None
                if spin_counts[0] is None
                else float(spin_counts[0]) - float(spin_counts[1])
            ),
            "max_orbital_residual": outcome.max_orbital_residual,
            "eigensolver_tolerance": self.progress.eigensolver_tolerance,
            "eigensolver_method": "davidson",
            "all_kpoints_converged": str(outcome.all_eigen_converged).lower(),
            "orbital_residual_source": (
                "direct_operator"
                if outcome.eigen_residuals_directly_validated
                else "paired_subspace"
            ),
            "internal_energy_hartree": outcome.energy_terms.get(
                "internal_total",
                outcome.energy_terms["total"],
            ),
            "chemical_potential_hartree": chemical_potential,
            "spin_up_chemical_potential_hartree": spin_chemical_potentials[0],
            "spin_down_chemical_potential_hartree": spin_chemical_potentials[1],
            "electronic_entropy": outcome.occupations.electronic_entropy,
            "smearing_width_hartree": (
                None
                if self.setup.config.smearing is None
                else self.setup.config.smearing.width_hartree
            ),
        }
        self.progress.history.append(record)
        observer = self.setup.observer
        if observer is not None:
            observer.emit(
                "scf_iteration",
                status="completed",
                iteration=iteration,
                total_energy_hartree=outcome.energy_terms["total"],
                energy_delta_hartree=outcome.energy_delta,
                density_residual=outcome.density_residual,
                max_orbital_residual=outcome.max_orbital_residual,
                eigensolver_tolerance=self.progress.eigensolver_tolerance,
                eigensolver_method="davidson",
                all_kpoints_converged=outcome.all_eigen_converged,
                orbital_residual_source=(
                    "direct_operator"
                    if outcome.eigen_residuals_directly_validated
                    else "paired_subspace"
                ),
                internal_energy_hartree=outcome.energy_terms.get(
                    "internal_total",
                    outcome.energy_terms["total"],
                ),
                chemical_potential_hartree=chemical_potential,
                spin_up_electron_count=spin_counts[0],
                spin_down_electron_count=spin_counts[1],
                magnetization_residual=outcome.magnetization_residual,
                electronic_entropy=outcome.occupations.electronic_entropy,
                smearing_width_hartree=(
                    None
                    if self.setup.config.smearing is None
                    else self.setup.config.smearing.width_hartree
                ),
            )

    def _accept_converged(
        self,
        iteration: int,
        outcome: _PeriodicSCFIterationResult,
    ) -> bool:
        config = self.setup.config
        converged = (
            iteration >= config.min_iterations
            and outcome.eigen_residuals_directly_validated
            and outcome.all_eigen_converged
            and outcome.density_residual <= config.density_tolerance
            and outcome.energy_delta is not None
            and abs(outcome.energy_delta) <= config.energy_tolerance
            and outcome.max_orbital_residual <= config.orbital_tolerance
        )
        if converged:
            self.progress.converged = True
            self.progress.density = outcome.target_density
            self.progress.spin_densities = outcome.target_spin_densities
        return converged

    def _advance_unconverged(
        self,
        outcome: _PeriodicSCFIterationResult,
    ) -> None:
        self.progress.eigensolver_tolerance = _next_scf_eigensolver_tolerance(
            self.setup.config,
            self.progress.eigensolver_tolerance,
            outcome.density_residual,
            self.setup.system.electron_count,
        )
        if outcome.target_spin_densities is None:
            self._mix_density(outcome.target_density)
        else:
            self._mix_spin_densities(
                outcome.target_density,
                outcome.target_spin_densities,
            )
        self.progress.previous_energy = outcome.energy_terms["total"]
        if outcome.spin_owned_results is None:
            self.progress.previous_states = {
                result.explicit_index: result.eigen._compact_coefficients
                for result in outcome.owned_results
                if result.explicit_index is not None
            }
        else:
            channel_states = tuple(
                {
                    result.explicit_index: result.eigen._compact_coefficients
                    for result in results
                    if result.explicit_index is not None
                }
                for results in outcome.spin_owned_results
            )
            self.progress.spin_previous_states = (channel_states[0], channel_states[1])

    def _mix_density(self, target_density: mx.array) -> None:
        with observed_phase(self.setup.observer, "mixing"):
            mixed = self.setup.mixer.mix(
                self.progress.density,
                target_density,
            )
            dv = self.setup.system.grid.dv
            mixed_finite_mx = mx.all(mx.isfinite(mixed))
            mixed_min_mx = (
                mx.min(mixed) if mixed.size > 0 else mx.array(float("nan"), dtype=mx.float32)
            )
            mx.eval(mixed, mixed_finite_mx, mixed_min_mx)
            mixed_finite = bool(mixed_finite_mx.item())
            mixed_minimum = float(mixed_min_mx.item())
            mixed_count = _float64_grid_integral(mixed, dv)
            if (
                not mixed_finite
                or not np.isfinite(mixed_minimum)
                or mixed_minimum < 0.0
                or not np.isfinite(mixed_count)
                or mixed_count <= 0.0
            ):
                msg = "SCF mixer produced a non-finite, negative, or empty density"
                raise ValueError(msg)
            scale = self.setup.system.electron_count / mixed_count
            normalized_density = mixed * scale
            normalized_finite = mx.all(mx.isfinite(normalized_density))
            mx.eval(
                normalized_density,
                normalized_finite,
            )
            normalized_count = _float64_grid_integral(normalized_density, dv)
            if (
                not bool(normalized_finite)
                or not np.isfinite(normalized_count)
                or abs(normalized_count - self.setup.system.electron_count) > 1e-4
            ):
                msg = "SCF mixer density normalization failed"
                raise ValueError(msg)
            self.progress.density = normalized_density
            if self.setup.observer is not None:
                stored_history = int(self.setup.mixer.metadata().get("stored", 0))
                self.setup.observer.record_peak_memory(
                    "shared_full_grid_bytes",
                    (4 + 2 * stored_history) * self.setup.system.grid.size * 4,
                )

    def _mix_spin_densities(
        self,
        target_density: mx.array,
        target_spin_densities: tuple[mx.array, mx.array],
    ) -> None:
        current_spin = self.progress.spin_densities
        if current_spin is None or self.setup.magnetization_mixer is None:
            raise RuntimeError("spin mixing requires charge and magnetization state")
        with observed_phase(self.setup.observer, "mixing"):
            if self.setup.config.mixer == "spin_diis":
                raw_up, raw_down, channel_counts = self._mix_spin_pair(
                    current_spin, target_spin_densities
                )
            else:
                raw_up, raw_down, channel_counts = self._mix_charge_and_magnetization(
                    target_density, current_spin, target_spin_densities
                )
            dv = self.setup.system.grid.dv

            def normalize_channel(values: mx.array, expected_count: float) -> mx.array:
                count = _float64_grid_integral(values, dv)
                if expected_count == 0.0:
                    return mx.zeros_like(values)
                if not np.isfinite(count) or count <= 0.0:
                    raise ValueError("spin mixer produced an empty occupied channel")
                return (values * (expected_count / count)).astype(mx.float32)

            up = normalize_channel(raw_up, channel_counts[0])
            down = normalize_channel(raw_down, channel_counts[1])
            total = up + down
            valid = (
                mx.all(mx.isfinite(up))
                & mx.all(mx.isfinite(down))
                & (mx.min(up) >= 0.0)
                & (mx.min(down) >= 0.0)
            )
            mx.eval(up, down, total, valid)
            total_count = _float64_grid_integral(total, dv)
            if not bool(valid) or abs(
                total_count - self.setup.system.electron_count
            ) > 1.0e-4:
                raise ValueError("spin mixer failed charge and positivity validation")
            self.progress.spin_densities = (up, down)
            self.progress.density = total
            mixer = self.setup.mixer
            if self.setup.observer is not None and isinstance(mixer, PulayDIISMixer):
                self.setup.observer.record_peak_memory(
                    "shared_full_grid_bytes",
                    self._static_grid_bytes(self.setup) + mixer._checkpoint_array_bytes(),
                )

    def _spin_channel_counts(self, moment: float) -> tuple[float, float]:
        electron_count = self.setup.system.electron_count
        moment = float(np.clip(moment, -electron_count, electron_count))
        return 0.5 * (electron_count + moment), 0.5 * (electron_count - moment)

    def _mix_charge_and_magnetization(
        self,
        target_density: mx.array,
        current_spin: tuple[mx.array, mx.array],
        target_spin: tuple[mx.array, mx.array],
    ) -> tuple[mx.array, mx.array, tuple[float, float]]:
        """Mix the charge and the signed magnetization with separate mixers."""

        mixed_charge = self.setup.mixer.mix(self.progress.density, target_density)
        mixed_magnetization = self.setup.magnetization_mixer.mix(
            current_spin[0] - current_spin[1],
            target_spin[0] - target_spin[1],
        )
        finite = (
            mx.all(mx.isfinite(mixed_charge))
            & mx.all(mx.isfinite(mixed_magnetization))
        )
        mx.eval(mixed_charge, mixed_magnetization, finite)
        dv = self.setup.system.grid.dv
        charge_count = _float64_grid_integral(mixed_charge, dv)
        if not bool(finite) or not np.isfinite(charge_count) or charge_count <= 0.0:
            raise ValueError("spin mixer produced a non-finite or empty charge density")
        mixed_charge = mixed_charge * (
            self.setup.system.electron_count / charge_count
        )
        raw_up = mx.maximum(0.5 * (mixed_charge + mixed_magnetization), 0.0)
        raw_down = mx.maximum(0.5 * (mixed_charge - mixed_magnetization), 0.0)
        moment = _float64_grid_integral(mixed_magnetization, dv)
        spin = self.setup.spin
        if spin is None:
            raise RuntimeError("spin mixer has no spin configuration")
        if spin.mode == "fixed_magnetization":
            moment = float(spin.magnetization)
        return raw_up, raw_down, self._spin_channel_counts(moment)

    def _mix_spin_pair(
        self,
        current_spin: tuple[mx.array, mx.array],
        target_spin: tuple[mx.array, mx.array],
    ) -> tuple[mx.array, mx.array, tuple[float, float]]:
        """Mix both spin densities with one Pulay history and one set of coefficients."""

        spin = self.setup.spin
        if spin is None:
            raise RuntimeError("spin mixer has no spin configuration")
        channel_counts = self._spin_channel_counts(float(spin.magnetization))
        charge_beta = self.setup.config.mixing_beta
        spin_beta = spin.magnetization_mixing_beta
        current = mx.stack(current_spin)
        change = mx.stack(target_spin) - current
        # The charge changes by charge_beta and the magnetization by spin_beta times its
        # difference. Unequal factors let one channel follow the other.
        provisional = (
            current
            + 0.5 * (charge_beta + spin_beta) * change
            + 0.5 * (charge_beta - spin_beta) * change[::-1]
        )
        # That can cross zero and would fill an empty channel. The Pulay guard restarts
        # its history at a negative density, so both limits hold before it is stored.
        provisional = mx.maximum(provisional, 0.0)
        if min(channel_counts) <= 0.0:
            occupied = mx.array([[[[float(count > 0.0)]]] for count in channel_counts])
            provisional = provisional * occupied
        mixed = self.setup.mixer.mix(current, provisional)
        return mixed[0], mixed[1], channel_counts

    def _stop_at_boundary(self, iteration: int) -> bool:
        pause = self.pause
        if pause is not None and iteration == pause.iteration:
            pause.capture(self._capture_boundary(iteration, max_array_bytes=pause.max_array_bytes))
            return True
        if self.checkpoint_callback is None or (
            self.checkpoint_iteration is not None and self.checkpoint_iteration != iteration
        ):
            return False
        observer = self.setup.observer
        if observer is not None:
            observer.emit(
                "persistence",
                status="started",
                iteration=iteration,
                resume_eligible=True,
            )
        try:
            with observed_phase(observer, "persistence"):
                checkpoint_state = self._capture_boundary(iteration)
                self.progress.final_checkpoint_state = checkpoint_state
                stop_after_checkpoint = bool(self.checkpoint_callback(checkpoint_state))
        except Exception as error:
            if observer is not None:
                observer.emit(
                    "persistence",
                    status="failed",
                    iteration=iteration,
                    resume_eligible=True,
                    error=str(error),
                )
            raise
        if observer is not None:
            observer.emit(
                "persistence",
                status="completed",
                iteration=iteration,
                resume_eligible=True,
            )
        return stop_after_checkpoint

    def _recheck_host_pressure(self, iteration: int) -> None:
        """Recheck the existing grant before starting another iteration.

        Call only after the boundary is accepted. The check reads host and
        allocator counters. It requests no bytes and evaluates no arrays. On
        refusal this controller is finished, so its accepted state moves into
        the handle without a copy.
        """

        if monotonic() < self._pressure_check_at:
            return
        try:
            _admission.admit(additional_bytes=0, refresh=True)
        except MemoryError as error:
            # Keep only the text. The traceback would hold solver arrays.
            reason = str(error)
        else:
            self._pressure_check_at = monotonic() + _PRESSURE_CHECK_SECONDS
            return
        message = f"periodic SCF stopped after iteration {iteration}. {reason}"
        continuation = None
        if self.handoff is not None:
            limit = None if self.pause is None else self.pause.max_array_bytes
            try:
                continuation = self.handoff(
                    self._capture_boundary(iteration, max_array_bytes=limit, copy=False)
                )
            except Exception as error:
                # A state that cannot be saved must not hide the refusal.
                message = f"{message} No continuation is available: {error}"
        failure = PeriodicSCFAdmissionError(message)
        failure.completed_iteration = iteration
        failure.continuation = continuation
        raise failure

    def _capture_boundary(
        self,
        iteration: int,
        *,
        max_array_bytes: int | None = None,
        copy: bool = True,
    ) -> _PeriodicSCFContinuationState:
        spin_owned = self.progress.final_spin_owned_results
        return _periodic_resume._continuation_state_from_boundary(
            completed_iteration=iteration,
            density=self.progress.density,
            owned_results=(
                self.progress.final_owned_results if spin_owned is None else spin_owned[0]
            ),
            previous_energy=float(self.progress.energy_terms["total"]),
            energy_by_term=self.progress.energy_terms,
            history=self.progress.history,
            mixer=self.setup.mixer,
            ownership=self.setup.ownership,
            lineage=self.progress.lineage,
            spin_densities=self.progress.spin_densities,
            down_owned_results=() if spin_owned is None else spin_owned[1],
            magnetization_mixer=self.setup.magnetization_mixer,
            max_array_bytes=max_array_bytes,
            started_with_density_and_orbitals=self.setup.started_with_density_and_orbitals,
            copy=copy,
        )

    def _finalize(self, iteration: int) -> PeriodicSCFResult:
        if self.progress.final_spin_owned_results is None:
            final_owned_by_index = {
                result.explicit_index: result
                for result in self.progress.final_owned_results
                if result.explicit_index is not None
            }
            final_results = _publish_explicit_kpoints(
                self.setup.ownership,
                self.setup.bases,
                final_owned_by_index,
                self.setup.observer,
            )
            spin_channels: tuple[PeriodicSpinChannelResult, ...] = ()
            magnetization_density = None
            integrated_magnetization = None
        else:
            explicit_channels = tuple(
                _publish_explicit_kpoints(
                    self.setup.ownership,
                    self.setup.spin_bases[channel_index],
                    {
                        result.explicit_index: result
                        for result in owned_results
                        if result.explicit_index is not None
                    },
                    self.setup.observer,
                )
                for channel_index, owned_results in enumerate(
                    self.progress.final_spin_owned_results
                )
            )
            final_results = ()
            spin_densities = self.progress.spin_densities
            if spin_densities is None:
                raise RuntimeError("spin finalization has no channel densities")
            channel_counts = tuple(
                _float64_grid_integral(density, self.setup.system.grid.dv)
                for density in spin_densities
            )
            final_history = self.progress.history[-1]
            channel_chemical_potentials = (
                final_history["spin_up_chemical_potential_hartree"],
                final_history["spin_down_chemical_potential_hartree"],
            )
            spin_channels = tuple(
                PeriodicSpinChannelResult(
                    label=label,
                    electron_count=channel_counts[channel_index],
                    density=spin_densities[channel_index],
                    kpoints=explicit_channels[channel_index],
                    chemical_potential=(
                        None
                        if channel_chemical_potentials[channel_index] is None
                        else float(channel_chemical_potentials[channel_index])
                    ),
                )
                for channel_index, label in enumerate(("up", "down"))
            )
            magnetization_density = spin_densities[0] - spin_densities[1]
            integrated_magnetization = channel_counts[0] - channel_counts[1]
        electron_count = _float64_grid_integral(
            self.progress.density,
            self.setup.system.grid.dv,
        )
        final_history = self.progress.history[-1]
        self._emit_completion(iteration)
        result_status = self._result_status()
        timing_admission_status = (
            "ineligible_resumed_state"
            if self.setup.resumed
            else "ineligible_paused"
            if result_status == "paused"
            else "ineligible_checkpointed"
            if result_status == "checkpointed"
            else "fresh"
        )
        result = PeriodicSCFResult(
            converged=self.progress.converged,
            status=result_status,
            iterations=iteration,
            total_energy=float(self.progress.energy_terms["total"]),
            electron_count=electron_count,
            density_residual=self.progress.density_residual,
            energy_delta=self.progress.energy_delta,
            density=self.progress.density,
            kpoints=final_results,
            energy_by_term=self.progress.energy_terms,
            history=tuple(self.progress.history),
            timings=self.progress.timings,
            batch_policy=self.setup.config.batch_policy(),
            time_reversal_ownership=self.setup.ownership,
            point_group_symmetry_reduced=(
                self.setup.density_symmetry_plan is not None
            ),
            numerical_status=result_status,
            resume_integrity_status="validated" if self.setup.resumed else "fresh",
            timing_admission_status=timing_admission_status,
            lineage=self.progress.lineage,
            system_fingerprint=self.setup.system.fingerprint,
            internal_energy=float(
                self.progress.energy_terms.get(
                    "internal_total",
                    self.progress.energy_terms["total"],
                )
            ),
            chemical_potential=(
                None
                if final_history["chemical_potential_hartree"] is None
                else float(final_history["chemical_potential_hartree"])
            ),
            electronic_entropy=float(final_history["electronic_entropy"]),
            smearing_width_hartree=(
                None
                if self.setup.config.smearing is None
                else self.setup.config.smearing.width_hartree
            ),
            spin_channels=spin_channels,
            integrated_magnetization=integrated_magnetization,
            magnetization_density=magnetization_density,
            _owned_kpoints=(
                self.progress.final_owned_results
                if self.progress.final_spin_owned_results is None
                else ()
            ),
            _checkpoint_state=(
                None if self.progress.converged else self.progress.final_checkpoint_state
            ),
            _xc_functional_name=(
                self.setup.spin_xc.name
                if self.setup.spin_xc is not None
                else (None if self.setup.xc is None else self.setup.xc.name)
            ),
            _spin_mode=(None if self.setup.spin is None else self.setup.spin.mode),
            _hpsi_precision=self.setup.config.hpsi_precision,
            _spin_xc_revision=(
                _PRODUCTION_SPIN_PBE_CONTRACT_ID
                if type(self.setup.spin_xc) is ProductionSpinPBEExchangeCorrelation
                else None
            ),
        )
        if self.progress.converged and self.setup.nlcc_core is not None:
            object.__setattr__(result, "_retained_nlcc_core", self.setup.nlcc_core)
        if (
            self.progress.converged
            and self.setup.density_symmetry_plan is None
            and not self.setup.projector_cache._closed
        ):
            retained_cache = self.setup.projector_cache._snapshot_live()
            source_operators = (
                self.setup.nonlocal_operators
                if self.setup.spin is None
                else self.setup.spin_nonlocal_operators[0]
            )
            retained_operators = {
                (
                    operator.basis.basis_fingerprint,
                    operator.basis.order_fingerprint,
                ): operator._rebind_cache(retained_cache)
                for operator in source_operators.values()
            }
            object.__setattr__(result, "_retained_projector_cache", retained_cache)
            object.__setattr__(
                result,
                "_retained_nonlocal_operators",
                retained_operators,
            )
        return result

    def _emit_completion(self, iteration: int) -> None:
        observer = self.setup.observer
        if observer is None:
            return
        owned_results = self.progress.final_owned_results
        if self.progress.final_spin_owned_results is not None:
            owned_results = (
                self.progress.final_spin_owned_results[0]
                + self.progress.final_spin_owned_results[1]
            )
        coefficient_bytes = sum(
            int(np.prod(result.eigen._compact_coefficients.values.shape)) * 8
            for result in owned_results
            if isinstance(result.eigen._compact_coefficients, _CompactLaneState)
        )
        observer.record_memory("persistent_coefficient_bytes", coefficient_bytes)
        observer.record_memory("coefficient_payload_bytes", coefficient_bytes)
        observation = observer.snapshot()
        traffic_elements = int(observation["work_counters"]["projector_traffic_elements"])
        observer.record_memory("projector_traffic_bytes", traffic_elements * 8)
        observer.emit(
            "completion",
            stage="scf",
            status=self._result_status(),
            iterations=iteration,
            total_energy_hartree=float(self.progress.energy_terms["total"]),
        )

    def _result_status(self) -> str:
        if self.progress.converged:
            return "converged"
        if self.progress.stopped_at_boundary:
            return "paused" if self.pause is not None else "checkpointed"
        return "max_iterations"


def _run_periodic_scf_with_projector_cache(
    system: PeriodicDFTSystem,
    *,
    cutoff_hartree: float,
    kpoint_mesh: KPointMesh,
    n_bands: int | None = None,
    config: PeriodicSCFConfig | None = None,
    xc_functional: ExchangeCorrelationFunctional | None = None,
    initial_density: mx.array | None = None,
    initial_coefficients: Sequence[mx.array] | None = None,
    basis_integer_g: Sequence[np.ndarray] | None = None,
    observer: RuntimeObserver | None = None,
    projector_cache: _ProjectorCache,
    resume_state: _PeriodicSCFContinuationState | None = None,
    checkpoint_callback: Callable[[_PeriodicSCFContinuationState], bool] | None = None,
    checkpoint_iteration: int | None = None,
    pause: _PeriodicSCFPause | None = None,
    allow_in_process_resume: bool = False,
    initial_spin_densities: Sequence[mx.array] | None = None,
    handoff: _ContinuationHandoff | None = None,
) -> PeriodicSCFResult:
    """Run periodic SCF inside a caller-owned projector-cache lifetime."""

    return _PeriodicSCFController.create(
        system,
        cutoff_hartree=cutoff_hartree,
        kpoint_mesh=kpoint_mesh,
        n_bands=n_bands,
        config=config,
        xc_functional=xc_functional,
        initial_density=initial_density,
        initial_coefficients=initial_coefficients,
        basis_integer_g=basis_integer_g,
        observer=observer,
        projector_cache=projector_cache,
        resume_state=resume_state,
        checkpoint_callback=checkpoint_callback,
        checkpoint_iteration=checkpoint_iteration,
        pause=pause,
        allow_in_process_resume=allow_in_process_resume,
        initial_spin_densities=initial_spin_densities,
        handoff=handoff,
    ).run()


def _run_periodic_scf_controlled(
    system: PeriodicDFTSystem,
    *,
    cutoff_hartree: float,
    kpoint_mesh: KPointMesh,
    n_bands: int | None = None,
    config: PeriodicSCFConfig | None = None,
    xc_functional: ExchangeCorrelationFunctional | None = None,
    initial_density: mx.array | None = None,
    initial_coefficients: Sequence[mx.array] | None = None,
    basis_integer_g: Sequence[np.ndarray] | None = None,
    observer: RuntimeObserver | None = None,
    resume_state: _PeriodicSCFContinuationState | None = None,
    checkpoint_callback: Callable[[_PeriodicSCFContinuationState], bool] | None = None,
    checkpoint_iteration: int | None = None,
    pause: _PeriodicSCFPause | None = None,
    allow_in_process_resume: bool = False,
    initial_spin_densities: Sequence[mx.array] | None = None,
    handoff: _ContinuationHandoff | None = None,
) -> PeriodicSCFResult:
    try:
        with _bounded_dft_allocator(), _ProjectorCache() as projector_cache:
            return _run_periodic_scf_with_projector_cache(
                system,
                cutoff_hartree=cutoff_hartree,
                kpoint_mesh=kpoint_mesh,
                n_bands=n_bands,
                config=config,
                xc_functional=xc_functional,
                initial_density=initial_density,
                initial_coefficients=initial_coefficients,
                basis_integer_g=basis_integer_g,
                observer=observer,
                projector_cache=projector_cache,
                resume_state=resume_state,
                checkpoint_callback=checkpoint_callback,
                checkpoint_iteration=checkpoint_iteration,
                pause=pause,
                allow_in_process_resume=allow_in_process_resume,
                initial_spin_densities=initial_spin_densities,
                handoff=handoff,
            )
    except PeriodicSCFAdmissionError as error:
        # Drop the solver frames first. Then neither a saved error nor an
        # observer that raises can keep the solver arrays alive.
        error.__traceback__ = None
        _report_pressure_stop(observer, error)
        raise error.with_traceback(None) from None


def _report_pressure_stop(
    observer: RuntimeObserver | None, failure: PeriodicSCFAdmissionError
) -> None:
    if observer is None:
        return
    try:
        observer.emit(
            "failure",
            stage="host_pressure",
            scf_iteration=failure.completed_iteration,
            failure_message=str(failure),
            resume_eligible=failure.continuation is not None,
        )
    except Exception as error:
        failure.add_note(f"The runtime observer raised {type(error).__name__}: {error}")
