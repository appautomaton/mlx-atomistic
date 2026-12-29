"""Molecular dynamics primitives."""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from io import BytesIO, StringIO
from math import exp, log1p, sqrt
from time import monotonic, perf_counter
from types import NotImplementedType
from typing import Any, Literal

import mlx.core as mx
import numpy as np

import mlx_atomistic.metal_kernels as _metal_kernels
from mlx_atomistic import _admission
from mlx_atomistic._md_langevin import (
    _LangevinBlockExecutor,
    _LangevinBlockState,
    _next_recording_local_step,
)
from mlx_atomistic._md_state import (
    Barostat,
    BarostatProposal,
    CRescaleBarostat,
    LangevinThermostat,
    MonteCarloBarostat,
    NoseHooverThermostat,
    NPTResult,
    NVEResult,
    NVTResult,
    ReporterEvent,
    RuntimeReporter,
    SimulationConfig,
    SimulationResult,
    SimulationState,
    StepState,
    Thermostat,
    _barostat_axis_index,
    _barostat_plane_axes,
    _NVTBoundaryDiagnostics,
    _validate_barostat_cell_support,
)
from mlx_atomistic._md_thermodynamics import (
    _broadcast_zero_series,
    _pressure_diagnostics_from_virial,
    _remove_center_of_mass_velocity,
    _temperature_degrees_of_freedom,
    _zero_scalar,
    _zero_tensor33,
    instantaneous_temperature,
    kinetic_energy,
    kinetic_pressure_tensor,
    virial_tensor,
)
from mlx_atomistic._molecule_images import molecule_image_offsets
from mlx_atomistic.constraints import (
    CompositeConstraints,
    DistanceConstraints,
    SettleWaterConstraints,
    _constraint_step_displacement,
    _ConstraintMonitor,
    _require_valid_distances,
)
from mlx_atomistic.core import Cell, _matmul_3x3, as_mx_array
from mlx_atomistic.force_evaluation import (
    ForceTerm,
    _dense_pair_count,
    _energy_forces_by_term,
    _energy_forces_from_terms,
    _energy_from_term_demands,
    _forces_from_term_demands,
    _groupable_potential_terms,
    _is_energy_component,
    _named_force_terms,
    _neighbor_evaluation_positions,
    _validate_neighbor_coverage,
)
from mlx_atomistic.force_runtime import (
    _BoundForcePipeline,
    _ExclusiveRouteProfiler,
    _PreparedForcePipeline,
)
from mlx_atomistic.forcefields import HarmonicBondPotential, PositionalRestraintPotential
from mlx_atomistic.lj import LennardJonesPotential, _lj_workspace_bytes
from mlx_atomistic.metal_kernels import _fused_langevin_baoab_drift
from mlx_atomistic.neighbors import (
    NeighborBlocks,
    NeighborList,
    NeighborListManager,
    _bounded_metal_md_cache,
    build_neighbor_list,
)
from mlx_atomistic.nonbonded import (
    _MoleculeReduction,
    molecularly_strained_positions,
    normalize_molecule_ids,
)
from mlx_atomistic.pme import PMEPlanMismatchError
from mlx_atomistic.runtime import (
    VIRIAL_SUPPORT_ANALYTIC,
    VIRIAL_SUPPORT_FINITE_DIFFERENCE_ORACLE,
    VIRIAL_SUPPORT_UNSUPPORTED,
    ReadinessReport,
    normalize_virial_support,
)
from mlx_atomistic.topology import Topology
from mlx_atomistic.virtual_sites import VirtualSiteManager

RUNTIME_SYNC_REASONS = (
    "reporter",
    "diagnostic",
    "checkpoint",
    "final_state",
    "failure_check",
    "explicit_user_output",
)


_ForceEvaluationMode = Literal[
    "forces",
    "energy_forces",
    "energy",
    "diagnostic",
]

_DEFAULT_STREAMING_BAROSTAT_PROPOSAL_HISTORY_CAP = 256


@dataclass(frozen=True)
class _ForceEvaluationRequest:
    """Describe one exact internal force-evaluation demand."""

    mode: _ForceEvaluationMode
    virial_mode: str | None = None
    include_components: bool = True

    def __post_init__(self) -> None:
        if self.mode not in {
            "forces",
            "energy_forces",
            "energy",
            "diagnostic",
        }:
            msg = f"unsupported force-evaluation mode: {self.mode!r}"
            raise ValueError(msg)
        if self.virial_mode is not None:
            if self.mode != "diagnostic":
                msg = "virial output is available only in diagnostic mode"
                raise ValueError(msg)
            object.__setattr__(
                self,
                "virial_mode",
                normalize_virial_support(self.virial_mode),
            )
        object.__setattr__(self, "include_components", bool(self.include_components))


@dataclass(frozen=True)
class _ForceEvaluationResult:
    """Hold only the outputs requested by an internal force evaluation."""

    energy: mx.array | None = None
    forces: mx.array | None = None
    components: dict[str, mx.array] = field(default_factory=dict)
    virial: mx.array | None = None
    optimized_terms: int = 0
    fallback_terms: int = 0


_FORCES_REQUEST = _ForceEvaluationRequest("forces")
_ENERGY_FORCES_REQUEST = _ForceEvaluationRequest("energy_forces")
_ENERGY_REQUEST = _ForceEvaluationRequest("energy")
_DIAGNOSTIC_REQUEST = _ForceEvaluationRequest("diagnostic")
_DIAGNOSTIC_NO_COMPONENTS_REQUEST = _ForceEvaluationRequest(
    "diagnostic",
    include_components=False,
)


def configurational_virial_tensor(
    positions: mx.array,
    forces: mx.array,
    force_terms: tuple[ForceTerm, ...],
    *,
    cell: Cell | None,
    pairs: object | None,
    virtual_sites: VirtualSiteManager | None = None,
    strain_epsilon: float = 1e-3,
    masses: mx.array | None = None,
    molecule_ids: object | None = None,
    virial_mode: str = VIRIAL_SUPPORT_ANALYTIC,
) -> mx.array:
    """Return an analytic production virial or the named validation oracle.

    Args:
        positions: Particle coordinates, shape ``(n_particles, 3)``.
        forces: Forces used for the non-periodic fallback.
        force_terms: Force terms contributing to the configurational virial.
        cell: Periodic cell; ``None`` uses the non-periodic force virial.
        pairs: Optional neighbor/pair structure forwarded to analytic terms.
        virtual_sites: Optional virtual-site manager applied before energy
            evaluation. Defaults to ``None``.
        strain_epsilon: Half-width used only by the finite-difference oracle.
        masses: Optional particle masses for molecular center construction.
        molecule_ids: Optional contiguous per-particle molecule identifiers;
            absent identifiers treat every particle as its own molecule.
        virial_mode: ``analytic`` for production or
            ``finite_difference_oracle`` for validation.

    Returns:
        The ``(3, 3)`` configurational virial tensor (full 3x3 for analytic
        mode, or diagonal for the finite-difference oracle).

    Raises:
        ValueError: If the requested support level or cell is invalid.
    """

    mode = normalize_virial_support(virial_mode)
    if mode == VIRIAL_SUPPORT_ANALYTIC:
        if cell is not None and virtual_sites is not None and virtual_sites.n_virtual_sites:
            raise ValueError("periodic analytic virial does not support virtual sites")
        return analytic_configurational_virial_tensor(
            positions,
            forces,
            force_terms,
            cell=cell,
            pairs=pairs,
            masses=masses,
            molecule_ids=molecule_ids,
        )
    if mode == VIRIAL_SUPPORT_FINITE_DIFFERENCE_ORACLE:
        return finite_difference_configurational_virial_oracle(
            positions,
            forces,
            force_terms,
            cell=cell,
            pairs=pairs,
            virtual_sites=virtual_sites,
            strain_epsilon=strain_epsilon,
            masses=masses,
            molecule_ids=molecule_ids,
        )
    msg = "unsupported virial mode cannot produce pressure"
    raise ValueError(msg)


def analytic_configurational_virial_tensor(
    positions: mx.array,
    forces: mx.array,
    force_terms: tuple[ForceTerm, ...],
    *,
    cell: Cell | None,
    pairs: object | None,
    masses: mx.array | None = None,
    molecule_ids: object | None = None,
) -> mx.array:
    """Return the production analytic full 3x3 configurational virial."""

    validate_analytic_virial_support(force_terms)
    positions = as_mx_array(positions)
    if cell is None:
        return virial_tensor(positions, forces)
    if float(np.asarray(cell.volume)) <= 0.0:
        msg = "analytic pressure requires a positive cell volume"
        raise ValueError(msg)
    contributions = []
    for _, term in _named_force_terms(force_terms):
        method = getattr(term, "analytic_virial_tensor", None)
        if not callable(method):
            msg = "analytic virial support requires analytic_virial_tensor"
            raise ValueError(msg)
        contribution = as_mx_array(
            method(
                positions,
                cell=cell,
                pairs=pairs,
                masses=masses,
                molecule_ids=molecule_ids,
            )
        )
        if contribution.shape != (3, 3):
            msg = "analytic virial contributions must have shape (3, 3)"
            raise ValueError(msg)
        contributions.append(contribution)
    if not contributions:
        return mx.zeros((3, 3), dtype=positions.dtype)
    return sum(contributions[1:], start=contributions[0])


def finite_difference_configurational_virial_oracle(
    positions: mx.array,
    forces: mx.array,
    force_terms: tuple[ForceTerm, ...],
    *,
    cell: Cell | None,
    pairs: object | None,
    virtual_sites: VirtualSiteManager | None = None,
    strain_epsilon: float = 1e-3,
    masses: mx.array | None = None,
    molecule_ids: object | None = None,
) -> mx.array:
    """Return the validation-only molecular cell-strain virial oracle."""

    validate_virial_support(force_terms)
    positions = as_mx_array(positions)
    if cell is None:
        return virial_tensor(positions, forces)
    if strain_epsilon <= 0.0:
        msg = "strain_epsilon must be positive"
        raise ValueError(msg)
    if float(np.asarray(cell.volume)) <= 0.0:
        msg = "virial diagnostics require positive cell volume"
        raise ValueError(msg)

    specialized = []
    remaining_terms = []
    if virtual_sites is None:
        for term in force_terms:
            method = getattr(term, "finite_difference_virial_tensor", None)
            if (
                callable(method)
                and getattr(term, "electrostatics", None) == "pme"
                and getattr(term, "pme_config", None) is not None
            ):
                specialized.append(
                    method(
                        positions,
                        cell=cell,
                        pairs=pairs,
                        masses=masses,
                        molecule_ids=molecule_ids,
                        strain_epsilon=strain_epsilon,
                    )
                )
            else:
                remaining_terms.append(term)
    else:
        remaining_terms.extend(force_terms)
    if not remaining_terms:
        return sum(
            specialized[1:],
            start=specialized[0],
        )

    diagonal = []
    for axis in range(3):
        plus_cell = Cell(_strained_cell_matrix(cell.matrix, axis, strain_epsilon))
        minus_cell = Cell(_strained_cell_matrix(cell.matrix, axis, -strain_epsilon))
        plus_energy = _potential_energy_for_virial(
            _molecularly_strained_positions(
                positions,
                source_cell=cell,
                target_cell=plus_cell,
                masses=masses,
                molecule_ids=molecule_ids,
            ),
            tuple(remaining_terms),
            cell=plus_cell,
            pairs=pairs,
            virtual_sites=virtual_sites,
        )
        minus_energy = _potential_energy_for_virial(
            _molecularly_strained_positions(
                positions,
                source_cell=cell,
                target_cell=minus_cell,
                masses=masses,
                molecule_ids=molecule_ids,
            ),
            tuple(remaining_terms),
            cell=minus_cell,
            pairs=pairs,
            virtual_sites=virtual_sites,
        )
        diagonal.append(-(plus_energy - minus_energy) / (2.0 * strain_epsilon))
    generic = mx.diag(mx.stack(diagonal))
    return sum(specialized, start=generic)


def _molecularly_strained_positions(
    positions: mx.array,
    *,
    source_cell: Cell,
    target_cell: Cell,
    masses: mx.array | None,
    molecule_ids: object | None,
) -> mx.array:
    return molecularly_strained_positions(
        positions,
        source_cell=source_cell,
        target_cell=target_cell,
        masses=masses,
        molecule_ids=molecule_ids,
    )


def _normalize_pressure_molecule_ids(
    molecule_ids: object | None,
    *,
    particle_count: int,
) -> np.ndarray:
    return normalize_molecule_ids(
        molecule_ids,
        particle_count=particle_count,
    )


def _validate_orthorhombic_pressure_cell(cell: Cell) -> None:
    matrix = np.asarray(cell.matrix, dtype=np.float64)
    off_diagonal = matrix - np.diag(np.diag(matrix))
    if not np.allclose(off_diagonal, 0.0, rtol=0.0, atol=1.0e-7):
        msg = "analytic pressure currently requires an orthorhombic cell"
        raise ValueError(msg)


def _strained_cell_matrix(matrix: mx.array, axis: int, strain: float) -> mx.array:
    """Scale Cartesian column ``axis`` of row-vector cell matrix ``H`` by ``1 + strain``."""

    factors = as_mx_array(
        [1.0 + strain if item == axis else 1.0 for item in range(3)],
        dtype=matrix.dtype,
    )
    return matrix * factors[None, :]


def _virial_neighbor_cutoff(term: ForceTerm) -> float | None:
    required = getattr(term, "required_neighbor_cutoff", None)
    if required is not None:
        return float(required)
    cutoff = getattr(term, "cutoff", None)
    return None if cutoff is None else float(cutoff)


def _potential_energy_for_virial(
    positions: mx.array,
    force_terms: tuple[ForceTerm, ...],
    *,
    cell: Cell,
    pairs: object | None,
    virtual_sites: VirtualSiteManager | None = None,
) -> mx.array:
    candidate_terms = force_terms
    uses_pme = any(getattr(term, "electrostatics", None) == "pme" for term in force_terms)
    if uses_pme:
        candidate_terms = _cell_bound_force_terms(
            force_terms,
            cell,
            rebuild_plans=True,
        )
    if pairs is not None:
        # Compression can admit pairs even when the original list was empty.
        # Never narrow the supplied interaction set for a term without a cutoff.
        cutoffs = tuple(_virial_neighbor_cutoff(term) for term in candidate_terms)
        finite = tuple(value is not None and np.isfinite(value) for value in cutoffs)
        if any(finite):
            eval_positions = _neighbor_evaluation_positions(
                as_mx_array(positions),
                virtual_sites,
                cell=cell,
            )
            candidate_pairs = build_neighbor_list(
                eval_positions,
                cell,
                cutoff=max(
                    value for value, use in zip(cutoffs, finite, strict=True) if use
                ),
                skin=0.0,
                backend="mlx_cell_blocks" if isinstance(pairs, NeighborBlocks) else None,
            ).diagnostic_pairs
            cutoff_terms = tuple(
                term
                for term, use_cutoff in zip(candidate_terms, finite, strict=True)
                if use_cutoff
            )
            uncut_terms = tuple(
                term
                for term, use_cutoff in zip(candidate_terms, finite, strict=True)
                if not use_cutoff
            )
            total, _ = _energy_forces_from_terms(
                positions,
                cutoff_terms,
                cell=cell,
                pairs=candidate_pairs,
                virtual_sites=virtual_sites,
            )
            if uncut_terms:
                uncut_energy, _ = _energy_forces_from_terms(
                    positions,
                    uncut_terms,
                    cell=cell,
                    pairs=pairs,
                    virtual_sites=virtual_sites,
                )
                total = total + uncut_energy
            return total
        if uses_pme:
            raise ValueError("PME virial oracle requires an explicit direct-space cutoff")
    energy, _ = _energy_forces_from_terms(
        positions,
        candidate_terms,
        cell=cell,
        pairs=pairs,
        virtual_sites=virtual_sites,
    )
    return energy


def pressure_tensor(
    positions: mx.array,
    velocities: mx.array,
    masses: mx.array,
    forces: mx.array,
    force_terms: tuple[ForceTerm, ...],
    *,
    cell: Cell | None,
    pairs: object | None,
    kinetic_energy_scale: float = 1.0,
    virtual_sites: VirtualSiteManager | None = None,
    molecule_ids: object | None = None,
    virial_mode: str = VIRIAL_SUPPORT_ANALYTIC,
) -> tuple[mx.array, mx.array, mx.array]:
    """Return virial tensor, pressure tensor, and scalar pressure diagnostics.

    The pressure tensor uses the reduced-unit convention
    ``P = (kinetic tensor + configurational virial) / V``. Periodic analytic
    virials return the full 3x3 tensor, the finite-difference oracle returns
    the Cartesian diagonal strain virial, and non-periodic runs report finite
    zero pressure diagnostics because no volume is defined.

    Args:
        positions: Particle coordinates, shape ``(n_particles, 3)``.
        velocities: Per-particle velocities, shape ``(n_particles, 3)``.
        masses: Per-particle masses, shape ``(n_particles,)``.
        forces: Forces on each particle, shape ``(n_particles, 3)``.
        force_terms: Force terms supplying the configurational virial; each must
            support virial diagnostics.
        cell: Periodic cell; ``None`` reports zero pressure (no volume defined).
        pairs: Optional neighbor/pair structure forwarded to the force terms.
        kinetic_energy_scale: Energy-unit factor for the kinetic tensor.
            Defaults to ``1.0``.
        virtual_sites: Optional virtual-site manager applied before energy
            evaluation. Defaults to ``None``.
        molecule_ids: Optional exact molecule membership for molecular
            configurational and kinetic pressure.
        virial_mode: ``analytic`` for production or
            ``finite_difference_oracle`` for validation.

    Returns:
        A ``(virial, pressure, scalar)`` tuple: the ``(3, 3)`` configurational
            virial, the ``(3, 3)`` pressure tensor ``(kinetic + virial) / V``,
            and the scalar pressure ``tr(P) / 3``.

    Raises:
        ValueError: If a periodic cell has non-positive volume.
    """

    virial = configurational_virial_tensor(
        positions,
        forces,
        force_terms,
        cell=cell,
        pairs=pairs,
        virtual_sites=virtual_sites,
        masses=masses,
        molecule_ids=molecule_ids,
        virial_mode=virial_mode,
    )
    if cell is None:
        zeros = mx.zeros((3, 3), dtype=virial.dtype)
        return virial, zeros, mx.sum(virial * 0.0)
    volume = cell.volume
    if float(np.asarray(volume)) <= 0.0:
        msg = "pressure diagnostics require positive cell volume"
        raise ValueError(msg)
    kinetic_tensor = kinetic_pressure_tensor(
        velocities,
        masses,
        kinetic_energy_scale=kinetic_energy_scale,
        molecule_ids=molecule_ids,
    )
    tensor = (kinetic_tensor + virial) / volume
    scalar = mx.trace(tensor) / 3.0
    return virial, tensor, scalar


def _pressure_diagnostics(
    positions: mx.array,
    velocities: mx.array,
    masses: mx.array,
    forces: mx.array,
    force_terms: tuple[ForceTerm, ...],
    *,
    cell: Cell | None,
    pairs: object | None,
    kinetic_energy_scale: float,
    enabled: bool,
    virtual_sites: VirtualSiteManager | None = None,
    virial_mode: str = VIRIAL_SUPPORT_FINITE_DIFFERENCE_ORACLE,
    molecule_ids: object | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    if enabled:
        return pressure_tensor(
            positions,
            velocities,
            masses,
            forces,
            force_terms,
            cell=cell,
            pairs=pairs,
            kinetic_energy_scale=kinetic_energy_scale,
            virtual_sites=virtual_sites,
            molecule_ids=molecule_ids,
            virial_mode=virial_mode,
        )
    zeros = mx.zeros((3, 3), dtype=positions.dtype)
    return zeros, zeros, mx.sum(positions[:, 0] * 0.0)


def virial_support_state(term: ForceTerm) -> str:
    """Return one force term's truthful virial capability."""

    if bool(getattr(term, "analytic_virial_supported", False)) and callable(
        getattr(term, "analytic_virial_tensor", None)
    ):
        return VIRIAL_SUPPORT_ANALYTIC
    if _term_supports_virial(term):
        return VIRIAL_SUPPORT_FINITE_DIFFERENCE_ORACLE
    return VIRIAL_SUPPORT_UNSUPPORTED


def virial_readiness_report(
    force_terms: ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...],
    *,
    require_analytic: bool = False,
) -> ReadinessReport:
    """Return per-term analytic, oracle-only, or unsupported virial readiness."""

    states = {name: virial_support_state(term) for name, term in _named_force_terms(force_terms)}
    unsupported = tuple(
        name for name, state in states.items() if state == VIRIAL_SUPPORT_UNSUPPORTED
    )
    oracle_only = tuple(
        name for name, state in states.items() if state == VIRIAL_SUPPORT_FINITE_DIFFERENCE_ORACLE
    )
    blockers = tuple(f"unsupported:{name}" for name in unsupported)
    if require_analytic:
        blockers += tuple(f"analytic_required:{name}" for name in oracle_only)
    if blockers:
        status = "blocked"
    elif oracle_only:
        status = "oracle_only"
    else:
        status = "ready"
    return ReadinessReport(
        name="virial",
        status=status,
        blockers=blockers,
        warnings=(
            tuple(f"finite_difference_oracle_only:{name}" for name in oracle_only)
            if not require_analytic
            else ()
        ),
        metadata={
            "require_analytic": require_analytic,
            "term_support": states,
        },
    )


def missing_virial_support(
    force_terms: ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...],
) -> tuple[str, ...]:
    """Return exact force-term names without a supported virial diagnostics path.

    Args:
        force_terms: A single force term or a list/tuple of force terms to inspect.

    Returns:
        The names of the terms lacking virial support, in input order
            (empty if all are supported).
    """

    missing = []
    for name, term in _named_force_terms(force_terms):
        if not _term_supports_virial(term):
            missing.append(name)
    return tuple(missing)


def missing_analytic_virial_support(
    force_terms: ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...],
) -> tuple[str, ...]:
    """Return exact force-term names lacking production analytic virial support."""

    return tuple(
        name
        for name, term in _named_force_terms(force_terms)
        if virial_support_state(term) != VIRIAL_SUPPORT_ANALYTIC
    )


def validate_virial_support(
    force_terms: ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...],
) -> None:
    """Fail closed when future pressure-coupled runtimes see unsupported terms.

    Args:
        force_terms: A single force term or a list/tuple of force terms to validate.

    Raises:
        ValueError: If any term lacks a supported virial diagnostics path.
    """

    missing = missing_virial_support(force_terms)
    if missing:
        msg = "missing virial support for force terms: " + ", ".join(missing)
        raise ValueError(msg)


def validate_analytic_virial_support(
    force_terms: ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...],
) -> None:
    """Fail closed when production pressure sees an oracle-only force term."""

    missing = missing_analytic_virial_support(force_terms)
    if missing:
        msg = "missing analytic virial support for force terms: " + ", ".join(missing)
        raise ValueError(msg)


def _validate_pressure_virial_support(
    force_terms: ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...],
    *,
    virial_mode: str,
) -> None:
    mode = normalize_virial_support(virial_mode)
    if mode == VIRIAL_SUPPORT_ANALYTIC:
        validate_analytic_virial_support(force_terms)
        return
    if mode == VIRIAL_SUPPORT_FINITE_DIFFERENCE_ORACLE:
        validate_virial_support(force_terms)
        return
    msg = "unsupported virial mode cannot produce pressure"
    raise ValueError(msg)


def _term_supports_virial(term: ForceTerm) -> bool:
    declared = getattr(term, "supports_virial", None)
    if declared is not None:
        return bool(declared)
    return callable(getattr(term, "virial_tensor", None)) or callable(
        getattr(term, "virial_diagnostics", None)
    )


def _evaluate_force_terms(
    positions: mx.array,
    force_terms: tuple[ForceTerm, ...],
    *,
    request: _ForceEvaluationRequest,
    cell: Cell | None,
    pairs: object | None,
    virtual_sites: VirtualSiteManager | None = None,
    masses: mx.array | None = None,
    molecule_ids: object | None = None,
    named_force_terms: tuple[tuple[str, ForceTerm], ...] | None = None,
    cutoff_strain_pairs: mx.array | None = None,
) -> _ForceEvaluationResult:
    """Evaluate force terms for one exact internal output demand."""

    if request.mode == "diagnostic":
        named_terms = (
            _named_force_terms(force_terms) if named_force_terms is None else named_force_terms
        )
        if request.virial_mode == VIRIAL_SUPPORT_ANALYTIC:
            combined = _analytic_diagnostic_by_term(
                positions,
                named_terms,
                cell=cell,
                pairs=pairs,
                virtual_sites=virtual_sites,
                masses=masses,
                molecule_ids=molecule_ids,
                cutoff_strain_pairs=cutoff_strain_pairs,
                include_components=request.include_components,
            )
            if combined is not NotImplemented:
                (
                    energy,
                    forces,
                    components,
                    virial,
                    optimized_terms,
                    fallback_terms,
                ) = combined
                return _ForceEvaluationResult(
                    energy=energy,
                    forces=forces,
                    components=components,
                    virial=virial,
                    optimized_terms=optimized_terms,
                    fallback_terms=fallback_terms,
                )
        energy, forces, components = _energy_forces_by_term(
            positions,
            named_terms,
            cell=cell,
            pairs=pairs,
            virtual_sites=virtual_sites,
            include_components=request.include_components,
        )
        virial = None
        if request.virial_mode is not None:
            virial = configurational_virial_tensor(
                positions,
                forces,
                force_terms,
                cell=cell,
                pairs=pairs,
                virtual_sites=virtual_sites,
                masses=masses,
                molecule_ids=molecule_ids,
                virial_mode=request.virial_mode,
            )
        return _ForceEvaluationResult(
            energy=energy,
            forces=forces,
            components=components,
            virial=virial,
            fallback_terms=len(force_terms),
        )
    if request.mode == "energy_forces":
        energy, forces = _energy_forces_from_terms(
            positions,
            force_terms,
            cell=cell,
            pairs=pairs,
            virtual_sites=virtual_sites,
        )
        return _ForceEvaluationResult(
            energy=energy,
            forces=forces,
            fallback_terms=len(force_terms),
        )
    if request.mode == "forces":
        forces, optimized_terms, fallback_terms = _forces_from_term_demands(
            positions,
            force_terms,
            cell=cell,
            pairs=pairs,
            virtual_sites=virtual_sites,
        )
        return _ForceEvaluationResult(
            forces=forces,
            optimized_terms=optimized_terms,
            fallback_terms=fallback_terms,
        )
    energy, optimized_terms, fallback_terms = _energy_from_term_demands(
        positions,
        force_terms,
        cell=cell,
        pairs=pairs,
        virtual_sites=virtual_sites,
    )
    return _ForceEvaluationResult(
        energy=energy,
        optimized_terms=optimized_terms,
        fallback_terms=fallback_terms,
    )


def _analytic_diagnostic_by_term(
    positions: mx.array,
    force_terms: tuple[tuple[str, ForceTerm], ...],
    *,
    cell: Cell | None,
    pairs: object | None,
    virtual_sites: VirtualSiteManager | None,
    masses: mx.array | None,
    molecule_ids: object | None,
    cutoff_strain_pairs: mx.array | None = None,
    include_components: bool = True,
) -> (
    tuple[
        mx.array,
        mx.array,
        dict[str, mx.array],
        mx.array,
        int,
        int,
    ]
    | NotImplementedType
):
    """Evaluate analytic diagnostics through one owning term pass."""

    unnamed_terms = tuple(term for _, term in force_terms)
    if (
        cell is None
        or (virtual_sites is not None and virtual_sites.n_virtual_sites > 0)
        or _groupable_potential_terms(unnamed_terms, pairs)
    ):
        return NotImplemented
    validate_analytic_virial_support(unnamed_terms)
    if float(np.asarray(cell.volume)) <= 0.0:
        msg = "analytic pressure requires a positive cell volume"
        raise ValueError(msg)
    eval_positions = as_mx_array(positions)
    total_energy = None
    total_forces = mx.zeros_like(eval_positions)
    total_virial = mx.zeros((3, 3), dtype=eval_positions.dtype)
    energy_by_term: dict[str, mx.array] = {}
    optimized_terms = 0
    fallback_terms = 0

    for name, term in force_terms:
        combined_diagnostic = getattr(
            term,
            "_runtime_energy_forces_with_components_virial",
            None,
        )
        reuse_diagnostic = None
        reuses_cutoff_strain_pairs = False
        if cutoff_strain_pairs is not None:
            reuse_diagnostic = getattr(
                term,
                "_runtime_energy_forces_with_components_virial_reusing_pairs",
                None,
            )
            if callable(reuse_diagnostic):
                combined_diagnostic = reuse_diagnostic
                reuses_cutoff_strain_pairs = True
        result = (
            combined_diagnostic(
                eval_positions,
                cell,
                pairs,
                masses=masses,
                molecule_ids=molecule_ids,
                **(
                    {"cutoff_strain_pairs": cutoff_strain_pairs}
                    if reuses_cutoff_strain_pairs
                    else {}
                ),
            )
            if callable(combined_diagnostic)
            else NotImplemented
        )
        if result is NotImplemented:
            combined_components = getattr(
                term,
                "_runtime_energy_forces_with_components",
                None,
            )
            if not callable(combined_components):
                combined_components = getattr(
                    term,
                    "energy_forces_with_components",
                    None,
                )
            if callable(combined_components):
                energy, forces, components = combined_components(
                    eval_positions,
                    cell,
                    pairs=pairs,
                )
            else:
                energy, forces = term.energy_forces(
                    eval_positions,
                    cell,
                    pairs=pairs,
                )
                if include_components:
                    component_energies = getattr(
                        term,
                        "component_energies",
                        None,
                    )
                    components = (
                        component_energies(
                            eval_positions,
                            cell=cell,
                            pairs=pairs,
                        )
                        if callable(component_energies)
                        else {}
                    )
                else:
                    components = {}
            virial_method = getattr(
                term,
                "analytic_virial_tensor",
                None,
            )
            if not callable(virial_method):
                msg = "analytic virial support requires analytic_virial_tensor"
                raise ValueError(msg)
            term_virial = virial_method(
                eval_positions,
                cell=cell,
                pairs=pairs,
                masses=masses,
                molecule_ids=molecule_ids,
            )
            fallback_terms += 1
        else:
            energy, forces, components, term_virial = result
            optimized_terms += 1

        if include_components:
            component_count = 0
            for component_name, component_energy in components.items():
                if _is_energy_component(component_energy):
                    energy_by_term[f"{name}.{component_name}"] = component_energy
                    component_count += 1
            if component_count == 0:
                energy_by_term[name] = energy
        term_virial = as_mx_array(term_virial)
        if term_virial.shape != (3, 3):
            msg = "analytic virial contributions must have shape (3, 3)"
            raise ValueError(msg)
        total_energy = energy if total_energy is None else total_energy + energy
        total_forces = total_forces + forces
        total_virial = total_virial + term_virial

    if total_energy is None:
        msg = "force_terms must not be empty"
        raise ValueError(msg)
    return (
        total_energy,
        total_forces,
        energy_by_term,
        total_virial,
        optimized_terms,
        fallback_terms,
    )


def _diagnostic_cutoff_strain_pairs(
    neighbor_manager: NeighborListManager | None,
    neighbor_list: NeighborList | None,
    cell: Cell | None,
    *,
    strain_epsilon: float = 1.0e-3,
) -> mx.array | None:
    """Return current Verlet pairs when they safely cover cell-strain work."""

    if (
        neighbor_manager is None
        or neighbor_list is None
        or cell is None
        or not cell.is_orthorhombic
        or neighbor_list is not neighbor_manager.neighbor_list
        or neighbor_manager.updates_since_check != 0
        or strain_epsilon <= 0.0
        or not np.isclose(
            float(neighbor_list.cutoff),
            float(neighbor_manager.cutoff),
            rtol=1.0e-7,
            atol=1.0e-8,
        )
        or not np.isclose(
            float(neighbor_list.skin),
            float(neighbor_manager.skin),
            rtol=1.0e-7,
            atol=1.0e-8,
        )
        or not isinstance(neighbor_list.diagnostic_pairs, mx.array)
        or not np.array_equal(
            np.asarray(neighbor_manager.cell.matrix),
            np.asarray(cell.matrix),
        )
    ):
        return None
    required_shell = (
        float(np.max(np.asarray(cell.lengths, dtype=np.float64))) * strain_epsilon * 1.1
    )
    remaining_pair_margin = float(neighbor_list.skin) - 2.0 * float(
        neighbor_manager.last_max_displacement
    )
    if remaining_pair_margin + 1.0e-7 < required_shell:
        return None
    return neighbor_list.diagnostic_pairs


def _forces_from_terms(
    positions: mx.array,
    force_terms: tuple[ForceTerm, ...],
    *,
    cell: Cell | None,
    pairs: object | None,
    virtual_sites: VirtualSiteManager | None = None,
) -> mx.array:
    if not any(callable(getattr(term, "_runtime_forces", None)) for term in force_terms):
        _, forces = _energy_forces_from_terms(
            positions,
            force_terms,
            cell=cell,
            pairs=pairs,
            virtual_sites=virtual_sites,
        )
        return forces
    result = _evaluate_force_terms(
        positions,
        force_terms,
        request=_FORCES_REQUEST,
        cell=cell,
        pairs=pairs,
        virtual_sites=virtual_sites,
    )
    if result.forces is None:
        msg = "forces evaluation did not return forces"
        raise RuntimeError(msg)
    return result.forces


def _energy_from_terms(
    positions: mx.array,
    force_terms: tuple[ForceTerm, ...],
    *,
    cell: Cell | None,
    pairs: object | None,
    virtual_sites: VirtualSiteManager | None = None,
) -> mx.array:
    if pairs is not None and not any(
        callable(getattr(term, "_runtime_energy", None)) for term in force_terms
    ):
        energy, _ = _energy_forces_from_terms(
            positions,
            force_terms,
            cell=cell,
            pairs=pairs,
            virtual_sites=virtual_sites,
        )
        return energy
    result = _evaluate_force_terms(
        positions,
        force_terms,
        request=_ENERGY_REQUEST,
        cell=cell,
        pairs=pairs,
        virtual_sites=virtual_sites,
    )
    if result.energy is None:
        msg = "energy evaluation did not return energy"
        raise RuntimeError(msg)
    return result.energy


def _diagnostic_from_terms(
    positions: mx.array,
    force_terms: tuple[tuple[str, ForceTerm], ...],
    *,
    cell: Cell | None,
    pairs: object | None,
    virtual_sites: VirtualSiteManager | None = None,
    virial_mode: str | None = None,
    masses: mx.array | None = None,
    molecule_ids: object | None = None,
    cutoff_strain_pairs: mx.array | None = None,
    include_components: bool = True,
) -> tuple[mx.array, mx.array, dict[str, mx.array], mx.array | None]:
    if virial_mode is None:
        request = _DIAGNOSTIC_REQUEST if include_components else _DIAGNOSTIC_NO_COMPONENTS_REQUEST
    else:
        request = _ForceEvaluationRequest(
            "diagnostic",
            virial_mode=virial_mode,
            include_components=include_components,
        )
    result = _evaluate_force_terms(
        positions,
        tuple(term for _, term in force_terms),
        request=request,
        cell=cell,
        pairs=pairs,
        virtual_sites=virtual_sites,
        masses=masses,
        molecule_ids=molecule_ids,
        named_force_terms=force_terms,
        cutoff_strain_pairs=cutoff_strain_pairs,
    )
    if result.energy is None or result.forces is None:
        msg = "diagnostic evaluation did not return energy and forces"
        raise RuntimeError(msg)
    return result.energy, result.forces, result.components, result.virial


def _terms_support_compile(force_terms: tuple[ForceTerm, ...]) -> bool:
    """Return whether every term can run inside ``mx.compile``.

    A term opts out with ``supports_compile = False``, for example because it reads positions
    on the host. All other terms count as supported.
    """

    return all(getattr(term, "supports_compile", True) for term in force_terms)


def _make_energy_forces_by_term_evaluator(
    force_terms: tuple[tuple[str, ForceTerm], ...],
    *,
    cell: Cell | None,
    pairs: object | None,
    compile_evaluator: bool,
    virtual_sites: VirtualSiteManager | None = None,
    virial_mode: str | None = None,
    masses: mx.array | None = None,
    molecule_ids: object | None = None,
    cutoff_strain_pairs: mx.array | None = None,
    include_components: bool = True,
):
    unnamed_terms = tuple(term for _, term in force_terms)
    if virial_mode is None:
        request = _DIAGNOSTIC_REQUEST if include_components else _DIAGNOSTIC_NO_COMPONENTS_REQUEST
    else:
        request = _ForceEvaluationRequest(
            "diagnostic",
            virial_mode=virial_mode,
            include_components=include_components,
        )

    def evaluate(pos: mx.array):
        result = _evaluate_force_terms(
            pos,
            unnamed_terms,
            request=request,
            cell=cell,
            pairs=pairs,
            virtual_sites=virtual_sites,
            masses=masses,
            molecule_ids=molecule_ids,
            named_force_terms=force_terms,
            cutoff_strain_pairs=cutoff_strain_pairs,
        )
        if result.energy is None or result.forces is None:
            msg = "diagnostic evaluation did not return energy and forces"
            raise RuntimeError(msg)
        return result.energy, result.forces, result.components, result.virial

    # Analytic pressure diagnostics can materialize the virial and rebuild
    # cutoff pairs. Keep these host operations out of the compiled graph.
    if (
        compile_evaluator
        and pairs is None
        and virtual_sites is None
        and virial_mode != VIRIAL_SUPPORT_ANALYTIC
        and _terms_support_compile(unnamed_terms)
    ):
        return mx.compile(evaluate)
    return evaluate


def _make_forces_evaluator(
    force_terms: tuple[ForceTerm, ...],
    *,
    cell: Cell | None,
    pairs: object | None,
    compile_evaluator: bool,
    virtual_sites: VirtualSiteManager | None = None,
):
    runtime_force_hooks = any(
        callable(getattr(term, "_runtime_forces", None)) for term in force_terms
    )

    def evaluate(pos: mx.array):
        if not runtime_force_hooks:
            _, forces = _energy_forces_from_terms(
                pos,
                force_terms,
                cell=cell,
                pairs=pairs,
                virtual_sites=virtual_sites,
            )
            return forces
        result = _evaluate_force_terms(
            pos,
            force_terms,
            request=_FORCES_REQUEST,
            cell=cell,
            pairs=pairs,
            virtual_sites=virtual_sites,
        )
        if result.forces is None:
            msg = "forces evaluation did not return forces"
            raise RuntimeError(msg)
        return result.forces

    if (
        compile_evaluator
        and pairs is None
        and virtual_sites is None
        and _terms_support_compile(force_terms)
    ):
        return mx.compile(evaluate)
    return evaluate


def _make_energy_forces_evaluator(
    force_terms: tuple[ForceTerm, ...],
    *,
    cell: Cell | None,
    pairs: object | None,
    compile_evaluator: bool,
    virtual_sites: VirtualSiteManager | None = None,
):
    def evaluate(pos: mx.array):
        result = _evaluate_force_terms(
            pos,
            force_terms,
            request=_ENERGY_FORCES_REQUEST,
            cell=cell,
            pairs=pairs,
            virtual_sites=virtual_sites,
        )
        if result.energy is None or result.forces is None:
            msg = "energy-forces evaluation did not return energy and forces"
            raise RuntimeError(msg)
        return result.energy, result.forces

    if (
        compile_evaluator
        and pairs is None
        and virtual_sites is None
        and _terms_support_compile(force_terms)
    ):
        return mx.compile(evaluate)
    return evaluate


def _zero_reason_ints() -> dict[str, int]:
    return {reason: 0 for reason in RUNTIME_SYNC_REASONS}


def _zero_reason_floats() -> dict[str, float]:
    return {reason: 0.0 for reason in RUNTIME_SYNC_REASONS}


@dataclass
class _RuntimeSyncRecorder:
    sync_counts: dict[str, int] = field(default_factory=_zero_reason_ints)
    sync_wall_seconds: dict[str, float] = field(default_factory=_zero_reason_floats)
    materialization_counts: dict[str, int] = field(default_factory=_zero_reason_ints)
    materialization_wall_seconds: dict[str, float] = field(default_factory=_zero_reason_floats)

    def record_sync(self, reason: str, *values: mx.array) -> float:
        _validate_runtime_sync_reason(reason)
        start = perf_counter()
        mx.eval(*values)
        elapsed = perf_counter() - start
        self.sync_counts[reason] += 1
        self.sync_wall_seconds[reason] += elapsed
        return elapsed

    def record_materialization(self, reason: str, elapsed: float = 0.0) -> None:
        _validate_runtime_sync_reason(reason)
        self.materialization_counts[reason] += 1
        self.materialization_wall_seconds[reason] += elapsed

    def record_callback(self, reason: str, callback) -> None:
        _validate_runtime_sync_reason(reason)
        start = perf_counter()
        callback()
        self.record_materialization(reason, perf_counter() - start)

    def to_report(self) -> dict[str, int | float]:
        report: dict[str, int | float] = {
            "runtime_sync_total_count": sum(self.sync_counts.values()),
            "runtime_sync_total_wall_seconds": sum(self.sync_wall_seconds.values()),
            "runtime_materialization_total_count": sum(self.materialization_counts.values()),
            "runtime_materialization_total_wall_seconds": sum(
                self.materialization_wall_seconds.values()
            ),
        }
        for reason in RUNTIME_SYNC_REASONS:
            report[f"runtime_sync_{reason}_count"] = self.sync_counts[reason]
            report[f"runtime_sync_{reason}_wall_seconds"] = self.sync_wall_seconds[reason]
            report[f"runtime_materialization_{reason}_count"] = self.materialization_counts[reason]
            report[f"runtime_materialization_{reason}_wall_seconds"] = (
                self.materialization_wall_seconds[reason]
            )
        return report


def _validate_runtime_sync_reason(reason: str) -> None:
    if reason not in RUNTIME_SYNC_REASONS:
        msg = f"unknown runtime sync reason: {reason}"
        raise ValueError(msg)


def _constraint_profile_name(constraint: object, operation: str) -> str:
    family = getattr(constraint, "_profile_family", None)
    if family is None:
        family = (
            "settle"
            if isinstance(constraint, SettleWaterConstraints)
            else (
                "composite_constraints"
                if isinstance(constraint, CompositeConstraints)
                else "generic_constraints"
            )
        )
    return f"{family}_{operation}"


def _constrained_position_step(
    constraints: object,
    reference_positions: mx.array,
    predicted_positions: mx.array,
    masses: mx.array,
    cell: Cell | None,
    *,
    validate: bool,
    profiler: _ExclusiveRouteProfiler | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Constrain one thermostatted drift.

    Returns the constrained positions, the displacement that produced them and the
    largest constraint error. The error is zero unless ``validate`` is set. RATTLE
    adds the displacement over the time step to the drift velocity.
    """

    started = None if profiler is None else profiler.start()
    displacement = _constraint_step_displacement(
        constraints,
        reference_positions,
        predicted_positions,
        masses,
        cell,
    )
    constrained = predicted_positions + displacement
    error = (
        constraints.max_error(constrained, cell)
        if validate
        else _zero_constraint_error(constrained)
    )
    if profiler is not None:
        profiler.finish(
            _constraint_profile_name(constraints, "position"),
            started,
            constrained,
            displacement,
            error,
        )
    return constrained, displacement, error


def _profile_constraint_positions(
    constraints: object,
    positions: mx.array,
    masses: mx.array,
    cell: Cell | None,
    profiler: _ExclusiveRouteProfiler,
) -> tuple[mx.array, mx.array]:
    """Constrain the starting positions behind one profile barrier."""

    started = profiler.start()
    constrained, error = constraints.apply_positions(positions, masses, cell)
    profiler.finish(
        _constraint_profile_name(constraints, "position"),
        started,
        constrained,
        error,
    )
    return constrained, error


def _profile_constraint_pre_force_velocities(
    constraints: object,
    positions: mx.array,
    velocities: mx.array,
    masses: mx.array,
    cell: Cell | None,
    profiler: _ExclusiveRouteProfiler,
) -> mx.array:
    """Apply the production pre-force projection behind one profile barrier."""

    projector = getattr(
        constraints,
        "_apply_pre_force_velocities",
        constraints.apply_velocities,
    )
    started = profiler.start()
    constrained = projector(positions, velocities, masses, cell)
    profiler.finish(
        _constraint_profile_name(constraints, "pre_force_velocity"),
        started,
        constrained,
    )
    return constrained


def _profile_constraint_velocities(
    constraints: object,
    positions: mx.array,
    velocities: mx.array,
    masses: mx.array,
    cell: Cell | None,
    profiler: _ExclusiveRouteProfiler,
    *,
    operation: str = "velocity",
) -> mx.array:
    """Apply the production final velocity route behind one profile barrier."""

    started = profiler.start()
    constrained = constraints.apply_velocities(
        positions,
        velocities,
        masses,
        cell,
    )
    profiler.finish(
        _constraint_profile_name(constraints, operation),
        started,
        constrained,
    )
    return constrained


def _neighbor_profile_values(neighbor_list: NeighborList | None) -> tuple[mx.array, ...]:
    if neighbor_list is None:
        return ()
    values = []
    if neighbor_list.materialized_diagnostic_pairs is not None:
        values.append(neighbor_list.materialized_diagnostic_pairs)
    if neighbor_list.blocks is not None:
        values.extend(
            (
                neighbor_list.blocks.left,
                neighbor_list.blocks.right,
                neighbor_list.blocks.valid_mask,
            )
        )
    if neighbor_list.tiles is not None:
        values.extend(
            (
                neighbor_list.tiles.atom_blocks,
                neighbor_list.tiles.tile_blocks,
                neighbor_list.tiles.member_mask,
            )
        )
        if neighbor_list.tiles.force_columns is not None:
            values.extend(
                (
                    neighbor_list.tiles.force_columns,
                    neighbor_list.tiles.force_group_starts,
                    neighbor_list.tiles.force_group_counts,
                )
            )
    if neighbor_list.interaction32 is not None:
        schedule = neighbor_list.interaction32
        values.extend(
            (
                schedule.atom_order,
                schedule.ordinary_left_blocks,
                schedule.ordinary_right_atoms,
                schedule.ordinary_half_modes,
                schedule.ordinary_group_starts,
                schedule.ordinary_group_counts,
                schedule.special_work_left_blocks,
                schedule.special_work_left_slices,
                schedule.special_work_right_atoms,
                schedule.special_work_lj_enabled,
                schedule.special_work_lj_one_four,
                schedule.special_work_diagonal,
            )
        )
    if neighbor_list._diagnostic_tiles is not None:
        tiles = neighbor_list._diagnostic_tiles
        values.extend(
            (
                tiles.atom_blocks,
                tiles.tile_blocks,
                tiles.member_mask,
            )
        )
        if tiles.force_columns is not None:
            values.extend(
                (
                    tiles.force_columns,
                    tiles.force_group_starts,
                    tiles.force_group_counts,
                )
            )
    return tuple(values)


def _force_terms_support_tile_diagnostics(
    force_terms: tuple[ForceTerm, ...],
) -> bool:
    """Return whether every term declares exact-tile diagnostic ownership."""

    policies = tuple(
        getattr(term, "_neighbor_tile_diagnostic_policy", None) for term in force_terms
    )
    return "consume" in policies and all(policy in {"consume", "ignore"} for policy in policies)


def _term_ignores_neighbor_list(term: ForceTerm) -> bool:
    uses_neighbor_list = getattr(term, "uses_neighbor_list", None)
    if uses_neighbor_list is False:
        return True
    if uses_neighbor_list is True:
        return False
    return getattr(term, "_neighbor_tile_diagnostic_policy", None) == "ignore"


def _term_supports_interaction32_energy(
    term: ForceTerm,
    *,
    cell: Cell | None,
    schedule: object | None,
) -> bool:
    if (
        getattr(term, "_supports_interaction32_energy", False)
        or getattr(term, "supports_interaction32_energy", False)
        or getattr(term, "supports_neighbor_list_energy", False)
    ):
        return True
    if not callable(getattr(term, "_runtime_interaction32_energy_forces_with_components", None)):
        return False
    if cell is None or not cell.is_orthorhombic:
        return False
    if (
        getattr(term, "electrostatics", None) != "pme"
        or getattr(term, "pme_config", None) is None
    ):
        return False
    prepare_binding = getattr(term, "_prepare_interaction32_force_binding", None)
    if callable(prepare_binding) and schedule is not None:
        return prepare_binding(cell, None, schedule) is not NotImplemented
    return True


def _force_terms_support_interaction32_energy(
    force_terms: tuple[ForceTerm, ...],
    *,
    cell: Cell | None = None,
    schedule: object | None = None,
) -> bool:
    """Return whether every term can evaluate energy directly on Interaction32."""

    has_consumer = False
    for term in force_terms:
        if _term_ignores_neighbor_list(term):
            continue
        if not _term_supports_interaction32_energy(term, cell=cell, schedule=schedule):
            return False
        has_consumer = True
    return has_consumer


def _terms_accept_tile_energy(
    force_terms: tuple[ForceTerm, ...],
    cell: Cell | None,
) -> bool:
    """Return whether every consuming term supports tile PME energy evaluation."""

    if cell is None or not cell.is_orthorhombic:
        return False
    if not _force_terms_support_tile_diagnostics(force_terms):
        return False
    for term in force_terms:
        if _term_ignores_neighbor_list(term):
            continue
        if (
            getattr(term, "electrostatics", None) != "pme"
            or getattr(term, "pme_config", None) is None
        ):
            return False
    return True


def _select_diagnostic_pairs(
    neighbor_list: NeighborList | None,
    force_terms: tuple[ForceTerm, ...],
    *,
    cell: Cell | None,
    pressure_diagnostics: bool,
    force_binding: _BoundForcePipeline | None = None,
) -> object | None:
    """Pick the cheapest exact candidate representation for diagnostics."""

    if neighbor_list is None:
        return None
    if not pressure_diagnostics:
        if (
            neighbor_list.interaction32 is not None
            and _force_terms_support_interaction32_energy(
                force_terms,
                cell=cell,
                schedule=neighbor_list.interaction32,
            )
        ):
            return neighbor_list.interaction32
        if (
            force_binding is not None
            and force_binding.interactions is None
            and neighbor_list.supports_tile_diagnostics
            and _force_terms_support_tile_diagnostics(force_terms)
        ):
            return neighbor_list.diagnostic_force_candidates(prefer_tiles=True)
        if (
            force_binding is None
            and neighbor_list.tiles is not None
            and _terms_accept_tile_energy(force_terms, cell)
        ):
            return neighbor_list.tiles
    return neighbor_list.diagnostic_pairs


def _try_interaction32_energy_forces(
    positions: mx.array,
    force_terms: tuple[ForceTerm, ...],
    *,
    cell: Cell | None,
    schedule: object,
    virtual_sites: VirtualSiteManager | None,
    need_forces: bool,
) -> tuple[mx.array, mx.array | None] | NotImplementedType:
    """Evaluate energy (and optionally forces) directly on an Interaction32 schedule."""

    real_positions = as_mx_array(positions)
    eval_positions = _neighbor_evaluation_positions(real_positions, virtual_sites, cell=cell)
    total_energy: mx.array | None = None
    total_forces = mx.zeros_like(eval_positions) if need_forces else None

    for term in force_terms:
        term_pairs = None if _term_ignores_neighbor_list(term) else schedule
        if not need_forces:
            energy_hook = getattr(term, "_runtime_energy", None)
            energy = (
                energy_hook(eval_positions, cell=cell, pairs=term_pairs)
                if callable(energy_hook)
                else NotImplemented
            )
            if energy is not NotImplemented:
                total_energy = energy if total_energy is None else total_energy + energy
                continue
        if term_pairs is not None:
            inter32_hook = getattr(
                term,
                "_runtime_interaction32_energy_forces_with_components",
                None,
            )
            if callable(inter32_hook):
                res = inter32_hook(eval_positions, cell, term_pairs)
                if res is NotImplemented:
                    return NotImplemented
                energy, forces, _ = res
            else:
                runtime_hook = getattr(term, "_runtime_energy_forces_with_components", None)
                if callable(runtime_hook):
                    res = runtime_hook(eval_positions, cell, term_pairs)
                    if res is NotImplemented:
                        return NotImplemented
                    energy, forces, _ = res
                else:
                    res = term.energy_forces(eval_positions, cell, pairs=term_pairs)
                    if res is NotImplemented:
                        return NotImplemented
                    energy, forces = res
        else:
            energy, forces = term.energy_forces(eval_positions, cell, pairs=None)
        total_energy = energy if total_energy is None else total_energy + energy
        if total_forces is not None:
            total_forces = total_forces + forces

    if total_energy is None:
        msg = "force_terms must not be empty"
        raise ValueError(msg)
    if not need_forces or total_forces is None:
        return total_energy, None
    if virtual_sites is not None and virtual_sites.n_virtual_sites > 0:
        total_forces = virtual_sites.redistribute_forces(total_forces, eval_positions, cell=cell)
    return total_energy, total_forces


def _evaluate_energy_forces_for_neighbor_list(
    positions: mx.array,
    force_terms: tuple[ForceTerm, ...],
    *,
    cell: Cell | None,
    neighbor_list: NeighborList | None,
    virtual_sites: VirtualSiteManager | None = None,
    need_energy: bool = True,
    need_forces: bool = True,
    prepared_pipeline: _PreparedForcePipeline | None = None,
) -> tuple[mx.array | None, mx.array | None]:
    """Evaluate potential energy and optional forces without forcing pair materialization."""

    if not need_energy:
        if not need_forces:
            return None, None
        if neighbor_list is None:
            return (
                None,
                _forces_from_terms(
                    positions,
                    force_terms,
                    cell=cell,
                    pairs=None,
                    virtual_sites=virtual_sites,
                ),
            )
        if neighbor_list.interaction32 is not None or neighbor_list.tiles is not None:
            binding = _reuse_or_prepare_force_pipeline(
                prepared_pipeline,
                force_terms,
                cell=cell,
                virtual_sites=virtual_sites,
                route_profiler=None,
            ).bind(neighbor_list)
            return None, binding.forces(positions)
        return (
            None,
            _forces_from_terms(
                positions,
                force_terms,
                cell=cell,
                pairs=neighbor_list.diagnostic_pairs,
                virtual_sites=virtual_sites,
            ),
        )

    if neighbor_list is None:
        if not need_forces:
            return (
                _energy_from_terms(
                    positions,
                    force_terms,
                    cell=cell,
                    pairs=None,
                    virtual_sites=virtual_sites,
                ),
                None,
            )
        return _energy_forces_from_terms(
            positions,
            force_terms,
            cell=cell,
            pairs=None,
            virtual_sites=virtual_sites,
        )

    if (
        neighbor_list.interaction32 is not None
        and _force_terms_support_interaction32_energy(
            force_terms,
            cell=cell,
            schedule=neighbor_list.interaction32,
        )
    ):
        direct = _try_interaction32_energy_forces(
            positions,
            force_terms,
            cell=cell,
            schedule=neighbor_list.interaction32,
            virtual_sites=virtual_sites,
            need_forces=need_forces,
        )
        if direct is not NotImplemented:
            return direct

    if (
        neighbor_list.tiles is not None
        and _terms_accept_tile_energy(force_terms, cell)
    ):
        energy, forces, _ = _energy_forces_by_term(
            positions,
            _named_force_terms(force_terms),
            cell=cell,
            pairs=neighbor_list.tiles,
            virtual_sites=virtual_sites,
            include_components=False,
        )
        return energy, forces if need_forces else None

    pairs = neighbor_list.diagnostic_pairs
    if not need_forces:
        return (
            _energy_from_terms(
                positions,
                force_terms,
                cell=cell,
                pairs=pairs,
                virtual_sites=virtual_sites,
            ),
            None,
        )
    return _energy_forces_from_terms(
        positions,
        force_terms,
        cell=cell,
        pairs=pairs,
        virtual_sites=virtual_sites,
    )


def _validate_compact_nonbonded_backend(
    force_terms: tuple[ForceTerm, ...],
    *,
    cell: Cell | None,
    neighbor_manager: NeighborListManager | None,
) -> None:
    _validate_neighbor_coverage(force_terms, cell=cell, neighbor_manager=neighbor_manager)
    for term in force_terms:
        topology = getattr(term, "topology", None)
        if topology is None or getattr(topology, "nonbonded_pair_policy", None) != "lazy":
            continue
        if neighbor_manager is not None:
            continue
        msg = (
            "large lazy topology requires compact periodic neighbor pairs; "
            "dense/tiled all-pairs fallback is refused"
        )
        raise ValueError(msg)


def _nonbonded_runtime_report(
    positions: mx.array,
    *,
    neighbor_manager: NeighborListManager | None,
    neighbor_list: NeighborList | None,
    force_evaluation_wall_seconds: float = 0.0,
    runtime_sync_report: dict[str, int | float] | None = None,
    block_route: _LangevinBlockRoute | None = None,
) -> dict[str, int | float | str | None]:
    route: dict[str, int | str | None] = (
        {}
        if block_route is None
        else {
            "langevin_block_size": block_route.block_size,
            "langevin_block_fallback_reason": block_route.fallback_reason,
        }
    )
    if neighbor_list is None:
        dense_pair_count = _dense_pair_count(positions)
        report = {
            **route,
            "backend": "dense_all_pairs",
            "pair_count": dense_pair_count,
            "compact_pair_count": dense_pair_count,
            "cutoff": None,
            "skin": None,
            "rebuild_count": 0,
            "estimated_pair_memory_bytes": dense_pair_count * 2 * 4,
            "estimated_compact_pair_memory_bytes": dense_pair_count * 2 * 4,
            "diagnostic_pairs_materialized": True,
            "estimated_cell_list_memory_bytes": 0,
            "representation_kind": "pairs",
            "candidate_count": dense_pair_count,
            "candidate_waste_count": 0,
            "candidate_waste_fraction": 0.0,
            "estimated_candidate_memory_bytes": 0,
            "compaction_backend": None,
            "fallback_reason": None,
            "adaptation_reason": None,
            "two_level_schedule_admitted": None,
            "two_level_observed_generations": 0,
            "two_level_mean_generation_updates": None,
            "neighbor_update_wall_seconds": 0.0,
            "neighbor_rebuild_wall_seconds": 0.0,
            "force_evaluation_wall_seconds": force_evaluation_wall_seconds,
        }
        return _with_runtime_sync_report(report, runtime_sync_report)
    observed_generations = (
        0
        if neighbor_manager is None
        else neighbor_manager._interaction32.observed_generations
    )
    observed_updates = (
        0
        if neighbor_manager is None
        else neighbor_manager._interaction32.observed_updates
    )
    report = {
        **route,
        "backend": neighbor_list.backend,
        "pair_count": neighbor_list.pair_count,
        "compact_pair_count": neighbor_list.compact_pair_count,
        "cutoff": neighbor_list.cutoff,
        "skin": neighbor_list.skin,
        "rebuild_count": 0 if neighbor_manager is None else neighbor_manager.rebuild_count,
        "estimated_pair_memory_bytes": neighbor_list.estimated_pair_bytes,
        "estimated_compact_pair_memory_bytes": neighbor_list.estimated_compact_pair_bytes,
        "diagnostic_pairs_materialized": (neighbor_list.diagnostic_pairs_materialized),
        "estimated_cell_list_memory_bytes": neighbor_list.estimated_cell_list_bytes,
        "representation_kind": neighbor_list.representation_kind,
        "candidate_count": neighbor_list.candidate_count,
        "candidate_waste_count": neighbor_list.candidate_waste_count,
        "candidate_waste_fraction": neighbor_list.candidate_waste_fraction,
        "estimated_candidate_memory_bytes": neighbor_list.estimated_candidate_bytes,
        "compaction_backend": neighbor_list.compaction_backend,
        "fallback_reason": neighbor_list.fallback_reason,
        "adaptation_reason": neighbor_list.adaptation_reason,
        "two_level_schedule_admitted": (
            None
            if neighbor_manager is None
            else neighbor_manager._interaction32.two_level_admitted
        ),
        "two_level_observed_generations": observed_generations,
        "two_level_mean_generation_updates": (
            None if observed_generations == 0 else observed_updates / observed_generations
        ),
        "neighbor_update_wall_seconds": (
            0.0 if neighbor_manager is None else neighbor_manager.update_wall_seconds
        ),
        "neighbor_rebuild_wall_seconds": (
            0.0 if neighbor_manager is None else neighbor_manager.rebuild_wall_seconds
        ),
        "force_evaluation_wall_seconds": force_evaluation_wall_seconds,
    }
    return _with_runtime_sync_report(report, runtime_sync_report)


def _with_runtime_sync_report(
    report: dict[str, int | float | str | None],
    runtime_sync_report: dict[str, int | float] | None,
) -> dict[str, int | float | str | None]:
    if runtime_sync_report is None:
        return report
    report.update(runtime_sync_report)
    return report


def _cell_volume_float64(cell: Cell) -> float:
    """Compute cell volume in float64 from the 3x3 cell matrix."""

    return float(abs(np.linalg.det(np.asarray(cell.matrix, dtype=np.float64))))


def _append_pending_diagnostics(
    pending: list[mx.array],
    *,
    potential_energy: mx.array | None,
    kinetic_energy_value: mx.array,
    temperature_value: mx.array,
    virial_value: mx.array | None,
    pressure_tensor_value: mx.array | None,
    pressure_value: mx.array | None,
    constraint_error: mx.array,
    energy_by_term: dict[str, mx.array] | None,
) -> None:
    """Queue lazy diagnostic scalars so they drain at the next evaluation barrier."""

    if potential_energy is not None:
        pending.append(potential_energy)
    pending.extend((kinetic_energy_value, temperature_value))
    if virial_value is not None:
        pending.append(virial_value)
    if pressure_tensor_value is not None:
        pending.append(pressure_tensor_value)
    if pressure_value is not None:
        pending.append(pressure_value)
    pending.append(constraint_error)
    if energy_by_term:
        pending.extend(energy_by_term.values())


def _eval_step_state(
    state: SimulationState,
    potential_energy: mx.array,
    kinetic_energy_value: mx.array,
    temperature_value: mx.array,
    virial_value: mx.array | None,
    pressure_tensor_value: mx.array | None,
    pressure_value: mx.array | None,
    constraint_error: mx.array,
    energy_by_term: dict[str, mx.array] | None,
    *,
    evaluate_sampled_state: bool = True,
    runtime_sync: _RuntimeSyncRecorder | None = None,
    sync_reason: str = "diagnostic",
    extra_values: tuple[mx.array, ...] = (),
) -> float:
    state_values = (state.positions, state.velocities) if evaluate_sampled_state else ()
    pressure_values = tuple(
        item
        for item in (virial_value, pressure_tensor_value, pressure_value)
        if item is not None
    )
    term_values = () if not energy_by_term else tuple(energy_by_term.values())
    values = (
        *state_values,
        state.forces,
        potential_energy,
        kinetic_energy_value,
        temperature_value,
        *pressure_values,
        constraint_error,
        *term_values,
        *extra_values,
    )
    if runtime_sync is not None:
        return runtime_sync.record_sync(sync_reason, *values)
    start = perf_counter()
    mx.eval(*values)
    return perf_counter() - start


def _eval_runtime_state(
    state: SimulationState,
    potential_energy: mx.array | None,
    constraint_error: mx.array,
    *,
    evaluate_sampled_state: bool = True,
    runtime_sync: _RuntimeSyncRecorder | None = None,
    sync_reason: str = "failure_check",
    extra_values: tuple[mx.array, ...] = (),
) -> float:
    state_values = (state.positions, state.velocities) if evaluate_sampled_state else ()
    energy_values = () if potential_energy is None else (potential_energy,)
    values = (
        *state_values,
        state.forces,
        *energy_values,
        constraint_error,
        *extra_values,
    )
    if runtime_sync is not None:
        return runtime_sync.record_sync(sync_reason, *values)
    start = perf_counter()
    mx.eval(*values)
    return perf_counter() - start


def _is_diagnostic_step(step: int, config: SimulationConfig, *, final: bool = False) -> bool:
    return step % config.diagnostic_interval == 0 or final


@dataclass(frozen=True)
class _LangevinBlockRoute:
    """Block size that a run executes, and why a larger request was declined."""

    block_size: int = 1
    fallback_reason: str | None = None


def _untraceable_force_term(
    force_terms: tuple[ForceTerm, ...],
    positions: mx.array,
    cell: Cell | None,
) -> str | None:
    """Name the first term whose forces cannot be compiled for changing pairs.

    Topology filters and PME validation, for example, read values on the host. Each
    term is traced once with a single placeholder pair and nothing is evaluated.
    """

    pairs = mx.zeros((1, 2), dtype=mx.int32)
    for term in force_terms:
        traceable = getattr(term, "supports_compile", True)
        if traceable:
            forces = partial(_forces_from_terms, force_terms=(term,), cell=cell, virtual_sites=None)
            try:
                mx.compile(lambda x, p, forces=forces: forces(x, pairs=p))(positions, pairs)
            except (RuntimeError, TypeError, ValueError):
                # The per-step path repeats a genuine input error with its own message.
                traceable = False
        if not traceable:
            return str(getattr(term, "name", type(term).__name__))
    return None


def _select_langevin_block_route(
    config: SimulationConfig,
    *,
    force_terms: tuple[ForceTerm, ...],
    positions: mx.array,
    cell: Cell | None,
    thermostat: object,
    neighbor_manager: NeighborListManager | None,
    constraints: object | None,
) -> _LangevinBlockRoute:
    """Choose compiled Langevin blocks or the per-step path once for a run.

    A block runs ``block_size`` substeps between neighbor checks as one compiled
    function and syncs to the host once. This is only possible when nothing in the
    loop needs the host at each step. Every other run uses the prepared per-step
    path on the same device. Recording cadences need not divide ``block_size``,
    because a block ends at the next sampling or diagnostic step.
    """

    if config.block_size <= 1:
        return _LangevinBlockRoute()
    blockers = (
        (not isinstance(thermostat, LangevinThermostat), "thermostat"),
        (cell is None or neighbor_manager is None, "no periodic neighbor manager"),
        (constraints is not None, "constraints"),
        (config.virtual_sites is not None, "virtual sites"),
        (config.center_of_mass_motion_interval is not None, "center-of-mass motion removal"),
        (config.runtime_profile, "runtime profile"),
    )
    reason = next((name for blocked, name in blockers if blocked), None)
    if reason is None:
        term = _untraceable_force_term(force_terms, positions, cell)
        reason = None if term is None else f"force term {term} reads values on the host"
    if reason is None:
        return _LangevinBlockRoute(config.block_size)
    return _LangevinBlockRoute(fallback_reason=reason)


def _stack_or_empty(
    items: list[mx.array],
    *,
    tail_shape: tuple[int, ...],
    dtype: mx.Dtype,
) -> mx.array:
    if items:
        return mx.stack(items)
    return mx.zeros((0, *tail_shape), dtype=dtype)


def _stack_pressure_diagnostics(
    virials: list[mx.array],
    tensors: list[mx.array],
    pressures: list[mx.array],
    *,
    count: int,
    dtype: mx.Dtype,
    virial_measured: bool,
    pressure_measured: bool,
) -> tuple[mx.array, mx.array, mx.array]:
    """Keep measured rows aligned and share one scalar across omitted fields."""
    zero = None if virial_measured and pressure_measured else _zero_scalar(dtype)

    def series(values: list[mx.array], measured: bool, shape: tuple[int, ...]) -> mx.array:
        if not measured:
            return _broadcast_zero_series(count, tail_shape=shape, dtype=dtype, zero_scalar=zero)
        if len(values) != count:
            raise RuntimeError("measured pressure or virial rows do not match the diagnostic axis")
        return _stack_or_empty(values, tail_shape=shape, dtype=dtype)

    return (
        series(virials, virial_measured, (3, 3)),
        series(tensors, pressure_measured, (3, 3)),
        series(pressures, pressure_measured, ()),
    )


def _array_or_empty(
    items: list[int] | list[float],
    *,
    dtype: mx.Dtype,
) -> mx.array:
    if items:
        return mx.array(items, dtype=dtype)
    return mx.zeros((0,), dtype=dtype)


@dataclass(frozen=True)
class _SpeculativeForceSubmission:
    """Own one asynchronously submitted displacement probe and speculative forces."""

    probe: object
    binding: _BoundForcePipeline
    forces: mx.array | None = None
    independent_forces: mx.array | None = None
    dependent_forces: mx.array | None = None


@dataclass
class _NVTSegmentCarry:
    """Carry live PRNG state, prepared pipeline, compiled block executor, and boundary scalars."""

    prng_key: mx.array | None = None
    rng_step_offset: int | None = None
    boundary_potential_energy: mx.array | None = None
    boundary_constraint_error: mx.array | None = None
    prepared_force_pipeline: _PreparedForcePipeline | None = None
    langevin_block_executor: _LangevinBlockExecutor | None = None
    langevin_block_signature: tuple[Any, ...] | None = None
    last_diagnostic_step: int | None = None
    boundary_finite: mx.array | None = None


def _finite_boundary(state: SimulationState, *carried: mx.array) -> mx.array:
    """Return one lazy flag for the arrays and scalars that the next segment starts from.

    Integrators evaluate it together with the final state, which adds no sync.
    """

    finite = mx.all(mx.isfinite(state.forces))
    for values in (state.positions, state.velocities, *carried):
        finite = finite & mx.all(mx.isfinite(values))
    return finite


def _require_finite_boundary(finite: mx.array, state: SimulationState) -> None:
    """Refuse to commit a state that has diverged. Nonfinite energies alone are allowed."""

    if not (bool(finite) and np.isfinite(state.time)):
        msg = (
            f"the simulation state is not finite at step {state.step}, so this advance is not "
            "committed. Restore a checkpoint taken before it, then minimize the structure "
            "or reduce the time step"
        )
        raise FloatingPointError(msg)


@dataclass(frozen=True)
class _PreparedBarostatTopology:
    """Molecular groups validated against the constraints once per NPT run."""

    molecule_labels: np.ndarray
    molecule_count: int
    reduction: _MoleculeReduction | None
    constraints: DistanceConstraints | None


def _resolve_pressure_diagnostics(
    requested: bool | None,
    *,
    cell: Cell | None,
    constraints: DistanceConstraints | None,
    virtual_sites: VirtualSiteManager | None,
    molecule_ids: object | None = None,
    topology: _PreparedBarostatTopology | None = None,
) -> tuple[bool, str | None]:
    """Omit unsupported automatic measurements and reject explicit requests."""

    if requested is not None and not requested:
        return False, None
    if cell is None:
        return True, None
    if topology is not None:
        molecule_ids = topology.molecule_labels
    if virtual_sites is not None and virtual_sites.n_virtual_sites:
        labels = None if molecule_ids is None else np.asarray(molecule_ids)
        for site in virtual_sites.virtual_sites:
            parents = getattr(site, "parent_atoms", ())
            if labels is None or not parents or any(
                labels[index] != labels[parents[0]] for index in parents[1:]
            ):
                if requested:
                    raise ValueError(
                        "periodic pressure diagnostics require molecule_ids grouping "
                        "all parents of each virtual site"
                    )
                return False, "disabled_virtual_sites_without_molecular_pressure"
    # A prepared NPT topology already guarantees intramolecular constraints.
    if (
        constraints is not None
        and (topology is None or topology.constraints is not constraints)
        and _constraints_cross_molecules(constraints.pairs, molecule_ids)
    ):
        if requested:
            raise ValueError(
                "periodic pressure diagnostics require molecule_ids covering all constrained bonds"
            )
        return False, "disabled_constraints_without_molecular_pressure"
    return True, None


@dataclass
class _NPTHotSegmentCarry:
    """Carry live NPT PRNGs, barostat state, prepared pipeline, and boundary caches."""

    prng_key: mx.array | None = None
    rng_step_offset: int | None = None
    barostat_rng: np.random.Generator | None = None
    next_barostat_step: int | None = None
    attempts: int = 0
    accepted_count: int = 0
    proposal_volume_step: float | None = None
    proposal_volume_steps: dict[str, float] | None = None
    axis_attempts: dict[str, int] | None = None
    axis_accepted: dict[str, int] | None = None
    adaptation_attempts: dict[str, int] | None = None
    adaptation_accepted: dict[str, int] | None = None
    proposal_history: deque[dict[str, Any]] | None = None
    proposal_history_mode: str = "bounded"
    proposal_history_max_entries: int | None = None
    prepared_force_pipeline: _PreparedForcePipeline | None = None
    langevin_block_executor: _LangevinBlockExecutor | None = None
    langevin_block_signature: tuple[Any, ...] | None = None
    boundary_forces: mx.array | None = None
    boundary_constraint_error: mx.array | None = None
    boundary_term_names: tuple[str, ...] | None = None
    barostat_topology: _PreparedBarostatTopology | None = None
    cell_history_cursor: int = 0
    last_diagnostic_step: int | None = None
    emitted_sample_count: int = 0
    initial_volume: float | None = None
    barostat_state_initialized: bool = False
    boundary_finite: mx.array | None = None


def _constraints_cross_molecules(pairs: object, molecule_ids: object | None) -> bool:
    indices = np.asarray(pairs, dtype=np.int32).reshape((-1, 2))
    if not indices.size:
        return False
    if molecule_ids is None:
        return True
    labels = np.asarray(molecule_ids)
    if labels.ndim != 1 or np.any(indices < 0) or np.any(indices >= labels.size):
        return True
    return bool(np.any(labels[indices[:, 0]] != labels[indices[:, 1]]))


def _require_barostat_constraint_coverage(pairs: object, molecule_ids: object | None) -> None:
    """Require one translation per constrained group before any NPT preparation."""

    if _constraints_cross_molecules(pairs, molecule_ids):
        raise ValueError(
            "NPT requires molecule_ids covering all constrained bonds. "
            "Assign both atoms of each constrained pair to the same molecule."
        )


def _prepare_barostat_topology(
    molecule_ids: object | None,
    *,
    particle_count: int,
    dtype: mx.Dtype,
    constraints: DistanceConstraints | None,
) -> _PreparedBarostatTopology:
    """Hoist molecule normalization, counts, and constraint checks out of NPT loops."""

    labels = normalize_molecule_ids(
        molecule_ids,
        particle_count=particle_count,
    )
    if constraints is not None:
        _require_barostat_constraint_coverage(
            constraints.pairs, None if molecule_ids is None else labels
        )
    molecule_count = int(np.max(labels)) + 1 if labels.size else 0
    is_monatomic = bool(np.array_equal(labels, np.arange(particle_count, dtype=np.int32)))
    return _PreparedBarostatTopology(
        molecule_labels=labels,
        molecule_count=molecule_count,
        reduction=None if is_monatomic else _MoleculeReduction.from_ids(labels, dtype=dtype),
        constraints=constraints,
    )


def _continuous_molecule_positions(
    positions: mx.array,
    *,
    cell: Cell,
    force_terms: tuple[ForceTerm, ...],
    constraints: DistanceConstraints | None,
    topology: _PreparedBarostatTopology,
) -> mx.array:
    """Rejoin molecules that an earlier stage split across the cell.

    Molecular volume moves translate each molecule by its center, which needs
    continuous coordinates. Bonds come from harmonic bond terms, nonbonded
    topologies and constraints. The input array is returned when nothing is split.
    """

    if topology.reduction is None:
        return positions
    bonds = [] if constraints is None else [np.asarray(constraints.pairs)]
    for term in force_terms:
        if isinstance(term, HarmonicBondPotential):
            bonds.append(np.asarray(term.bonds))
        term_topology = getattr(term, "topology", None)
        if isinstance(term_topology, Topology):
            bonds.append(np.asarray(term_topology.bonds))
    if not bonds:
        return positions
    edges = np.concatenate([np.asarray(pairs, dtype=np.int64).reshape((-1, 2)) for pairs in bonds])
    # Topologies can include virtual sites, which NPT rebuilds from their parents.
    edges = edges[np.all(edges < positions.shape[0], axis=1)]
    offsets = molecule_image_offsets(
        np.asarray(positions), edges, cell, molecule_ids=topology.molecule_labels
    )
    if offsets is None:
        return positions
    return positions + mx.array(offsets, dtype=positions.dtype)


def _stored_restraint_force_is_unverifiable(
    force_terms: tuple[ForceTerm, ...],
    positions: object,
    cell: Cell | None,
) -> bool:
    """Whether a checkpoint force may contain the pull of a full cell length.

    Restraints once ignored the cell, and checkpoints do not record which rule they
    used. Both rules agree unless a restrained atom is in another image than its
    reference. Only then does a resumed run evaluate the force again.
    """

    return cell is not None and any(
        isinstance(term, PositionalRestraintPotential)
        and term._needs_another_image(as_mx_array(positions), cell)
        for term in force_terms
    )


def _strained_positions_from_topology(
    positions: mx.array,
    *,
    source_cell: Cell,
    target_cell: Cell,
    masses: mx.array | None,
    topology: _PreparedBarostatTopology,
) -> mx.array:
    """Apply molecular barostat strain using precomputed molecule counts."""

    positions = as_mx_array(positions)
    particle_count = positions.shape[0]
    if masses is not None and as_mx_array(masses).shape != (particle_count,):
        msg = "masses must have shape (n_particles,)"
        raise ValueError(msg)
    if topology.reduction is None:
        source_matrix = np.asarray(source_cell.matrix, dtype=np.float64)
        target_matrix = np.asarray(target_cell.matrix, dtype=np.float64)
        delta_matrix = np.linalg.solve(source_matrix, target_matrix) - np.eye(
            3,
            dtype=np.float64,
        )
        if source_cell.is_orthorhombic and target_cell.is_orthorhombic:
            delta_diag = mx.array(np.diag(delta_matrix), dtype=positions.dtype)
            return positions + positions * delta_diag
        delta_mx = mx.array(delta_matrix, dtype=positions.dtype)
        return positions + _matmul_3x3(positions, delta_mx)
    centers = topology.reduction.centers_by_atom(positions)
    if source_cell.is_orthorhombic and target_cell.is_orthorhombic:
        target_centers = centers * (target_cell.lengths / source_cell.lengths)
    else:
        fractional_centers = source_cell.fractional_coordinates(centers)
        target_centers = target_cell.cartesian_coordinates(fractional_centers)
    return positions + (target_centers - centers)


def _reuse_or_prepare_force_pipeline(
    existing: _PreparedForcePipeline | None,
    force_terms: tuple[ForceTerm, ...],
    *,
    cell: Cell | None,
    virtual_sites: VirtualSiteManager | None,
    route_profiler: _ExclusiveRouteProfiler | None,
) -> _PreparedForcePipeline:
    """Reuse an existing force pipeline across NPT segments when bonded terms stay fixed."""

    if existing is None:
        return _PreparedForcePipeline.prepare(
            force_terms,
            cell=cell,
            virtual_sites=virtual_sites,
            route_profiler=route_profiler,
        )
    if existing.virtual_sites is not virtual_sites or len(existing.force_terms) != len(force_terms):
        return _PreparedForcePipeline.prepare(
            force_terms,
            cell=cell,
            virtual_sites=virtual_sites,
            route_profiler=route_profiler,
        )
    same_terms = all(
        left is right for left, right in zip(existing.force_terms, force_terms, strict=True)
    )
    if same_terms and existing.cell is cell and existing.route_profiler is route_profiler:
        return existing

    prev_ortho = existing.cell is not None and existing.cell.is_orthorhombic
    next_ortho = cell is not None and cell.is_orthorhombic
    fused = existing.fused_bonded_binding
    if fused is not None:
        if not next_ortho or not all(
            force_terms[idx] is existing.force_terms[idx] for idx in fused.term_indices
        ):
            return _PreparedForcePipeline.prepare(
                force_terms,
                cell=cell,
                virtual_sites=virtual_sites,
                route_profiler=route_profiler,
            )
        assert cell is not None
        box_lengths = cell._lengths if cell._lengths is not None else mx.diag(cell.matrix)
        new_fused = replace(fused, box_lengths=box_lengths)
    else:
        same_types = all(
            type(left) is type(right)
            for left, right in zip(existing.force_terms, force_terms, strict=True)
        )
        if not same_types or prev_ortho != next_ortho:
            return _PreparedForcePipeline.prepare(
                force_terms,
                cell=cell,
                virtual_sites=virtual_sites,
                route_profiler=route_profiler,
            )
        new_fused = None

    existing.force_terms = force_terms
    existing.cell = cell
    existing.route_profiler = route_profiler
    existing.fused_bonded_binding = new_fused
    existing._cached_neighbor_list = None
    existing._cached_binding = None
    existing._cached_context_identity = None
    return existing


def _add_forces_and_velocity_kick(
    independent_forces: mx.array,
    dependent_forces: mx.array,
    velocities: mx.array,
    half_dt_acc_scale: mx.array,
) -> tuple[mx.array, mx.array]:
    """Combine split forces and apply the half-step velocity kick."""

    fused = getattr(_metal_kernels, "metal_add_forces_and_velocity_kick", None)
    if (
        callable(fused)
        and mx.metal.is_available()
        and "gpu" in str(mx.default_device()).lower()
        and independent_forces.dtype == mx.float32
        and dependent_forces.dtype == mx.float32
        and velocities.dtype == mx.float32
    ):
        scale_1d = half_dt_acc_scale[:, 0] if half_dt_acc_scale.ndim == 2 else half_dt_acc_scale
        return fused(independent_forces, dependent_forces, velocities, scale_1d)
    total_forces = independent_forces + dependent_forces
    return total_forces, velocities + half_dt_acc_scale * total_forces


def _nve_async_force_submission_enabled(
    config: SimulationConfig,
    *,
    prepared_force_pipeline: _PreparedForcePipeline | None,
    neighbor_list: NeighborList | None,
) -> bool:
    """Whether one NVE step may submit its force graph without blocking."""

    return (
        not config.runtime_profile
        and prepared_force_pipeline is not None
        and neighbor_list is not None
        and neighbor_list.supports_async_force_submission
        and "gpu" in str(mx.default_device()).lower()
        and callable(getattr(mx, "async_eval", None))
    )


def _submit_speculative_step(
    neighbor_manager: NeighborListManager,
    force_binding: _BoundForcePipeline,
    next_positions: mx.array,
    eval_positions: mx.array,
) -> tuple[_SpeculativeForceSubmission | None, float]:
    """Queue a displacement probe and speculative split or unified forces."""

    probe = neighbor_manager._begin_speculative_update(eval_positions)
    if probe is None:
        return None, 0.0
    started = perf_counter()
    check_required = bool(getattr(probe, "check_required", True))
    use_split = force_binding.has_split_forces and (
        check_required
        or (
            force_binding.virtual_sites is None
            and callable(getattr(_metal_kernels, "metal_add_forces_and_velocity_kick", None))
        )
    )
    if use_split:
        independent_forces, dependent_forces = force_binding.split_forces(
            next_positions,
            evaluation_positions=eval_positions,
        )
        mx.async_eval(independent_forces, dependent_forces)
        return (
            _SpeculativeForceSubmission(
                probe=probe,
                binding=force_binding,
                independent_forces=independent_forces,
                dependent_forces=dependent_forces,
            ),
            perf_counter() - started,
        )
    speculative_forces = force_binding.forces(
        next_positions,
        evaluation_positions=eval_positions,
    )
    mx.async_eval(speculative_forces)
    return (
        _SpeculativeForceSubmission(
            probe=probe,
            binding=force_binding,
            forces=speculative_forces,
        ),
        perf_counter() - started,
    )


def _resolve_speculative_step_components(
    submission: _SpeculativeForceSubmission | None,
    force_binding: _BoundForcePipeline | None,
    next_positions: mx.array,
    eval_positions: mx.array,
) -> tuple[mx.array | None, tuple[mx.array, mx.array] | None, bool]:
    """Reuse speculative forces or split force pairs on hit and partial miss."""

    if submission is None:
        return None, None, False
    if force_binding is submission.binding:
        if (
            submission.independent_forces is not None
            and submission.dependent_forces is not None
        ):
            return None, (submission.independent_forces, submission.dependent_forces), True
        if submission.forces is not None:
            return submission.forces, None, True
    if (
        submission.independent_forces is not None
        and force_binding is not None
        and force_binding.has_split_forces
        and force_binding._split_signature == submission.binding._split_signature
    ):
        dependent_forces = force_binding.neighbor_dependent_forces(
            next_positions,
            evaluation_positions=eval_positions,
        )
        return None, (submission.independent_forces, dependent_forces), False
    return None, None, False


def _resolve_speculative_step(
    submission: _SpeculativeForceSubmission | None,
    force_binding: _BoundForcePipeline | None,
    next_positions: mx.array,
    eval_positions: mx.array,
) -> tuple[mx.array | None, bool]:
    """Reuse speculative forces on hit, or reuse independent forces on miss."""

    forces, split_pair, reused = _resolve_speculative_step_components(
        submission,
        force_binding,
        next_positions,
        eval_positions,
    )
    if split_pair is not None:
        return split_pair[0] + split_pair[1], reused
    return forces, reused


def _async_force_submission_enabled(
    config: SimulationConfig,
    *,
    thermostat: object,
    constraints: object | None,
    prepared_force_pipeline: _PreparedForcePipeline | None,
    neighbor_list: NeighborList | None,
) -> bool:
    """Whether one NVT step may submit its force graph without blocking."""

    return (
        not config.runtime_profile
        and isinstance(thermostat, LangevinThermostat)
        and constraints is not None
        and prepared_force_pipeline is not None
        and neighbor_list is not None
        and neighbor_list.supports_async_force_submission
        and "gpu" in str(mx.default_device()).lower()
        and callable(getattr(mx, "async_eval", None))
    )


def _normalize_reporters(
    reporters: RuntimeReporter | list[RuntimeReporter] | tuple[RuntimeReporter, ...] | None,
) -> tuple[RuntimeReporter, ...]:
    if reporters is None:
        return ()
    if isinstance(reporters, (list, tuple)):
        return tuple(reporters)
    return (reporters,)


def _reporters_need_energy_by_term(reporters: tuple[RuntimeReporter, ...]) -> bool:
    """Return whether any registered reporter expects per-term diagnostic energies."""

    return any(bool(getattr(reporter, "_needs_energy_by_term", True)) for reporter in reporters)


def _notify_reporters(
    reporters: tuple[RuntimeReporter, ...],
    event: ReporterEvent,
    *,
    runtime_sync: _RuntimeSyncRecorder | None = None,
) -> None:
    for reporter in reporters:
        if runtime_sync is None:
            reporter(event)
        else:
            runtime_sync.record_callback(
                "reporter",
                lambda reporter=reporter, event=event: reporter(event),
            )


def _flush_reporters(reporters: tuple[RuntimeReporter, ...]) -> None:
    """Flush any buffered streaming reporters once a simulation finishes."""

    for reporter in reporters:
        flush = getattr(reporter, "flush", None)
        if callable(flush):
            flush()


def _segment_sampled_frame_count(
    start_step: int,
    end_step: int,
    *,
    sample_interval: int,
    is_first_segment: bool,
    is_final_segment: bool,
) -> int:
    """Count sampled frames emitted by one NPT segment without reporter callbacks."""

    count = 1 if is_first_segment else 0
    if end_step > start_step:
        count += end_step // sample_interval - start_step // sample_interval
        if is_final_segment and end_step % sample_interval != 0:
            count += 1
    return count


def _reject_unbudgeted_sample_reporters(
    reporters: RuntimeReporter | list[RuntimeReporter] | tuple[RuntimeReporter, ...] | None,
) -> None:
    """Reject observers needing scratch in runners with no shared segment scope."""
    for reporter in _normalize_reporters(reporters):
        if hasattr(type(reporter), "_md_sample_workspace"):
            raise ValueError(
                "this staged runner cannot reserve sample analysis scratch before output. "
                "Attach the reporter to Simulation.run or use simulate_nvt or simulate_npt"
            )


def _preflight_sample_reporters(
    reporters: tuple[RuntimeReporter, ...],
    *,
    n_atoms: int,
    cell: Cell | None,
    start_step: int,
    steps: int,
    sample_interval: int,
    include_initial: bool,
) -> dict[_admission.Workspace, int]:
    """Validate opt-in observers before advancing. Their scratch is sequential."""
    plans: dict[_admission.Workspace, int] = {}
    seen = set()
    for reporter in reporters:
        preflight = getattr(type(reporter), "_md_sample_workspace", None)
        if preflight is None:
            continue
        if id(reporter) in seen:
            raise ValueError("duplicate sample reporter in one segment")
        seen.add(id(reporter))
        workspace, size = preflight(
            reporter,
            n_atoms=n_atoms,
            cell=cell,
            start_step=start_step,
            steps=steps,
            sample_interval=sample_interval,
            include_initial=include_initial,
        )
        plans[workspace] = max(size, plans.get(workspace, 0))
    return plans


def _reporter_workspace_bytes(
    reporters: tuple[RuntimeReporter, ...],
    *,
    coordinate_bytes: int,
    sample_count: int,
    diagnostic_count: int,
    attempt_count: int,
) -> int:
    if not reporters:
        return 0
    # The I/O module imports the MD event classes.
    from mlx_atomistic.io import RuntimeTraceReporter, ScalarLogReporter, StreamingDCDReporter

    # Callbacks share the current state. Allow a frame of staging plus the
    # accumulated output of known collecting sinks.
    estimate = coordinate_bytes + 4096
    for reporter in reporters:
        if isinstance(reporter, RuntimeTraceReporter):
            samples = sample_count if reporter.include_samples else 0
            diagnostics = diagnostic_count if reporter.include_diagnostics else 0
            estimate += 1024 * (samples + diagnostics) + 3072 * attempt_count
        elif isinstance(reporter, StreamingDCDReporter) and isinstance(reporter._stream, BytesIO):
            estimate += 2 * (1024 + sample_count * (coordinate_bytes + 64))
        elif isinstance(reporter, ScalarLogReporter) and isinstance(reporter._stream, StringIO):
            estimate += 2048 * diagnostic_count
    return estimate


class _MDPressureCheck:
    """One clock per direct call, shared across its integration segments.

    Live sessions leave this unset. Only Simulation.run can check after the
    carry has committed its state and cleared the incomplete-advance flag.
    """

    def __init__(self, phase: str) -> None:
        self.phase = phase
        self._last_boundary = monotonic()
        self._recheck_at = self._last_boundary + 1.0
        self._largest_gap = 0.0

    def before_continuation(
        self, step: int, *, admit_next: Callable[[], None] | None = None
    ) -> None:
        """Use a required next-phase admission in place of a timed refresh."""
        now = monotonic()
        self._largest_gap = max(self._largest_gap, now - self._last_boundary)
        self._last_boundary = now
        if admit_next is None and now < self._recheck_at:
            return
        try:
            if admit_next is None:
                _admission.admit(refresh=True)
            else:
                admit_next()
        except MemoryError as exc:
            msg = (
                f"{self.phase} stopped after evaluated step {step} before further integration "
                f"(longest boundary interval {self._largest_gap:.3f} s). "
                f"No partial result or checkpoint is returned. {exc}"
            )
            raise MemoryError(msg) from exc
        self._recheck_at = now + 1.0


def _admit_direct_md(
    positions: Any,
    config: SimulationConfig,
    terms: tuple[ForceTerm, ...],
    reporters: tuple[RuntimeReporter, ...],
    *,
    neighbor_manager: NeighborListManager | None,
    cell: Cell | None,
    barostat: Barostat | None = None,
    barostat_state: dict[str, Any] | None = None,
) -> None:
    """Project integrator state, selected output and known reporter-owned buffers."""
    atoms = len(positions)
    start = int(config.initial_step)
    end = start + int(config.steps)

    def count(interval: int) -> int:
        return _segment_sampled_frame_count(
            start, end, sample_interval=interval, is_first_segment=True, is_final_segment=True
        )

    # Integration converts both coordinate arrays to FP32 before stepping.
    coordinates = 12 * atoms
    sample_count = count(config.sample_interval)
    diagnostic_count = count(config.diagnostic_interval)
    pending_steps = min(config.steps, config.evaluation_interval)
    # Current and next state plus pending drift and kick arrays up to evaluation.
    state_bytes = (8 + 4 * pending_steps) * coordinates + 16 * atoms
    effective_atoms = atoms
    if config.virtual_sites is not None:
        effective_atoms += config.virtual_sites.n_virtual_sites
        state_bytes += 24 * effective_atoms
    force_bytes = _lj_workspace_bytes(
        effective_atoms, terms, neighbor_manager=neighbor_manager, cell=cell,
    )

    # Retained sample arrays coexist with their stacked or concatenated output.
    frame_bytes = 2 * (2 * coordinates + 8) + 256
    diagnostic_bytes = 128 * (10 + len(terms))
    if config.pressure_diagnostics:
        diagnostic_bytes += 512

    attempts = 0
    proposal_bytes = 0
    if barostat is not None:
        frame_bytes += 2 * 9 * 4
        state_bytes += 6 * coordinates + 4096  # Trial cell, coordinates and forces.
        attempts = end // barostat.interval - start // barostat.interval
        history = (
            barostat_state.get("proposal_history") if isinstance(barostat_state, dict) else None
        )
        restored_count = len(history) if isinstance(history, list) else 0
        _, cap = _resolve_barostat_proposal_history_policy(config)
        retained_proposals = restored_count + attempts
        if cap is not None:
            retained_proposals = min(retained_proposals, cap)
        # Restore copies incoming record dicts before truncating to the new cap.
        proposal_bytes = (restored_count + retained_proposals) * (2048 + 160 * len(terms))

    retained = sample_count * frame_bytes if config.retain_sampled_frames else 0
    retained += diagnostic_count * diagnostic_bytes if config.retain_diagnostics else 0
    workspaces = _preflight_sample_reporters(
        reporters,
        n_atoms=atoms,
        cell=cell,
        start_step=start,
        steps=int(config.steps),
        sample_interval=config.sample_interval,
        include_initial=True,
    )
    reporter_bytes = max(workspaces.values(), default=0) + _reporter_workspace_bytes(
        reporters,
        coordinate_bytes=coordinates,
        sample_count=sample_count,
        diagnostic_count=diagnostic_count,
        attempt_count=attempts,
    )
    total = int(state_bytes + force_bytes + retained + proposal_bytes + reporter_bytes)
    if neighbor_manager is not None:
        total += neighbor_manager._schedule_growth_bytes(
            effective_atoms, advancing=config.steps > 0,
        )
    _admission.admit(additional_bytes=total)
    _admission.cover_workspace(force_bytes)
    for workspace, size in workspaces.items():
        workspace.cover(size)


def _zero_constraint_error(positions: mx.array) -> mx.array:
    return mx.array(0.0, dtype=positions.dtype)


def _materialize_sampled_state(
    state: SimulationState,
    *,
    runtime_sync: _RuntimeSyncRecorder | None = None,
    reason: str = "explicit_user_output",
    monitor: _ConstraintMonitor | None = None,
) -> None:
    # Sampled frames may be retained until trajectory serialization; force
    # evaluation so long sampled runs do not retain unevaluated step graphs.
    extra = () if monitor is None else monitor.values()
    if runtime_sync is None:
        mx.eval(state.positions, state.velocities, *extra)
    else:
        runtime_sync.record_sync(reason, state.positions, state.velocities, *extra)
        runtime_sync.record_materialization(reason)
    if monitor is not None:
        monitor.check(state.step)


def _local_prng_key(seed: int | None) -> mx.array:
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "little")
    return mx.random.key(seed)


def _advance_prng_key(key: mx.array, steps: int) -> mx.array:
    for _ in range(int(steps)):
        key = mx.random.split(key, 2)[0]
    return key


def _prng_key_to_words(key: mx.array | None) -> np.ndarray | None:
    if key is None:
        return None
    words = np.asarray(key, dtype=np.uint32).reshape(-1)
    if words.shape != (2,):
        msg = f"expected MLX PRNG key with 2 uint32 words, got shape {words.shape}"
        raise ValueError(msg)
    return words.copy()


def _prng_key_from_words(words: object) -> mx.array:
    arr = np.asarray(words, dtype=np.uint32).reshape(-1)
    if arr.shape != (2,):
        msg = f"expected PRNG key with 2 uint32 words, got shape {arr.shape}"
        raise ValueError(msg)
    return mx.array(arr, dtype=mx.uint32)


def _record_diagnostic_value(target: list[Any], value: Any, *, retain: bool) -> None:
    if retain:
        target.append(value)
    else:
        target[:] = [value]


def _nose_hoover_thermal_mass(
    thermostat: NoseHooverThermostat,
    *,
    dof: int,
    boltzmann_constant: float,
) -> float:
    if thermostat.thermal_mass is not None:
        return float(thermostat.thermal_mass)
    return (
        float(dof)
        * boltzmann_constant
        * thermostat.temperature
        * thermostat.relaxation_time
        * thermostat.relaxation_time
    )


def _thermostat_metadata(
    thermostat: Thermostat,
    *,
    dof: int,
    boltzmann_constant: float,
    chain_position: float | None = None,
    chain_velocity: float | None = None,
    rng_step_offset: int | None = None,
) -> dict[str, Any]:
    if isinstance(thermostat, NoseHooverThermostat):
        return {
            "family": "nose_hoover",
            "integrator": "nose_hoover_velocity_verlet",
            "deterministic_state": True,
            "temperature": float(thermostat.temperature),
            "relaxation_time": float(thermostat.relaxation_time),
            "thermal_mass": _nose_hoover_thermal_mass(
                thermostat,
                dof=dof,
                boltzmann_constant=boltzmann_constant,
            ),
            "chain_position": float(
                thermostat.chain_position if chain_position is None else chain_position
            ),
            "chain_velocity": float(
                thermostat.chain_velocity if chain_velocity is None else chain_velocity
            ),
        }
    return {
        "family": "langevin_baoab",
        "integrator": "baoab",
        "temperature": float(thermostat.temperature),
        "friction": float(thermostat.friction),
        "seed": thermostat.seed,
        "rng_step_offset": (
            thermostat.rng_step_offset if rng_step_offset is None else int(rng_step_offset)
        ),
    }


@dataclass(frozen=True)
class VelocityVerlet:
    """Velocity Verlet integrator."""

    dt: float

    def step(
        self,
        positions: mx.array,
        velocities: mx.array,
        masses: mx.array,
        potential: LennardJonesPotential,
        *,
        cell: Cell | None = None,
        forces: mx.array | None = None,
        pairs: object | None = None,
    ) -> StepState:
        """Advance one MD step.

        Args:
            positions: Current coordinates, shape ``(n_particles, 3)``.
            velocities: Current velocities, shape ``(n_particles, 3)``.
            masses: Per-particle masses, shape ``(n_particles,)``.
            potential: Force model providing ``energy_forces``.
            cell: Optional periodic cell; positions are wrapped into it when given.
                Defaults to ``None``.
            forces: Optional forces at the current positions to skip a recompute;
                ``None`` evaluates them. Defaults to ``None``.
            pairs: Optional neighbor/pair structure passed to the potential.
                Defaults to ``None``.

        Returns:
            The `StepState` after one Velocity Verlet step (new positions,
                velocities, forces, and energies).
        """

        if forces is None:
            _, forces = potential.energy_forces(positions, cell, pairs=pairs)

        acceleration = forces / masses[:, None]
        velocities_half = velocities + 0.5 * self.dt * acceleration
        next_positions = positions + self.dt * velocities_half
        if cell is not None:
            next_positions = cell.wrap(next_positions)

        potential_energy, next_forces = potential.energy_forces(next_positions, cell, pairs=pairs)
        next_acceleration = next_forces / masses[:, None]
        next_velocities = velocities_half + 0.5 * self.dt * next_acceleration

        return StepState(
            positions=next_positions,
            velocities=next_velocities,
            forces=next_forces,
            potential_energy=potential_energy,
            kinetic_energy=kinetic_energy(next_velocities, masses),
        )


def _validate_positive_real_scalar(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        msg = f"{name} must be a finite positive real scalar"
        raise ValueError(msg)
    scalar = float(value)
    if not np.isfinite(scalar) or scalar <= 0.0:
        msg = f"{name} must be a finite positive real scalar"
        raise ValueError(msg)
    return scalar


def _as_numeric_mx_array(name: str, value) -> mx.array:
    if isinstance(value, mx.array):
        if value.dtype == mx.bool_:
            msg = f"{name} must be a numeric array, not boolean"
            raise ValueError(msg)
        return as_mx_array(value)
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        msg = f"{name} must be a numeric array, not boolean or non-numeric"
        raise ValueError(msg)
    if np.issubdtype(raw.dtype, np.complexfloating):
        msg = f"{name} must be a real numeric array"
        raise ValueError(msg)
    return as_mx_array(value)


@dataclass(frozen=True)
class ForwardEuler:
    """Explicit first-order forward Euler integrator for stability diagnostics.

    Forward Euler is non-symplectic and intended strictly for
    integrator-stability diagnostics rather than production molecular dynamics
    trajectories. On a harmonic oscillator with angular frequency ``omega``,
    discrete total energy grows by ``1 + (omega * dt) ** 2`` per step.

    Args:
        dt: Integration time step. Must be finite and positive.
    """

    dt: float

    def __post_init__(self) -> None:
        _validate_positive_real_scalar("dt", self.dt)

    def step(
        self,
        positions: mx.array,
        velocities: mx.array,
        masses: mx.array,
        potential: ForceTerm,
        *,
        cell: Cell | None = None,
        forces: mx.array | None = None,
        pairs: object | None = None,
        force_to_acceleration_scale: float = 1.0,
    ) -> StepState:
        """Advance one explicit forward Euler diagnostic step.

        Args:
            positions: Current coordinates, shape ``(n_particles, 3)``.
            velocities: Current velocities, shape ``(n_particles, 3)``.
            masses: Per-particle masses, shape ``(n_particles,)``.
            potential: Force model providing ``energy_forces``.
            cell: Optional periodic cell. Positions are wrapped into it when
                given. Defaults to ``None``.
            forces: Optional forces at the current positions to skip a
                recompute. ``None`` evaluates them from ``potential``.
                Defaults to ``None``.
            pairs: Optional neighbor or pair structure passed to ``potential``.
                Defaults to ``None``.
            force_to_acceleration_scale: Multiplicative factor converting
                ``forces / masses`` into coordinate-unit acceleration.
                Defaults to ``1.0`` (reduced units).

        Returns:
            The `StepState` after one forward Euler step with updated
            positions, velocities, forces, potential energy, and kinetic
            energy.

        Raises:
            ValueError: If ``force_to_acceleration_scale`` is not a finite
                positive real scalar, or if array inputs are boolean or have
                incompatible shapes.
        """

        force_to_acceleration_scale = _validate_positive_real_scalar(
            "force_to_acceleration_scale",
            force_to_acceleration_scale,
        )

        positions = _as_numeric_mx_array("positions", positions)
        velocities = _as_numeric_mx_array("velocities", velocities)
        masses = _as_numeric_mx_array("masses", masses)
        if positions.ndim != 2 or positions.shape[0] == 0 or positions.shape[1] != 3:
            msg = "positions must have shape (n_particles, 3)"
            raise ValueError(msg)
        if velocities.shape != positions.shape:
            msg = "velocities must have shape (n_particles, 3) matching positions"
            raise ValueError(msg)
        if masses.shape != (positions.shape[0],):
            msg = "masses must have shape (n_particles,)"
            raise ValueError(msg)
        if forces is None:
            _, forces = potential.energy_forces(positions, cell, pairs=pairs)
        else:
            forces = _as_numeric_mx_array("forces", forces)
            if forces.shape != positions.shape:
                msg = "forces must have shape (n_particles, 3) matching positions"
                raise ValueError(msg)

        acceleration = force_to_acceleration_scale * forces / masses[:, None]
        next_positions = positions + self.dt * velocities
        if cell is not None:
            next_positions = cell.wrap(next_positions)
        next_velocities = velocities + self.dt * acceleration

        potential_energy, next_forces = potential.energy_forces(
            next_positions,
            cell,
            pairs=pairs,
        )
        return StepState(
            positions=next_positions,
            velocities=next_velocities,
            forces=next_forces,
            potential_energy=potential_energy,
            kinetic_energy=kinetic_energy(
                next_velocities,
                masses,
                kinetic_energy_scale=1.0 / force_to_acceleration_scale,
            ),
        )


def simulate(
    positions,
    velocities,
    *,
    masses=None,
    cell: Cell | None = None,
    potential: LennardJonesPotential | None = None,
    pairs: object | None = None,
    dt: float = 0.005,
    steps: int = 100,
) -> SimulationResult:
    """Run a short NVE MD simulation in reduced units.

    Args:
        positions: Initial coordinates, shape ``(n_particles, 3)``.
        velocities: Initial velocities, shape ``(n_particles, 3)``.
        masses: Per-particle masses, shape ``(n_particles,)``; ``None`` uses unit
            masses. Defaults to ``None``.
        cell: Optional periodic cell for minimum-image distances and wrapping.
            Defaults to ``None``.
        potential: Force model to integrate; ``None`` uses a default
            `LennardJonesPotential`. Defaults to ``None``.
        pairs: Optional precomputed neighbor/pair structure passed to the
            potential. Defaults to ``None``.
        dt: Integration time step. Defaults to ``0.005``.
        steps: Number of Velocity Verlet steps. Defaults to ``100``.

    Returns:
        A `SimulationResult` with stacked per-frame positions,
            velocities, and energy/temperature series (``steps + 1`` frames).
    """

    positions = as_mx_array(positions)
    velocities = as_mx_array(velocities)
    masses = as_mx_array([1.0] * positions.shape[0]) if masses is None else as_mx_array(masses)
    if potential is None:
        potential = LennardJonesPotential()

    potential_energy, forces = potential.energy_forces(positions, cell, pairs=pairs)
    state = StepState(
        positions=positions,
        velocities=velocities,
        forces=forces,
        potential_energy=potential_energy,
        kinetic_energy=kinetic_energy(velocities, masses),
    )

    position_frames = [state.positions]
    velocity_frames = [state.velocities]
    potential_energies = [state.potential_energy]
    kinetic_energies = [state.kinetic_energy]
    temperatures = [instantaneous_temperature(state.velocities, masses)]

    integrator = VelocityVerlet(dt)
    for _ in range(steps):
        state = integrator.step(
            state.positions,
            state.velocities,
            masses,
            potential,
            cell=cell,
            forces=state.forces,
            pairs=pairs,
        )
        position_frames.append(state.positions)
        velocity_frames.append(state.velocities)
        potential_energies.append(state.potential_energy)
        kinetic_energies.append(state.kinetic_energy)
        temperatures.append(instantaneous_temperature(state.velocities, masses))

    potential_energy_series = mx.stack(potential_energies)
    kinetic_energy_series = mx.stack(kinetic_energies)
    return SimulationResult(
        positions=mx.stack(position_frames),
        velocities=mx.stack(velocity_frames),
        potential_energy=potential_energy_series,
        kinetic_energy=kinetic_energy_series,
        total_energy=potential_energy_series + kinetic_energy_series,
        temperature=mx.stack(temperatures),
    )


@_bounded_metal_md_cache()
@_admission.workspace_scope()
def simulate_nve(
    positions,
    velocities,
    *,
    masses=None,
    cell: Cell | None = None,
    force_terms: ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...] | None = None,
    neighbor_manager: NeighborListManager | None = None,
    config: SimulationConfig | None = None,
    constraints: DistanceConstraints | None = None,
    reporters: RuntimeReporter | list[RuntimeReporter] | tuple[RuntimeReporter, ...] | None = None,
) -> NVEResult:
    """Run NVE molecular dynamics with sparse trajectory and configurable diagnostics.

    ``sample_interval`` controls trajectory storage. ``diagnostic_interval``
    controls energy, temperature, pair-count, and constraint diagnostics.

    Args:
        positions: Initial coordinates, shape ``(n_particles, 3)``.
        velocities: Initial velocities, shape ``(n_particles, 3)``.
        masses: Per-particle masses, shape ``(n_particles,)``; ``None`` uses unit
            masses. Defaults to ``None``.
        cell: Optional periodic cell. Defaults to ``None``.
        force_terms: One or more force terms; ``None`` uses a default
            `LennardJonesPotential`. Defaults to ``None``.
        neighbor_manager: Optional neighbor-list manager for compact nonbonded
            backends. It must share ``cell`` and cover the interaction cutoff of
            every term, not counting its skin. Defaults to ``None``.
        config: Run configuration (step count, sampling/diagnostic intervals,
            virtual sites); ``None`` uses defaults. Defaults to ``None``.
        constraints: Optional distance constraints applied each step.
            Defaults to ``None``.
        reporters: Optional runtime reporter(s) invoked on diagnostic events.
            Defaults to ``None``.

    Returns:
        An `NVEResult` with the sparse trajectory, diagnostics, and
            energy-drift metrics.
    """

    if config is None:
        config = SimulationConfig()
    virtual_sites = config.virtual_sites
    reporters_tuple = _normalize_reporters(reporters)
    runtime_sync = _RuntimeSyncRecorder()
    if force_terms is None:
        force_terms = LennardJonesPotential()
    raw_terms = tuple(force_terms) if isinstance(force_terms, (list, tuple)) else (force_terms,)
    _admit_direct_md(
        positions, config, raw_terms, reporters_tuple,
        neighbor_manager=neighbor_manager, cell=cell,
    )
    pressure_check = _MDPressureCheck("NVE")
    bound_terms = _auto_bind_pme_force_terms(raw_terms, cell)
    terms = _named_force_terms(bound_terms)
    unnamed_terms = tuple(term for _, term in terms)
    if config.pressure_diagnostics:
        _resolve_pressure_diagnostics(
            True, cell=cell, constraints=constraints, virtual_sites=virtual_sites
        )
        _validate_pressure_virial_support(
            unnamed_terms,
            virial_mode=config.pressure_virial_mode,
        )
    _validate_compact_nonbonded_backend(
        unnamed_terms,
        cell=cell,
        neighbor_manager=neighbor_manager,
    )

    positions = as_mx_array(positions)
    velocities = as_mx_array(velocities)
    masses = as_mx_array([1.0] * positions.shape[0]) if masses is None else as_mx_array(masses)
    masses_col = masses[:, None]
    zero_constraint_error = _zero_constraint_error(positions)
    constraint_error = zero_constraint_error
    if constraints is not None:
        positions, constraint_error = constraints.apply_positions(positions, masses, cell)
        velocities = constraints.apply_velocities(positions, velocities, masses, cell)
    monitor = _ConstraintMonitor(constraints, cell)
    _require_valid_distances(
        constraints, positions, cell, label="initial NVE state", error=constraint_error
    )
    remove_com = config.center_of_mass_motion_interval is not None and positions.shape[0] > 1
    temperature_dof = _temperature_degrees_of_freedom(positions, constraints, remove_com=remove_com)

    eval_positions = _neighbor_evaluation_positions(positions, virtual_sites, cell=cell)
    neighbor_list = (
        neighbor_manager.update(eval_positions) if neighbor_manager is not None else None
    )
    prepared_force_pipeline = (
        None
        if neighbor_manager is None
        else _PreparedForcePipeline.prepare(
            unnamed_terms,
            cell=cell,
            virtual_sites=virtual_sites,
        )
    )
    force_binding = (
        None if prepared_force_pipeline is None else prepared_force_pipeline.bind(neighbor_list)
    )
    bound_neighbor_list = neighbor_list if force_binding is not None else None
    pairs = _select_diagnostic_pairs(
        neighbor_list,
        unnamed_terms,
        cell=cell,
        pressure_diagnostics=config.pressure_diagnostics,
        force_binding=force_binding,
    )
    pair_count = (
        _dense_pair_count(eval_positions) if neighbor_list is None else neighbor_list.pair_count
    )
    rebuild_count = 0 if neighbor_manager is None else neighbor_manager.rebuild_count
    cutoff_strain_pairs = (
        _diagnostic_cutoff_strain_pairs(
            neighbor_manager,
            neighbor_list,
            cell,
        )
        if config.pressure_diagnostics
        else None
    )
    retain_diag = bool(config.retain_diagnostics)
    emit_term_energy = retain_diag or _reporters_need_energy_by_term(reporters_tuple)
    virial_measured = bool(config.pressure_diagnostics)
    pressure_measured = bool(config.pressure_diagnostics and cell is not None)
    force_evaluation_wall_seconds = 0.0
    energy_forces_by_term = _make_energy_forces_by_term_evaluator(
        terms,
        cell=cell,
        pairs=pairs,
        compile_evaluator=config.compile_force_evaluator and neighbor_manager is None,
        virtual_sites=virtual_sites,
        virial_mode=(config.pressure_virial_mode if config.pressure_diagnostics else None),
        masses=masses,
        cutoff_strain_pairs=cutoff_strain_pairs,
        include_components=emit_term_energy,
    )
    forces_evaluator = _make_forces_evaluator(
        unnamed_terms,
        cell=cell,
        pairs=pairs,
        compile_evaluator=config.compile_force_evaluator and neighbor_manager is None,
        virtual_sites=virtual_sites,
    )
    force_start = perf_counter()
    potential_energy, forces, energy_by_term, diagnostic_virial = energy_forces_by_term(positions)
    force_evaluation_wall_seconds += perf_counter() - force_start
    state = SimulationState(
        positions=positions,
        velocities=velocities,
        masses=masses,
        forces=forces,
        step=config.initial_step,
        time=config.initial_time,
    )

    if config.retain_sampled_frames or reporters_tuple:
        _materialize_sampled_state(
            state,
            runtime_sync=runtime_sync,
            reason="explicit_user_output",
        )
    sampled_positions = [state.positions] if config.retain_sampled_frames else []
    sampled_velocities = [state.velocities] if config.retain_sampled_frames else []
    sampled_steps = [config.initial_step] if config.retain_sampled_frames else []
    sampled_times = [config.initial_time] if config.retain_sampled_frames else []
    diagnostic_steps = [config.initial_step]
    diagnostic_times = [config.initial_time]
    potential_energies = [potential_energy]
    potential_energy_by_term: dict[str, list[mx.array]] = (
        {name: [energy] for name, energy in energy_by_term.items()} if retain_diag else {}
    )
    kinetic_energies = [
        kinetic_energy(
            state.velocities,
            masses,
            kinetic_energy_scale=config.kinetic_energy_scale,
        )
    ]
    temperatures = [
        instantaneous_temperature(
            state.velocities,
            masses,
            dof=temperature_dof,
            remove_com=remove_com,
            kinetic_energy_scale=config.kinetic_energy_scale,
            boltzmann_constant=config.boltzmann_constant,
        )
    ]
    if config.pressure_diagnostics:
        virial, pressure_tensor_value, pressure_value = _pressure_diagnostics_from_virial(
            diagnostic_virial,
            state.positions,
            state.velocities,
            masses,
            cell=cell,
            kinetic_energy_scale=config.kinetic_energy_scale,
            enabled=True,
        )
    else:
        virial, pressure_tensor_value, pressure_value = None, None, None
    virials: list[mx.array] = [virial] if (virial_measured and virial is not None) else []
    pressure_tensors: list[mx.array] = (
        [pressure_tensor_value]
        if (pressure_measured and pressure_tensor_value is not None)
        else []
    )
    pressures: list[mx.array] = (
        [pressure_value] if (pressure_measured and pressure_value is not None) else []
    )
    pair_counts = [pair_count]
    rebuild_counts = [rebuild_count]
    constraint_errors = [constraint_error]
    pending_diagnostic_eval: list[mx.array] = []
    event_energy_by_term = energy_by_term if emit_term_energy else {}
    _append_pending_diagnostics(
        pending_diagnostic_eval,
        potential_energy=potential_energy,
        kinetic_energy_value=kinetic_energies[-1],
        temperature_value=temperatures[-1],
        virial_value=virial,
        pressure_tensor_value=pressure_tensor_value,
        pressure_value=pressure_value,
        constraint_error=constraint_error,
        energy_by_term=event_energy_by_term,
    )
    _notify_reporters(
        reporters_tuple,
        ReporterEvent(
            ensemble="nve",
            event_type="sample",
            step=config.initial_step,
            time=config.initial_time,
            state=state,
            cell=cell,
        ),
        runtime_sync=runtime_sync,
    )
    _notify_reporters(
        reporters_tuple,
        ReporterEvent(
            ensemble="nve",
            event_type="diagnostic",
            step=config.initial_step,
            time=config.initial_time,
            state=state,
            potential_energy=potential_energy,
            kinetic_energy=kinetic_energies[-1],
            total_energy=potential_energy + kinetic_energies[-1],
            temperature=temperatures[-1],
            energy_by_term=event_energy_by_term,
            virial_tensor=virial,
            pressure_tensor=pressure_tensor_value,
            pressure=pressure_value,
            pair_count=pair_count,
            rebuild_count=rebuild_count,
            constraint_max_error=constraint_error,
            cell=cell,
        ),
        runtime_sync=runtime_sync,
    )

    async_force_submission = _nve_async_force_submission_enabled(
        config,
        prepared_force_pipeline=prepared_force_pipeline,
        neighbor_list=neighbor_list,
    )
    half_dt_acc_scale = (0.5 * config.dt * config.force_to_acceleration_scale) / masses_col
    for local_step in range(1, config.steps + 1):
        current_step = config.initial_step + local_step
        current_time = config.initial_time + local_step * config.dt
        diagnostic_step = _is_diagnostic_step(
            current_step,
            config,
            final=local_step == config.steps,
        )
        velocities_half = state.velocities + half_dt_acc_scale * state.forces
        drift = config.dt * velocities_half
        if constraints is not None:
            constraint_displacement = _constraint_step_displacement(
                constraints,
                state.positions,
                state.positions + drift,
                masses,
                cell,
            )
            # Adding both parts first rounds the stored positions once. A second
            # rounding would heat rigid water at small time steps.
            drift = drift + constraint_displacement
            velocities_half = velocities_half + constraint_displacement / config.dt
        next_positions = state.positions + drift
        if cell is not None and config.wrap_positions:
            next_positions = cell.wrap(next_positions)
        constraint_error = (
            constraints.max_error(next_positions, cell)
            if constraints is not None and diagnostic_step
            else zero_constraint_error
        )

        eval_positions = _neighbor_evaluation_positions(next_positions, virtual_sites, cell=cell)
        speculative_submission = None
        if (
            async_force_submission
            and not diagnostic_step
            and neighbor_manager is not None
            and force_binding is not None
        ):
            speculative_submission, speculative_elapsed = _submit_speculative_step(
                neighbor_manager,
                force_binding,
                next_positions,
                eval_positions,
            )
            force_evaluation_wall_seconds += speculative_elapsed
        if neighbor_manager is None:
            neighbor_list = None
        elif speculative_submission is None:
            neighbor_list = neighbor_manager.update(eval_positions)
        else:
            neighbor_list = neighbor_manager._finish_speculative_update(
                speculative_submission.probe
            )
        if prepared_force_pipeline is not None and neighbor_list is not bound_neighbor_list:
            force_binding = prepared_force_pipeline.bind(neighbor_list)
            bound_neighbor_list = neighbor_list
        if neighbor_list is None:
            pairs = None
        elif diagnostic_step:
            pairs = _select_diagnostic_pairs(
                neighbor_list,
                unnamed_terms,
                cell=cell,
                pressure_diagnostics=config.pressure_diagnostics,
                force_binding=force_binding,
            )
        elif force_binding is None:
            pairs = neighbor_list.diagnostic_pairs
        else:
            pairs = force_binding.interactions
        pair_count = (
            _dense_pair_count(eval_positions) if neighbor_list is None else neighbor_list.pair_count
        )
        rebuild_count = 0 if neighbor_manager is None else neighbor_manager.rebuild_count

        force_start = perf_counter()
        diagnostic_virial = None
        reused_speculative_forces = False
        split_forces_pair: tuple[mx.array, mx.array] | None = None
        next_forces: mx.array | None = None
        if neighbor_manager is None and diagnostic_step:
            (
                potential_energy,
                next_forces,
                energy_by_term,
                diagnostic_virial,
            ) = energy_forces_by_term(next_positions)
        elif neighbor_manager is None:
            potential_energy = None
            next_forces = forces_evaluator(next_positions)
            energy_by_term = None
        elif diagnostic_step:
            cutoff_strain_pairs = (
                _diagnostic_cutoff_strain_pairs(
                    neighbor_manager,
                    neighbor_list,
                    cell,
                )
                if config.pressure_diagnostics
                else None
            )
            (
                potential_energy,
                next_forces,
                energy_by_term,
                diagnostic_virial,
            ) = _diagnostic_from_terms(
                next_positions,
                terms,
                cell=cell,
                pairs=pairs,
                virtual_sites=virtual_sites,
                virial_mode=(config.pressure_virial_mode if config.pressure_diagnostics else None),
                masses=masses,
                cutoff_strain_pairs=cutoff_strain_pairs,
                include_components=emit_term_energy,
            )
        else:
            potential_energy = None
            (
                resolved_forces,
                split_forces_pair,
                reused_speculative_forces,
            ) = _resolve_speculative_step_components(
                speculative_submission,
                force_binding,
                next_positions,
                eval_positions,
            )
            if resolved_forces is not None:
                next_forces = resolved_forces
            elif split_forces_pair is None:
                next_forces = (
                    _forces_from_terms(
                        next_positions,
                        unnamed_terms,
                        cell=cell,
                        pairs=pairs,
                        virtual_sites=virtual_sites,
                    )
                    if force_binding is None
                    else force_binding.forces(
                        next_positions,
                        evaluation_positions=eval_positions,
                    )
                )
            energy_by_term = None
        force_evaluation_wall_seconds += perf_counter() - force_start
        if split_forces_pair is not None:
            next_forces, next_velocities = _add_forces_and_velocity_kick(
                split_forces_pair[0],
                split_forces_pair[1],
                velocities_half,
                half_dt_acc_scale,
            )
            if (
                async_force_submission
                and force_binding is not None
                and neighbor_list is not None
                and neighbor_list.supports_async_force_submission
                and not diagnostic_step
                and not reused_speculative_forces
            ):
                mx.async_eval(next_forces, next_velocities)
        else:
            assert next_forces is not None
            if (
                async_force_submission
                and force_binding is not None
                and neighbor_list is not None
                and neighbor_list.supports_async_force_submission
                and not diagnostic_step
                and not reused_speculative_forces
            ):
                mx.async_eval(next_forces)
            next_velocities = velocities_half + half_dt_acc_scale * next_forces
        if constraints is not None:
            next_velocities = constraints.apply_velocities(
                next_positions,
                next_velocities,
                masses,
                cell,
            )
        if remove_com and current_step % config.center_of_mass_motion_interval == 0:
            next_velocities = _remove_center_of_mass_velocity(next_velocities, masses)
        state = SimulationState(
            positions=next_positions,
            velocities=next_velocities,
            masses=masses,
            forces=next_forces,
            step=current_step,
            time=current_time,
        )

        monitor.observe(next_positions, constraint_error if diagnostic_step else None)
        sampled_state_evaluated = False
        if current_step % config.sample_interval == 0 or local_step == config.steps:
            if config.retain_sampled_frames or reporters_tuple or local_step == config.steps:
                _materialize_sampled_state(
                    state,
                    monitor=monitor,
                    runtime_sync=runtime_sync,
                    reason=(
                        "final_state" if local_step == config.steps else "explicit_user_output"
                    ),
                )
                sampled_state_evaluated = True
            if config.retain_sampled_frames:
                sampled_positions.append(state.positions)
                sampled_velocities.append(state.velocities)
                sampled_steps.append(current_step)
                sampled_times.append(state.time)
            _notify_reporters(
                reporters_tuple,
                ReporterEvent(
                    ensemble="nve",
                    event_type="sample",
                    step=current_step,
                    time=state.time,
                    state=state,
                    cell=cell,
                ),
                runtime_sync=runtime_sync,
            )
        if diagnostic_step:
            _record_diagnostic_value(diagnostic_steps, current_step, retain=retain_diag)
            _record_diagnostic_value(diagnostic_times, state.time, retain=retain_diag)
            _record_diagnostic_value(potential_energies, potential_energy, retain=retain_diag)
            if retain_diag and energy_by_term is not None:
                for name, energy in energy_by_term.items():
                    _record_diagnostic_value(
                        potential_energy_by_term.setdefault(name, []),
                        energy,
                        retain=True,
                    )
            _record_diagnostic_value(
                kinetic_energies,
                kinetic_energy(
                    state.velocities,
                    masses,
                    kinetic_energy_scale=config.kinetic_energy_scale,
                ),
                retain=retain_diag,
            )
            _record_diagnostic_value(
                temperatures,
                instantaneous_temperature(
                    state.velocities,
                    masses,
                    dof=temperature_dof,
                    remove_com=remove_com,
                    kinetic_energy_scale=config.kinetic_energy_scale,
                    boltzmann_constant=config.boltzmann_constant,
                ),
                retain=retain_diag,
            )
            if config.pressure_diagnostics:
                virial, pressure_tensor_value, pressure_value = _pressure_diagnostics_from_virial(
                    diagnostic_virial,
                    state.positions,
                    state.velocities,
                    masses,
                    cell=cell,
                    kinetic_energy_scale=config.kinetic_energy_scale,
                    enabled=True,
                )
            else:
                virial, pressure_tensor_value, pressure_value = None, None, None
            if virial_measured and virial is not None:
                _record_diagnostic_value(virials, virial, retain=retain_diag)
            if pressure_measured and pressure_tensor_value is not None:
                _record_diagnostic_value(
                    pressure_tensors,
                    pressure_tensor_value,
                    retain=retain_diag,
                )
            if pressure_measured and pressure_value is not None:
                _record_diagnostic_value(pressures, pressure_value, retain=retain_diag)
            _record_diagnostic_value(pair_counts, pair_count, retain=retain_diag)
            _record_diagnostic_value(rebuild_counts, rebuild_count, retain=retain_diag)
            _record_diagnostic_value(constraint_errors, constraint_error, retain=retain_diag)
            event_energy_by_term = (
                {} if (not emit_term_energy or energy_by_term is None) else energy_by_term
            )
            if not (
                (current_step % config.evaluation_interval == 0 or local_step == config.steps)
                and energy_by_term is not None
            ):
                _append_pending_diagnostics(
                    pending_diagnostic_eval,
                    potential_energy=potential_energy,
                    kinetic_energy_value=kinetic_energies[-1],
                    temperature_value=temperatures[-1],
                    virial_value=virial,
                    pressure_tensor_value=pressure_tensor_value,
                    pressure_value=pressure_value,
                    constraint_error=constraint_error,
                    energy_by_term=event_energy_by_term,
                )
            _notify_reporters(
                reporters_tuple,
                ReporterEvent(
                    ensemble="nve",
                    event_type="diagnostic",
                    step=current_step,
                    time=state.time,
                    state=state,
                    potential_energy=potential_energy,
                    kinetic_energy=kinetic_energies[-1],
                    total_energy=potential_energy + kinetic_energies[-1],
                    temperature=temperatures[-1],
                    energy_by_term=event_energy_by_term,
                    virial_tensor=virial,
                    pressure_tensor=pressure_tensor_value,
                    pressure=pressure_value,
                    pair_count=pair_count,
                    rebuild_count=rebuild_count,
                    constraint_max_error=constraint_error,
                    cell=cell,
                ),
                runtime_sync=runtime_sync,
            )
        if current_step % config.evaluation_interval == 0 or local_step == config.steps:
            pending_extra = (*pending_diagnostic_eval, *monitor.values())
            if diagnostic_step and energy_by_term is not None:
                _eval_step_state(
                    state,
                    potential_energy,
                    kinetic_energies[-1],
                    temperatures[-1],
                    virial,
                    pressure_tensor_value,
                    pressure_value,
                    constraint_error,
                    event_energy_by_term,
                    evaluate_sampled_state=not sampled_state_evaluated,
                    runtime_sync=runtime_sync,
                    sync_reason="diagnostic",
                    extra_values=pending_extra,
                )
            else:
                _eval_runtime_state(
                    state,
                    potential_energy,
                    constraint_error,
                    evaluate_sampled_state=not sampled_state_evaluated,
                    runtime_sync=runtime_sync,
                    sync_reason="failure_check",
                    extra_values=pending_extra,
                )
            monitor.check(current_step)
            pending_diagnostic_eval.clear()
            if local_step < config.steps:
                pressure_check.before_continuation(current_step)
    _flush_reporters(reporters_tuple)
    virial_series, tensor_series, pressure_series = _stack_pressure_diagnostics(
        virials,
        pressure_tensors,
        pressures,
        count=len(diagnostic_steps),
        dtype=positions.dtype,
        virial_measured=virial_measured,
        pressure_measured=pressure_measured,
    )
    potential_energy_series = mx.stack(potential_energies)
    kinetic_energy_series = mx.stack(kinetic_energies)
    runtime_sync_report = runtime_sync.to_report()
    return NVEResult(
        sampled_positions=_stack_or_empty(
            sampled_positions,
            tail_shape=(positions.shape[0], 3),
            dtype=positions.dtype,
        ),
        sampled_velocities=_stack_or_empty(
            sampled_velocities,
            tail_shape=(velocities.shape[0], 3),
            dtype=velocities.dtype,
        ),
        sampled_steps=_array_or_empty(sampled_steps, dtype=mx.int32),
        sampled_time=_array_or_empty(sampled_times, dtype=positions.dtype),
        diagnostic_steps=mx.array(diagnostic_steps, dtype=mx.int32),
        diagnostic_time=mx.array(diagnostic_times),
        potential_energy=potential_energy_series,
        kinetic_energy=kinetic_energy_series,
        total_energy=potential_energy_series + kinetic_energy_series,
        potential_energy_by_term=(
            {name: mx.stack(energies) for name, energies in potential_energy_by_term.items()}
            if retain_diag
            else {}
        ),
        temperature=mx.stack(temperatures),
        virial_tensor=virial_series,
        pressure_tensor=tensor_series,
        pressure=pressure_series,
        pair_count=mx.array(pair_counts, dtype=mx.int32),
        rebuild_count=mx.array(rebuild_counts, dtype=mx.int32),
        constraint_max_error=mx.stack(constraint_errors),
        final_state=state,
        nonbonded_report=_nonbonded_runtime_report(
            _neighbor_evaluation_positions(state.positions, virtual_sites, cell=cell),
            neighbor_manager=neighbor_manager,
            neighbor_list=None if neighbor_manager is None else neighbor_manager.neighbor_list,
            force_evaluation_wall_seconds=force_evaluation_wall_seconds,
            runtime_sync_report=runtime_sync_report,
        ),
        runtime_sync_report=runtime_sync_report,
        virial_measured=virial_measured,
        pressure_measured=pressure_measured,
    )


@_admission.workspace_scope()
def simulate_nvt(
    positions,
    velocities,
    *,
    masses=None,
    cell: Cell | None = None,
    force_terms: ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...] | None = None,
    neighbor_manager: NeighborListManager | None = None,
    config: SimulationConfig | None = None,
    thermostat: Thermostat | None = None,
    constraints: DistanceConstraints | None = None,
    reporters: RuntimeReporter | list[RuntimeReporter] | tuple[RuntimeReporter, ...] | None = None,
) -> NVTResult:
    """Run NVT molecular dynamics with Langevin BAOAB or Nose-Hoover dynamics.

    Args:
        positions: Initial coordinates, shape ``(n_particles, 3)``.
        velocities: Initial velocities, shape ``(n_particles, 3)``.
        masses: Per-particle masses, shape ``(n_particles,)``; ``None`` uses unit
            masses. Defaults to ``None``.
        cell: Optional periodic cell. Defaults to ``None``.
        force_terms: One or more force terms; ``None`` uses a default
            `LennardJonesPotential`. Defaults to ``None``.
        neighbor_manager: Optional neighbor-list manager for compact nonbonded
            backends. It must share ``cell`` and cover the interaction cutoff of
            every term, not counting its skin. Defaults to ``None``.
        config: Run configuration; ``None`` uses defaults. Defaults to ``None``.
        thermostat: Langevin (BAOAB) or Nose-Hoover thermostat; ``None`` uses a
            default `LangevinThermostat`. Defaults to ``None``.
        constraints: Optional distance constraints applied each step.
            Defaults to ``None``.
        reporters: Optional runtime reporter(s). Defaults to ``None``.

    Returns:
        An `NVTResult` with the trajectory, diagnostics, and
            temperature-control metrics.
    """

    reporters_tuple = _normalize_reporters(reporters)
    result = _simulate_nvt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=force_terms,
        neighbor_manager=neighbor_manager,
        config=config,
        thermostat=thermostat,
        constraints=constraints,
        reporters=reporters_tuple,
        _admit_public=True,
    )
    _flush_reporters(reporters_tuple)
    return result


@_bounded_metal_md_cache()
def _simulate_nvt(
    positions,
    velocities,
    *,
    masses=None,
    cell: Cell | None = None,
    force_terms: ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...] | None = None,
    neighbor_manager: NeighborListManager | None = None,
    config: SimulationConfig | None = None,
    thermostat: Thermostat | None = None,
    constraints: DistanceConstraints | None = None,
    reporters: RuntimeReporter | list[RuntimeReporter] | tuple[RuntimeReporter, ...] | None = None,
    initial_diagnostics: _NVTBoundaryDiagnostics | None = None,
    initial_forces: mx.array | None = None,
    initial_constraint_error: mx.array | None = None,
    resumed_boundary: bool = False,
    defer_final_diagnostics: bool = False,
    capture_boundary_energy: bool | None = None,
    molecule_ids: object | None = None,
    barostat_topology: _PreparedBarostatTopology | None = None,
    record_initial_frame: bool = True,
    record_final_frame_always: bool = True,
    boundary_energy_term_names: tuple[str, ...] | None = None,
    segment_carry: _NVTSegmentCarry | None = None,
    block_route: _LangevinBlockRoute | None = None,
    _admit_public: bool = False,
    pressure_check: _MDPressureCheck | None = None,
) -> NVTResult:
    """Run the NVT core with optional NPT boundary-diagnostic reuse."""

    if config is None:
        config = SimulationConfig()
    effective_capture_boundary_energy = (
        defer_final_diagnostics if capture_boundary_energy is None else capture_boundary_energy
    )
    kinetic_molecule_ids = (
        None
        if (barostat_topology is not None and barostat_topology.reduction is None)
        else molecule_ids
    )
    kinetic_molecule_reduction = (
        None if barostat_topology is None else barostat_topology.reduction
    )
    route_profiler = _ExclusiveRouteProfiler() if config.runtime_profile else None
    virtual_sites = config.virtual_sites
    reporters_tuple = _normalize_reporters(reporters)
    runtime_sync = _RuntimeSyncRecorder()
    if thermostat is None:
        thermostat = LangevinThermostat()
    if force_terms is None:
        force_terms = LennardJonesPotential()
    raw_terms = tuple(force_terms) if isinstance(force_terms, (list, tuple)) else (force_terms,)
    if _admit_public:
        _admit_direct_md(
            positions, config, raw_terms, reporters_tuple,
            neighbor_manager=neighbor_manager, cell=cell,
        )
        pressure_check = _MDPressureCheck("NVT")
    bound_terms = _auto_bind_pme_force_terms(raw_terms, cell)
    terms = _named_force_terms(bound_terms)
    unnamed_terms = tuple(term for _, term in terms)
    if config.pressure_diagnostics:
        if barostat_topology is None:
            _resolve_pressure_diagnostics(
                True, cell=cell, constraints=constraints, virtual_sites=virtual_sites,
                molecule_ids=molecule_ids,
            )
        _validate_pressure_virial_support(
            unnamed_terms,
            virial_mode=config.pressure_virial_mode,
        )
    _validate_compact_nonbonded_backend(
        unnamed_terms,
        cell=cell,
        neighbor_manager=neighbor_manager,
    )

    positions = as_mx_array(positions)
    velocities = as_mx_array(velocities)
    masses = as_mx_array([1.0] * positions.shape[0]) if masses is None else as_mx_array(masses)
    masses_col = masses[:, None]
    zero_constraint_error = _zero_constraint_error(positions)
    reuse_boundary = (not record_initial_frame) or (initial_diagnostics is not None)
    if initial_diagnostics is not None:
        constraint_error = initial_diagnostics.constraint_error
    elif initial_constraint_error is not None:
        constraint_error = initial_constraint_error
    else:
        constraint_error = zero_constraint_error
    if constraints is not None and resumed_boundary:
        # A saved step has already been constrained. Projecting it again can
        # change float32 coordinates before the first resumed force evaluation.
        constraint_error = constraints.max_error(positions, cell)
    elif constraints is not None and not reuse_boundary:
        if route_profiler is None:
            positions, constraint_error = constraints.apply_positions(
                positions,
                masses,
                cell,
            )
            velocities = constraints.apply_velocities(
                positions,
                velocities,
                masses,
                cell,
            )
        else:
            positions, constraint_error = _profile_constraint_positions(
                constraints,
                positions,
                masses,
                cell,
                route_profiler,
            )
            velocities = _profile_constraint_velocities(
                constraints,
                positions,
                velocities,
                masses,
                cell,
                route_profiler,
            )
    monitor = _ConstraintMonitor(constraints, cell)
    if not reuse_boundary or resumed_boundary:
        _require_valid_distances(
            constraints, positions, cell, label="initial NVT state", error=constraint_error
        )
    remove_com = config.center_of_mass_motion_interval is not None and positions.shape[0] > 1
    temperature_dof = _temperature_degrees_of_freedom(positions, constraints, remove_com=remove_com)

    eval_positions = _neighbor_evaluation_positions(positions, virtual_sites, cell=cell)
    neighbor_started = None if route_profiler is None else route_profiler.start()
    if neighbor_manager is None:
        neighbor_list = None
    elif (
        reuse_boundary
        or (resumed_boundary and initial_forces is not None)
    ) and neighbor_manager.neighbor_list is not None:
        # A restored list already includes this step's displacement check.
        # Recording the boundary again must not advance the check interval.
        _validate_neighbor_manager_cell(neighbor_manager, cell)
        neighbor_list = neighbor_manager.neighbor_list
    else:
        neighbor_list = neighbor_manager.update(eval_positions)
    if neighbor_started is not None:
        route_profiler.finish(
            "neighbor_update_rebuild",
            neighbor_started,
            _neighbor_profile_values(neighbor_list),
        )
    existing_pipeline = (
        None if segment_carry is None else segment_carry.prepared_force_pipeline
    )
    prepared_force_pipeline = (
        None
        if neighbor_manager is None
        else _reuse_or_prepare_force_pipeline(
            existing_pipeline,
            unnamed_terms,
            cell=cell,
            virtual_sites=virtual_sites,
            route_profiler=route_profiler,
        )
    )
    binding_started = None if route_profiler is None else route_profiler.start()
    force_binding = (
        None if prepared_force_pipeline is None else prepared_force_pipeline.bind(neighbor_list)
    )
    bound_neighbor_list = neighbor_list if force_binding is not None else None
    if binding_started is not None:
        route_profiler.finish(
            "neighbor_force_binding",
            binding_started,
        )
    needs_initial_diagnostic = record_initial_frame and initial_diagnostics is None
    if neighbor_list is None:
        pairs = None
    elif needs_initial_diagnostic:
        pairs = _select_diagnostic_pairs(
            neighbor_list,
            unnamed_terms,
            cell=cell,
            pressure_diagnostics=config.pressure_diagnostics,
            force_binding=force_binding,
        )
    elif force_binding is not None:
        pairs = force_binding.interactions
    else:
        pairs = neighbor_list.diagnostic_pairs
    pair_count = (
        _dense_pair_count(eval_positions) if neighbor_list is None else neighbor_list.pair_count
    )
    rebuild_count = 0 if neighbor_manager is None else neighbor_manager.rebuild_count
    cutoff_strain_pairs = (
        _diagnostic_cutoff_strain_pairs(
            neighbor_manager,
            neighbor_list,
            cell,
        )
        if config.pressure_diagnostics and (needs_initial_diagnostic or neighbor_manager is None)
        else None
    )
    retain_diag = bool(config.retain_diagnostics)
    emit_term_energy = retain_diag or _reporters_need_energy_by_term(reporters_tuple)
    virial_measured = bool(config.pressure_diagnostics) or (
        initial_diagnostics is not None and initial_diagnostics.virial_tensor is not None
    )
    pressure_measured = bool(config.pressure_diagnostics and cell is not None) or (
        initial_diagnostics is not None and initial_diagnostics.pressure is not None
    )
    force_evaluation_wall_seconds = 0.0
    energy_forces_by_term = (
        _make_energy_forces_by_term_evaluator(
            terms,
            cell=cell,
            pairs=pairs,
            compile_evaluator=config.compile_force_evaluator and neighbor_manager is None,
            virtual_sites=virtual_sites,
            virial_mode=(config.pressure_virial_mode if config.pressure_diagnostics else None),
            masses=masses,
            molecule_ids=molecule_ids,
            cutoff_strain_pairs=cutoff_strain_pairs,
            include_components=emit_term_energy,
        )
        if needs_initial_diagnostic or neighbor_manager is None
        else None
    )
    energy_forces = (
        _make_energy_forces_evaluator(
            unnamed_terms,
            cell=cell,
            pairs=pairs,
            compile_evaluator=config.compile_force_evaluator,
            virtual_sites=virtual_sites,
        )
        if neighbor_manager is None
        else None
    )
    forces_evaluator = (
        _make_forces_evaluator(
            unnamed_terms,
            cell=cell,
            pairs=pairs,
            compile_evaluator=config.compile_force_evaluator,
            virtual_sites=virtual_sites,
        )
        if neighbor_manager is None
        else None
    )
    force_start = perf_counter()
    diagnostic_profile_started = None if route_profiler is None else route_profiler.start()
    if not record_initial_frame:
        potential_energy = None
        if initial_forces is not None:
            forces = as_mx_array(initial_forces)
        elif initial_diagnostics is not None:
            forces = initial_diagnostics.forces
        elif force_binding is not None:
            forces = force_binding.forces(positions, evaluation_positions=eval_positions)
        elif forces_evaluator is not None:
            forces = forces_evaluator(positions)
        else:
            forces = _forces_from_terms(
                positions,
                force_terms=unnamed_terms,
                cell=cell,
                pairs=pairs,
                virtual_sites=virtual_sites,
            )
        energy_by_term = {}
        diagnostic_virial = None
    elif initial_diagnostics is None:
        potential_energy, forces, energy_by_term, diagnostic_virial = energy_forces_by_term(
            positions
        )
        if resumed_boundary and initial_forces is not None:
            # Diagnostics may sum the force components in a different order
            # from the force committed by the preceding barostat move.
            forces = initial_forces
    else:
        potential_energy = initial_diagnostics.potential_energy
        forces = initial_diagnostics.forces
        energy_by_term = dict(initial_diagnostics.energy_by_term)
        diagnostic_virial = initial_diagnostics.virial_tensor
    if diagnostic_profile_started is not None:
        route_profiler.finish(
            "diagnostics_reporting",
            diagnostic_profile_started,
            potential_energy,
            forces,
            energy_by_term,
            diagnostic_virial,
        )
    force_evaluation_wall_seconds += perf_counter() - force_start
    state = SimulationState(
        positions=positions,
        velocities=velocities,
        masses=masses,
        forces=forces,
        step=config.initial_step,
        time=config.initial_time,
    )

    sampled_positions: list[mx.array] = []
    sampled_velocities: list[mx.array] = []
    sampled_steps: list[int] = []
    sampled_times: list[float] = []
    diagnostic_steps: list[int] = []
    diagnostic_times: list[float] = []
    potential_energies: list[mx.array] = []
    initial_term_names = (
        (
            tuple(energy_by_term.keys())
            if record_initial_frame
            else tuple(boundary_energy_term_names or ())
        )
        if retain_diag
        else ()
    )
    potential_energy_by_term: dict[str, list[mx.array]] = {
        name: [] for name in initial_term_names
    }
    kinetic_energies: list[mx.array] = []
    temperatures: list[mx.array] = []
    virials: list[mx.array] = []
    pressure_tensors: list[mx.array] = []
    pressures: list[mx.array] = []
    pair_counts: list[int] = []
    rebuild_counts: list[int] = []
    constraint_errors: list[mx.array] = []
    pending_diagnostic_eval: list[mx.array] = []

    rng_step_offset = None
    key = None
    velocity_decay = None
    noise_scale = None
    thermal_scale = None
    metal_langevin_drift = None
    nh_chain_position = None
    nh_chain_velocity = None
    nh_thermal_mass = None
    nh_target_kinetic = None
    if isinstance(thermostat, LangevinThermostat):
        rng_step_offset = (
            config.initial_step
            if thermostat.rng_step_offset is None
            else thermostat.rng_step_offset
        )
        if segment_carry is not None and segment_carry.prng_key is not None:
            key = segment_carry.prng_key
        else:
            key = _local_prng_key(thermostat.seed)
            key = _advance_prng_key(key, rng_step_offset)
        velocity_decay = exp(-thermostat.friction * config.dt)
        noise_scale = sqrt(
            (1.0 - velocity_decay * velocity_decay)
            * thermostat.temperature
            * config.boltzmann_constant
            / config.kinetic_energy_scale
        )
        thermal_scale = noise_scale / mx.sqrt(masses)[:, None]
        if (
            mx.metal.is_available()
            and "gpu" in str(mx.default_device()).lower()
            and state.positions.dtype == mx.float32
            and (cell is None or cell.is_orthorhombic)
        ):
            metal_langevin_drift = (
                config.force_to_acceleration_scale / masses,
                (
                    mx.ones((3,), dtype=mx.float32)
                    if cell is None
                    else (cell._lengths if cell._lengths is not None else mx.diag(cell.matrix))
                ),
                mx.array(
                    [
                        0.5 * config.dt,
                        velocity_decay,
                        float(cell is not None and config.wrap_positions),
                    ],
                    dtype=mx.float32,
                ),
                mx.array([state.positions.shape[0]], dtype=mx.int32),
            )
        thermostat_metadata = _thermostat_metadata(
            thermostat,
            dof=temperature_dof,
            boltzmann_constant=config.boltzmann_constant,
            rng_step_offset=rng_step_offset,
        )
    else:
        nh_chain_position = mx.array(float(thermostat.chain_position))
        nh_chain_velocity = mx.array(float(thermostat.chain_velocity))
        nh_thermal_mass = mx.array(
            _nose_hoover_thermal_mass(
                thermostat,
                dof=temperature_dof,
                boltzmann_constant=config.boltzmann_constant,
            )
        )
        nh_target_kinetic = mx.array(
            float(temperature_dof) * config.boltzmann_constant * thermostat.temperature
        )
        thermostat_metadata = _thermostat_metadata(
            thermostat,
            dof=temperature_dof,
            boltzmann_constant=config.boltzmann_constant,
            chain_position=float(np.asarray(nh_chain_position)),
            chain_velocity=float(np.asarray(nh_chain_velocity)),
        )

    if record_initial_frame:
        if config.retain_sampled_frames or reporters_tuple:
            _materialize_sampled_state(
                state,
                runtime_sync=runtime_sync,
                reason="explicit_user_output",
            )
        if config.retain_sampled_frames:
            sampled_positions.append(state.positions)
            sampled_velocities.append(state.velocities)
            sampled_steps.append(config.initial_step)
            sampled_times.append(config.initial_time)
        _record_diagnostic_value(diagnostic_steps, config.initial_step, retain=retain_diag)
        _record_diagnostic_value(diagnostic_times, config.initial_time, retain=retain_diag)
        _record_diagnostic_value(potential_energies, potential_energy, retain=retain_diag)
        if retain_diag:
            for name, energy in energy_by_term.items():
                _record_diagnostic_value(
                    potential_energy_by_term.setdefault(name, []),
                    energy,
                    retain=True,
                )
        _record_diagnostic_value(
            kinetic_energies,
            kinetic_energy(
                state.velocities,
                masses,
                kinetic_energy_scale=config.kinetic_energy_scale,
            ),
            retain=retain_diag,
        )
        _record_diagnostic_value(
            temperatures,
            instantaneous_temperature(
                state.velocities,
                masses,
                dof=temperature_dof,
                remove_com=remove_com,
                kinetic_energy_scale=config.kinetic_energy_scale,
                boltzmann_constant=config.boltzmann_constant,
            ),
            retain=retain_diag,
        )
        if initial_diagnostics is not None:
            virial = initial_diagnostics.virial_tensor
            pressure_tensor_value = initial_diagnostics.pressure_tensor
            pressure_value = initial_diagnostics.pressure
        elif config.pressure_diagnostics:
            virial, pressure_tensor_value, pressure_value = _pressure_diagnostics_from_virial(
                diagnostic_virial,
                state.positions,
                state.velocities,
                masses,
                cell=cell,
                kinetic_energy_scale=config.kinetic_energy_scale,
                enabled=True,
                molecule_ids=kinetic_molecule_ids,
                molecule_reduction=kinetic_molecule_reduction,
            )
        else:
            virial, pressure_tensor_value, pressure_value = None, None, None
        if virial_measured and virial is not None:
            _record_diagnostic_value(virials, virial, retain=retain_diag)
        if pressure_measured and pressure_tensor_value is not None:
            _record_diagnostic_value(pressure_tensors, pressure_tensor_value, retain=retain_diag)
        if pressure_measured and pressure_value is not None:
            _record_diagnostic_value(pressures, pressure_value, retain=retain_diag)
        _record_diagnostic_value(pair_counts, pair_count, retain=retain_diag)
        _record_diagnostic_value(rebuild_counts, rebuild_count, retain=retain_diag)
        _record_diagnostic_value(constraint_errors, constraint_error, retain=retain_diag)
        event_energy_by_term = energy_by_term if emit_term_energy else {}
        _append_pending_diagnostics(
            pending_diagnostic_eval,
            potential_energy=potential_energy,
            kinetic_energy_value=kinetic_energies[-1],
            temperature_value=temperatures[-1],
            virial_value=virial,
            pressure_tensor_value=pressure_tensor_value,
            pressure_value=pressure_value,
            constraint_error=constraint_error,
            energy_by_term=event_energy_by_term,
        )
        _notify_reporters(
            reporters_tuple,
            ReporterEvent(
                ensemble="nvt",
                event_type="sample",
                step=config.initial_step,
                time=config.initial_time,
                state=state,
                thermostat=thermostat_metadata,
                cell=cell,
            ),
            runtime_sync=runtime_sync,
        )
        _notify_reporters(
            reporters_tuple,
            ReporterEvent(
                ensemble="nvt",
                event_type="diagnostic",
                step=config.initial_step,
                time=config.initial_time,
                state=state,
                potential_energy=potential_energy,
                kinetic_energy=kinetic_energies[-1],
                total_energy=potential_energy + kinetic_energies[-1],
                temperature=temperatures[-1],
                energy_by_term=event_energy_by_term,
                virial_tensor=virial,
                pressure_tensor=pressure_tensor_value,
                pressure=pressure_value,
                pair_count=pair_count,
                rebuild_count=rebuild_count,
                constraint_max_error=constraint_error,
                thermostat=thermostat_metadata,
                cell=cell,
            ),
            runtime_sync=runtime_sync,
        )

    if block_route is None:
        block_route = _select_langevin_block_route(
            config,
            force_terms=unnamed_terms,
            positions=state.positions,
            cell=cell,
            thermostat=thermostat,
            neighbor_manager=neighbor_manager,
            constraints=constraints,
        )
    _batched = block_route.block_size > 1
    async_force_submission = _async_force_submission_enabled(
        config,
        thermostat=thermostat,
        constraints=constraints,
        prepared_force_pipeline=prepared_force_pipeline,
        neighbor_list=neighbor_list,
    )
    block_executor: _LangevinBlockExecutor | None = None
    block_signature: tuple[Any, ...] | None = None
    if _batched:
        if (
            cell is None
            or neighbor_manager is None
            or neighbor_list is None
            or key is None
            or velocity_decay is None
            or noise_scale is None
        ):
            msg = "compiled Langevin blocks require initialized periodic runtime state"
            raise RuntimeError(msg)
        cell_signature = (
            bool(cell.is_orthorhombic),
            np.asarray(cell.matrix, dtype=np.float32).tobytes(),
        )
        block_signature = (
            cell_signature,
            bool(config.wrap_positions),
            float(config.dt),
            float(config.force_to_acceleration_scale),
            float(velocity_decay),
            float(noise_scale),
            id(neighbor_manager),
            id(prepared_force_pipeline),
            tuple(id(term) for term in unnamed_terms),
            tuple(masses.shape),
            str(masses.dtype),
        )
        if (
            segment_carry is not None
            and segment_carry.langevin_block_executor is not None
            and segment_carry.langevin_block_signature == block_signature
        ):
            block_executor = segment_carry.langevin_block_executor
        else:
            block_force_evaluator = partial(
                _forces_from_terms,
                force_terms=unnamed_terms,
                cell=cell,
                virtual_sites=None,
            )
            block_executor = _LangevinBlockExecutor(
                cell=cell,
                wrap_positions=config.wrap_positions,
                dt=config.dt,
                force_to_acceleration_scale=config.force_to_acceleration_scale,
                masses=masses,
                velocity_decay=velocity_decay,
                noise_scale=noise_scale,
                neighbor_manager=neighbor_manager,
                force_evaluator=block_force_evaluator,
                prepared_force_pipeline=prepared_force_pipeline,
            )

        def _run_langevin_batched(
            state,
            key,
            thermostat_metadata,
            neighbor_list,
            pairs,
            pair_count,
            rebuild_count,
            fe_wall,
        ):
            block_state = _LangevinBlockState(
                positions=state.positions,
                velocities=state.velocities,
                forces=state.forces,
                key=key,
                pairs=pairs,
                pair_count=pair_count,
                rebuild_count=rebuild_count,
                neighbor_list=neighbor_list,
            )
            local_step = 0
            while local_step < config.steps:
                next_recording_step = _next_recording_local_step(config, local_step)
                n = min(block_route.block_size, next_recording_step - local_step)
                block_state = block_executor.advance(block_state, n)
                local_step += n
                current_step = config.initial_step + local_step
                current_time = config.initial_time + local_step * config.dt
                pos = block_state.positions
                vel = block_state.velocities
                forces = block_state.forces
                pairs = block_state.pairs
                pair_count = block_state.pair_count
                rebuild_count = block_state.rebuild_count
                neighbor_list = block_state.neighbor_list

                state = SimulationState(
                    positions=pos,
                    velocities=vel,
                    masses=masses,
                    forces=forces,
                    step=current_step,
                    time=current_time,
                )
                thermostat_metadata = _thermostat_metadata(
                    thermostat,
                    dof=temperature_dof,
                    boltzmann_constant=config.boltzmann_constant,
                    rng_step_offset=rng_step_offset + local_step,
                )

                is_final_local = local_step == config.steps
                is_recorded_final = record_final_frame_always and is_final_local
                diagnostic_step = _is_diagnostic_step(
                    current_step,
                    config,
                    final=is_recorded_final,
                )
                sample_step = current_step % config.sample_interval == 0 or is_recorded_final
                deferred_final = diagnostic_step and defer_final_diagnostics and is_final_local
                needs_deferred_barostat_energy = (
                    effective_capture_boundary_energy and is_final_local
                )
                full_diagnostic_step = diagnostic_step and not deferred_final
                energy_by_term = None
                potential_energy = None
                diagnostic_virial = None
                if full_diagnostic_step or needs_deferred_barostat_energy:
                    force_start = perf_counter()
                    if needs_deferred_barostat_energy:
                        potential_energy = _energy_from_terms(
                            pos,
                            unnamed_terms,
                            cell=cell,
                            pairs=pairs,
                            virtual_sites=None,
                        )
                        if segment_carry is not None:
                            segment_carry.boundary_potential_energy = potential_energy
                    else:
                        cutoff_strain_pairs = (
                            _diagnostic_cutoff_strain_pairs(
                                neighbor_manager,
                                neighbor_list,
                                cell,
                            )
                            if config.pressure_diagnostics
                            else None
                        )
                        (
                            potential_energy,
                            _,
                            energy_by_term,
                            diagnostic_virial,
                        ) = _diagnostic_from_terms(
                            pos,
                            terms,
                            cell=cell,
                            pairs=pairs,
                            virtual_sites=None,
                            virial_mode=(
                                config.pressure_virial_mode if config.pressure_diagnostics else None
                            ),
                            masses=masses,
                            molecule_ids=molecule_ids,
                            cutoff_strain_pairs=cutoff_strain_pairs,
                            include_components=emit_term_energy,
                        )
                    fe_wall += perf_counter() - force_start
                deferred_zero = None
                if deferred_final:
                    deferred_zero = _zero_scalar(pos.dtype)
                    if potential_energy is None:
                        potential_energy = deferred_zero
                    energy_by_term = (
                        {name: deferred_zero for name in potential_energy_by_term}
                        if retain_diag
                        else {}
                    )

                sampled_state_evaluated = False
                if sample_step:
                    if config.retain_sampled_frames or reporters_tuple or is_final_local:
                        _materialize_sampled_state(
                            state,
                            runtime_sync=runtime_sync,
                            reason="final_state" if is_final_local else "explicit_user_output",
                        )
                        sampled_state_evaluated = True
                    if config.retain_sampled_frames:
                        sampled_positions.append(state.positions)
                        sampled_velocities.append(state.velocities)
                        sampled_steps.append(current_step)
                        sampled_times.append(state.time)
                    _notify_reporters(
                        reporters_tuple,
                        ReporterEvent(
                            ensemble="nvt",
                            event_type="sample",
                            step=current_step,
                            time=state.time,
                            state=state,
                            thermostat=thermostat_metadata,
                            cell=cell,
                        ),
                        runtime_sync=runtime_sync,
                    )
                if diagnostic_step:
                    _record_diagnostic_value(diagnostic_steps, current_step, retain=retain_diag)
                    _record_diagnostic_value(diagnostic_times, state.time, retain=retain_diag)
                    _record_diagnostic_value(
                        potential_energies,
                        potential_energy,
                        retain=retain_diag,
                    )
                    if retain_diag and energy_by_term is not None:
                        for name, energy in energy_by_term.items():
                            _record_diagnostic_value(
                                potential_energy_by_term.setdefault(name, []),
                                energy,
                                retain=True,
                            )
                    _record_diagnostic_value(
                        kinetic_energies,
                        kinetic_energy(
                            state.velocities,
                            masses,
                            kinetic_energy_scale=config.kinetic_energy_scale,
                        ),
                        retain=retain_diag,
                    )
                    _record_diagnostic_value(
                        temperatures,
                        instantaneous_temperature(
                            state.velocities,
                            masses,
                            dof=temperature_dof,
                            remove_com=remove_com,
                            kinetic_energy_scale=config.kinetic_energy_scale,
                            boltzmann_constant=config.boltzmann_constant,
                        ),
                        retain=retain_diag,
                    )
                    if deferred_final:
                        virial = (
                            _zero_tensor33(pos.dtype, zero_scalar=deferred_zero)
                            if virial_measured
                            else None
                        )
                        pressure_tensor_value = (
                            _zero_tensor33(pos.dtype, zero_scalar=deferred_zero)
                            if pressure_measured
                            else None
                        )
                        pressure_value = (
                            (
                                _zero_scalar(pos.dtype)
                                if deferred_zero is None
                                else deferred_zero
                            )
                            if pressure_measured
                            else None
                        )
                    elif config.pressure_diagnostics:
                        virial, pressure_tensor_value, pressure_value = (
                            _pressure_diagnostics_from_virial(
                                diagnostic_virial,
                                state.positions,
                                state.velocities,
                                masses,
                                cell=cell,
                                kinetic_energy_scale=config.kinetic_energy_scale,
                                enabled=True,
                                molecule_ids=kinetic_molecule_ids,
                                molecule_reduction=kinetic_molecule_reduction,
                            )
                        )
                    else:
                        virial, pressure_tensor_value, pressure_value = None, None, None
                    if virial_measured and virial is not None:
                        _record_diagnostic_value(virials, virial, retain=retain_diag)
                    if pressure_measured and pressure_tensor_value is not None:
                        _record_diagnostic_value(
                            pressure_tensors,
                            pressure_tensor_value,
                            retain=retain_diag,
                        )
                    if pressure_measured and pressure_value is not None:
                        _record_diagnostic_value(pressures, pressure_value, retain=retain_diag)
                    _record_diagnostic_value(pair_counts, pair_count, retain=retain_diag)
                    _record_diagnostic_value(rebuild_counts, rebuild_count, retain=retain_diag)
                    _record_diagnostic_value(
                        constraint_errors,
                        constraint_error,
                        retain=retain_diag,
                    )
                    event_energy_by_term = (
                        {} if (not emit_term_energy or energy_by_term is None) else energy_by_term
                    )
                    if not (
                        (
                            current_step % config.evaluation_interval == 0
                            or local_step == config.steps
                        )
                        and energy_by_term is not None
                    ):
                        _append_pending_diagnostics(
                            pending_diagnostic_eval,
                            potential_energy=potential_energy,
                            kinetic_energy_value=kinetic_energies[-1],
                            temperature_value=temperatures[-1],
                            virial_value=virial,
                            pressure_tensor_value=pressure_tensor_value,
                            pressure_value=pressure_value,
                            constraint_error=constraint_error,
                            energy_by_term=event_energy_by_term,
                        )
                    _notify_reporters(
                        reporters_tuple,
                        ReporterEvent(
                            ensemble="nvt",
                            event_type="diagnostic",
                            step=current_step,
                            time=state.time,
                            state=state,
                            potential_energy=potential_energy,
                            kinetic_energy=kinetic_energies[-1],
                            total_energy=potential_energy + kinetic_energies[-1],
                            temperature=temperatures[-1],
                            energy_by_term=event_energy_by_term,
                            virial_tensor=virial,
                            pressure_tensor=pressure_tensor_value,
                            pressure=pressure_value,
                            pair_count=pair_count,
                            rebuild_count=rebuild_count,
                            constraint_max_error=constraint_error,
                            thermostat=thermostat_metadata,
                            cell=cell,
                        ),
                        runtime_sync=runtime_sync,
                    )
                if (
                    (current_step % config.evaluation_interval == 0 or local_step == config.steps)
                    and diagnostic_step
                    and energy_by_term is not None
                ):
                    _eval_step_state(
                        state,
                        potential_energy,
                        kinetic_energies[-1],
                        temperatures[-1],
                        virial,
                        pressure_tensor_value,
                        pressure_value,
                        constraint_error,
                        event_energy_by_term,
                        evaluate_sampled_state=not sampled_state_evaluated,
                        runtime_sync=runtime_sync,
                        sync_reason="diagnostic",
                        extra_values=tuple(pending_diagnostic_eval),
                    )
                    pending_diagnostic_eval.clear()
                # Bound the lazy graph and catch divergence: one sync per block
                # (every block_size steps) instead of per step. The manager
                # update above already materialized positions. This covers the
                # velocity/force/PRNG state carried into the next block and any
                # queued diagnostic scalars from intermediate blocks.
                finite_values = ()
                if segment_carry is not None and is_final_local:
                    segment_carry.boundary_finite = _finite_boundary(state)
                    finite_values = (segment_carry.boundary_finite,)
                runtime_sync.record_sync(
                    "failure_check",
                    vel,
                    forces,
                    block_state.key,
                    *finite_values,
                    *pending_diagnostic_eval,
                )
                pending_diagnostic_eval.clear()
                if pressure_check is not None and not is_final_local:
                    pressure_check.before_continuation(current_step)
            return (
                state,
                block_state.key,
                thermostat_metadata,
                pairs,
                pair_count,
                rebuild_count,
                fe_wall,
            )

        if pairs is None:
            pairs = neighbor_list.force_candidates(prefer_tiles=False)
        (
            state,
            key,
            thermostat_metadata,
            pairs,
            pair_count,
            rebuild_count,
            force_evaluation_wall_seconds,
        ) = _run_langevin_batched(
            state,
            key,
            thermostat_metadata,
            neighbor_list,
            pairs,
            pair_count,
            rebuild_count,
            force_evaluation_wall_seconds,
        )

    step_range = range(0) if _batched else range(1, config.steps + 1)
    half_dt_acc_scale = (0.5 * config.dt * config.force_to_acceleration_scale) / masses_col
    pre_force_velocity_projector = (
        None
        if constraints is None
        else getattr(
            constraints,
            "_apply_pre_force_velocities",
            constraints.apply_velocities,
        )
    )
    center_of_mass_total_mass = (
        mx.sum(masses) if remove_com else None
    )
    for local_step in step_range:
        integration_started = None if route_profiler is None else route_profiler.start()
        current_step = config.initial_step + local_step
        current_time = config.initial_time + local_step * config.dt
        is_final_local = local_step == config.steps
        is_recorded_final = record_final_frame_always and is_final_local
        diagnostic_step = _is_diagnostic_step(
            current_step,
            config,
            final=is_recorded_final,
        )
        sample_step = current_step % config.sample_interval == 0 or is_recorded_final
        validate_constraint_step = diagnostic_step or sample_step or is_final_local
        if isinstance(thermostat, LangevinThermostat):
            keys = mx.random.split(key, 2)
            key = keys[0]
            noise = mx.random.normal(state.velocities.shape, key=keys[1])
            if metal_langevin_drift is None:
                velocities_half = state.velocities + half_dt_acc_scale * state.forces
                next_positions = state.positions + 0.5 * config.dt * velocities_half
                if cell is not None and config.wrap_positions:
                    next_positions = cell.wrap(next_positions)
                middle_velocities = velocity_decay * velocities_half + thermal_scale * noise
                next_positions = next_positions + 0.5 * config.dt * middle_velocities
            else:
                force_scale_over_mass, metal_box, metal_params, metal_counts = metal_langevin_drift
                next_positions, middle_velocities = _fused_langevin_baoab_drift(
                    state.positions,
                    state.velocities,
                    state.forces,
                    force_scale_over_mass,
                    thermal_scale[:, 0],
                    noise,
                    metal_box,
                    metal_params,
                    metal_counts,
                )
        else:
            thermal = state.velocities
            if remove_com:
                thermal = _remove_center_of_mass_velocity(
                    thermal, masses, total_mass=center_of_mass_total_mass
                )
            current_kinetic = kinetic_energy(
                thermal,
                masses,
                kinetic_energy_scale=config.kinetic_energy_scale,
            )
            nh_chain_velocity = nh_chain_velocity + 0.5 * config.dt * (
                (2.0 * current_kinetic - nh_target_kinetic) / nh_thermal_mass
            )
            thermostat_scale = mx.exp(-0.5 * config.dt * nh_chain_velocity)
            scaled_velocities = (
                state.velocities + (thermostat_scale - 1.0) * thermal
                if remove_com else state.velocities * thermostat_scale
            )
            velocities_half = scaled_velocities + half_dt_acc_scale * state.forces
            next_positions = state.positions + config.dt * velocities_half
        if cell is not None and config.wrap_positions and metal_langevin_drift is None:
            next_positions = cell.wrap(next_positions)
        constraint_error = zero_constraint_error
        velocity_before_final_kick = (
            middle_velocities if isinstance(thermostat, LangevinThermostat) else velocities_half
        )
        if integration_started is not None:
            route_profiler.finish(
                "integration_thermostat",
                integration_started,
                next_positions,
                velocity_before_final_kick,
                key,
            )
        if constraints is not None:
            next_positions, constraint_displacement, constraint_error = (
                _constrained_position_step(
                    constraints,
                    state.positions,
                    next_positions,
                    masses,
                    cell,
                    validate=validate_constraint_step,
                    profiler=route_profiler,
                )
            )
            velocity_before_final_kick = (
                velocity_before_final_kick + constraint_displacement / config.dt
            )
            if route_profiler is None:
                velocity_before_final_kick = pre_force_velocity_projector(
                    next_positions,
                    velocity_before_final_kick,
                    masses,
                    cell,
                )
            else:
                velocity_before_final_kick = _profile_constraint_pre_force_velocities(
                    constraints,
                    next_positions,
                    velocity_before_final_kick,
                    masses,
                    cell,
                    route_profiler,
                )

        eval_positions = _neighbor_evaluation_positions(next_positions, virtual_sites, cell=cell)
        deferred_final = diagnostic_step and defer_final_diagnostics and is_final_local
        needs_deferred_barostat_energy = effective_capture_boundary_energy and is_final_local
        full_diagnostic_step = diagnostic_step and not deferred_final
        speculative_submission = None
        # Queue the displacement probe before current-generation force work.
        # Split pipelines queue independent and dependent forces separately so
        # inner-to-outer promotion or rebuild reuses the independent half.
        if (
            async_force_submission
            and not full_diagnostic_step
            and not needs_deferred_barostat_energy
            and neighbor_manager is not None
            and force_binding is not None
        ):
            speculative_submission, speculative_elapsed = _submit_speculative_step(
                neighbor_manager,
                force_binding,
                next_positions,
                eval_positions,
            )
            force_evaluation_wall_seconds += speculative_elapsed
        neighbor_started = None if route_profiler is None else route_profiler.start()
        if neighbor_manager is None:
            neighbor_list = None
        elif speculative_submission is None:
            neighbor_list = neighbor_manager.update(eval_positions)
        else:
            neighbor_list = neighbor_manager._finish_speculative_update(
                speculative_submission.probe
            )
        if neighbor_started is not None:
            route_profiler.finish(
                "neighbor_update_rebuild",
                neighbor_started,
                eval_positions,
                _neighbor_profile_values(neighbor_list),
            )
        if prepared_force_pipeline is not None and neighbor_list is not bound_neighbor_list:
            binding_started = None if route_profiler is None else route_profiler.start()
            force_binding = prepared_force_pipeline.bind(neighbor_list)
            bound_neighbor_list = neighbor_list
            if binding_started is not None:
                route_profiler.finish(
                    "neighbor_force_binding",
                    binding_started,
                )
        if neighbor_list is None:
            pairs = None
        elif full_diagnostic_step:
            pairs = _select_diagnostic_pairs(
                neighbor_list,
                unnamed_terms,
                cell=cell,
                pressure_diagnostics=config.pressure_diagnostics,
                force_binding=force_binding,
            )
        elif needs_deferred_barostat_energy:
            pairs = None if force_binding is None else force_binding.interactions
        elif force_binding is None:
            pairs = neighbor_list.diagnostic_pairs
        else:
            pairs = force_binding.interactions
        pair_count = (
            _dense_pair_count(eval_positions) if neighbor_list is None else neighbor_list.pair_count
        )
        rebuild_count = 0 if neighbor_manager is None else neighbor_manager.rebuild_count

        force_start = perf_counter()
        force_profile_started = (
            None
            if route_profiler is None
            or (
                force_binding is not None
                and not full_diagnostic_step
                and not needs_deferred_barostat_energy
            )
            else route_profiler.start()
        )
        diagnostic_virial = None
        reused_speculative_forces = False
        split_forces_pair: tuple[mx.array, mx.array] | None = None
        next_forces: mx.array | None = None
        if neighbor_manager is None and full_diagnostic_step:
            (
                potential_energy,
                next_forces,
                energy_by_term,
                diagnostic_virial,
            ) = energy_forces_by_term(next_positions)
        elif neighbor_manager is None and needs_deferred_barostat_energy:
            potential_energy, next_forces = energy_forces(next_positions)
            if segment_carry is not None:
                segment_carry.boundary_potential_energy = potential_energy
            energy_by_term = None
        elif neighbor_manager is None:
            potential_energy = None
            next_forces = forces_evaluator(next_positions)
            energy_by_term = None
        elif full_diagnostic_step:
            cutoff_strain_pairs = (
                _diagnostic_cutoff_strain_pairs(
                    neighbor_manager,
                    neighbor_list,
                    cell,
                )
                if config.pressure_diagnostics
                else None
            )
            (
                potential_energy,
                next_forces,
                energy_by_term,
                diagnostic_virial,
            ) = _diagnostic_from_terms(
                next_positions,
                terms,
                cell=cell,
                pairs=pairs,
                virtual_sites=virtual_sites,
                virial_mode=(config.pressure_virial_mode if config.pressure_diagnostics else None),
                masses=masses,
                molecule_ids=molecule_ids,
                cutoff_strain_pairs=cutoff_strain_pairs,
                include_components=emit_term_energy,
            )
        elif needs_deferred_barostat_energy:
            potential_energy, next_forces = _evaluate_energy_forces_for_neighbor_list(
                next_positions,
                unnamed_terms,
                cell=cell,
                neighbor_list=neighbor_list,
                virtual_sites=virtual_sites,
                need_forces=True,
            )
            if segment_carry is not None:
                segment_carry.boundary_potential_energy = potential_energy
            energy_by_term = None
        else:
            potential_energy = None
            (
                resolved_forces,
                split_forces_pair,
                reused_speculative_forces,
            ) = _resolve_speculative_step_components(
                speculative_submission,
                force_binding,
                next_positions,
                eval_positions,
            )
            if resolved_forces is not None:
                next_forces = resolved_forces
            elif split_forces_pair is None:
                next_forces = (
                    _forces_from_terms(
                        next_positions,
                        unnamed_terms,
                        cell=cell,
                        pairs=pairs,
                        virtual_sites=virtual_sites,
                    )
                    if force_binding is None
                    else force_binding.forces(
                        next_positions,
                        evaluation_positions=eval_positions,
                    )
                )
            energy_by_term = None
        deferred_zero = None
        if deferred_final:
            deferred_zero = _zero_scalar(next_positions.dtype)
            if potential_energy is None:
                potential_energy = deferred_zero
            energy_by_term = (
                {name: deferred_zero for name in potential_energy_by_term} if retain_diag else {}
            )
        if force_profile_started is not None:
            force_profile_name = (
                "diagnostics_reporting"
                if full_diagnostic_step or needs_deferred_barostat_energy
                else "other_force_terms"
            )
            route_profiler.finish(
                force_profile_name,
                force_profile_started,
                potential_energy,
                next_forces,
                energy_by_term,
                diagnostic_virial,
            )
        force_evaluation_wall_seconds += perf_counter() - force_start
        final_integration_started = None if route_profiler is None else route_profiler.start()
        if split_forces_pair is not None:
            next_forces, next_velocities = _add_forces_and_velocity_kick(
                split_forces_pair[0],
                split_forces_pair[1],
                velocity_before_final_kick,
                half_dt_acc_scale,
            )
            if (
                async_force_submission
                and force_binding is not None
                and neighbor_list is not None
                and neighbor_list.supports_async_force_submission
                and not full_diagnostic_step
                and not needs_deferred_barostat_energy
                and not reused_speculative_forces
            ):
                mx.async_eval(next_forces, next_velocities)
        else:
            assert next_forces is not None
            if (
                async_force_submission
                and force_binding is not None
                and neighbor_list is not None
                and neighbor_list.supports_async_force_submission
                and not full_diagnostic_step
                and not needs_deferred_barostat_energy
                and not reused_speculative_forces
            ):
                mx.async_eval(next_forces)
            next_velocities = velocity_before_final_kick + half_dt_acc_scale * next_forces
        if final_integration_started is not None:
            route_profiler.finish(
                "integration_thermostat",
                final_integration_started,
                next_velocities,
            )
        if constraints is not None:
            if route_profiler is None:
                next_velocities = constraints.apply_velocities(
                    next_positions,
                    next_velocities,
                    masses,
                    cell,
                )
            else:
                next_velocities = _profile_constraint_velocities(
                    constraints,
                    next_positions,
                    next_velocities,
                    masses,
                    cell,
                    route_profiler,
                )
        post_integration_started = None if route_profiler is None else route_profiler.start()
        if (
            remove_com and current_step % config.center_of_mass_motion_interval == 0
        ):
            next_velocities = _remove_center_of_mass_velocity(
                next_velocities,
                masses,
                total_mass=center_of_mass_total_mass,
            )
        if isinstance(thermostat, NoseHooverThermostat):
            thermostat_scale = mx.exp(-0.5 * config.dt * nh_chain_velocity)
            thermal = next_velocities
            if remove_com:
                thermal = _remove_center_of_mass_velocity(
                    thermal, masses, total_mass=center_of_mass_total_mass
                )
                next_velocities = next_velocities + (thermostat_scale - 1.0) * thermal
            else:
                next_velocities = next_velocities * thermostat_scale
            nh_chain_position = nh_chain_position + config.dt * nh_chain_velocity
            next_kinetic = kinetic_energy(
                thermal * thermostat_scale if remove_com else next_velocities,
                masses,
                kinetic_energy_scale=config.kinetic_energy_scale,
            )
            nh_chain_velocity = nh_chain_velocity + 0.5 * config.dt * (
                (2.0 * next_kinetic - nh_target_kinetic) / nh_thermal_mass
            )
        state = SimulationState(
            positions=next_positions,
            velocities=next_velocities,
            masses=masses,
            forces=next_forces,
            step=current_step,
            time=current_time,
        )
        needs_thermostat_metadata = local_step == config.steps or (
            bool(reporters_tuple) and (sample_step or diagnostic_step)
        )
        if needs_thermostat_metadata:
            if isinstance(thermostat, LangevinThermostat):
                thermostat_metadata = _thermostat_metadata(
                    thermostat,
                    dof=temperature_dof,
                    boltzmann_constant=config.boltzmann_constant,
                    rng_step_offset=rng_step_offset + local_step,
                )
            else:
                thermostat_metadata = _thermostat_metadata(
                    thermostat,
                    dof=temperature_dof,
                    boltzmann_constant=config.boltzmann_constant,
                    chain_position=float(np.asarray(nh_chain_position)),
                    chain_velocity=float(np.asarray(nh_chain_velocity)),
                )
        if post_integration_started is not None:
            route_profiler.finish(
                "integration_thermostat",
                post_integration_started,
                state.positions,
                state.velocities,
                state.forces,
                nh_chain_position,
                nh_chain_velocity,
            )

        monitor.observe(next_positions, constraint_error if validate_constraint_step else None)
        sampled_state_evaluated = False
        if sample_step:
            if config.retain_sampled_frames or reporters_tuple or is_final_local:
                _materialize_sampled_state(
                    state,
                    monitor=monitor,
                    runtime_sync=runtime_sync,
                    reason="final_state" if is_final_local else "explicit_user_output",
                )
                sampled_state_evaluated = True
            if config.retain_sampled_frames:
                sampled_positions.append(state.positions)
                sampled_velocities.append(state.velocities)
                sampled_steps.append(current_step)
                sampled_times.append(state.time)
            _notify_reporters(
                reporters_tuple,
                ReporterEvent(
                    ensemble="nvt",
                    event_type="sample",
                    step=current_step,
                    time=state.time,
                    state=state,
                    thermostat=thermostat_metadata,
                    cell=cell,
                ),
                runtime_sync=runtime_sync,
            )
        if diagnostic_step:
            _record_diagnostic_value(diagnostic_steps, current_step, retain=retain_diag)
            _record_diagnostic_value(diagnostic_times, state.time, retain=retain_diag)
            _record_diagnostic_value(potential_energies, potential_energy, retain=retain_diag)
            if retain_diag and energy_by_term is not None:
                for name, energy in energy_by_term.items():
                    _record_diagnostic_value(
                        potential_energy_by_term.setdefault(name, []),
                        energy,
                        retain=True,
                    )
            _record_diagnostic_value(
                kinetic_energies,
                kinetic_energy(
                    state.velocities,
                    masses,
                    kinetic_energy_scale=config.kinetic_energy_scale,
                ),
                retain=retain_diag,
            )
            _record_diagnostic_value(
                temperatures,
                instantaneous_temperature(
                    state.velocities,
                    masses,
                    dof=temperature_dof,
                    remove_com=remove_com,
                    kinetic_energy_scale=config.kinetic_energy_scale,
                    boltzmann_constant=config.boltzmann_constant,
                ),
                retain=retain_diag,
            )
            if deferred_final:
                virial = (
                    _zero_tensor33(next_positions.dtype, zero_scalar=deferred_zero)
                    if virial_measured
                    else None
                )
                pressure_tensor_value = (
                    _zero_tensor33(next_positions.dtype, zero_scalar=deferred_zero)
                    if pressure_measured
                    else None
                )
                pressure_value = (
                    (
                        _zero_scalar(next_positions.dtype)
                        if deferred_zero is None
                        else deferred_zero
                    )
                    if pressure_measured
                    else None
                )
            elif config.pressure_diagnostics:
                virial, pressure_tensor_value, pressure_value = _pressure_diagnostics_from_virial(
                    diagnostic_virial,
                    state.positions,
                    state.velocities,
                    masses,
                    cell=cell,
                    kinetic_energy_scale=config.kinetic_energy_scale,
                    enabled=True,
                    molecule_ids=kinetic_molecule_ids,
                    molecule_reduction=kinetic_molecule_reduction,
                )
            else:
                virial, pressure_tensor_value, pressure_value = None, None, None
            if virial_measured and virial is not None:
                _record_diagnostic_value(virials, virial, retain=retain_diag)
            if pressure_measured and pressure_tensor_value is not None:
                _record_diagnostic_value(
                    pressure_tensors,
                    pressure_tensor_value,
                    retain=retain_diag,
                )
            if pressure_measured and pressure_value is not None:
                _record_diagnostic_value(pressures, pressure_value, retain=retain_diag)
            _record_diagnostic_value(pair_counts, pair_count, retain=retain_diag)
            _record_diagnostic_value(rebuild_counts, rebuild_count, retain=retain_diag)
            _record_diagnostic_value(constraint_errors, constraint_error, retain=retain_diag)
            event_energy_by_term = (
                {} if (not emit_term_energy or energy_by_term is None) else energy_by_term
            )
            if not (
                (current_step % config.evaluation_interval == 0 or local_step == config.steps)
                and energy_by_term is not None
            ):
                _append_pending_diagnostics(
                    pending_diagnostic_eval,
                    potential_energy=potential_energy,
                    kinetic_energy_value=kinetic_energies[-1],
                    temperature_value=temperatures[-1],
                    virial_value=virial,
                    pressure_tensor_value=pressure_tensor_value,
                    pressure_value=pressure_value,
                    constraint_error=constraint_error,
                    energy_by_term=event_energy_by_term,
                )
            _notify_reporters(
                reporters_tuple,
                ReporterEvent(
                    ensemble="nvt",
                    event_type="diagnostic",
                    step=current_step,
                    time=state.time,
                    state=state,
                    potential_energy=potential_energy,
                    kinetic_energy=kinetic_energies[-1],
                    total_energy=potential_energy + kinetic_energies[-1],
                    temperature=temperatures[-1],
                    energy_by_term=event_energy_by_term,
                    virial_tensor=virial,
                    pressure_tensor=pressure_tensor_value,
                    pressure=pressure_value,
                    pair_count=pair_count,
                    rebuild_count=rebuild_count,
                    constraint_max_error=constraint_error,
                    thermostat=thermostat_metadata,
                    cell=cell,
                ),
                runtime_sync=runtime_sync,
            )
        if current_step % config.evaluation_interval == 0 or local_step == config.steps:
            if isinstance(thermostat, NoseHooverThermostat):
                thermostat_eval_values = (nh_chain_position, nh_chain_velocity)
            elif key is not None and (segment_carry is not None or local_step < config.steps):
                # Bound the lazy key chain only while another step or segment can use it.
                thermostat_eval_values = (key,)
            else:
                thermostat_eval_values = ()
            extra_eval_values = (
                *thermostat_eval_values, *pending_diagnostic_eval, *monitor.values()
            )
            if segment_carry is not None and local_step == config.steps:
                chain = () if nh_chain_position is None else (nh_chain_position, nh_chain_velocity)
                segment_carry.boundary_finite = _finite_boundary(state, *chain)
                extra_eval_values = (*extra_eval_values, segment_carry.boundary_finite)
            if diagnostic_step and energy_by_term is not None:
                _eval_step_state(
                    state,
                    potential_energy,
                    kinetic_energies[-1],
                    temperatures[-1],
                    virial,
                    pressure_tensor_value,
                    pressure_value,
                    constraint_error,
                    event_energy_by_term,
                    evaluate_sampled_state=not sampled_state_evaluated,
                    runtime_sync=runtime_sync,
                    sync_reason="diagnostic",
                    extra_values=extra_eval_values,
                )
            else:
                _eval_runtime_state(
                    state,
                    potential_energy,
                    constraint_error,
                    evaluate_sampled_state=not sampled_state_evaluated,
                    runtime_sync=runtime_sync,
                    sync_reason="failure_check",
                    extra_values=extra_eval_values,
                )
            monitor.check(current_step)
            pending_diagnostic_eval.clear()
            if pressure_check is not None and not is_final_local:
                pressure_check.before_continuation(current_step)

    if segment_carry is not None:
        # Nonempty runs already evaluate these at the final step or compiled block.
        if config.steps == 0:
            chain = () if nh_chain_position is None else (nh_chain_position, nh_chain_velocity)
            segment_carry.boundary_finite = _finite_boundary(state, *chain)
            mx.eval(segment_carry.boundary_finite, *(() if key is None else (key,)))
        segment_carry.prng_key = key
        segment_carry.rng_step_offset = (
            None if rng_step_offset is None else int(rng_step_offset) + int(config.steps)
        )
        segment_carry.boundary_constraint_error = constraint_error
        segment_carry.prepared_force_pipeline = prepared_force_pipeline
        if block_executor is not None:
            segment_carry.langevin_block_executor = block_executor
            segment_carry.langevin_block_signature = block_signature
        if diagnostic_steps:
            segment_carry.last_diagnostic_step = int(diagnostic_steps[-1])
    virial_series, tensor_series, pressure_series = _stack_pressure_diagnostics(
        virials,
        pressure_tensors,
        pressures,
        count=len(diagnostic_steps),
        dtype=positions.dtype,
        virial_measured=virial_measured,
        pressure_measured=pressure_measured,
    )
    potential_energy_series = _stack_or_empty(
        potential_energies,
        tail_shape=(),
        dtype=positions.dtype,
    )
    kinetic_energy_series = _stack_or_empty(
        kinetic_energies,
        tail_shape=(),
        dtype=positions.dtype,
    )
    runtime_sync_report = runtime_sync.to_report()
    route_profile = {} if route_profiler is None else route_profiler.report()
    return NVTResult(
        sampled_positions=_stack_or_empty(
            sampled_positions,
            tail_shape=(positions.shape[0], 3),
            dtype=positions.dtype,
        ),
        sampled_velocities=_stack_or_empty(
            sampled_velocities,
            tail_shape=(velocities.shape[0], 3),
            dtype=velocities.dtype,
        ),
        sampled_steps=_array_or_empty(sampled_steps, dtype=mx.int32),
        sampled_time=_array_or_empty(sampled_times, dtype=positions.dtype),
        diagnostic_steps=_array_or_empty(diagnostic_steps, dtype=mx.int32),
        diagnostic_time=_array_or_empty(diagnostic_times, dtype=positions.dtype),
        potential_energy=potential_energy_series,
        kinetic_energy=kinetic_energy_series,
        total_energy=potential_energy_series + kinetic_energy_series,
        potential_energy_by_term=(
            {
                name: _stack_or_empty(energies, tail_shape=(), dtype=positions.dtype)
                for name, energies in potential_energy_by_term.items()
            }
            if retain_diag
            else {}
        ),
        temperature=_stack_or_empty(temperatures, tail_shape=(), dtype=positions.dtype),
        virial_tensor=virial_series,
        pressure_tensor=tensor_series,
        pressure=pressure_series,
        pair_count=_array_or_empty(pair_counts, dtype=mx.int32),
        rebuild_count=_array_or_empty(rebuild_counts, dtype=mx.int32),
        constraint_max_error=_stack_or_empty(
            constraint_errors,
            tail_shape=(),
            dtype=positions.dtype,
        ),
        final_state=state,
        target_temperature=thermostat.temperature,
        thermostat_metadata=thermostat_metadata,
        nonbonded_report=_nonbonded_runtime_report(
            _neighbor_evaluation_positions(state.positions, virtual_sites, cell=cell),
            neighbor_manager=neighbor_manager,
            neighbor_list=None if neighbor_manager is None else neighbor_manager.neighbor_list,
            force_evaluation_wall_seconds=force_evaluation_wall_seconds,
            runtime_sync_report=runtime_sync_report,
            block_route=block_route,
        ),
        runtime_sync_report=runtime_sync_report,
        route_profile=route_profile,
        virial_measured=virial_measured,
        pressure_measured=pressure_measured,
    )


@_admission.workspace_scope()
def simulate_npt(
    positions,
    velocities,
    *,
    masses=None,
    cell: Cell | None = None,
    force_terms: ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...] | None = None,
    neighbor_manager: NeighborListManager | None = None,
    config: SimulationConfig | None = None,
    thermostat: Thermostat | None = None,
    barostat: Barostat | None = None,
    barostat_state: dict[str, Any] | None = None,
    _resume_forces: np.ndarray | None = None,
    constraints: DistanceConstraints | None = None,
    molecule_ids: object | None = None,
    reporters: RuntimeReporter | list[RuntimeReporter] | tuple[RuntimeReporter, ...] | None = None,
) -> NPTResult:
    """Run pressure-coupled NPT dynamics with Monte Carlo or C-rescale barostats.

    Args:
        positions: Initial coordinates, shape ``(n_particles, 3)``.
        velocities: Initial velocities, shape ``(n_particles, 3)``.
        masses: Per-particle masses, shape ``(n_particles,)``. Passing ``None``
            uses unit masses. Defaults to ``None``.
        cell: Periodic cell (required for NPT). Defaults to ``None``.
        force_terms: One or more force terms. Passing ``None`` uses a default
            `LennardJonesPotential`. Defaults to ``None``.
        neighbor_manager: Optional neighbor-list manager. It must share ``cell``
            and cover the interaction cutoff of every term, not counting its
            skin. Defaults to ``None``.
        config: Run configuration. Passing ``None`` uses defaults. Defaults to
            ``None``.
        thermostat: Thermostat for the NVT stage. Passing ``None`` uses a
            default `LangevinThermostat`. Defaults to ``None``.
        barostat: `MonteCarloBarostat` or `CRescaleBarostat`. Passing ``None``
            uses a `MonteCarloBarostat` matched to the thermostat temperature.
            Defaults to ``None``.
        barostat_state: Optional serialized persistent barostat state from a
            prior committed NPT boundary. Defaults to ``None``.
        _resume_forces: Integration forces from a prepared checkpoint whose
            boundary checksum and force identity the runner has validated.
            Defaults to ``None``, which evaluates forces at the initial frame.
        constraints: Optional distance constraints applied each step.
            Defaults to ``None``.
        molecule_ids: Contiguous per-particle molecule identifiers. Both atoms
            of every constrained pair must belong to the same molecule. With
            no constraints, omitting IDs treats each particle as a molecule.
            A molecule that the initial positions split across the cell is
            rejoined along its bonds and constraints before the first step.
        reporters: Optional runtime reporter(s). Defaults to ``None``.

    Returns:
        An `NPTResult` with the integrated trajectory, sampled cell history,
            and persistent barostat counters.

    Raises:
        ValueError: If ``cell`` is ``None``, a force term rejects NPT, or
            ``molecule_ids`` do not cover all constrained pairs. `CRescaleBarostat`
            also rejects active virtual sites and terms lacking analytic virial support.
    """

    return _simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=force_terms,
        neighbor_manager=neighbor_manager,
        config=config,
        thermostat=thermostat,
        barostat=barostat,
        barostat_state=barostat_state,
        _resume_forces=_resume_forces,
        constraints=constraints,
        molecule_ids=molecule_ids,
        reporters=reporters,
        _admit_public=True,
    )


@_bounded_metal_md_cache()
@_metal_kernels._npt_force_scatter()
def _simulate_npt(
    positions,
    velocities,
    *,
    masses=None,
    cell: Cell | None = None,
    force_terms: ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...] | None = None,
    neighbor_manager: NeighborListManager | None = None,
    config: SimulationConfig | None = None,
    thermostat: Thermostat | None = None,
    barostat: Barostat | None = None,
    barostat_state: dict[str, Any] | None = None,
    _resume_forces: np.ndarray | None = None,
    constraints: DistanceConstraints | None = None,
    molecule_ids: object | None = None,
    reporters: RuntimeReporter | list[RuntimeReporter] | tuple[RuntimeReporter, ...] | None = None,
    record_initial_frame: bool = True,
    record_final_frame_always: bool = True,
    resumed_boundary: bool = False,
    segment_carry: _NPTHotSegmentCarry | None = None,
    _admit_public: bool = False,
    pressure_check: _MDPressureCheck | None = None,
) -> NPTResult:
    """Run the NPT core with optional hot segment carry across misaligned splits."""

    if cell is None:
        msg = "NPT simulation requires a periodic cell"
        raise ValueError(msg)
    if config is None:
        config = SimulationConfig()
    if thermostat is None:
        thermostat = LangevinThermostat()
    if barostat is None:
        barostat = MonteCarloBarostat(temperature=thermostat.temperature)
    if not isinstance(barostat, (MonteCarloBarostat, CRescaleBarostat)):
        msg = "barostat must be a MonteCarloBarostat or CRescaleBarostat"
        raise TypeError(msg)
    if force_terms is None:
        force_terms = LennardJonesPotential()
    terms = tuple(force_terms) if isinstance(force_terms, (list, tuple)) else (force_terms,)
    for term in terms:
        if getattr(term, "supports_npt", None) is False:
            name = getattr(term, "name", type(term).__name__)
            raise ValueError(f"{name} does not support NPT")
    if isinstance(barostat, CRescaleBarostat):
        validate_analytic_virial_support(terms)
        if config.virtual_sites is not None and config.virtual_sites.n_virtual_sites > 0:
            msg = (
                "CRescaleBarostat does not support virtual sites without "
                "analytic virtual-site virial"
            )
            raise ValueError(msg)
    if config.pressure_diagnostics:
        _validate_pressure_virial_support(
            terms,
            virial_mode=config.pressure_virial_mode,
        )
    _validate_barostat_cell_support(cell, barostat)
    reporters_tuple = _normalize_reporters(reporters)
    if _admit_public:
        _admit_direct_md(
            positions, config, terms, reporters_tuple, neighbor_manager=neighbor_manager,
            cell=cell, barostat=barostat, barostat_state=barostat_state,
        )
        pressure_check = _MDPressureCheck("NPT")
    initial_positions = as_mx_array(positions)
    initial_positions_shape = initial_positions.shape
    if segment_carry is not None and segment_carry.barostat_topology is not None:
        barostat_topology = segment_carry.barostat_topology
    else:
        barostat_topology = _prepare_barostat_topology(
            molecule_ids,
            particle_count=initial_positions_shape[0],
            dtype=initial_positions.dtype,
            constraints=constraints,
        )
        initial_positions = _continuous_molecule_positions(
            initial_positions,
            cell=cell,
            force_terms=terms,
            constraints=constraints,
            topology=barostat_topology,
        )
    if config.pressure_diagnostics:
        _resolve_pressure_diagnostics(
            True, cell=cell, constraints=constraints, virtual_sites=config.virtual_sites,
            topology=barostat_topology,
        )
    molecule_labels = barostat_topology.molecule_labels
    molecule_count = barostat_topology.molecule_count
    end_step = config.initial_step + config.steps
    current_step = config.initial_step
    current_time = config.initial_time
    current_positions = initial_positions
    del initial_positions
    current_velocities = as_mx_array(velocities)
    current_masses = masses
    current_cell = cell
    current_terms = _cell_bound_force_terms(
        terms,
        current_cell,
        rebuild_plans=False,
    )
    _validate_dynamic_cell_cutoffs(
        current_terms,
        current_cell,
        neighbor_manager=neighbor_manager,
    )
    if isinstance(thermostat, LangevinThermostat):
        if segment_carry is not None and segment_carry.rng_step_offset is not None:
            base_rng_offset = int(segment_carry.rng_step_offset)
        elif thermostat.rng_step_offset is not None:
            base_rng_offset = int(thermostat.rng_step_offset)
        else:
            base_rng_offset = int(config.initial_step)
        if segment_carry is not None and segment_carry.prng_key is not None:
            live_prng_key: mx.array | None = segment_carry.prng_key
        else:
            live_prng_key = _advance_prng_key(
                _local_prng_key(thermostat.seed),
                base_rng_offset,
            )
    else:
        base_rng_offset = int(config.initial_step)
        live_prng_key = None
    active_thermostat: Thermostat = thermostat
    # A volume move rebinds terms to a new cell but does not change how they run.
    block_route = _select_langevin_block_route(
        config,
        force_terms=current_terms,
        positions=current_positions,
        cell=current_cell,
        thermostat=active_thermostat,
        neighbor_manager=neighbor_manager,
        constraints=constraints,
    )
    accumulator = _NPTSegmentAccumulator(
        cell_dtype=cell.matrix.dtype,
        retain_diagnostics=config.retain_diagnostics,
    )
    last_forwarded_step_by_type: dict[str, int] = {}
    prior_emitted_sample_count = (
        0 if segment_carry is None else int(segment_carry.emitted_sample_count)
    )
    call_emitted_sample_count = 0
    history_mode, history_cap = _resolve_barostat_proposal_history_policy(config)
    if segment_carry is not None and segment_carry.barostat_state_initialized:
        assert segment_carry.barostat_rng is not None
        barostat_rng = segment_carry.barostat_rng
        next_barostat_step = (
            ((current_step // barostat.interval) + 1) * barostat.interval
            if segment_carry.next_barostat_step is None
            else int(segment_carry.next_barostat_step)
        )
        attempts = int(segment_carry.attempts)
        accepted_count = int(segment_carry.accepted_count)
        proposal_volume_step = (
            0.0
            if segment_carry.proposal_volume_step is None
            else float(segment_carry.proposal_volume_step)
        )
        proposal_volume_steps = (
            {axis: proposal_volume_step for axis in "xyz"}
            if segment_carry.proposal_volume_steps is None
            else dict(segment_carry.proposal_volume_steps)
        )
        axis_attempts = (
            {axis: 0 for axis in "xyz"}
            if segment_carry.axis_attempts is None
            else dict(segment_carry.axis_attempts)
        )
        axis_accepted = (
            {axis: 0 for axis in "xyz"}
            if segment_carry.axis_accepted is None
            else dict(segment_carry.axis_accepted)
        )
        adaptation_attempts = (
            {axis: 0 for axis in "xyz"}
            if segment_carry.adaptation_attempts is None
            else dict(segment_carry.adaptation_attempts)
        )
        adaptation_accepted = (
            {axis: 0 for axis in "xyz"}
            if segment_carry.adaptation_accepted is None
            else dict(segment_carry.adaptation_accepted)
        )
        if segment_carry.proposal_history is None:
            proposal_history: deque[dict[str, Any]] = deque(maxlen=history_cap)
        elif segment_carry.proposal_history.maxlen == history_cap:
            proposal_history = segment_carry.proposal_history
        else:
            proposal_history = deque(segment_carry.proposal_history, maxlen=history_cap)
        initial_volume = (
            _cell_volume_float64(cell)
            if segment_carry.initial_volume is None
            else float(segment_carry.initial_volume)
        )
    else:
        barostat_rng = (
            segment_carry.barostat_rng
            if segment_carry is not None and segment_carry.barostat_rng is not None
            else np.random.default_rng(barostat.seed)
        )
        next_barostat_step = ((current_step // barostat.interval) + 1) * barostat.interval
        (
            attempts,
            accepted_count,
            proposal_volume_step,
            proposal_volume_steps,
            axis_attempts,
            axis_accepted,
            adaptation_attempts,
            adaptation_accepted,
            restored_proposal_history,
        ) = _restore_barostat_state(
            barostat,
            barostat_rng,
            barostat_state,
            current_volume=_cell_volume_float64(cell),
            molecule_count=molecule_count,
            center_of_mass_motion_interval=config.center_of_mass_motion_interval,
        )
        proposal_history = deque(
            restored_proposal_history,
            maxlen=history_cap,
        )
        del restored_proposal_history
        if barostat_state is not None and barostat_state.get(
            "final_pme_plan_fingerprints", []
        ) != list(_pme_plan_fingerprints(current_terms)):
            msg = "barostat checkpoint PME plan does not match the restored cell and force terms"
            raise ValueError(msg)
        initial_volume = _cell_volume_float64(cell)

    boundary_forces: mx.array | None = None
    if _resume_forces is not None:
        if barostat_state is None and segment_carry is None:
            raise ValueError("NPT checkpoint forces require restored barostat state")
        if _resume_forces.shape != initial_positions_shape or not np.all(
            np.isfinite(_resume_forces)
        ):
            raise ValueError("NPT checkpoint forces must be finite and match positions")
        boundary_forces = as_mx_array(_resume_forces)
    elif segment_carry is not None and segment_carry.boundary_forces is not None:
        boundary_forces = segment_carry.boundary_forces
    boundary_constraint_error: mx.array | None = (
        None if segment_carry is None else segment_carry.boundary_constraint_error
    )
    boundary_term_names: tuple[str, ...] | None = (
        None if segment_carry is None else segment_carry.boundary_term_names
    )
    live_prepared_pipeline: _PreparedForcePipeline | None = (
        None if segment_carry is None else segment_carry.prepared_force_pipeline
    )
    live_langevin_block_executor: _LangevinBlockExecutor | None = (
        None if segment_carry is None else segment_carry.langevin_block_executor
    )
    live_langevin_block_signature: tuple[Any, ...] | None = (
        None if segment_carry is None else segment_carry.langevin_block_signature
    )
    last_diag_step: int | None = (
        None if segment_carry is None else segment_carry.last_diagnostic_step
    )
    need_reporter_terms = _reporters_need_energy_by_term(reporters_tuple)
    emit_term_energy = bool(config.retain_diagnostics) or need_reporter_terms

    while accumulator.segment_count == 0 or current_step < end_step:
        is_first_segment = accumulator.segment_count == 0
        segment_end = min(end_step, next_barostat_step)
        segment_steps = segment_end - current_step
        is_final_segment = segment_end == end_step
        should_attempt = (
            segment_steps > 0 and segment_end == next_barostat_step and segment_end <= end_step
        )
        sub_record_initial_frame = record_initial_frame and is_first_segment
        sub_record_final_frame_always = record_final_frame_always and is_final_segment
        sub_resumed_boundary = is_first_segment and (
            resumed_boundary or barostat_state is not None
        )
        segment_config = replace(
            config,
            steps=segment_steps,
            initial_step=current_step,
            initial_time=current_time,
            wrap_positions=False,
        )
        if isinstance(thermostat, LangevinThermostat):
            active_thermostat = replace(
                thermostat,
                rng_step_offset=base_rng_offset + (current_step - config.initial_step),
            )
        buffered_events: list[ReporterEvent] | None = [] if reporters_tuple else None

        def _route_npt_event(
            event: ReporterEvent,
            *,
            _defer: bool = should_attempt,
            _end_step: int = segment_end,
            _pending: list[ReporterEvent] | None = buffered_events,
        ) -> None:
            nonlocal call_emitted_sample_count
            if _defer and event.step == _end_step:
                assert _pending is not None
                _pending.append(event)
                return
            if event.step <= last_forwarded_step_by_type.get(event.event_type, -1):
                return
            last_forwarded_step_by_type[event.event_type] = event.step
            if event.event_type == "sample":
                call_emitted_sample_count += 1
            forwarded = replace(event, ensemble="npt")
            for reporter in reporters_tuple:
                reporter(forwarded)

        _route_npt_event._needs_energy_by_term = need_reporter_terms  # type: ignore[attr-defined]
        nvt_segment_carry = _NVTSegmentCarry(
            prng_key=live_prng_key,
            prepared_force_pipeline=live_prepared_pipeline,
            langevin_block_executor=live_langevin_block_executor,
            langevin_block_signature=live_langevin_block_signature,
        )
        segment = _simulate_nvt(
            current_positions,
            current_velocities,
            masses=current_masses,
            cell=current_cell,
            force_terms=current_terms,
            neighbor_manager=neighbor_manager,
            config=segment_config,
            thermostat=active_thermostat,
            constraints=constraints,
            reporters=(None if buffered_events is None else _route_npt_event),
            initial_forces=boundary_forces,
            initial_constraint_error=boundary_constraint_error,
            resumed_boundary=sub_resumed_boundary,
            defer_final_diagnostics=should_attempt,
            capture_boundary_energy=(
                should_attempt and isinstance(barostat, MonteCarloBarostat)
            ),
            molecule_ids=molecule_labels,
            barostat_topology=barostat_topology,
            record_initial_frame=sub_record_initial_frame,
            record_final_frame_always=sub_record_final_frame_always,
            boundary_energy_term_names=boundary_term_names,
            segment_carry=nvt_segment_carry,
            block_route=block_route,
            pressure_check=pressure_check,
        )
        live_prng_key = nvt_segment_carry.prng_key
        live_prepared_pipeline = nvt_segment_carry.prepared_force_pipeline
        live_langevin_block_executor = nvt_segment_carry.langevin_block_executor
        live_langevin_block_signature = nvt_segment_carry.langevin_block_signature
        if nvt_segment_carry.last_diagnostic_step is not None:
            last_diag_step = int(nvt_segment_carry.last_diagnostic_step)
        if boundary_term_names is None and segment.potential_energy_by_term:
            boundary_term_names = tuple(segment.potential_energy_by_term.keys())
        segment_source_cell = current_cell
        proposal: BarostatProposal | None = None
        proposal_record: dict[str, Any] | None = None
        accepted = False
        old_volume = _cell_volume_float64(current_cell)
        boundary_has_sample = False
        boundary_energy_by_term: dict[str, mx.array] | None = None
        if should_attempt:
            attempts += 1
            extra_proposal_fields: dict[str, Any] = {}
            if isinstance(barostat, CRescaleBarostat):
                (
                    final_state,
                    final_cell,
                    current_terms,
                    accepted,
                    proposal,
                    extra_proposal_fields,
                ) = _apply_crescale_barostat_step(
                    segment.final_state,
                    current_terms,
                    current_cell,
                    barostat=barostat,
                    rng=barostat_rng,
                    dt_eff=float(barostat.interval) * float(config.dt),
                    kinetic_energy_scale=config.kinetic_energy_scale,
                    boltzmann_constant=config.boltzmann_constant,
                    constraints=constraints,
                    neighbor_manager=neighbor_manager,
                    virtual_sites=config.virtual_sites,
                    molecule_ids=molecule_labels,
                    barostat_topology=barostat_topology,
                    prepared_pipeline=live_prepared_pipeline,
                )
            else:
                (
                    final_state,
                    final_cell,
                    current_terms,
                    accepted,
                    proposal,
                ) = _attempt_barostat_move(
                    segment.final_state,
                    current_terms,
                    current_cell,
                    current_energy=nvt_segment_carry.boundary_potential_energy,
                    barostat=barostat,
                    rng=barostat_rng,
                    volume_step=proposal_volume_step,
                    axis_volume_steps=proposal_volume_steps,
                    constraints=constraints,
                    boltzmann_constant=config.boltzmann_constant,
                    neighbor_manager=neighbor_manager,
                    virtual_sites=config.virtual_sites,
                    molecule_ids=molecule_labels,
                    barostat_topology=barostat_topology,
                )
            if buffered_events is not None:
                buffered_has_boundary_sample = any(
                    event.event_type == "sample" and event.step == final_state.step
                    for event in buffered_events
                )
            else:
                buffered_has_boundary_sample = (
                    final_state.step % segment_config.sample_interval == 0
                    or sub_record_final_frame_always
                )
            boundary_has_sample = buffered_has_boundary_sample or (
                segment.sampled_steps.shape[0] > 0
                and int(np.asarray(segment.sampled_steps[-1])) == final_state.step
            )
            boundary_has_diagnostic = (
                segment.diagnostic_steps.shape[0] > 0
                and int(np.asarray(segment.diagnostic_steps[-1])) == final_state.step
            )
            if emit_term_energy and boundary_has_diagnostic:
                boundary_energy_by_term = {}
            segment = _npt_production_with_final_barostat_state(
                segment,
                final_state,
                current_terms,
                final_cell,
                constraints=constraints,
                config=segment_config,
                neighbor_manager=neighbor_manager,
                molecule_ids=molecule_labels,
                barostat_topology=barostat_topology,
                update_sampled_frame=boundary_has_sample,
                update_diagnostic_frame=boundary_has_diagnostic,
                boundary_energy_by_term_out=boundary_energy_by_term,
            )
            if boundary_term_names is None and segment.potential_energy_by_term:
                boundary_term_names = tuple(segment.potential_energy_by_term.keys())
            current_cell = final_cell
            accepted_count += int(accepted)
            axis_name = None if proposal.axis is None else "xyz"[proposal.axis]
            if isinstance(barostat, MonteCarloBarostat) and axis_name is not None:
                axis_attempts[axis_name] += 1
                axis_accepted[axis_name] += int(accepted)
                adaptation_attempts[axis_name] += 1
                adaptation_accepted[axis_name] += int(accepted)
                proposal_volume_steps[axis_name] = _adapt_anisotropic_volume_step(
                    volume_step=proposal_volume_steps[axis_name],
                    attempted=adaptation_attempts[axis_name],
                    accepted=adaptation_accepted[axis_name],
                    current_volume=old_volume,
                )
                if adaptation_attempts[axis_name] >= 10 and (
                    adaptation_accepted[axis_name] < 0.25 * adaptation_attempts[axis_name]
                    or adaptation_accepted[axis_name] > 0.75 * adaptation_attempts[axis_name]
                ):
                    adaptation_attempts[axis_name] = 0
                    adaptation_accepted[axis_name] = 0
            proposal_record = {
                "attempt": attempts,
                "step": final_state.step,
                "axis": axis_name,
                "accepted": int(accepted),
                "kernel": proposal.kernel,
                "scale_factors": list(proposal.scale_factors),
                "log_reverse_over_forward": proposal.log_reverse_over_forward,
                "source_pme_plan_fingerprints": list(proposal.source_pme_plan_fingerprints),
                "candidate_pme_plan_fingerprints": list(proposal.candidate_pme_plan_fingerprints),
                "delta_energy": proposal.delta_energy,
                "log_acceptance": proposal.log_acceptance,
                "log_uniform_draw": proposal.log_uniform_draw,
                "volume_step": proposal.volume_step,
                "old_volume": old_volume,
                "new_volume": _cell_volume_float64(final_cell),
                **extra_proposal_fields,
            }
            proposal_history.append(proposal_record)
            boundary_constraint_error = (
                segment.constraint_max_error[-1]
                if boundary_has_diagnostic
                else (
                    _zero_constraint_error(final_state.positions)
                    if constraints is None
                    else constraints.max_error(final_state.positions, current_cell)
                )
            )
        else:
            final_state = segment.final_state
            boundary_constraint_error = nvt_segment_carry.boundary_constraint_error
        sampled_frame_count = int(segment.sampled_positions.shape[0])
        segment_cells: mx.array | None = None
        if sampled_frame_count > 0:
            segment_cells = mx.broadcast_to(
                segment_source_cell.matrix,
                (sampled_frame_count, 3, 3),
            )
            if should_attempt and boundary_has_sample:
                segment_cells = _replace_last_frame(
                    segment_cells,
                    current_cell.matrix,
                )
        extra_materialize: tuple[mx.array, ...] = (
            tuple(boundary_energy_by_term.values())
            if (boundary_energy_by_term and not segment.potential_energy_by_term)
            else ()
        )
        if segment_carry is not None and final_state.step >= end_step:
            segment_carry.boundary_finite = nvt_segment_carry.boundary_finite
            if should_attempt:
                # An accepted volume move replaces the state and cell after the last step.
                segment_carry.boundary_finite = segment_carry.boundary_finite & _finite_boundary(
                    final_state, current_cell.matrix
                )
            extra_materialize = (*extra_materialize, segment_carry.boundary_finite)
        _materialize_npt_segment(
            segment,
            segment_cells,
            prng_key=live_prng_key,
            extra_values=extra_materialize,
        )
        accumulator.add_segment(segment, segment_cells=segment_cells)
        boundary_forces = final_state.forces

        if buffered_events is not None:
            call_emitted_sample_count += _forward_npt_segment_events(
                buffered_events,
                reporters_tuple,
                segment=segment,
                final_cell=current_cell,
                last_forwarded_step_by_type=last_forwarded_step_by_type,
                boundary_energy_by_term=boundary_energy_by_term,
                emit_term_energy=emit_term_energy,
            )
        else:
            call_emitted_sample_count += _segment_sampled_frame_count(
                current_step,
                segment_end,
                sample_interval=segment_config.sample_interval,
                is_first_segment=sub_record_initial_frame,
                is_final_segment=sub_record_final_frame_always,
            )
        if should_attempt and proposal_record is not None:
            _notify_barostat_reporters(
                reporters_tuple,
                final_state=final_state,
                final_cell=current_cell,
                metadata={
                    **_barostat_metadata(barostat),
                    **proposal_record,
                },
            )
            next_barostat_step += barostat.interval

        current_positions = final_state.positions
        current_velocities = final_state.velocities
        current_masses = final_state.masses
        current_step = final_state.step
        current_time = final_state.time
        if isinstance(active_thermostat, NoseHooverThermostat):
            active_thermostat = replace(
                active_thermostat,
                chain_position=float(segment.thermostat_metadata["chain_position"]),
                chain_velocity=float(segment.thermostat_metadata["chain_velocity"]),
            )
        # Drop references to the completed segment and its buffered events
        # before the next barostat interval allocates new states.
        if buffered_events is not None:
            buffered_events.clear()
        del segment, segment_cells, buffered_events, boundary_energy_by_term
        if current_step >= end_step:
            break
        # The last NVT step belongs to the volume move until the proposal,
        # materialization and deferred reporter events above are complete.
        if pressure_check is not None:
            pressure_check.before_continuation(current_step)

    production = accumulator.finalize_production()
    cell_matrix = accumulator.finalize_cell_matrix()
    cell_lengths = mx.sqrt(mx.sum(cell_matrix * cell_matrix, axis=2))
    volumes = (
        cell_matrix[:, 0, 0]
        * (
            cell_matrix[:, 1, 1] * cell_matrix[:, 2, 2]
            - cell_matrix[:, 1, 2] * cell_matrix[:, 2, 1]
        )
        - cell_matrix[:, 0, 1]
        * (
            cell_matrix[:, 1, 0] * cell_matrix[:, 2, 2]
            - cell_matrix[:, 1, 2] * cell_matrix[:, 2, 0]
        )
        + cell_matrix[:, 0, 2]
        * (
            cell_matrix[:, 1, 0] * cell_matrix[:, 2, 1]
            - cell_matrix[:, 1, 1] * cell_matrix[:, 2, 0]
        )
    )
    total_emitted_sample_count = prior_emitted_sample_count + call_emitted_sample_count
    proposal_history_list = list(proposal_history)
    dropped_count = attempts - len(proposal_history_list)
    emitted_history_mode = history_mode
    emitted_history_cap = history_cap
    if emitted_history_mode == "full" and dropped_count > 0:
        # Resuming a previously bounded checkpoint with retain_sampled_frames=True
        # cannot recover dropped proposals, so keep bounded schema metadata.
        emitted_history_mode = "bounded"
        emitted_history_cap = len(proposal_history_list)
    elif (
        emitted_history_mode == "bounded"
        and emitted_history_cap is not None
        and emitted_history_cap > 0
        and attempts > 0
        and len(proposal_history_list) == 0
    ):
        # Resuming a zero-cap checkpoint with zero new attempts leaves no retained
        # records, so keep cap zero to satisfy bounded checkpoint validation.
        emitted_history_cap = 0

    if segment_carry is not None:
        if live_prng_key is not None:
            mx.eval(live_prng_key)
        prior_cell_cursor = int(segment_carry.cell_history_cursor)
        if record_initial_frame:
            new_cell_cursor = prior_cell_cursor + max(call_emitted_sample_count - 1, 0)
        else:
            new_cell_cursor = prior_cell_cursor + call_emitted_sample_count
        segment_carry.prng_key = live_prng_key
        segment_carry.rng_step_offset = (
            None
            if not isinstance(thermostat, LangevinThermostat)
            else int(base_rng_offset) + int(config.steps)
        )
        segment_carry.barostat_rng = barostat_rng
        segment_carry.next_barostat_step = int(next_barostat_step)
        segment_carry.attempts = int(attempts)
        segment_carry.accepted_count = int(accepted_count)
        segment_carry.proposal_volume_step = float(proposal_volume_step)
        segment_carry.proposal_volume_steps = dict(proposal_volume_steps)
        segment_carry.axis_attempts = dict(axis_attempts)
        segment_carry.axis_accepted = dict(axis_accepted)
        segment_carry.adaptation_attempts = dict(adaptation_attempts)
        segment_carry.adaptation_accepted = dict(adaptation_accepted)
        segment_carry.proposal_history = proposal_history
        segment_carry.proposal_history_mode = emitted_history_mode
        segment_carry.proposal_history_max_entries = emitted_history_cap
        segment_carry.prepared_force_pipeline = live_prepared_pipeline
        segment_carry.langevin_block_executor = live_langevin_block_executor
        segment_carry.langevin_block_signature = live_langevin_block_signature
        segment_carry.boundary_forces = boundary_forces
        segment_carry.boundary_constraint_error = boundary_constraint_error
        segment_carry.boundary_term_names = boundary_term_names
        segment_carry.barostat_topology = barostat_topology
        segment_carry.cell_history_cursor = int(new_cell_cursor)
        segment_carry.last_diagnostic_step = last_diag_step
        segment_carry.emitted_sample_count = int(total_emitted_sample_count)
        segment_carry.initial_volume = float(initial_volume)
        segment_carry.barostat_state_initialized = True

    barostat_metadata = _barostat_metadata(barostat)
    barostat_metadata.update(
        {
            "attempts": attempts,
            "accepted": accepted_count,
            "target_pressure": barostat.pressure,
            "initial_volume": initial_volume,
            "final_volume": _cell_volume_float64(current_cell),
            "molecule_count": molecule_count,
            "sampled_frame_count": total_emitted_sample_count,
            "proposal_volume_step": proposal_volume_step,
            "proposal_volume_steps": proposal_volume_steps,
            "axis_attempts": axis_attempts,
            "axis_accepted": axis_accepted,
            "adaptation_attempts": adaptation_attempts,
            "adaptation_accepted": adaptation_accepted,
            "proposal_history_schema_version": 2,
            "proposal_history_mode": emitted_history_mode,
            "proposal_history_max_entries": emitted_history_cap,
            "proposal_history_dropped_count": dropped_count,
            "proposal_history": proposal_history_list,
            "rng_state": dict(barostat_rng.bit_generator.state),
            "center_of_mass_motion_interval": config.center_of_mass_motion_interval,
            "final_pme_plan_fingerprints": list(_pme_plan_fingerprints(current_terms)),
        }
    )
    _flush_reporters(reporters_tuple)
    return NPTResult(
        production=production,
        final_state=production.final_state,
        final_cell=current_cell,
        final_force_terms=current_terms,
        cell_lengths=cell_lengths,
        cell_matrix=cell_matrix,
        volume=volumes,
        target_pressure=barostat.pressure,
        barostat_attempts=attempts,
        barostat_accepted=accepted_count,
        barostat_metadata=barostat_metadata,
    )


def _materialize_npt_segment(
    segment: NVTResult,
    cell_history: mx.array | None = None,
    *,
    prng_key: mx.array | None = None,
    extra_values: tuple[mx.array, ...] = (),
) -> None:
    arrays = [
        segment.sampled_positions,
        segment.sampled_velocities,
        segment.sampled_steps,
        segment.sampled_time,
        segment.diagnostic_steps,
        segment.diagnostic_time,
        segment.potential_energy,
        segment.kinetic_energy,
        segment.total_energy,
        segment.temperature,
        segment.pair_count,
        segment.rebuild_count,
        segment.constraint_max_error,
        segment.final_state.positions,
        segment.final_state.velocities,
        segment.final_state.forces,
        *segment.potential_energy_by_term.values(),
        *extra_values,
    ]
    if segment.virial_measured:
        arrays.append(segment.virial_tensor)
    if segment.pressure_measured:
        arrays.append(segment.pressure_tensor)
        arrays.append(segment.pressure)
    if cell_history is not None:
        arrays.append(cell_history)
    if prng_key is not None:
        arrays.append(prng_key)
    mx.eval(*arrays)


def _nvt_boundary_diagnostics(
    segment: NVTResult,
) -> _NVTBoundaryDiagnostics:
    return _NVTBoundaryDiagnostics(
        potential_energy=segment.potential_energy[-1],
        forces=segment.final_state.forces,
        energy_by_term={
            name: values[-1] for name, values in segment.potential_energy_by_term.items()
        },
        virial_tensor=segment.virial_tensor[-1] if segment.virial_measured else None,
        pressure_tensor=segment.pressure_tensor[-1] if segment.pressure_measured else None,
        pressure=segment.pressure[-1] if segment.pressure_measured else None,
        constraint_error=segment.constraint_max_error[-1],
    )


class _NPTSegmentAccumulator:
    """Incrementally combine NPT segment outputs without retaining past segment states."""

    _TEMPLATE_FIELDS = (
        "sampled_positions",
        "sampled_velocities",
        "sampled_steps",
        "sampled_time",
        "diagnostic_steps",
        "diagnostic_time",
        "potential_energy",
        "kinetic_energy",
        "temperature",
        "virial_tensor",
        "pressure_tensor",
        "pressure",
        "pair_count",
        "rebuild_count",
        "constraint_max_error",
    )

    def __init__(
        self,
        *,
        cell_dtype: mx.Dtype | None = None,
        retain_diagnostics: bool = True,
    ) -> None:
        self.segment_count: int = 0
        self._cell_dtype: mx.Dtype | None = cell_dtype
        self._retain_diagnostics = bool(retain_diagnostics)
        self._virial_measured: bool | None = None
        self._pressure_measured: bool | None = None
        self._term_names: tuple[str, ...] = ()
        self._sampled_positions_chunks: list[mx.array] = []
        self._sampled_velocities_chunks: list[mx.array] = []
        self._sampled_steps_chunks: list[mx.array] = []
        self._sampled_time_chunks: list[mx.array] = []
        self._cell_history_chunks: list[mx.array] = []
        self._diagnostic_steps_chunks: list[mx.array] = []
        self._diagnostic_time_chunks: list[mx.array] = []
        self._potential_energy_chunks: list[mx.array] = []
        self._kinetic_energy_chunks: list[mx.array] = []
        self._potential_energy_by_term_chunks: dict[str, list[mx.array]] = {}
        self._temperature_chunks: list[mx.array] = []
        self._virial_tensor_chunks: list[mx.array] = []
        self._pressure_tensor_chunks: list[mx.array] = []
        self._pressure_chunks: list[mx.array] = []
        self._pair_count_chunks: list[mx.array] = []
        self._rebuild_count_chunks: list[mx.array] = []
        self._constraint_max_error_chunks: list[mx.array] = []
        self._empty_templates: dict[str, tuple[tuple[int, ...], mx.Dtype]] = {}
        self._term_dtypes: dict[str, mx.Dtype] = {}
        self._latest_final_state: SimulationState | None = None
        self._latest_target_temperature: float = 0.0
        self._latest_thermostat_metadata: dict[str, Any] = {}
        self._latest_nonbonded_report: dict[str, int | float | str | None] = {}
        self._latest_route_profile: dict[str, Any] = {}
        self._latest_runtime_sync_keys: tuple[str, ...] = ()
        self._runtime_sync_totals: dict[str, int | float] = {}
        self._force_evaluation_wall_seconds: float = 0.0

    def add_segment(
        self,
        segment: NVTResult,
        *,
        segment_cells: mx.array | None = None,
    ) -> None:
        """Record one completed NPT segment and release previous state references."""

        if self.segment_count == 0:
            for field_name in self._TEMPLATE_FIELDS:
                arr = getattr(segment, field_name)
                self._empty_templates[field_name] = (tuple(arr.shape[1:]), arr.dtype)
            self._virial_measured = bool(segment.virial_measured)
            self._pressure_measured = bool(segment.pressure_measured)
        else:
            self._virial_measured = bool(self._virial_measured) and bool(segment.virial_measured)
            self._pressure_measured = bool(self._pressure_measured) and bool(
                segment.pressure_measured
            )
        if self._retain_diagnostics and not self._term_names and segment.potential_energy_by_term:
            self._term_names = tuple(segment.potential_energy_by_term.keys())
            self._potential_energy_by_term_chunks = {name: [] for name in self._term_names}
            self._term_dtypes = {
                name: arr.dtype for name, arr in segment.potential_energy_by_term.items()
            }
        if self._cell_dtype is None and segment_cells is not None:
            self._cell_dtype = segment_cells.dtype

        self.segment_count += 1
        self._latest_final_state = segment.final_state
        self._latest_target_temperature = segment.target_temperature
        self._latest_thermostat_metadata = segment.thermostat_metadata
        self._latest_nonbonded_report = segment.nonbonded_report
        self._latest_route_profile = segment.route_profile
        self._latest_runtime_sync_keys = tuple(segment.runtime_sync_report.keys())

        for key, value in segment.runtime_sync_report.items():
            if "seconds" in key:
                self._runtime_sync_totals[key] = float(
                    self._runtime_sync_totals.get(key, 0.0)
                ) + float(value)
            else:
                self._runtime_sync_totals[key] = int(
                    self._runtime_sync_totals.get(key, 0)
                ) + int(value)
        self._force_evaluation_wall_seconds += float(
            segment.nonbonded_report.get("force_evaluation_wall_seconds", 0.0)
        )

        if int(segment.sampled_positions.shape[0]) > 0:
            self._sampled_positions_chunks.append(segment.sampled_positions)
            self._sampled_velocities_chunks.append(segment.sampled_velocities)
            self._sampled_steps_chunks.append(segment.sampled_steps)
            self._sampled_time_chunks.append(segment.sampled_time)
            if segment_cells is not None:
                self._cell_history_chunks.append(segment_cells)

        if int(segment.diagnostic_steps.shape[0]) > 0:
            retain_diag = self._retain_diagnostics
            _record_diagnostic_value(
                self._diagnostic_steps_chunks,
                segment.diagnostic_steps,
                retain=retain_diag,
            )
            _record_diagnostic_value(
                self._diagnostic_time_chunks,
                segment.diagnostic_time,
                retain=retain_diag,
            )
            _record_diagnostic_value(
                self._potential_energy_chunks,
                segment.potential_energy,
                retain=retain_diag,
            )
            _record_diagnostic_value(
                self._kinetic_energy_chunks,
                segment.kinetic_energy,
                retain=retain_diag,
            )
            if retain_diag:
                for name in self._term_names:
                    if name in segment.potential_energy_by_term:
                        _record_diagnostic_value(
                            self._potential_energy_by_term_chunks[name],
                            segment.potential_energy_by_term[name],
                            retain=True,
                        )
            _record_diagnostic_value(
                self._temperature_chunks,
                segment.temperature,
                retain=retain_diag,
            )
            if segment.virial_measured:
                _record_diagnostic_value(
                    self._virial_tensor_chunks,
                    segment.virial_tensor,
                    retain=retain_diag,
                )
            if segment.pressure_measured:
                _record_diagnostic_value(
                    self._pressure_tensor_chunks,
                    segment.pressure_tensor,
                    retain=retain_diag,
                )
                _record_diagnostic_value(
                    self._pressure_chunks,
                    segment.pressure,
                    retain=retain_diag,
                )
            _record_diagnostic_value(
                self._pair_count_chunks,
                segment.pair_count,
                retain=retain_diag,
            )
            _record_diagnostic_value(
                self._rebuild_count_chunks,
                segment.rebuild_count,
                retain=retain_diag,
            )
            _record_diagnostic_value(
                self._constraint_max_error_chunks,
                segment.constraint_max_error,
                retain=retain_diag,
            )

    def _concat_or_empty(self, chunks: list[mx.array], field_name: str) -> mx.array:
        if len(chunks) == 1:
            return chunks[0]
        if chunks:
            return mx.concatenate(chunks, axis=0)
        tail_shape, dtype = self._empty_templates[field_name]
        return mx.zeros((0, *tail_shape), dtype=dtype)

    def finalize_production(self) -> NVTResult:
        """Assemble the combined `NVTResult` from all accumulated segments."""

        if self.segment_count == 0 or self._latest_final_state is None:
            msg = "NPT integration requires at least one NVT segment"
            raise ValueError(msg)
        runtime_sync_report: dict[str, int | float] = {}
        for key in self._latest_runtime_sync_keys:
            if "seconds" in key:
                runtime_sync_report[key] = float(self._runtime_sync_totals.get(key, 0.0))
            else:
                runtime_sync_report[key] = int(self._runtime_sync_totals.get(key, 0))
        nonbonded_report = dict(self._latest_nonbonded_report)
        nonbonded_report["force_evaluation_wall_seconds"] = self._force_evaluation_wall_seconds
        potential_energy = self._concat_or_empty(
            self._potential_energy_chunks,
            "potential_energy",
        )
        kinetic_energy_values = self._concat_or_empty(
            self._kinetic_energy_chunks,
            "kinetic_energy",
        )
        diagnostic_steps = self._concat_or_empty(
            self._diagnostic_steps_chunks,
            "diagnostic_steps",
        )
        n_diag = int(diagnostic_steps.shape[0])
        virial_measured = bool(self._virial_measured)
        pressure_measured = bool(self._pressure_measured)
        _, virial_dtype = self._empty_templates["virial_tensor"]
        _, pressure_tensor_dtype = self._empty_templates["pressure_tensor"]
        _, pressure_dtype = self._empty_templates["pressure"]
        shared_zero: mx.array | None = None
        if not virial_measured or not pressure_measured:
            shared_zero = _zero_scalar(virial_dtype)
        if virial_measured:
            virial_tensor = self._concat_or_empty(self._virial_tensor_chunks, "virial_tensor")
        else:
            virial_tensor = _broadcast_zero_series(
                n_diag,
                tail_shape=(3, 3),
                dtype=virial_dtype,
                zero_scalar=shared_zero,
            )
        if pressure_measured:
            pressure_tensor = self._concat_or_empty(
                self._pressure_tensor_chunks,
                "pressure_tensor",
            )
            pressure = self._concat_or_empty(self._pressure_chunks, "pressure")
        else:
            pressure_tensor = _broadcast_zero_series(
                n_diag,
                tail_shape=(3, 3),
                dtype=pressure_tensor_dtype,
                zero_scalar=shared_zero if pressure_tensor_dtype == virial_dtype else None,
            )
            pressure = _broadcast_zero_series(
                n_diag,
                tail_shape=(),
                dtype=pressure_dtype,
                zero_scalar=shared_zero if pressure_dtype == virial_dtype else None,
            )
        potential_energy_by_term: dict[str, mx.array] = {}
        if self._retain_diagnostics:
            for name in self._term_names:
                term_chunks = self._potential_energy_by_term_chunks[name]
                if len(term_chunks) == 1:
                    potential_energy_by_term[name] = term_chunks[0]
                elif term_chunks:
                    potential_energy_by_term[name] = mx.concatenate(term_chunks, axis=0)
                else:
                    potential_energy_by_term[name] = mx.zeros(
                        (0,),
                        dtype=self._term_dtypes[name],
                    )
        return NVTResult(
            sampled_positions=self._concat_or_empty(
                self._sampled_positions_chunks,
                "sampled_positions",
            ),
            sampled_velocities=self._concat_or_empty(
                self._sampled_velocities_chunks,
                "sampled_velocities",
            ),
            sampled_steps=self._concat_or_empty(
                self._sampled_steps_chunks,
                "sampled_steps",
            ),
            sampled_time=self._concat_or_empty(
                self._sampled_time_chunks,
                "sampled_time",
            ),
            diagnostic_steps=diagnostic_steps,
            diagnostic_time=self._concat_or_empty(
                self._diagnostic_time_chunks,
                "diagnostic_time",
            ),
            potential_energy=potential_energy,
            kinetic_energy=kinetic_energy_values,
            total_energy=potential_energy + kinetic_energy_values,
            potential_energy_by_term=potential_energy_by_term,
            temperature=self._concat_or_empty(self._temperature_chunks, "temperature"),
            virial_tensor=virial_tensor,
            pressure_tensor=pressure_tensor,
            pressure=pressure,
            pair_count=self._concat_or_empty(self._pair_count_chunks, "pair_count"),
            rebuild_count=self._concat_or_empty(self._rebuild_count_chunks, "rebuild_count"),
            constraint_max_error=self._concat_or_empty(
                self._constraint_max_error_chunks,
                "constraint_max_error",
            ),
            final_state=self._latest_final_state,
            target_temperature=self._latest_target_temperature,
            thermostat_metadata=self._latest_thermostat_metadata,
            nonbonded_report=nonbonded_report,
            runtime_sync_report=runtime_sync_report,
            route_profile=self._latest_route_profile,
            virial_measured=virial_measured,
            pressure_measured=pressure_measured,
        )

    def finalize_cell_matrix(self) -> mx.array:
        """Assemble the sampled cell-matrix history or return an empty array."""

        if len(self._cell_history_chunks) == 1:
            return self._cell_history_chunks[0]
        if self._cell_history_chunks:
            return mx.concatenate(self._cell_history_chunks, axis=0)
        cell_dtype = mx.float32 if self._cell_dtype is None else self._cell_dtype
        return mx.zeros((0, 3, 3), dtype=cell_dtype)


def _concatenate_nvt_segments(segments: list[NVTResult]) -> NVTResult:
    accumulator = _NPTSegmentAccumulator()
    for segment in segments:
        accumulator.add_segment(segment)
    return accumulator.finalize_production()


def _forward_npt_segment_events(
    events: list[ReporterEvent],
    reporters: tuple[RuntimeReporter, ...],
    *,
    segment: NVTResult,
    final_cell: Cell,
    last_forwarded_step_by_type: dict[str, int],
    boundary_energy_by_term: dict[str, mx.array] | None = None,
    emit_term_energy: bool | None = None,
) -> int:
    emitted_samples = 0
    if emit_term_energy is None:
        emit_term_energy = bool(segment.potential_energy_by_term or boundary_energy_by_term)
    for event in events:
        if event.step <= last_forwarded_step_by_type.get(event.event_type, -1):
            continue
        last_forwarded_step_by_type[event.event_type] = event.step
        if event.event_type == "sample":
            emitted_samples += 1
        if not reporters:
            continue
        forwarded = replace(event, ensemble="npt")
        if event.step == segment.final_state.step:
            if event.event_type == "sample":
                forwarded = replace(
                    forwarded,
                    state=segment.final_state,
                    cell=final_cell,
                )
            elif event.event_type == "diagnostic" and segment.diagnostic_steps.shape[0] > 0:
                if not emit_term_energy:
                    term_payload: dict[str, mx.array] = {}
                elif boundary_energy_by_term is not None:
                    term_payload = dict(boundary_energy_by_term)
                else:
                    term_payload = {
                        name: values[-1]
                        for name, values in segment.potential_energy_by_term.items()
                    }
                forwarded = replace(
                    forwarded,
                    state=segment.final_state,
                    cell=final_cell,
                    potential_energy=segment.potential_energy[-1],
                    kinetic_energy=segment.kinetic_energy[-1],
                    total_energy=segment.total_energy[-1],
                    temperature=segment.temperature[-1],
                    energy_by_term=term_payload,
                    virial_tensor=(
                        segment.virial_tensor[-1] if segment.virial_measured else None
                    ),
                    pressure_tensor=(
                        segment.pressure_tensor[-1] if segment.pressure_measured else None
                    ),
                    pressure=(segment.pressure[-1] if segment.pressure_measured else None),
                    pair_count=segment.pair_count[-1],
                    rebuild_count=segment.rebuild_count[-1],
                    constraint_max_error=segment.constraint_max_error[-1],
                    thermostat=segment.thermostat_metadata,
                )
        for reporter in reporters:
            reporter(forwarded)
    return emitted_samples


def _npt_production_with_final_barostat_state(
    production: NVTResult,
    final_state: SimulationState,
    force_terms: tuple[ForceTerm, ...],
    final_cell: Cell,
    *,
    constraints: DistanceConstraints | None,
    config: SimulationConfig,
    neighbor_manager: NeighborListManager | None,
    molecule_ids: object | None = None,
    barostat_topology: _PreparedBarostatTopology | None = None,
    update_sampled_frame: bool = True,
    update_diagnostic_frame: bool = True,
    boundary_energy_by_term_out: dict[str, mx.array] | None = None,
) -> NVTResult:
    virtual_sites = config.virtual_sites
    eval_positions = _neighbor_evaluation_positions(
        final_state.positions,
        virtual_sites,
        cell=final_cell,
    )
    if neighbor_manager is not None:
        _validate_neighbor_manager_cell(neighbor_manager, final_cell)
        neighbor_list = neighbor_manager.neighbor_list
        if neighbor_list is None:
            msg = "NPT committed state requires an initialized neighbor list"
            raise RuntimeError(msg)
    else:
        neighbor_list = None
    force_evaluation_wall_seconds = float(
        production.nonbonded_report.get("force_evaluation_wall_seconds", 0.0)
    )
    runtime_sync_report = production.runtime_sync_report
    updated_sampled_positions = (
        _replace_last_frame(production.sampled_positions, final_state.positions)
        if update_sampled_frame and production.sampled_positions.shape[0] > 0
        else production.sampled_positions
    )
    updated_sampled_velocities = (
        _replace_last_frame(production.sampled_velocities, final_state.velocities)
        if update_sampled_frame and production.sampled_velocities.shape[0] > 0
        else production.sampled_velocities
    )
    # The segments already reported the integration route, which stays the same.
    updated_report = production.nonbonded_report | _nonbonded_runtime_report(
        eval_positions,
        neighbor_manager=neighbor_manager,
        neighbor_list=neighbor_list,
        force_evaluation_wall_seconds=force_evaluation_wall_seconds,
        runtime_sync_report=runtime_sync_report,
    )
    if not update_diagnostic_frame or production.diagnostic_steps.shape[0] == 0:
        return replace(
            production,
            sampled_positions=updated_sampled_positions,
            sampled_velocities=updated_sampled_velocities,
            final_state=final_state,
            nonbonded_report=updated_report,
        )

    include_components = bool(
        config.retain_diagnostics or boundary_energy_by_term_out is not None
    )
    if config.pressure_diagnostics:
        named_terms = _named_force_terms(force_terms)
        pairs = _select_diagnostic_pairs(
            neighbor_list,
            force_terms,
            cell=final_cell,
            pressure_diagnostics=True,
        )
        cutoff_strain_pairs = _diagnostic_cutoff_strain_pairs(
            neighbor_manager,
            neighbor_list,
            final_cell,
        )
        (
            potential_energy,
            _,
            energy_by_term,
            diagnostic_virial,
        ) = _diagnostic_from_terms(
            final_state.positions,
            named_terms,
            cell=final_cell,
            pairs=pairs,
            virtual_sites=virtual_sites,
            virial_mode=config.pressure_virial_mode,
            masses=final_state.masses,
            molecule_ids=molecule_ids,
            cutoff_strain_pairs=cutoff_strain_pairs,
            include_components=include_components,
        )
    elif include_components:
        named_terms = _named_force_terms(force_terms)
        pairs = _select_diagnostic_pairs(
            neighbor_list,
            force_terms,
            cell=final_cell,
            pressure_diagnostics=False,
        )
        potential_energy, _, energy_by_term = _energy_forces_by_term(
            final_state.positions,
            named_terms,
            cell=final_cell,
            pairs=pairs,
            virtual_sites=virtual_sites,
            include_components=True,
        )
        diagnostic_virial = None
    else:
        potential_energy_opt, _ = _evaluate_energy_forces_for_neighbor_list(
            final_state.positions,
            force_terms,
            cell=final_cell,
            neighbor_list=neighbor_list,
            virtual_sites=virtual_sites,
            need_energy=True,
            need_forces=False,
        )
        assert potential_energy_opt is not None
        potential_energy = potential_energy_opt
        energy_by_term = {}
        diagnostic_virial = None
    kinetic_energy_value = kinetic_energy(
        final_state.velocities,
        final_state.masses,
        kinetic_energy_scale=config.kinetic_energy_scale,
    )
    remove_com = (
        config.center_of_mass_motion_interval is not None and final_state.positions.shape[0] > 1
    )
    temperature_dof = _temperature_degrees_of_freedom(
        final_state.positions, constraints, remove_com=remove_com
    )
    temperature_value = instantaneous_temperature(
        final_state.velocities,
        final_state.masses,
        dof=temperature_dof,
        remove_com=remove_com,
        kinetic_energy_scale=config.kinetic_energy_scale,
        boltzmann_constant=config.boltzmann_constant,
    )
    kinetic_molecule_ids = (
        None
        if (barostat_topology is not None and barostat_topology.reduction is None)
        else molecule_ids
    )
    kinetic_molecule_reduction = (
        None if barostat_topology is None else barostat_topology.reduction
    )
    if config.pressure_diagnostics:
        virial, pressure_tensor_value, pressure_value = _pressure_diagnostics_from_virial(
            diagnostic_virial,
            final_state.positions,
            final_state.velocities,
            final_state.masses,
            cell=final_cell,
            kinetic_energy_scale=config.kinetic_energy_scale,
            enabled=True,
            molecule_ids=kinetic_molecule_ids,
            molecule_reduction=kinetic_molecule_reduction,
        )
    else:
        virial, pressure_tensor_value, pressure_value = None, None, None
    constraint_error = (
        _zero_constraint_error(final_state.positions)
        if constraints is None
        else constraints.max_error(final_state.positions, final_cell)
    )
    if boundary_energy_by_term_out is not None:
        boundary_energy_by_term_out.clear()
        boundary_energy_by_term_out.update(energy_by_term)
    if config.retain_diagnostics:
        if production.potential_energy_by_term:
            updated_terms = {
                name: _replace_last_frame(values, energy_by_term[name])
                for name, values in production.potential_energy_by_term.items()
                if name in energy_by_term
            }
        elif production.diagnostic_steps.shape[0] == 1:
            updated_terms = {name: energy[None] for name, energy in energy_by_term.items()}
        else:
            updated_terms = {}
    else:
        updated_terms = {}
    updated_virial = (
        _replace_last_frame(production.virial_tensor, virial)
        if production.virial_measured and virial is not None
        else production.virial_tensor
    )
    updated_pressure_tensor = (
        _replace_last_frame(production.pressure_tensor, pressure_tensor_value)
        if production.pressure_measured and pressure_tensor_value is not None
        else production.pressure_tensor
    )
    updated_pressure = (
        _replace_last_frame(production.pressure, pressure_value)
        if production.pressure_measured and pressure_value is not None
        else production.pressure
    )
    pair_count = (
        _dense_pair_count(eval_positions) if neighbor_list is None else neighbor_list.pair_count
    )
    rebuild_count = 0 if neighbor_manager is None else neighbor_manager.rebuild_count
    return replace(
        production,
        sampled_positions=updated_sampled_positions,
        sampled_velocities=updated_sampled_velocities,
        potential_energy=_replace_last_frame(production.potential_energy, potential_energy),
        kinetic_energy=_replace_last_frame(production.kinetic_energy, kinetic_energy_value),
        total_energy=_replace_last_frame(
            production.total_energy,
            potential_energy + kinetic_energy_value,
        ),
        potential_energy_by_term=updated_terms,
        temperature=_replace_last_frame(production.temperature, temperature_value),
        virial_tensor=updated_virial,
        pressure_tensor=updated_pressure_tensor,
        pressure=updated_pressure,
        pair_count=_replace_last_frame(
            production.pair_count,
            mx.array(pair_count, dtype=mx.int32),
        ),
        rebuild_count=_replace_last_frame(
            production.rebuild_count,
            mx.array(rebuild_count, dtype=mx.int32),
        ),
        constraint_max_error=_replace_last_frame(
            production.constraint_max_error,
            constraint_error,
        ),
        final_state=final_state,
        nonbonded_report=updated_report,
    )


def _replace_last_frame(frames: mx.array, frame: mx.array) -> mx.array:
    frame = as_mx_array(frame)
    if frames.shape[0] <= 1:
        return frame[None, ...]
    return mx.concatenate([frames[:-1], frame[None, ...]], axis=0)


def _attempt_barostat_move(
    state: SimulationState,
    force_terms: tuple[ForceTerm, ...],
    cell: Cell,
    *,
    current_energy: mx.array | None = None,
    barostat: MonteCarloBarostat,
    rng: np.random.Generator,
    volume_step: float,
    axis_volume_steps: dict[str, float] | None = None,
    constraints: DistanceConstraints | None,
    boltzmann_constant: float,
    neighbor_manager: NeighborListManager | None = None,
    virtual_sites: VirtualSiteManager | None = None,
    molecule_ids: object | None = None,
    barostat_topology: _PreparedBarostatTopology | None = None,
) -> tuple[
    SimulationState,
    Cell,
    tuple[ForceTerm, ...],
    bool,
    BarostatProposal,
]:
    # The Jacobian counts exactly the groups whose centers are scaled. A
    # subsequent bond projection would change that map. Check before drawing.
    if barostat_topology is None:
        barostat_topology = _prepare_barostat_topology(
            molecule_ids,
            particle_count=state.positions.shape[0],
            dtype=state.positions.dtype,
            constraints=constraints,
        )
    elif constraints is not None and barostat_topology.constraints is not constraints:
        _require_barostat_constraint_coverage(constraints.pairs, barostat_topology.molecule_labels)
    proposal = _barostat_proposal(
        barostat,
        rng,
        volume=float(np.asarray(cell.volume)),
        volume_step=volume_step,
        axis_volume_steps=axis_volume_steps,
    )
    proposed_cell = _scaled_cell(cell, np.asarray(proposal.scale_factors))
    current_force_terms = _cell_bound_force_terms(
        force_terms,
        cell,
        rebuild_plans=False,
    )
    # A cell that cannot hold the interaction range is outside the sampled volumes.
    if _crosses_nearest_image_cutoff(current_force_terms, proposed_cell) or (
        neighbor_manager is not None
        and neighbor_manager.backend == "mlx_interaction32"
        and 2.0 * (float(neighbor_manager.cutoff) + float(neighbor_manager.skin))
        >= float(np.min(np.asarray(proposed_cell.lengths, dtype=np.float32))) - 1.0e-4
    ):
        proposal = replace(
            proposal,
            source_pme_plan_fingerprints=_pme_plan_fingerprints(current_force_terms),
            candidate_pme_plan_fingerprints=_pme_plan_fingerprints(current_force_terms),
            delta_energy=None,
            log_acceptance=None,
            log_uniform_draw=None,
        )
        return state, cell, current_force_terms, False, proposal
    proposed_positions = _strained_positions_from_topology(
        state.positions,
        source_cell=cell,
        target_cell=proposed_cell,
        masses=state.masses,
        topology=barostat_topology,
    )
    proposed_velocities = state.velocities
    constraint_error = _zero_constraint_error(proposed_positions)
    if constraints is not None:
        constraint_error = constraints.max_error(proposed_positions, proposed_cell)

    proposed_eval_positions = _neighbor_evaluation_positions(
        proposed_positions,
        virtual_sites,
        cell=proposed_cell,
    )
    _validate_dynamic_cell_cutoffs(
        current_force_terms,
        proposed_cell,
        neighbor_manager=neighbor_manager,
    )
    proposed_force_terms = _cell_bound_force_terms(
        current_force_terms,
        proposed_cell,
        rebuild_plans=True,
    )
    proposal = replace(
        proposal,
        source_pme_plan_fingerprints=_pme_plan_fingerprints(current_force_terms),
        candidate_pme_plan_fingerprints=_pme_plan_fingerprints(proposed_force_terms),
    )
    candidate_neighbor_manager = None
    if neighbor_manager is not None:
        _validate_neighbor_manager_cell(neighbor_manager, cell)
        old_neighbor_list = neighbor_manager.neighbor_list
        if old_neighbor_list is None:
            msg = "barostat requires an initialized current neighbor list"
            raise RuntimeError(msg)
        candidate_neighbor_manager = neighbor_manager.build_cell_candidate(
            proposed_eval_positions,
            proposed_cell,
        )
        proposed_neighbor_list = candidate_neighbor_manager.neighbor_list
    else:
        old_neighbor_list = None
        proposed_neighbor_list = None
    if current_energy is None:
        old_energy, _ = _evaluate_energy_forces_for_neighbor_list(
            state.positions,
            current_force_terms,
            cell=cell,
            neighbor_list=old_neighbor_list,
            virtual_sites=virtual_sites,
            need_forces=False,
        )
    else:
        old_energy = as_mx_array(current_energy)
    new_energy, new_forces = _evaluate_energy_forces_for_neighbor_list(
        proposed_positions,
        proposed_force_terms,
        cell=proposed_cell,
        neighbor_list=proposed_neighbor_list,
        virtual_sites=virtual_sites,
        need_forces=True,
    )
    assert new_forces is not None
    old_volume = _cell_volume_float64(cell)
    new_volume = _cell_volume_float64(proposed_cell)
    beta = 1.0 / (boltzmann_constant * barostat.temperature)
    delta_energy = float(np.asarray(new_energy - old_energy))
    log_acceptance = _barostat_log_acceptance_probability(
        delta_energy=delta_energy,
        pressure=barostat.pressure,
        old_volume=old_volume,
        new_volume=new_volume,
        molecule_count=barostat_topology.molecule_count,
        beta=beta,
        log_reverse_over_forward=proposal.log_reverse_over_forward,
    )
    log_uniform_draw = None if log_acceptance >= 0.0 else float(np.log(rng.random()))
    accepted = (
        log_acceptance >= 0.0 or log_uniform_draw is not None and log_uniform_draw < log_acceptance
    )
    proposal = replace(
        proposal,
        delta_energy=delta_energy,
        log_acceptance=log_acceptance,
        log_uniform_draw=log_uniform_draw,
    )
    if not accepted:
        return state, cell, current_force_terms, False, proposal
    mx.eval(proposed_positions, proposed_velocities, new_forces, constraint_error)
    _require_valid_distances(
        constraints, proposed_positions, proposed_cell, label="MC proposal", error=constraint_error
    )
    if neighbor_manager is not None and candidate_neighbor_manager is not None:
        neighbor_manager.commit_cell_candidate(candidate_neighbor_manager)
    return (
        SimulationState(
            positions=proposed_positions,
            velocities=proposed_velocities,
            masses=state.masses,
            forces=new_forces,
            step=state.step,
            time=state.time,
        ),
        proposed_cell,
        proposed_force_terms,
        True,
        proposal,
    )


def _barostat_log_acceptance_probability(
    *,
    delta_energy: float,
    pressure: float,
    old_volume: float,
    new_volume: float,
    molecule_count: int,
    beta: float,
    log_reverse_over_forward: float,
) -> float:
    acceptance_work = (
        delta_energy
        + pressure * (new_volume - old_volume)
        - molecule_count / beta * log1p((new_volume - old_volume) / old_volume)
    )
    return -beta * acceptance_work + log_reverse_over_forward


def _auto_bind_pme_force_terms(
    force_terms: tuple[ForceTerm, ...],
    cell: Cell | None,
    *,
    require_binder: bool = False,
    rebuild_plans: bool = False,
) -> tuple[ForceTerm, ...]:
    """Bind or refresh orthorhombic or triclinic PME execution plans for MD loops."""

    if cell is None:
        return force_terms
    bound_terms: list[ForceTerm] = []
    rebindable_fields = {"cell_matrix", "real_cutoff", "device"}
    for term in force_terms:
        if getattr(term, "electrostatics", None) != "pme":
            bound_terms.append(term)
            continue
        binder = getattr(term, "bind_pme_plan", None)
        if not callable(binder):
            if require_binder:
                msg = "PME force term does not expose bind_pme_plan"
                raise TypeError(msg)
            bound_terms.append(term)
            continue
        if getattr(term, "pme_config", None) is None:
            bound_terms.append(term)
            continue
        plan = getattr(term, "pme_plan", None)
        if plan is None:
            bound_terms.append(binder(cell))
            continue
        if rebuild_plans:
            rebuild = getattr(plan, "rebuild", None)
            if not callable(rebuild):
                if require_binder:
                    msg = "PME execution plan does not expose rebuild"
                    raise TypeError(msg)
                bound_terms.append(binder(cell))
            else:
                bound_terms.append(binder(rebuild(cell=cell)))
            continue
        validator = getattr(plan, "validate", None)
        if not callable(validator):
            bound_terms.append(term)
            continue
        try:
            validator(
                cell,
                config=getattr(term, "pme_config", None),
                coulomb_constant=float(getattr(term, "coulomb_constant", 1.0)),
            )
        except PMEPlanMismatchError as err:
            if set(err.mismatches).issubset(rebindable_fields):
                rebuild = getattr(plan, "rebuild", None)
                if callable(rebuild):
                    bound_terms.append(binder(rebuild(cell=cell)))
                else:
                    bound_terms.append(binder(cell))
                continue
            raise
        bound_terms.append(term)
    return tuple(bound_terms)


def _cell_bound_force_terms(
    force_terms: tuple[ForceTerm, ...],
    cell: Cell,
    *,
    rebuild_plans: bool,
) -> tuple[ForceTerm, ...]:
    return _auto_bind_pme_force_terms(
        force_terms,
        cell,
        require_binder=True,
        rebuild_plans=rebuild_plans,
    )


def _pme_plan_fingerprints(
    force_terms: tuple[ForceTerm, ...],
) -> tuple[str, ...]:
    return tuple(
        str(plan.fingerprint)
        for term in force_terms
        if (plan := getattr(term, "pme_plan", None)) is not None
    )


def _validate_neighbor_manager_cell(
    neighbor_manager: NeighborListManager,
    cell: Cell,
) -> None:
    if not np.array_equal(
        np.asarray(neighbor_manager.cell.matrix),
        np.asarray(cell.matrix),
    ):
        msg = "neighbor manager cell does not match authoritative NPT cell"
        raise ValueError(msg)


def _crosses_nearest_image_cutoff(force_terms: tuple[ForceTerm, ...], cell: Cell) -> bool:
    """Whether a production direct cutoff would need more than the nearest images."""

    cutoffs = [
        cutoff
        for term in force_terms
        if (cutoff := getattr(term, "_nearest_image_cutoff", None)) is not None
    ]
    if not cutoffs:
        return False
    heights = np.asarray(cell.perpendicular_heights, dtype=np.float64)
    return max(cutoffs) >= 0.5 * float(np.min(heights))


def _validate_dynamic_cell_cutoffs(
    force_terms: tuple[ForceTerm, ...],
    cell: Cell,
    *,
    neighbor_manager: NeighborListManager | None,
) -> None:
    min_height = float(np.min(np.asarray(cell.perpendicular_heights, dtype=np.float64)))
    half_minimum_height = 0.5 * min_height
    if neighbor_manager is not None:
        min_box_length_f32 = float(np.min(np.asarray(cell.lengths, dtype=np.float32)))
        if (
            neighbor_manager.backend == "mlx_interaction32"
            and 2.0 * (float(neighbor_manager.cutoff) + float(neighbor_manager.skin))
            >= min_box_length_f32 - 1.0e-4
        ):
            msg = (
                "dynamic-cell Interaction32 search_radius (cutoff + skin) must be smaller "
                "than half the minimum box length"
            )
            raise ValueError(msg)
    if _crosses_nearest_image_cutoff(force_terms, cell):
        msg = (
            "dynamic-cell production direct cutoff must be smaller than half the minimum "
            f"perpendicular cell height, which is now {half_minimum_height:g}"
        )
        raise ValueError(msg)
    for term in force_terms:
        if getattr(term, "electrostatics", None) != "pme":
            continue
        config = getattr(term, "pme_config", None)
        cutoff = None if config is None else getattr(config, "real_cutoff", None)
        if cutoff is None:
            continue
        if float(cutoff) >= half_minimum_height:
            if cell.is_orthorhombic:
                msg = (
                    "dynamic-cell PME real_cutoff must be smaller than "
                    "half the minimum box length"
                )
            else:
                msg = (
                    "dynamic-cell PME real_cutoff must be smaller than half the minimum "
                    "perpendicular cell height"
                )
            raise ValueError(msg)


def _safe_crescale_exp(d_log: float, label: str) -> float:
    """Exponentiate a C-rescale log-strain increment and fail closed on overflow."""

    if not np.isfinite(d_log):
        msg = f"CRescaleBarostat produced a non-finite {label} cell scaling step"
        raise ValueError(msg)
    try:
        scale = float(exp(d_log))
    except OverflowError as exc:
        msg = f"CRescaleBarostat {label} cell scaling step overflowed"
        raise ValueError(msg) from exc
    if not np.isfinite(scale) or scale <= 0.0:
        msg = f"CRescaleBarostat {label} cell scale factor must be finite and positive"
        raise ValueError(msg)
    return scale


def _crescale_scale_factors(
    barostat: CRescaleBarostat,
    rng: np.random.Generator,
    *,
    pressure_tensor_np: np.ndarray,
    volume: float,
    dt_eff: float,
    boltzmann_constant: float,
) -> tuple[float, float, float]:
    """Compute exact Bernetti and Bussi (JCP 2020) exponential cell scale factors."""

    if not np.isfinite(volume) or volume <= 0.0:
        msg = "CRescaleBarostat requires a positive finite cell volume"
        raise ValueError(msg)
    if not np.isfinite(dt_eff) or dt_eff <= 0.0:
        msg = "CRescaleBarostat requires a positive effective timestep"
        raise ValueError(msg)
    beta_t = barostat.compressibility
    tau_p = barostat.tau_p
    p0 = barostat.pressure
    kbt = float(boltzmann_constant) * barostat.temperature

    if barostat.mode == "isotropic":
        p_inst = float(np.trace(pressure_tensor_np) / 3.0)
        drift = -(beta_t * dt_eff / (3.0 * tau_p)) * (p0 - p_inst)
        sigma = sqrt(2.0 * kbt * beta_t * dt_eff / (9.0 * volume * tau_p))
        d_log = drift + sigma * float(rng.standard_normal())
        scale = _safe_crescale_exp(d_log, "isotropic")
        return (scale, scale, scale)

    if barostat.mode == "membrane":
        plane_axes = _barostat_plane_axes(barostat.membrane_plane)
        normal_axis = _barostat_axis_index(barostat.normal_axis)
        p_plane = 0.5 * (
            float(pressure_tensor_np[plane_axes[0], plane_axes[0]])
            + float(pressure_tensor_np[plane_axes[1], plane_axes[1]])
        )
        p_normal = float(pressure_tensor_np[normal_axis, normal_axis])
        d_log_plane = (
            -(beta_t * dt_eff / (3.0 * tau_p)) * (p0 - p_plane)
            + sqrt(kbt * beta_t * dt_eff / (3.0 * volume * tau_p)) * float(rng.standard_normal())
        )
        d_log_normal = (
            -(beta_t * dt_eff / (3.0 * tau_p)) * (p0 - p_normal)
            + sqrt(2.0 * kbt * beta_t * dt_eff / (3.0 * volume * tau_p))
            * float(rng.standard_normal())
        )
        factors = [1.0, 1.0, 1.0]
        mu_plane = _safe_crescale_exp(d_log_plane, "membrane")
        mu_normal = _safe_crescale_exp(d_log_normal, "membrane")
        factors[plane_axes[0]] = mu_plane
        factors[plane_axes[1]] = mu_plane
        factors[normal_axis] = mu_normal
        return (factors[0], factors[1], factors[2])

    factors = [1.0, 1.0, 1.0]
    sigma_axis = sqrt(2.0 * kbt * beta_t * dt_eff / (3.0 * volume * tau_p))
    for axis in range(3):
        if not barostat.axes[axis]:
            continue
        p_axis = float(pressure_tensor_np[axis, axis])
        d_log = (
            -(beta_t * dt_eff / (3.0 * tau_p)) * (p0 - p_axis)
            + sigma_axis * float(rng.standard_normal())
        )
        factors[axis] = _safe_crescale_exp(d_log, "anisotropic")
    return (factors[0], factors[1], factors[2])


def _crescale_scaled_cell(cell: Cell, scale_factors: np.ndarray) -> Cell:
    """Scale cell matrix by Cartesian diagonal factors ``H -> H diag(mu_x, mu_y, mu_z)``."""

    factors = np.asarray(scale_factors, dtype=np.float64)
    if np.any(~np.isfinite(factors)) or np.any(factors <= 0.0):
        msg = "CRescaleBarostat scale factors must be finite and positive"
        raise ValueError(msg)
    if cell._from_1d and cell._lengths is not None:
        lengths = np.asarray(cell._lengths, dtype=np.float64) * factors
        return Cell(as_mx_array(lengths))
    matrix = np.asarray(cell.matrix, dtype=np.float64) * factors[None, :]
    return Cell(matrix)


def _crescale_scale_velocities(
    velocities: mx.array,
    masses: mx.array,
    scale_factors: tuple[float, float, float],
    *,
    topology: _PreparedBarostatTopology | None,
    molecule_ids: object | None,
) -> mx.array:
    """Apply canonical inverse velocity scaling matching molecular COM position scaling."""

    vel = as_mx_array(velocities)
    factors = np.asarray(scale_factors, dtype=np.float64)
    inv_scale_delta = mx.array((1.0 - factors) / factors, dtype=vel.dtype)
    reduction = None if topology is None else topology.reduction
    if reduction is None and topology is None and molecule_ids is not None:
        labels = normalize_molecule_ids(molecule_ids, particle_count=int(vel.shape[0]))
        if not np.array_equal(labels, np.arange(int(vel.shape[0]), dtype=np.int32)):
            reduction = _MoleculeReduction.from_ids(labels, dtype=vel.dtype)
    if reduction is None:
        return vel + inv_scale_delta * vel
    masses_mx = as_mx_array(masses, dtype=vel.dtype)
    molecule_masses = reduction.sums(masses_mx)
    molecule_momenta = reduction.sums(masses_mx[:, None] * vel)
    molecule_velocities = (molecule_momenta / molecule_masses[:, None])[reduction.molecule_index]
    return vel + inv_scale_delta * molecule_velocities


def _apply_crescale_barostat_step(
    state: SimulationState,
    force_terms: tuple[ForceTerm, ...],
    cell: Cell,
    *,
    barostat: CRescaleBarostat,
    rng: np.random.Generator,
    dt_eff: float,
    kinetic_energy_scale: float,
    boltzmann_constant: float,
    constraints: DistanceConstraints | None,
    neighbor_manager: NeighborListManager | None = None,
    virtual_sites: VirtualSiteManager | None = None,
    molecule_ids: object | None = None,
    barostat_topology: _PreparedBarostatTopology | None = None,
    prepared_pipeline: _PreparedForcePipeline | None = None,
) -> tuple[
    SimulationState,
    Cell,
    tuple[ForceTerm, ...],
    bool,
    BarostatProposal,
    dict[str, Any],
]:
    """Apply one stochastic cell-rescaling (Bernetti-Bussi C-rescale) update."""

    if constraints is not None and (
        barostat_topology is None or barostat_topology.constraints is not constraints
    ):
        _require_barostat_constraint_coverage(
            constraints.pairs,
            molecule_ids if barostat_topology is None else barostat_topology.molecule_labels,
        )
    current_force_terms = _cell_bound_force_terms(
        force_terms,
        cell,
        rebuild_plans=False,
    )
    if neighbor_manager is not None:
        _validate_neighbor_manager_cell(neighbor_manager, cell)
        old_neighbor_list = neighbor_manager.neighbor_list
        if old_neighbor_list is None:
            msg = "barostat requires an initialized current neighbor list"
            raise RuntimeError(msg)
        virial_pairs = _select_diagnostic_pairs(
            old_neighbor_list,
            current_force_terms,
            cell=cell,
            pressure_diagnostics=True,
        )
    else:
        virial_pairs = None

    virial = analytic_configurational_virial_tensor(
        state.positions,
        state.forces,
        current_force_terms,
        cell=cell,
        pairs=virial_pairs,
        masses=state.masses,
        molecule_ids=molecule_ids,
    )
    kinetic_molecule_ids = (
        None
        if (barostat_topology is not None and barostat_topology.reduction is None)
        else molecule_ids
    )
    kinetic_molecule_reduction = (
        None if barostat_topology is None else barostat_topology.reduction
    )
    kinetic_tensor = kinetic_pressure_tensor(
        state.velocities,
        state.masses,
        kinetic_energy_scale=kinetic_energy_scale,
        molecule_ids=kinetic_molecule_ids,
        molecule_reduction=kinetic_molecule_reduction,
    )
    mx.eval(kinetic_tensor, virial)
    volume = _cell_volume_float64(cell)
    pressure_tensor_np = (
        np.asarray(kinetic_tensor, dtype=np.float64) + np.asarray(virial, dtype=np.float64)
    ) / volume
    if not np.all(np.isfinite(pressure_tensor_np)):
        msg = "CRescaleBarostat encountered a non-finite instantaneous pressure tensor"
        raise ValueError(msg)

    scale_factors = _crescale_scale_factors(
        barostat,
        rng,
        pressure_tensor_np=pressure_tensor_np,
        volume=volume,
        dt_eff=dt_eff,
        boltzmann_constant=boltzmann_constant,
    )
    new_cell = _crescale_scaled_cell(cell, np.asarray(scale_factors, dtype=np.float64))
    _validate_dynamic_cell_cutoffs(
        current_force_terms,
        new_cell,
        neighbor_manager=neighbor_manager,
    )
    if barostat_topology is not None:
        new_positions = _strained_positions_from_topology(
            state.positions,
            source_cell=cell,
            target_cell=new_cell,
            masses=state.masses,
            topology=barostat_topology,
        )
    else:
        new_positions = molecularly_strained_positions(
            state.positions,
            source_cell=cell,
            target_cell=new_cell,
            masses=state.masses,
            molecule_ids=molecule_ids,
        )
    new_velocities = _crescale_scale_velocities(
        state.velocities,
        state.masses,
        scale_factors,
        topology=barostat_topology,
        molecule_ids=molecule_ids,
    )
    constraint_error = _zero_constraint_error(new_positions)
    if constraints is not None:
        constraint_error = constraints.max_error(new_positions, new_cell)

    new_eval_positions = _neighbor_evaluation_positions(
        new_positions,
        virtual_sites,
        cell=new_cell,
    )
    new_force_terms = _cell_bound_force_terms(
        current_force_terms,
        new_cell,
        rebuild_plans=True,
    )
    if neighbor_manager is not None:
        candidate_neighbor_manager = neighbor_manager.build_cell_candidate(
            new_eval_positions,
            new_cell,
        )
        new_neighbor_list = candidate_neighbor_manager.neighbor_list
    else:
        new_neighbor_list = None
    _, new_forces = _evaluate_energy_forces_for_neighbor_list(
        new_positions,
        new_force_terms,
        cell=new_cell,
        neighbor_list=new_neighbor_list,
        virtual_sites=virtual_sites,
        need_energy=False,
        need_forces=True,
        prepared_pipeline=prepared_pipeline,
    )
    assert new_forces is not None
    mx.eval(new_positions, new_velocities, new_forces, constraint_error)
    _require_valid_distances(
        constraints, new_positions, new_cell, label="C-rescale proposal", error=constraint_error
    )
    if neighbor_manager is not None:
        neighbor_manager.commit_cell_candidate(candidate_neighbor_manager)
    proposal = BarostatProposal(
        scale_factors=scale_factors,
        axis=None,
        log_reverse_over_forward=0.0,
        kernel="c_rescale",
        volume_step=0.0,
        source_pme_plan_fingerprints=_pme_plan_fingerprints(current_force_terms),
        candidate_pme_plan_fingerprints=_pme_plan_fingerprints(new_force_terms),
    )
    extra_fields = {
        "instantaneous_pressure": float(np.trace(pressure_tensor_np) / 3.0),
        "pressure_tensor_diag": [float(pressure_tensor_np[i, i]) for i in range(3)],
    }
    return (
        SimulationState(
            positions=new_positions,
            velocities=new_velocities,
            masses=state.masses,
            forces=new_forces,
            step=state.step,
            time=state.time,
        ),
        new_cell,
        new_force_terms,
        True,
        proposal,
        extra_fields,
    )


def _barostat_proposal(
    barostat: MonteCarloBarostat,
    rng: np.random.Generator,
    *,
    volume: float,
    volume_step: float,
    axis_volume_steps: dict[str, float] | None = None,
) -> BarostatProposal:
    max_scale = barostat.max_log_volume_scale
    if volume_step <= 0.0 or volume <= volume_step:
        msg = "barostat volume proposal step must be positive and smaller than volume"
        raise ValueError(msg)
    if barostat.mode == "isotropic":
        relative_volume_change = rng.uniform(-volume_step, volume_step) / volume
        length_scale = (1.0 + relative_volume_change) ** (1.0 / 3.0)
        return BarostatProposal(
            scale_factors=(length_scale, length_scale, length_scale),
            axis=None,
            log_reverse_over_forward=0.0,
            kernel="symmetric_volume_delta",
            volume_step=volume_step,
        )
    if barostat.mode == "anisotropic":
        enabled_axes = np.flatnonzero(np.asarray(barostat.axes, dtype=bool))
        axis = int(rng.choice(enabled_axes))
        selected_volume_step = (
            volume_step if axis_volume_steps is None else float(axis_volume_steps["xyz"[axis]])
        )
        relative_volume_change = rng.uniform(-selected_volume_step, selected_volume_step) / volume
        scale_factors = np.ones((3,), dtype=np.float64)
        scale_factors[axis] = 1.0 + relative_volume_change
        return BarostatProposal(
            scale_factors=tuple(float(value) for value in scale_factors),
            axis=axis,
            log_reverse_over_forward=0.0,
            kernel="symmetric_axis_volume_delta",
            volume_step=selected_volume_step,
        )

    plane_axes = _barostat_plane_axes(barostat.membrane_plane)
    normal_axis = _barostat_axis_index(barostat.normal_axis)
    log_area_scale = rng.uniform(-max_scale, max_scale)
    log_normal_scale = rng.uniform(-max_scale, max_scale)
    log_axis_scale = np.zeros(3, dtype=np.float64)
    for axis in plane_axes:
        log_axis_scale[axis] = log_area_scale / 2.0
    log_axis_scale[normal_axis] = log_normal_scale
    scale_factors = np.exp(log_axis_scale)
    return BarostatProposal(
        scale_factors=tuple(float(value) for value in scale_factors),
        axis=None,
        log_reverse_over_forward=float(np.sum(log_axis_scale)),
        kernel="symmetric_log_area_and_length",
        volume_step=volume_step,
    )


def _scaled_cell(cell: Cell, scale_factors: np.ndarray) -> Cell:
    factors = np.asarray(scale_factors, dtype=np.float64)
    if cell._from_1d and cell._lengths is not None:
        lengths = np.asarray(cell._lengths, dtype=np.float64) * factors
        return Cell(as_mx_array(lengths))
    matrix = np.asarray(cell.matrix, dtype=np.float64).copy()
    matrix *= factors[:, None]
    return Cell(matrix)


def _adapt_anisotropic_volume_step(
    *,
    volume_step: float,
    attempted: int,
    accepted: int,
    current_volume: float,
) -> float:
    if attempted < 10:
        return volume_step
    if accepted < 0.25 * attempted:
        return volume_step / 1.1
    if accepted > 0.75 * attempted:
        return min(volume_step * 1.1, current_volume * 0.3)
    return volume_step


def _restore_barostat_state(
    barostat: Barostat,
    rng: np.random.Generator,
    state: dict[str, Any] | None,
    *,
    current_volume: float,
    molecule_count: int,
    center_of_mass_motion_interval: int | None,
) -> tuple[
    int,
    int,
    float,
    dict[str, float],
    dict[str, int],
    dict[str, int],
    dict[str, int],
    dict[str, int],
    list[dict[str, Any]],
]:
    if state is None:
        initial_volume_step = (
            0.0
            if isinstance(barostat, CRescaleBarostat)
            else current_volume * float(np.expm1(barostat.max_log_volume_scale))
        )
        return (
            0,
            0,
            initial_volume_step,
            {axis: initial_volume_step for axis in "xyz"},
            {axis: 0 for axis in "xyz"},
            {axis: 0 for axis in "xyz"},
            {axis: 0 for axis in "xyz"},
            {axis: 0 for axis in "xyz"},
            [],
        )
    restored = dict(state)
    expected = _barostat_metadata(barostat)
    for name in ("family", "mode", "interval"):
        if restored.get(name) != expected[name]:
            msg = f"barostat checkpoint {name} does not match requested configuration"
            raise ValueError(msg)
    float_fields = (
        ("pressure", "temperature", "tau_p", "compressibility")
        if isinstance(barostat, CRescaleBarostat)
        else ("pressure", "temperature", "max_log_volume_scale")
    )
    for name in float_fields:
        if not np.isclose(
            float(restored.get(name, np.nan)),
            float(expected[name]),
            rtol=1.0e-12,
            atol=1.0e-12,
        ):
            msg = f"barostat checkpoint {name} does not match requested configuration"
            raise ValueError(msg)
    if barostat.mode == "anisotropic" and restored.get("axes") != expected["axes"]:
        msg = "barostat checkpoint axes do not match requested configuration"
        raise ValueError(msg)
    if barostat.mode == "membrane":
        for name in ("membrane_plane", "normal_axis"):
            if restored.get(name) != expected[name]:
                msg = f"barostat checkpoint {name} does not match requested configuration"
                raise ValueError(msg)
    if int(restored.get("molecule_count", -1)) != molecule_count:
        msg = "barostat checkpoint molecule count does not match runtime topology"
        raise ValueError(msg)
    if restored.get("center_of_mass_motion_interval") != center_of_mass_motion_interval:
        msg = "barostat checkpoint center-of-mass cadence does not match runtime"
        raise ValueError(msg)

    attempts = int(restored.get("attempts", -1))
    accepted = int(restored.get("accepted", -1))
    if attempts < 0 or accepted < 0 or accepted > attempts:
        msg = "barostat checkpoint counters are invalid"
        raise ValueError(msg)
    if isinstance(barostat, CRescaleBarostat):
        proposal_volume_step = 0.0
        proposal_volume_steps = {axis: 0.0 for axis in "xyz"}
        axis_attempts = {axis: 0 for axis in "xyz"}
        axis_accepted = {axis: 0 for axis in "xyz"}
        adaptation_attempts = {axis: 0 for axis in "xyz"}
        adaptation_accepted = {axis: 0 for axis in "xyz"}
    else:
        proposal_volume_step = float(restored.get("proposal_volume_step", np.nan))
        if not np.isfinite(proposal_volume_step) or proposal_volume_step <= 0.0:
            msg = "barostat checkpoint proposal_volume_step must be finite and positive"
            raise ValueError(msg)
        proposal_volume_steps = _restore_barostat_axis_values(
            restored.get(
                "proposal_volume_steps",
                {axis: proposal_volume_step for axis in "xyz"},
            ),
            name="proposal_volume_steps",
        )
        axis_attempts = _restore_barostat_axis_counts(
            restored.get("axis_attempts"),
            name="axis_attempts",
        )
        axis_accepted = _restore_barostat_axis_counts(
            restored.get("axis_accepted"),
            name="axis_accepted",
        )
        if any(axis_accepted[axis] > axis_attempts[axis] for axis in "xyz"):
            msg = "barostat checkpoint per-axis counters are invalid"
            raise ValueError(msg)
        adaptation_attempts = _restore_barostat_axis_counts(
            restored.get("adaptation_attempts", axis_attempts),
            name="adaptation_attempts",
        )
        adaptation_accepted = _restore_barostat_axis_counts(
            restored.get("adaptation_accepted", axis_accepted),
            name="adaptation_accepted",
        )
        if any(adaptation_accepted[axis] > adaptation_attempts[axis] for axis in "xyz"):
            msg = "barostat checkpoint adaptation counters are invalid"
            raise ValueError(msg)
    history = _restore_barostat_proposal_history(restored, attempts=attempts)
    rng_state = restored.get("rng_state")
    if not isinstance(rng_state, dict):
        msg = "barostat checkpoint RNG state is missing"
        raise ValueError(msg)
    try:
        rng.bit_generator.state = rng_state
    except (TypeError, ValueError) as error:
        msg = "barostat checkpoint RNG state is invalid"
        raise ValueError(msg) from error
    return (
        attempts,
        accepted,
        proposal_volume_step,
        proposal_volume_steps,
        axis_attempts,
        axis_accepted,
        adaptation_attempts,
        adaptation_accepted,
        history,
    )


def _is_non_bool_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _resolve_barostat_proposal_history_policy(
    config: SimulationConfig,
) -> tuple[str, int | None]:
    if config.max_barostat_proposal_history is not None:
        return "bounded", int(config.max_barostat_proposal_history)
    if not config.retain_sampled_frames:
        return "bounded", _DEFAULT_STREAMING_BAROSTAT_PROPOSAL_HISTORY_CAP
    return "full", None


def _restore_barostat_proposal_history(
    restored: dict[str, Any],
    *,
    attempts: int,
) -> list[dict[str, Any]]:
    history_mode = restored.get("proposal_history_mode", "full")
    schema_version = restored.get("proposal_history_schema_version")
    history = restored.get("proposal_history")
    if history_mode == "full":
        if schema_version is not None and (
            not _is_non_bool_int(schema_version) or int(schema_version) not in {1, 2}
        ):
            msg = "barostat checkpoint proposal_history_schema_version is unsupported"
            raise ValueError(msg)
        if (
            "proposal_history_max_entries" in restored
            and restored["proposal_history_max_entries"] is not None
        ):
            msg = "full barostat checkpoint proposal_history_max_entries must be None"
            raise ValueError(msg)
        if "proposal_history_dropped_count" in restored:
            dropped = restored["proposal_history_dropped_count"]
            if not _is_non_bool_int(dropped) or int(dropped) != 0:
                msg = "full barostat checkpoint proposal_history_dropped_count must be zero"
                raise ValueError(msg)
        if not isinstance(history, list) or len(history) != attempts:
            msg = "barostat checkpoint proposal history does not match attempts"
            raise ValueError(msg)
        return [dict(record) for record in history]

    if history_mode != "bounded":
        msg = f"unsupported barostat checkpoint proposal_history_mode: {history_mode!r}"
        raise ValueError(msg)

    if schema_version is not None and (
        not _is_non_bool_int(schema_version) or int(schema_version) != 2
    ):
        msg = "bounded barostat checkpoint requires proposal_history_schema_version 2"
        raise ValueError(msg)
    cap = restored.get("proposal_history_max_entries")
    if not _is_non_bool_int(cap) or int(cap) < 0:
        msg = (
            "bounded barostat checkpoint proposal_history_max_entries "
            "must be a non-negative integer"
        )
        raise ValueError(msg)
    cap_int = int(cap)
    dropped = restored.get("proposal_history_dropped_count")
    if not _is_non_bool_int(dropped) or int(dropped) < 0:
        msg = (
            "bounded barostat checkpoint proposal_history_dropped_count "
            "must be a non-negative integer"
        )
        raise ValueError(msg)
    dropped_int = int(dropped)
    if not isinstance(history, list):
        msg = "bounded barostat checkpoint proposal_history must be a list"
        raise ValueError(msg)
    if len(history) > cap_int:
        msg = "bounded barostat checkpoint proposal_history exceeds proposal_history_max_entries"
        raise ValueError(msg)
    if dropped_int + len(history) != attempts:
        msg = (
            "bounded barostat checkpoint proposal_history_dropped_count plus "
            "retained proposal_history length does not match attempts"
        )
        raise ValueError(msg)
    if cap_int > 0 and attempts > 0 and (len(history) < 1 or len(history) > min(attempts, cap_int)):
        msg = "bounded barostat checkpoint proposal_history length is inconsistent with attempts"
        raise ValueError(msg)
    restored_records: list[dict[str, Any]] = []
    expected_attempt = dropped_int + 1
    for record in history:
        if not isinstance(record, dict):
            msg = "bounded barostat checkpoint proposal_history entries must be mappings"
            raise ValueError(msg)
        attempt_value = record.get("attempt")
        if not _is_non_bool_int(attempt_value) or int(attempt_value) != expected_attempt:
            msg = (
                "bounded barostat checkpoint proposal_history attempt numbers "
                "must be consecutive and end at attempts"
            )
            raise ValueError(msg)
        expected_attempt += 1
        restored_records.append(dict(record))
    if restored_records and int(restored_records[-1]["attempt"]) != attempts:
        msg = (
            "bounded barostat checkpoint trailing proposal_history attempt "
            "does not match attempts"
        )
        raise ValueError(msg)
    return restored_records


def _restore_barostat_axis_counts(value: Any, *, name: str) -> dict[str, int]:
    if not isinstance(value, dict) or set(value) != set("xyz"):
        msg = f"barostat checkpoint {name} must contain x, y, and z"
        raise ValueError(msg)
    counts = {axis: int(value[axis]) for axis in "xyz"}
    if any(count < 0 for count in counts.values()):
        msg = f"barostat checkpoint {name} must be non-negative"
        raise ValueError(msg)
    return counts


def _restore_barostat_axis_values(
    value: Any,
    *,
    name: str,
) -> dict[str, float]:
    if not isinstance(value, dict) or set(value) != set("xyz"):
        msg = f"barostat checkpoint {name} must contain x, y, and z"
        raise ValueError(msg)
    values = {axis: float(value[axis]) for axis in "xyz"}
    if any(not np.isfinite(item) or item <= 0.0 for item in values.values()):
        msg = f"barostat checkpoint {name} must be finite and positive"
        raise ValueError(msg)
    return values


def _barostat_metadata(barostat: Barostat) -> dict[str, Any]:
    if isinstance(barostat, CRescaleBarostat):
        metadata: dict[str, Any] = {
            "family": "c_rescale",
            "mode": barostat.mode,
            "pressure": barostat.pressure,
            "temperature": barostat.temperature,
            "tau_p": barostat.tau_p,
            "compressibility": barostat.compressibility,
            "interval": barostat.interval,
        }
    else:
        metadata = {
            "family": "monte_carlo",
            "mode": barostat.mode,
            "pressure": barostat.pressure,
            "temperature": barostat.temperature,
            "interval": barostat.interval,
            "max_log_volume_scale": barostat.max_log_volume_scale,
        }
    if barostat.mode == "anisotropic":
        metadata["axes"] = {
            axis: enabled for axis, enabled in zip(("x", "y", "z"), barostat.axes, strict=True)
        }
    elif barostat.mode == "membrane":
        metadata["membrane_plane"] = barostat.membrane_plane
        metadata["normal_axis"] = barostat.normal_axis
        metadata["plane_policy"] = "coupled_area"
        metadata["normal_policy"] = "independent_length"
    return metadata


def _notify_barostat_reporters(
    reporters: RuntimeReporter | list[RuntimeReporter] | tuple[RuntimeReporter, ...] | None,
    *,
    final_state: SimulationState,
    final_cell: Cell,
    metadata: dict[str, Any],
) -> None:
    normalized_reporters = _normalize_reporters(reporters)
    if not normalized_reporters:
        return
    event_metadata = dict(metadata)
    event_metadata["final_cell"] = np.asarray(final_cell.matrix, dtype=np.float32).tolist()
    event = ReporterEvent(
        ensemble="npt",
        event_type="barostat",
        step=final_state.step,
        time=final_state.time,
        state=final_state,
        barostat=event_metadata,
        cell=final_cell,
    )
    for reporter in normalized_reporters:
        reporter(event)
