"""Run prepared systems with the MLX MD engine."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Mapping
from contextlib import ExitStack
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TextIO

import mlx.core as mx
import numpy as np

from mlx_atomistic._artifact_identity import canonical_json_bytes
from mlx_atomistic._md_state import _normalize_barostat_mode
from mlx_atomistic._session.npz import write_archive
from mlx_atomistic._session.retention import estimate_export_bytes, planned_sample_count
from mlx_atomistic.artifacts import (
    MLXCompatibilityError,
    PreparedMLXArtifact,
    _checkpoint_force_identity,
    _metadata_nonbonded_cutoff,
    artifact_readiness_report,
    build_mlx_system_from_artifact,
    load_prepared_mlx_artifact,
    validate_mlx_compatibility,
)
from mlx_atomistic.compatibility import normalize_compatibility_report
from mlx_atomistic.constraints import (
    CompositeConstraints,
    DistanceConstraints,
    SettleWaterConstraints,
    _ShakeClusterConstraints,
)
from mlx_atomistic.core import Cell
from mlx_atomistic.io import (
    ScalarLogReporter,
    SimulationCheckpoint,
    StreamingDCDReporter,
    TrajectoryRecord,
    _cell_payload,
    load_npz_trajectory,
    load_simulation_checkpoint,
    save_npz_trajectory,
    save_simulation_checkpoint,
    trajectory_record_from_result,
)
from mlx_atomistic.md import (
    LangevinThermostat,
    MonteCarloBarostat,
    RuntimeReporter,
    SimulationConfig,
    _NPTHotSegmentCarry,
    _NVTSegmentCarry,
    _prng_key_from_words,
    _prng_key_to_words,
    _simulate_npt,
    _simulate_nvt,
    missing_analytic_virial_support,
)
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.mm import MMSystem
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.pme import (
    PME_SUPPORTED_ASSIGNMENT_ORDERS,
    PMEConfig,
    pme_readiness_report,
)
from mlx_atomistic.prep.gpcrmd import (
    GPCRMD_IMPORT_REPORT_NAME,
    GPCRmdInspectionError,
    GPCRmdTargetError,
    attempt_gpcrmd_prepared_artifact_import,
    write_gpcrmd_import_report,
)
from mlx_atomistic.prep.io import (
    JSON_NAME,
    NPZ_ARRAY_NAMES,
    NPZ_NAME,
    OPTIONAL_NPZ_ARRAY_DEFAULTS,
    load_prepared_system,
    write_view_pdb,
)
from mlx_atomistic.prep.schema import (
    PreparedSystem,
    PreparedSystemMetadata,
    center_of_mass_motion_interval,
)
from mlx_atomistic.protocols import (
    MinimizeThenNVTProtocol,
    ProtocolCompatibilityError,
    protocol_readiness_report,
    run_minimize_then_nvt,
    validate_md_protocol_request,
)
from mlx_atomistic.runtime import get_platform_boundary_report
from mlx_atomistic.steering import SteeredCOMBiasPotential, simulate_steered_nvt
from mlx_atomistic.topology import DEFAULT_EAGER_NONBONDED_PAIR_LIMIT
from mlx_atomistic.trajectory_adapters import _StreamingXTCReporter
from mlx_atomistic.units import (
    ATM_TO_KJ_PER_MOL_ANGSTROM3,
    ATM_TO_KJ_PER_MOL_NM3,
    MDUnitSystem,
)

TRAJECTORY_NAME = "trajectory.npz"
STEERED_TRAJECTORY_NAME = "steered_trajectory.npz"
GPCRMD_RUN_REPORT_NAME = "gpcrmd_mlx_run_report.json"
PRESSURE_DIAGNOSTIC_ATOM_LIMIT = 50_000
_PROTOCOL_OVERRIDE_FIELDS = frozenset(
    {
        "ensemble",
        "proof_mode",
        "barostat",
        "npt_barostat",
        "membrane_barostat",
    }
)
# The fixed-cell task cache changed the short-run optimum, but the decisive
# matched 750-step JAC run remained faster at 5.5 A (18.036 versus 18.472 s at
# 4.0 A) because it rebuilt 15 fewer times. Both runs preserved cutoff physics.
GPCRMD_NEIGHBOR_SKIN = 5.5
DEFAULT_LONG_CUTOFF_NEIGHBOR_SKIN = 3.5
GPCRMD_NEIGHBOR_WORKERS = max(1, min(8, os.cpu_count() or 1))
_PRODUCTION_ACCELERATED_PME_MIN_ATOMS = 2_000
_PRODUCTION_ACCELERATED_PME_MIN_CUTOFF = 6.0
_PRODUCTION_ACCELERATED_PME_MAX_CUTOFF = 15.0
_NPT_ACCELERATED_PME_BOX_MARGIN_FACTOR = 1.10
_CHECKPOINT_NEIGHBOR_BACKENDS = frozenset(
    {
        "auto",
        "periodic_cell_list",
        "mlx_dense_pairs",
        "mlx_cell_pairs",
        "mlx_cell_blocks",
        "mlx_cell_tiles",
        "mlx_interaction32",
    }
)


def _artifact_from_prepared_system(
    prepared: PreparedSystem,
    *,
    require_production: bool,
    base_dir: Path | None = None,
) -> PreparedMLXArtifact:
    prepared.validate()
    metadata = prepared.metadata.to_json_dict()
    arrays: dict[str, np.ndarray] = {
        name: np.asarray(getattr(prepared, name)) for name in NPZ_ARRAY_NAMES
    }
    for name in OPTIONAL_NPZ_ARRAY_DEFAULTS:
        arrays[name] = np.asarray(getattr(prepared, name))
    metadata["compatibility_report"] = normalize_compatibility_report(
        metadata.get("compatibility_report", {}),
        source=metadata.get("source", {}),
        parameter_source=str(metadata.get("parameter_source", "")),
        arrays=arrays,
    )
    unit_system = validate_mlx_compatibility(
        metadata,
        require_production=require_production,
        arrays=arrays,
    )
    return PreparedMLXArtifact(
        base_dir=Path(".") if base_dir is None else Path(base_dir),
        metadata=metadata,
        arrays=arrays,
        unit_system=unit_system,
    )


def _prepared_system_from_artifact(artifact: PreparedMLXArtifact) -> PreparedSystem:
    """Build a validated PreparedSystem in memory from an already-loaded artifact."""

    metadata = PreparedSystemMetadata.from_json_dict(artifact.metadata)
    payload = {name: np.asarray(artifact.arrays[name]) for name in NPZ_ARRAY_NAMES}
    for name, default_factory in OPTIONAL_NPZ_ARRAY_DEFAULTS.items():
        payload[name] = (
            np.asarray(artifact.arrays[name]) if name in artifact.arrays else default_factory()
        )
    prepared = PreparedSystem(metadata=metadata, **payload)
    prepared.validate()
    return prepared


_FFT_LEGAL_PRIME_FACTORS = (2, 3, 5, 7, 11, 13)
_DEFAULT_PME_CHARGE_TOLERANCE = 1.0e-4


@dataclass(frozen=True)
class PreparedSimulationBundle:
    """Pair an `MMSystem` with its force terms, constraints, and integration units.

    For molecular NPT, pass `molecule_ids=bundle.system.molecule_ids` to
    `simulate_npt` so the barostat rescales molecule centers.
    """

    system: MMSystem
    force_terms: tuple[Any, ...]
    constraints: Any | None
    unit_system: MDUnitSystem | None

    def simulation_config(
        self,
        *,
        dt: float,
        steps: int = 100,
        **kwargs: Any,
    ) -> SimulationConfig:
        """Construct a `SimulationConfig` pre-populated with physical MD unit scales."""

        kinetic_scale = 1.0 if self.unit_system is None else self.unit_system.kinetic_energy_scale
        accel_scale = (
            1.0 if self.unit_system is None else self.unit_system.force_to_acceleration_scale
        )
        boltzmann = 1.0 if self.unit_system is None else self.unit_system.boltzmann_constant
        config_kwargs: dict[str, Any] = {
            "dt": dt,
            "steps": steps,
            "kinetic_energy_scale": kinetic_scale,
            "force_to_acceleration_scale": accel_scale,
            "boltzmann_constant": boltzmann,
            "virtual_sites": self.system.virtual_sites,
        }
        config_kwargs.update(kwargs)
        return SimulationConfig(**config_kwargs)


def _fft_legal_pme_dimension(minimum: int) -> int:
    candidate = max(4, int(minimum))
    while True:
        unfactored = candidate
        for factor in _FFT_LEGAL_PRIME_FACTORS:
            while unfactored > 1 and unfactored % factor == 0:
                unfactored //= factor
        if unfactored == 1:
            return candidate
        candidate += 1


def _validated_orthorhombic_box_lengths(prepared: PreparedSystem) -> np.ndarray:
    cell_matrix = np.asarray(prepared.cell_matrix, dtype=np.float32)
    cell_lengths = np.asarray(prepared.cell_lengths, dtype=np.float32)
    if cell_matrix.size != 0:
        if cell_matrix.shape != (3, 3) or not np.all(np.isfinite(cell_matrix)):
            msg = "configure_prepared_pme requires a finite (3, 3) cell_matrix"
            raise ValueError(msg)
        determinant = float(np.linalg.det(cell_matrix.astype(np.float64)))
        if not np.isfinite(determinant) or determinant <= 0.0:
            msg = "configure_prepared_pme requires a positive cell_matrix determinant"
            raise ValueError(msg)
        diagonal = np.diag(cell_matrix)
        off_diagonal = cell_matrix - np.diag(diagonal)
        if not np.allclose(off_diagonal, 0.0, atol=1.0e-7) or np.any(diagonal <= 0.0):
            msg = "configure_prepared_pme requires an orthorhombic periodic cell"
            raise ValueError(msg)
        resolved = diagonal.astype(np.float64)
        if cell_lengths.size != 0 and (
            cell_lengths.shape != (3,)
            or not np.allclose(cell_lengths, resolved, rtol=1.0e-5, atol=1.0e-5)
        ):
            msg = "prepared cell_lengths do not match cell_matrix diagonal lengths"
            raise ValueError(msg)
        return resolved
    if (
        cell_lengths.shape == (3,)
        and np.all(np.isfinite(cell_lengths))
        and np.all(cell_lengths > 0.0)
    ):
        return cell_lengths.astype(np.float64)
    msg = "configure_prepared_pme requires a periodic system with positive cell_lengths"
    raise ValueError(msg)


def configure_prepared_pme(
    prepared: PreparedSystem,
    *,
    cutoff: float = 9.0,
    ewald_error_tolerance: float = 5e-4,
    alpha: float | None = None,
    grid_shape: tuple[int, int, int] | None = None,
    interpolation_order: int = 4,
) -> PreparedSystem:
    """Populate PME arrays and compatibility metadata on a periodic `PreparedSystem`."""

    box_lengths = _validated_orthorhombic_box_lengths(prepared)
    cutoff_value = float(cutoff)
    if not math.isfinite(cutoff_value) or cutoff_value <= 0.0:
        msg = "PME cutoff must be finite and positive"
        raise ValueError(msg)
    max_cutoff = 0.5 * float(np.min(box_lengths))
    if cutoff_value > max_cutoff + 1.0e-7:
        msg = (
            f"PME cutoff {cutoff_value:g} exceeds half the minimum periodic box length "
            f"{max_cutoff:g}"
        )
        raise ValueError(msg)
    tol_value = float(ewald_error_tolerance)
    if not math.isfinite(tol_value) or tol_value <= 0.0 or tol_value >= 0.5:
        msg = "ewald_error_tolerance must be finite and strictly between 0 and 0.5"
        raise ValueError(msg)

    resolved_alpha = (
        math.sqrt(-math.log(2.0 * tol_value)) / cutoff_value if alpha is None else float(alpha)
    )
    if not math.isfinite(resolved_alpha) or resolved_alpha <= 0.0:
        msg = "PME alpha must be finite and positive"
        raise ValueError(msg)

    if grid_shape is None:
        mesh_scale = 2.0 * resolved_alpha / (3.0 * tol_value**0.2)
        resolved_grid_shape = (
            _fft_legal_pme_dimension(max(6, int(math.ceil(mesh_scale * float(box_lengths[0]))))),
            _fft_legal_pme_dimension(max(6, int(math.ceil(mesh_scale * float(box_lengths[1]))))),
            _fft_legal_pme_dimension(max(6, int(math.ceil(mesh_scale * float(box_lengths[2]))))),
        )
    else:
        if len(grid_shape) != 3:
            msg = "grid_shape must contain exactly three dimensions"
            raise ValueError(msg)
        checked_dims: list[int] = []
        for dim in grid_shape:
            if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)):
                msg = f"grid_shape entries must be integers, got {dim!r}"
                raise ValueError(msg)
            checked_dims.append(int(dim))
        resolved_grid_shape = (checked_dims[0], checked_dims[1], checked_dims[2])

    charges_f32 = np.asarray(prepared.charges, dtype=np.float32)
    net_charge = float(np.sum(charges_f32, dtype=np.float64)) if charges_f32.size else 0.0
    effective_charge_tol = float(np.float32(_DEFAULT_PME_CHARGE_TOLERANCE))
    background_policy = (
        "reject_non_neutral"
        if abs(net_charge) <= effective_charge_tol
        else "uniform_neutralizing_plasma"
    )
    pme_cfg = PMEConfig(
        mesh_shape=resolved_grid_shape,
        alpha=resolved_alpha,
        real_cutoff=cutoff_value,
        assignment_order=interpolation_order,
        charge_tolerance=_DEFAULT_PME_CHARGE_TOLERANCE,
        deconvolve_assignment=True,
        background_policy=background_policy,
    )

    report = dict(prepared.metadata.compatibility_report)
    report.pop("electrostatics", None)
    supported_terms = list(report.get("supported_terms", ()))
    if "pme" not in supported_terms:
        supported_terms.append("pme")
    required_terms = list(report.get("required_terms", supported_terms))
    if "pme" not in required_terms:
        required_terms.append("pme")
    report.update(
        {
            "periodic_box_present": True,
            "electrostatics_model": "pme",
            "supported_terms": supported_terms,
            "required_terms": required_terms,
        }
    )
    pme_config_payload = {
        "mesh_shape": list(pme_cfg.mesh_shape),
        "alpha": float(pme_cfg.alpha),
        "real_cutoff": cutoff_value,
        "assignment_order": int(pme_cfg.assignment_order),
        "charge_tolerance": float(pme_cfg.charge_tolerance),
        "deconvolve_assignment": bool(pme_cfg.deconvolve_assignment),
        "background_policy": pme_cfg.background_policy,
        "ewald_error_tolerance": tol_value,
    }
    protocol_metadata = dict(prepared.metadata.protocol_metadata)
    nonbonded_protocol = dict(protocol_metadata.get("nonbonded", {}))
    nonbonded_protocol["cutoff"] = cutoff_value
    protocol_metadata["nonbonded"] = nonbonded_protocol
    pme_protocol = dict(protocol_metadata.get("pme", {}))
    pme_protocol["ewald_error_tolerance"] = tol_value
    protocol_metadata["pme"] = pme_protocol

    updated_metadata = replace(
        prepared.metadata,
        compatibility_report=report,
        pme_config=pme_config_payload,
        protocol_metadata=protocol_metadata,
    )
    updated_cell_lengths = (
        np.asarray(prepared.cell_lengths, dtype=np.float32)
        if np.asarray(prepared.cell_lengths).size == 3
        else box_lengths.astype(np.float32)
    )
    updated = replace(
        prepared,
        metadata=updated_metadata,
        cell_lengths=updated_cell_lengths,
        pme_mesh_shape=np.asarray(pme_cfg.mesh_shape, dtype=np.int32),
        pme_alpha=np.asarray([pme_cfg.alpha], dtype=np.float32),
        pme_real_cutoff=np.asarray([cutoff_value], dtype=np.float32),
        pme_assignment_order=np.asarray([pme_cfg.assignment_order], dtype=np.int32),
        pme_charge_tolerance=np.asarray([pme_cfg.charge_tolerance], dtype=np.float32),
        pme_deconvolve_assignment=np.asarray([pme_cfg.deconvolve_assignment], dtype=bool),
        pme_background_policy=np.asarray([pme_cfg.background_policy], dtype=str),
    )
    updated.validate()
    _artifact_from_prepared_system(updated, require_production=False)
    return updated


def build_mlx_simulation_bundle(
    prepared: PreparedSystem,
    *,
    restraint_k: float = 0.0,
    require_production: bool = False,
    constraint_max_iterations: int = 20,
) -> PreparedSimulationBundle:
    """Build an `MMSystem`, force terms, constraints, and physical unit bundle."""

    artifact = _artifact_from_prepared_system(
        prepared,
        require_production=require_production,
    )
    # Legacy inputs can declare physical units without the compatibility flag.
    # Resolve them before constructing Coulomb terms and binding their PME plans.
    if artifact.unit_system is None:
        try:
            units = MDUnitSystem.from_metadata(prepared.metadata.units)
        except ValueError:
            pass  # Reduced-unit examples have no physical MDUnitSystem.
        else:
            artifact = replace(artifact, unit_system=units)
    system, terms, constraints = build_mlx_system_from_artifact(
        artifact,
        restraint_k=restraint_k,
        constraint_max_iterations=constraint_max_iterations,
    )
    if system.cell is not None:
        force_terms = _bind_initial_pme_plans(
            terms,
            system.cell,
            require_production=True,
        )
    else:
        force_terms = tuple(terms)
    return PreparedSimulationBundle(
        system=system,
        force_terms=force_terms,
        constraints=constraints,
        unit_system=artifact.unit_system,
    )


def build_mlx_system(
    prepared: PreparedSystem,
    *,
    restraint_k: float = 0.0,
    require_production: bool = False,
    receptor_mass_scale: float | None = None,
    constraint_max_iterations: int = 20,
):
    """Convert a prepared artifact into an MLX system and supported force terms.

    `receptor_mass_scale` is accepted for backward compatibility with older
    notebook demos. Production MD should keep physical masses unchanged.
    """

    if receptor_mass_scale not in {None, 1.0}:
        msg = "receptor_mass_scale is not supported for production MLX artifacts"
        raise ValueError(msg)
    artifact = _artifact_from_prepared_system(
        prepared,
        require_production=require_production,
    )
    system, terms, _ = build_mlx_system_from_artifact(
        artifact,
        restraint_k=restraint_k,
        constraint_max_iterations=constraint_max_iterations,
    )
    return system, tuple(terms)


def initialize_velocities(
    prepared: PreparedSystem,
    masses: np.ndarray,
    *,
    temperature: float,
    seed: int | None,
    kinetic_energy_scale: float = 1.0,
    boltzmann_constant: float = 1.0,
) -> np.ndarray:
    """Create deterministic Maxwell-like velocities if none are stored."""

    velocities = np.asarray(prepared.velocities, dtype=np.float32).copy()
    if not np.allclose(velocities, 0.0) or temperature <= 0.0:
        return velocities

    rng = np.random.default_rng(seed)
    dynamic_mask = np.ones((prepared.atom_count,), dtype=bool)
    variance = (
        boltzmann_constant
        * temperature
        / (kinetic_energy_scale * np.maximum(masses[dynamic_mask], 1e-6))
    )
    random_velocities = rng.normal(
        0.0,
        1.0,
        size=(int(np.count_nonzero(dynamic_mask)), 3),
    )
    velocities[dynamic_mask] = random_velocities * np.sqrt(variance)[:, None]
    total_mass = float(np.sum(masses[dynamic_mask]))
    com_velocity = (
        np.sum(velocities[dynamic_mask] * masses[dynamic_mask, None], axis=0) / total_mass
    )
    velocities[dynamic_mask] -= com_velocity
    return velocities.astype(np.float32)


def _initialize_system_velocities(
    system,
    masses: np.ndarray,
    *,
    temperature: float,
    seed: int | None,
    kinetic_energy_scale: float = 1.0,
    boltzmann_constant: float = 1.0,
) -> np.ndarray:
    velocities = np.asarray(system.velocities, dtype=np.float32).copy()
    if not np.allclose(velocities, 0.0) or temperature <= 0.0:
        return velocities

    rng = np.random.default_rng(seed)
    dynamic_mask = np.ones((len(masses),), dtype=bool)
    variance = (
        boltzmann_constant
        * temperature
        / (kinetic_energy_scale * np.maximum(masses[dynamic_mask], 1e-6))
    )
    random_velocities = rng.normal(
        0.0,
        1.0,
        size=(int(np.count_nonzero(dynamic_mask)), 3),
    )
    velocities[dynamic_mask] = random_velocities * np.sqrt(variance)[:, None]
    total_mass = float(np.sum(masses[dynamic_mask]))
    com_velocity = (
        np.sum(velocities[dynamic_mask] * masses[dynamic_mask, None], axis=0) / total_mass
    )
    velocities[dynamic_mask] -= com_velocity
    return velocities.astype(np.float32)


def _simulation_config_with_virtual_sites(*, virtual_sites=None, **kwargs) -> SimulationConfig:
    return SimulationConfig(virtual_sites=virtual_sites, **kwargs)


def _npt_sampled_frame_count(
    result: Any,
    *,
    retain_sampled_frames: bool,
) -> int:
    """Return the emitted NPT sample frame count for cell-history cursor updates."""

    retained_frames = int(np.asarray(result.cell_history).shape[0])
    barostat_metadata = getattr(result, "barostat_metadata", None) or {}
    recorded = barostat_metadata.get("sampled_frame_count")
    if retain_sampled_frames:
        if recorded is not None and int(recorded) != retained_frames:
            msg = (
                "NPT barostat_metadata sampled_frame_count does not match "
                "retained cell_history frame count"
            )
            raise ValueError(msg)
        return retained_frames
    if recorded is None:
        return retained_frames
    return int(recorded)


class _VirtualSiteForceAdapter:
    name = "virtual_site_force_adapter"
    supports_virial = True

    def __init__(self, force_terms, virtual_sites):
        self.force_terms = tuple(force_terms)
        self.virtual_sites = virtual_sites

    def energy_forces(self, positions, cell=None, pairs=None):
        del pairs
        eval_positions = self.virtual_sites.extend_positions(positions)
        total = mx.array(0.0, dtype=mx.float32)
        total_forces = mx.zeros_like(eval_positions)
        for term in self.force_terms:
            energy, forces = term.energy_forces(eval_positions, cell=cell, pairs=None)
            total = total + energy
            total_forces = total_forces + forces
        return total, self.virtual_sites.redistribute_forces(total_forces, eval_positions)


def _run_virtual_site_minimize_then_nvt(
    positions,
    velocities,
    masses,
    force_terms,
    *,
    protocol: MinimizeThenNVTProtocol,
    virtual_sites,
    cell,
    constraints,
    unit_system,
    neighbor_manager=None,
    pressure_diagnostics=True,
    reporters=None,
    segment_carry: _NVTSegmentCarry | None = None,
):
    simulation_units = {}
    if unit_system is not None:
        simulation_units = {
            "kinetic_energy_scale": unit_system.kinetic_energy_scale,
            "force_to_acceleration_scale": unit_system.force_to_acceleration_scale,
            "boltzmann_constant": unit_system.boltzmann_constant,
        }
    minimized = minimize_energy(
        positions,
        _VirtualSiteForceAdapter(force_terms, virtual_sites),
        cell=cell,
        max_steps=protocol.minimize_steps,
        step_size=protocol.minimize_step_size,
        force_tolerance=protocol.force_tolerance,
        neighbor_manager=neighbor_manager,
    )
    thermostat = LangevinThermostat(
        temperature=protocol.temperature,
        friction=protocol.friction,
        seed=protocol.seed,
    )
    start_positions = minimized.positions
    start_velocities = velocities
    if constraints is not None:
        start_positions, _ = constraints.apply_positions(start_positions, masses, cell)
        start_velocities = constraints.apply_velocities(
            start_positions,
            start_velocities,
            masses,
            cell,
        )
    start_velocities = _project_and_rescale_velocities(
        np.asarray(start_velocities, dtype=np.float32),
        positions=np.asarray(start_positions, dtype=np.float32),
        masses=masses,
        constraints=None,
        cell=cell,
        temperature=protocol.temperature,
        kinetic_energy_scale=simulation_units.get("kinetic_energy_scale", 1.0),
        boltzmann_constant=simulation_units.get("boltzmann_constant", 1.0),
    )
    active_carry = _NVTSegmentCarry() if segment_carry is None else segment_carry
    if protocol.equilibration_steps > 0:
        equilibration = _simulate_nvt(
            start_positions,
            start_velocities,
            masses=masses,
            cell=cell,
            force_terms=force_terms,
            neighbor_manager=neighbor_manager,
            config=SimulationConfig(
                dt=protocol.dt,
                steps=protocol.equilibration_steps,
                sample_interval=max(1, protocol.equilibration_steps),
                diagnostic_interval=max(1, protocol.equilibration_steps),
                compile_force_evaluator=protocol.compile_force_evaluator,
                retain_sampled_frames=False,
                retain_diagnostics=False,
                pressure_diagnostics=pressure_diagnostics,
                virtual_sites=virtual_sites,
                center_of_mass_motion_interval=protocol.center_of_mass_motion_interval,
                **simulation_units,
            ),
            thermostat=thermostat,
            constraints=constraints,
            segment_carry=active_carry,
        )
        start_positions = equilibration.final_state.positions
        start_velocities = equilibration.final_state.velocities
    production_thermostat = LangevinThermostat(
        temperature=protocol.temperature,
        friction=protocol.friction,
        seed=protocol.seed,
        rng_step_offset=protocol.equilibration_steps,
    )
    production = _simulate_nvt(
        start_positions,
        start_velocities,
        masses=masses,
        cell=cell,
        force_terms=force_terms,
        neighbor_manager=neighbor_manager,
        config=SimulationConfig(
            dt=protocol.dt,
            steps=protocol.production_steps,
            sample_interval=protocol.sample_interval,
            diagnostic_interval=protocol.diagnostic_interval,
            compile_force_evaluator=protocol.compile_force_evaluator,
            retain_sampled_frames=protocol.retain_sampled_frames,
            retain_diagnostics=protocol.retain_diagnostics,
            pressure_diagnostics=pressure_diagnostics,
            virtual_sites=virtual_sites,
            center_of_mass_motion_interval=protocol.center_of_mass_motion_interval,
            **simulation_units,
        ),
        thermostat=production_thermostat,
        constraints=constraints,
        reporters=reporters,
        segment_carry=active_carry,
    )
    return SimpleNamespace(minimization=minimized, equilibration=None, production=production)


def _temperature_degrees_of_freedom(atom_count: int, constraint_count: int) -> int:
    dof = 3 * int(atom_count) - int(constraint_count)
    if atom_count > 1:
        dof -= 3
    return max(1, dof)


def _project_and_rescale_velocities(
    velocities: np.ndarray,
    *,
    positions: np.ndarray,
    masses: np.ndarray,
    constraints,
    cell,
    temperature: float,
    kinetic_energy_scale: float,
    boltzmann_constant: float,
    rescale: bool = True,
) -> np.ndarray:
    if constraints is not None:
        velocities = np.asarray(
            constraints.apply_velocities(positions, velocities, masses, cell),
            dtype=np.float32,
        )
    if temperature <= 0.0 or not rescale:
        return velocities.astype(np.float32)
    constraint_count = 0 if constraints is None else int(constraints.pairs.shape[0])
    dof = _temperature_degrees_of_freedom(len(masses), constraint_count)
    current_ke = kinetic_energy_scale * 0.5 * float(np.sum(masses[:, None] * velocities**2))
    target_ke = 0.5 * dof * boltzmann_constant * temperature
    if current_ke <= 0.0 or target_ke <= 0.0:
        return velocities.astype(np.float32)
    velocities = velocities * np.sqrt(target_ke / current_ke)
    return velocities.astype(np.float32)


def _default_production_neighbor_skin(cutoff: float | None) -> float:
    """Return the default neighbor skin for a nonbonded cutoff in Angstrom."""

    if cutoff is not None and math.isfinite(float(cutoff)) and float(cutoff) >= 10.0:
        return DEFAULT_LONG_CUTOFF_NEIGHBOR_SKIN
    return GPCRMD_NEIGHBOR_SKIN


def _resolve_run_neighbor_skin(
    neighbor_skin: float | None,
    force_terms,
) -> float:
    """Resolve an explicit or cutoff-aware default neighbor skin for ``run_mlx``."""

    if neighbor_skin is not None:
        skin_value = float(neighbor_skin)
        if not np.isfinite(skin_value) or skin_value < 0.0:
            msg = "neighbor_skin must be finite and non-negative"
            raise ValueError(msg)
        return skin_value
    cutoffs: list[float] = []
    for term in force_terms:
        cutoff = getattr(term, "cutoff", None)
        if cutoff is None:
            continue
        cutoff_value = float(cutoff)
        if math.isfinite(cutoff_value) and cutoff_value > 0.0:
            cutoffs.append(cutoff_value)
    reference_cutoff = max(cutoffs) if cutoffs else None
    return _default_production_neighbor_skin(reference_cutoff)


def _merge_reporters(
    user_reporters: RuntimeReporter | list[RuntimeReporter] | tuple[RuntimeReporter, ...] | None,
    extra_reporters: list[RuntimeReporter],
) -> tuple[RuntimeReporter, ...] | None:
    """Combine user-supplied reporters with internal streaming reporters."""

    merged: list[RuntimeReporter] = []
    if user_reporters is not None:
        if isinstance(user_reporters, (list, tuple)):
            merged.extend(user_reporters)
        else:
            merged.append(user_reporters)
    merged.extend(extra_reporters)
    return tuple(merged) if merged else None


def _production_accelerated_pme_eligible(
    system,
    lazy_terms,
    *,
    fixed_cell: bool = True,
    neighbor_skin: float,
    require_npt_margin: bool = True,
) -> bool:
    """Return whether a periodic GPU PME workload qualifies for accelerated kernels."""

    if "gpu" not in str(mx.default_device()).lower():
        return False
    cell = getattr(system, "cell", None)
    if cell is None or not cell.is_orthorhombic:
        return False
    if not np.isfinite(neighbor_skin) or float(neighbor_skin) <= 0.0:
        return False
    pme_terms = tuple(term for term in lazy_terms if getattr(term, "electrostatics", None) == "pme")
    if not pme_terms:
        return False
    topology = getattr(pme_terms[0], "topology", None)
    atom_count = int(getattr(topology, "n_atoms", 0))
    positions = getattr(system, "positions", None)
    if positions is not None and getattr(positions, "ndim", 0) == 2:
        atom_count = int(positions.shape[0])
    if atom_count < _PRODUCTION_ACCELERATED_PME_MIN_ATOMS:
        return False
    min_box_length = float(np.min(np.asarray(cell.lengths, dtype=np.float32)))
    if not math.isfinite(min_box_length) or min_box_length <= 0.0:
        return False
    box_margin = (
        1.0 if (fixed_cell or not require_npt_margin) else _NPT_ACCELERATED_PME_BOX_MARGIN_FACTOR
    )
    for term in pme_terms:
        config = getattr(term, "pme_config", None)
        nbfix_pairs = getattr(term, "nbfix_pairs", None)
        has_atom_pair_nbfix = bool(nbfix_pairs is not None and int(nbfix_pairs.shape[0]) > 0)
        raw_cutoff = getattr(term, "cutoff", None)
        cutoff = float("nan") if raw_cutoff is None else float(raw_cutoff)
        real_cutoff = None if config is None else getattr(config, "real_cutoff", None)
        search_radius = cutoff + float(neighbor_skin)
        if (
            has_atom_pair_nbfix
            or config is None
            or real_cutoff is None
            or int(getattr(config, "assignment_order", 0)) not in PME_SUPPORTED_ASSIGNMENT_ORDERS
            or not math.isfinite(cutoff)
            or cutoff < _PRODUCTION_ACCELERATED_PME_MIN_CUTOFF
            or cutoff > _PRODUCTION_ACCELERATED_PME_MAX_CUTOFF
            or 2.0 * search_radius * box_margin >= min_box_length - 1.0e-4
            or not np.isclose(
                cutoff,
                float(real_cutoff),
                rtol=1e-6,
                atol=1e-7,
            )
        ):
            return False
    return True


def _production_neighbor_manager(
    system,
    force_terms,
    *,
    require_production: bool,
    fixed_cell: bool = True,
    neighbor_skin: float | None = None,
    neighbor_check_interval: int = 1,
    recorded_backend: str | None = None,
) -> NeighborListManager | None:
    if not require_production:
        return None
    lazy_terms = []
    for term in force_terms:
        topology = getattr(term, "topology", None)
        if topology is None or getattr(topology, "nonbonded_pair_policy", None) != "lazy":
            continue
        lazy_terms.append(term)
    if not lazy_terms:
        return None
    if system.cell is None:
        msg = "large GPCRmd runs require periodic cell-list neighbors"
        raise ValueError(msg)

    cutoffs: list[float] = []
    uses_pme = False
    for term in lazy_terms:
        cutoff = getattr(term, "cutoff", None)
        electrostatics = getattr(term, "electrostatics", "cutoff")
        if cutoff is None:
            msg = "large GPCRmd runs require a finite nonbonded cutoff"
            raise ValueError(msg)
        cutoff_value = float(cutoff)
        if not np.isfinite(cutoff_value) or cutoff_value <= 0.0:
            msg = "large GPCRmd runs require a finite positive nonbonded cutoff"
            raise ValueError(msg)
        cutoffs.append(cutoff_value)
        if electrostatics not in {"cutoff", "pme"}:
            msg = (
                "large GPCRmd runs require cutoff or PME compact neighbors; "
                f"got electrostatics={electrostatics!r}"
            )
            raise ValueError(msg)
        if electrostatics == "pme":
            uses_pme = True
            pme_config = getattr(term, "pme_config", None)
            if pme_config is None or pme_config.real_cutoff is None:
                msg = "production PME neighbors require pme_config.real_cutoff"
                raise ValueError(msg)
            if not np.isclose(
                cutoff_value,
                float(pme_config.real_cutoff),
                rtol=1e-6,
                atol=1e-7,
            ):
                msg = "production PME cutoff must match the nonbonded cutoff"
                raise ValueError(msg)
            heights = np.asarray(system.cell.perpendicular_heights, dtype=np.float64)
            if cutoff_value >= 0.5 * float(np.min(heights)):
                msg = (
                    "production PME cutoff must be smaller than half the minimum "
                    "perpendicular cell height"
                )
                raise ValueError(msg)
    reference_cutoff = cutoffs[0]
    if any(not np.isclose(value, reference_cutoff, rtol=1e-6, atol=1e-7) for value in cutoffs[1:]):
        msg = "production compact-neighbor force terms require one shared cutoff"
        raise ValueError(msg)
    resolved_skin = (
        _default_production_neighbor_skin(reference_cutoff)
        if neighbor_skin is None
        else float(neighbor_skin)
    )
    accelerated_pme_eligible = uses_pme and _production_accelerated_pme_eligible(
        system,
        lazy_terms,
        fixed_cell=fixed_cell,
        neighbor_skin=resolved_skin,
        require_npt_margin=(recorded_backend is None),
    )
    pme_terms = tuple(term for term in lazy_terms if getattr(term, "electrostatics", None) == "pme")
    interaction32_term = pme_terms[0] if len(pme_terms) == 1 else None
    system_positions = getattr(system, "positions", None)
    system_atom_count = (
        int(system_positions.shape[0]) if getattr(system_positions, "ndim", 0) == 2 else 0
    )
    interaction32_topology = getattr(interaction32_term, "topology", None)
    interaction32_eligible = bool(
        accelerated_pme_eligible
        and len(lazy_terms) == 1
        and interaction32_term is not None
        and getattr(interaction32_term, "pme_plan", None) is not None
        and getattr(interaction32_term, "_aligned_lj_exclusion_pairs", None) is not None
        and getattr(interaction32_term, "_aligned_lj_one_four_pairs", None) is not None
        and int(getattr(interaction32_topology, "n_atoms", 0)) == system_atom_count
        and callable(getattr(interaction32_term, "_prepare_interaction32_force_binding", None))
    )
    selected_backend = (
        "mlx_interaction32"
        if interaction32_eligible
        else (
            "mlx_cell_tiles"
            if accelerated_pme_eligible
            else (
                "periodic_cell_list"
                if (uses_pme and not system.cell.is_orthorhombic)
                else ("mlx_cell_pairs" if uses_pme else "auto")
            )
        )
    )
    if recorded_backend is not None:
        if recorded_backend not in _CHECKPOINT_NEIGHBOR_BACKENDS:
            msg = f"resume checkpoint has unsupported neighbor backend {recorded_backend!r}"
            raise ValueError(msg)
        if recorded_backend == "mlx_cell_tiles" and not accelerated_pme_eligible:
            msg = "resume checkpoint tile backend is outside the current production envelope"
            raise ValueError(msg)
        if recorded_backend == "mlx_interaction32" and not interaction32_eligible:
            msg = (
                "resume checkpoint Interaction32 backend is outside the current production envelope"
            )
            raise ValueError(msg)
        selected_backend = recorded_backend
    interaction32_exclusion_pairs = (
        getattr(interaction32_term, "_aligned_lj_exclusion_pairs", ())
        if selected_backend == "mlx_interaction32"
        else ()
    )
    interaction32_one_four_pairs = (
        getattr(interaction32_term, "_aligned_lj_one_four_pairs", ())
        if selected_backend == "mlx_interaction32"
        else ()
    )
    return NeighborListManager(
        system.cell,
        cutoff=reference_cutoff,
        skin=resolved_skin,
        check_interval=neighbor_check_interval,
        sort_pairs=False,
        max_workers=GPCRMD_NEIGHBOR_WORKERS,
        backend=selected_backend,
        displacement_check_backend="mlx_scalar",
        interaction32_exclusion_pairs=interaction32_exclusion_pairs,
        interaction32_one_four_pairs=interaction32_one_four_pairs,
    )


def _bind_initial_pme_plans(
    force_terms,
    cell,
    *,
    require_production: bool,
):
    terms = tuple(force_terms)
    pme_terms = tuple(term for term in terms if getattr(term, "electrostatics", None) == "pme")
    if not require_production or not pme_terms:
        return terms
    if cell is None:
        msg = "production PME execution plan requires a periodic cell"
        raise ValueError(msg)

    bound_terms = []
    for term in terms:
        if getattr(term, "electrostatics", None) != "pme":
            bound_terms.append(term)
            continue
        existing_plan = getattr(term, "pme_plan", None)
        if existing_plan is not None:
            existing_plan.validate(
                cell,
                config=getattr(term, "pme_config", None),
                coulomb_constant=float(getattr(term, "coulomb_constant", 1.0)),
            )
            bound_terms.append(term)
            continue
        binder = getattr(term, "bind_pme_plan", None)
        if not callable(binder):
            msg = "production PME force term does not expose bind_pme_plan"
            raise TypeError(msg)
        bound_terms.append(binder(cell))
    return tuple(bound_terms)


def _pme_execution_plan_diagnostics(force_terms) -> list[dict[str, object]]:
    diagnostics = []
    for term in force_terms:
        plan = getattr(term, "pme_plan", None)
        if plan is None:
            continue
        diagnostics.append(
            {
                "force_term": str(getattr(term, "name", type(term).__name__)),
                **plan.diagnostics,
            }
        )
    return diagnostics


def _rebind_pme_plans_for_cell(force_terms, cell):
    rebound = []
    for term in force_terms:
        if getattr(term, "electrostatics", None) != "pme":
            rebound.append(term)
            continue
        binder = getattr(term, "bind_pme_plan", None)
        if not callable(binder):
            msg = "production PME force term does not expose bind_pme_plan"
            raise TypeError(msg)
        rebound.append(binder(cell))
    return tuple(rebound)


def _checkpoint_cell(cell_payload: np.ndarray | None) -> Cell:
    if cell_payload is None:
        msg = "NPT resume checkpoint requires a periodic cell"
        raise ValueError(msg)
    values = np.asarray(cell_payload, dtype=np.float32)
    if values.shape == (3,):
        return Cell.orthorhombic(values.tolist())
    if values.shape == (3, 3):
        return Cell(values)
    msg = "NPT resume checkpoint cell must have shape (3,) or (3, 3)"
    raise ValueError(msg)


def _constraint_solver_report(
    constraints,
    *,
    requested_max_iterations: int,
) -> dict[str, Any]:
    """Report configured position projection limits for each prepared solver."""

    if constraints is None:
        children = ()
    elif isinstance(constraints, CompositeConstraints):
        children = constraints.constraints
    else:
        children = (constraints,)

    solvers = []
    for child in children:
        if isinstance(child, SettleWaterConstraints):
            solver = "settle"
            limit = None
        elif isinstance(child, _ShakeClusterConstraints):
            solver = "shake_clusters"
            limit = int(child.max_iterations)
        elif isinstance(child, DistanceConstraints):
            solver = "distance"
            limit = int(child.max_iterations)
        else:
            raise TypeError(f"Unknown prepared constraint solver {type(child).__name__}")
        solvers.append(
            {
                "solver": solver,
                "method": "analytic" if limit is None else "iterative",
                "pair_count": int(child.pairs.shape[0]),
                "effective_max_iterations": limit,
            }
        )
    return {
        "requested_max_iterations": int(requested_max_iterations),
        "pair_count": sum(row["pair_count"] for row in solvers),
        "solvers": solvers,
    }


def _runtime_execution_contract(
    force_terms,
    *,
    neighbor_manager: NeighborListManager | None,
    nonbonded_report: dict[str, Any],
    fixed_cell: bool,
) -> dict[str, Any]:
    topologies = {
        id(topology): topology
        for term in force_terms
        if (topology := getattr(term, "topology", None)) is not None
    }
    pair_policies = sorted(
        {
            str(getattr(topology, "nonbonded_pair_policy", "unknown"))
            for topology in topologies.values()
        }
    )
    eager_limits = sorted(
        {getattr(topology, "eager_nonbonded_pair_limit", None) for topology in topologies.values()},
        key=lambda value: -1 if value is None else int(value),
    )
    pme_term_count = sum(getattr(term, "electrostatics", None) == "pme" for term in force_terms)
    representation_kind = nonbonded_report.get("representation_kind")
    backend = nonbonded_report.get("backend")
    fallback_reason = nonbonded_report.get("fallback_reason")
    return {
        "fixed_cell": bool(fixed_cell),
        "topology_pair_policy": (pair_policies[0] if len(pair_policies) == 1 else pair_policies),
        "eager_nonbonded_pair_limit": (eager_limits[0] if len(eager_limits) == 1 else eager_limits),
        "neighbor_backend": backend,
        "neighbor_representation": (
            "NeighborBlocks" if representation_kind == "blocks" else representation_kind
        ),
        "shared_direct_space_neighbors": bool(
            pme_term_count
            and neighbor_manager is not None
            and representation_kind in {"blocks", "interaction32", "pairs", "tiles"}
        ),
        "dense_or_tiled_fallback_used": bool(
            backend in {"dense_all_pairs", "tiled_all_pairs"} or fallback_reason
        ),
        "neighbor_fallback_reason": fallback_reason,
        "pme_force_term_count": pme_term_count,
    }


def _pressure_atm_to_internal(
    pressure_atm: float,
    unit_system: MDUnitSystem | None,
) -> float:
    if unit_system is not None and unit_system.coordinates == "angstrom":
        return pressure_atm * ATM_TO_KJ_PER_MOL_ANGSTROM3
    if unit_system is not None and unit_system.coordinates in {"nanometer", "nm"}:
        return pressure_atm * ATM_TO_KJ_PER_MOL_NM3
    return pressure_atm


def _integration_boundary_sha256(
    state,
    *,
    ensemble: str,
    force_identity: str,
    cell: np.ndarray,
    neighbor_reference_positions,
    neighbor_policy: Mapping[str, Any],
    neighbor_state: Mapping[str, Any],
) -> str:
    """Bind the saved integration force and neighbor cursor to one committed state."""

    digest = hashlib.sha256(
        canonical_json_bytes(
            {
                "schema": f"mlx-atomistic.{ensemble}-boundary.v1",
                "force_identity": force_identity,
                "step": int(state.step),
                "time": float(state.time),
                "neighbor_policy": neighbor_policy,
                "neighbor_state": neighbor_state,
            }
        )
    )
    reference = (
        np.empty((0, 3), dtype=np.float32)
        if neighbor_reference_positions is None
        else neighbor_reference_positions
    )
    for values in (state.positions, state.velocities, state.forces, cell, reference):
        array = np.ascontiguousarray(values)
        digest.update(canonical_json_bytes([array.dtype.str, array.shape]))
        if array.size:
            digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _validate_resume_checkpoint(
    checkpoint,
    *,
    system,
    masses: np.ndarray,
    force_terms,
    fixed_cell: bool,
    dt: float,
    temperature: float,
    friction: float,
    seed: int | None,
    neighbor_skin: float,
    neighbor_check_interval: int,
    hmr_state: dict[str, Any],
    protocol_identity: Mapping[str, Any] | None = None,
    force_identity: str | None = None,
    pressure_atm: float | None = None,
    pressure_internal: float | None = None,
    barostat_interval: int | None = None,
    barostat_mode: str | None = None,
    barostat_axes: tuple[bool, bool, bool] | None = None,
    unit_system: MDUnitSystem | None = None,
) -> None:
    expected_shape = np.asarray(system.positions).shape
    for name in ("positions", "velocities", "forces"):
        values = np.asarray(getattr(checkpoint, name))
        if values.shape != expected_shape:
            msg = (
                f"resume checkpoint {name} shape {values.shape} does not match "
                f"prepared artifact shape {expected_shape}"
            )
            raise ValueError(msg)
        if not np.all(np.isfinite(values)):
            msg = f"resume checkpoint {name} must be finite"
            raise ValueError(msg)
    checkpoint_masses = np.asarray(checkpoint.masses)
    if checkpoint_masses.shape != masses.shape or not np.allclose(
        checkpoint_masses,
        masses,
        rtol=1e-7,
        atol=1e-7,
    ):
        msg = "resume checkpoint masses do not match the prepared artifact"
        raise ValueError(msg)
    if checkpoint.step < 0 or not np.isfinite(checkpoint.time) or checkpoint.time < 0.0:
        msg = "resume checkpoint step/time must be finite and non-negative"
        raise ValueError(msg)
    if protocol_identity is not None:
        checkpoint_protocol_identity = checkpoint.metadata.get("protocol_identity")
        if (
            (checkpoint_protocol_identity is not None or not fixed_cell)
            and checkpoint_protocol_identity != protocol_identity
        ):
            msg = "resume checkpoint protocol identity does not match the requested run"
            raise ValueError(msg)
    if fixed_cell and system.cell is not None:
        if checkpoint.cell is None:
            msg = "fixed-cell resume checkpoint requires the prepared periodic cell"
            raise ValueError(msg)
        expected_cell = np.asarray(
            system.cell.lengths if system.cell.is_orthorhombic else system.cell.matrix,
            dtype=np.float32,
        )
        if not np.array_equal(checkpoint.cell, expected_cell):
            msg = "resume checkpoint cell does not match the fixed prepared cell"
            raise ValueError(msg)
    elif fixed_cell and checkpoint.cell is not None:
        msg = "resume checkpoint cell does not match the non-periodic prepared artifact"
        raise ValueError(msg)
    elif not fixed_cell:
        _checkpoint_cell(checkpoint.cell)
        if checkpoint.cell_history_cursor < 0:
            msg = "NPT resume checkpoint cell-history cursor must be non-negative"
            raise ValueError(msg)
        expected_molecule_ids = (
            np.asarray([], dtype=np.int32)
            if system.molecule_ids is None
            else np.asarray(system.molecule_ids, dtype=np.int32)
        )
        if checkpoint.molecule_ids.shape != expected_molecule_ids.shape or not np.array_equal(
            checkpoint.molecule_ids,
            expected_molecule_ids,
        ):
            msg = "resume checkpoint molecule identity does not match the prepared artifact"
            raise ValueError(msg)
        if not checkpoint.barostat:
            msg = "NPT resume checkpoint requires persistent barostat state"
            raise ValueError(msg)
        barostat_state = checkpoint.barostat
        if (
            barostat_mode is not None
            and "mode" in barostat_state
            and str(barostat_state["mode"]) != str(barostat_mode)
        ):
            msg = "resume checkpoint barostat mode does not match the requested run"
            raise ValueError(msg)
        expected_pressure = (
            pressure_internal
            if pressure_internal is not None
            else (
                None
                if pressure_atm is None
                else _pressure_atm_to_internal(pressure_atm, unit_system)
            )
        )
        if (
            expected_pressure is not None
            and "pressure" in barostat_state
            and not np.isclose(
                float(barostat_state["pressure"]),
                float(expected_pressure),
                rtol=1e-8,
                atol=1e-12,
            )
        ):
            msg = "resume checkpoint barostat pressure does not match the requested run"
            raise ValueError(msg)
        if (
            barostat_interval is not None
            and "interval" in barostat_state
            and int(barostat_state["interval"]) != int(barostat_interval)
        ):
            msg = "resume checkpoint barostat interval does not match the requested run"
            raise ValueError(msg)
        if barostat_axes is not None and "axes" in barostat_state:
            recorded_axes = barostat_state["axes"]
            expected_axes = {
                axis: bool(enabled)
                for axis, enabled in zip(("x", "y", "z"), barostat_axes, strict=True)
            }
            if isinstance(recorded_axes, Mapping):
                axes_match = {
                    axis: bool(recorded_axes.get(axis)) for axis in ("x", "y", "z")
                } == expected_axes
            else:
                axes_match = tuple(bool(item) for item in recorded_axes) == tuple(
                    bool(item) for item in barostat_axes
                )
            if not axes_match:
                msg = "resume checkpoint barostat axes do not match the requested run"
                raise ValueError(msg)
    thermostat = checkpoint.thermostat
    for name, requested in (
        ("temperature", temperature),
        ("friction", friction),
    ):
        if name in thermostat and not np.isclose(
            float(thermostat[name]),
            requested,
            rtol=1e-8,
            atol=1e-10,
        ):
            msg = f"resume checkpoint thermostat {name} does not match the requested run"
            raise ValueError(msg)
    if "seed" in thermostat and thermostat["seed"] != seed:
        msg = "resume checkpoint thermostat seed does not match the requested run"
        raise ValueError(msg)
    rng_step_offset = int(thermostat.get("rng_step_offset", checkpoint.step))
    if rng_step_offset < 0:
        msg = "resume checkpoint thermostat RNG offset must be non-negative"
        raise ValueError(msg)
    neighbor_policy = checkpoint.neighbor_policy
    if "skin" in neighbor_policy and not np.isclose(
        float(neighbor_policy["skin"]),
        neighbor_skin,
        rtol=1e-8,
        atol=1e-10,
    ):
        msg = "resume checkpoint neighbor skin does not match the requested run"
        raise ValueError(msg)
    if (
        "check_interval" in neighbor_policy
        and int(neighbor_policy["check_interval"]) != neighbor_check_interval
    ):
        msg = "resume checkpoint neighbor interval does not match the requested run"
        raise ValueError(msg)
    expected_force_terms = tuple(
        str(getattr(term, "name", type(term).__name__)) for term in force_terms
    )
    if checkpoint.force_terms and checkpoint.force_terms != expected_force_terms:
        msg = "resume checkpoint force terms do not match the prepared artifact"
        raise ValueError(msg)
    if force_identity is not None:
        saved_identity = checkpoint.metadata.get("force_identity_sha256")
        if saved_identity is None:
            ensemble = "NVT" if fixed_cell else "NPT"
            msg = f"{ensemble} resume checkpoint lacks a force identity. Start a new run."
            raise ValueError(msg)
        if saved_identity is not None and saved_identity != force_identity:
            msg = "resume checkpoint force identity does not match the prepared artifact"
            raise ValueError(msg)
    checkpoint_dt = checkpoint.metadata.get("dt")
    if checkpoint_dt is not None and not np.isclose(
        float(checkpoint_dt),
        dt,
        rtol=1e-8,
        atol=1e-12,
    ):
        msg = "resume checkpoint timestep does not match the requested run"
        raise ValueError(msg)
    checkpoint_hmr = checkpoint.hmr_state
    if checkpoint_hmr.get("status") != "absent" and checkpoint_hmr.get("status") != hmr_state.get(
        "status"
    ):
        msg = "resume checkpoint HMR state does not match the prepared artifact"
        raise ValueError(msg)


def _compile_force_evaluator_safe(force_terms) -> bool:
    return not any(
        getattr(term, "electrostatics", None) == "pme"
        or getattr(term, "pme_config", None) is not None
        for term in force_terms
    )


def _restore_checkpoint_neighbor_state(
    checkpoint,
    *,
    neighbor_manager,
    positions_shape: tuple[int, ...],
    virtual_sites=None,
) -> None:
    reference = np.asarray(
        checkpoint.neighbor_reference_positions,
        dtype=np.float32,
    )
    state = dict(checkpoint.neighbor_state)
    if reference.size == 0 and not state:
        return
    if neighbor_manager is None:
        msg = "resume checkpoint carries neighbor state without a neighbor manager"
        raise ValueError(msg)
    expected_shape = (
        positions_shape
        if virtual_sites is None
        else (int(virtual_sites.n_total_atoms), *positions_shape[1:])
    )
    if reference.shape != expected_shape or not np.all(np.isfinite(reference)):
        msg = "resume checkpoint neighbor reference positions are invalid"
        raise ValueError(msg)
    rebuild_count = int(state.get("rebuild_count", -1))
    updates_since_check = int(state.get("updates_since_check", -1))
    last_max_displacement = float(state.get("last_max_displacement", np.nan))
    if rebuild_count < 1:
        msg = "resume checkpoint neighbor rebuild count must be positive"
        raise ValueError(msg)
    if not 0 <= updates_since_check < neighbor_manager.check_interval:
        msg = "resume checkpoint neighbor update cursor is invalid"
        raise ValueError(msg)
    if not np.isfinite(last_max_displacement) or last_max_displacement < 0.0:
        msg = "resume checkpoint neighbor displacement is invalid"
        raise ValueError(msg)
    neighbor_manager.rebuild(reference)
    neighbor_manager.rebuild_count = rebuild_count
    neighbor_manager.updates_since_check = updates_since_check
    neighbor_manager.last_max_displacement = last_max_displacement


def _path_identity(raw: str | Path) -> tuple[Path, Path, tuple[int, int] | None]:
    """Return lexical absolute path, resolved path, and ``(st_dev, st_ino)`` if present."""

    expanded = os.path.expanduser(str(raw))
    lex = Path(os.path.abspath(expanded))
    res = Path(expanded).resolve(strict=False)
    stat_id: tuple[int, int] | None = None
    try:
        st = os.stat(lex)
    except OSError:
        stat_id = None
    else:
        stat_id = (st.st_dev, st.st_ino)
    return lex, res, stat_id


def _paths_alias(
    a_lex: Path,
    a_res: Path,
    a_id: tuple[int, int] | None,
    b_lex: Path,
    b_res: Path,
    b_id: tuple[int, int] | None,
) -> bool:
    if a_lex == b_lex or a_res == b_res:
        return True
    if a_id is not None and b_id is not None:
        if a_id == b_id:
            return True
        try:
            if os.path.samefile(a_lex, b_lex):
                return True
        except OSError:
            pass
    return False


def _is_strict_ancestor(
    parent_lex: Path,
    parent_res: Path,
    child_lex: Path,
    child_res: Path,
) -> bool:
    return parent_lex in child_lex.parents or parent_res in child_res.parents


def _validate_output_paths(
    named_paths: Mapping[str, str | Path | None],
    *,
    protected_inputs: Mapping[str, str | Path | None] | None = None,
    reserved_dirs: Mapping[str, str | Path | None] | None = None,
    resume_checkpoint: str | Path | None = None,
) -> None:
    """Reject aliased or colliding output, input, and directory paths before disk mutation."""

    outputs: list[tuple[str, str | Path, Path, Path, tuple[int, int] | None]] = []
    for label, raw_path in named_paths.items():
        if raw_path is None:
            continue
        lex, res, stat_id = _path_identity(raw_path)
        if lex.exists() and lex.is_dir():
            msg = f"output path {label} ({raw_path}) points to an existing directory"
            raise ValueError(msg)
        outputs.append((label, raw_path, lex, res, stat_id))

    inputs: list[tuple[str, str | Path, Path, Path, tuple[int, int] | None]] = []
    if protected_inputs is not None:
        for label, raw_path in protected_inputs.items():
            if raw_path is None:
                continue
            lex, res, stat_id = _path_identity(raw_path)
            inputs.append((label, raw_path, lex, res, stat_id))
    if resume_checkpoint is not None:
        lex, res, stat_id = _path_identity(resume_checkpoint)
        inputs.append(("resume_checkpoint", resume_checkpoint, lex, res, stat_id))

    dirs: list[tuple[str, str | Path, Path, Path, tuple[int, int] | None]] = []
    if reserved_dirs is not None:
        for label, raw_path in reserved_dirs.items():
            if raw_path is None:
                continue
            lex, res, stat_id = _path_identity(raw_path)
            dirs.append((label, raw_path, lex, res, stat_id))

    # Output vs output: reject exact aliases and file-vs-ancestor conflicts.
    for i, (la, _raw_a, lex_a, res_a, id_a) in enumerate(outputs):
        for lb, _raw_b, lex_b, res_b, id_b in outputs[i + 1 :]:
            if _paths_alias(lex_a, res_a, id_a, lex_b, res_b, id_b):
                msg = f"output path {lb} ({_raw_b}) conflicts with {la}"
                raise ValueError(msg)
            if _is_strict_ancestor(lex_a, res_a, lex_b, res_b) or _is_strict_ancestor(
                lex_b, res_b, lex_a, res_a
            ):
                msg = f"output path {lb} ({_raw_b}) conflicts with ancestor/descendant {la}"
                raise ValueError(msg)

    # Output vs protected input (including resume_checkpoint and prepared_system files).
    for lo, raw_o, lex_o, res_o, id_o in outputs:
        for li, _raw_i, lex_i, res_i, id_i in inputs:
            if _paths_alias(lex_o, res_o, id_o, lex_i, res_i, id_i):
                if li == "resume_checkpoint" and lo == "checkpoint_out":
                    msg = "checkpoint_out cannot overwrite resume_checkpoint in place"
                else:
                    msg = f"output path {lo} ({raw_o}) conflicts with protected input {li}"
                raise ValueError(msg)
            if _is_strict_ancestor(lex_o, res_o, lex_i, res_i) or _is_strict_ancestor(
                lex_i, res_i, lex_o, res_o
            ):
                msg = (
                    f"output path {lo} ({raw_o}) conflicts with "
                    f"ancestor/descendant of protected input {li}"
                )
                raise ValueError(msg)

    # Output vs reserved directory: files may live inside reserved dirs, never replace them.
    for lo, raw_o, lex_o, res_o, id_o in outputs:
        for ld, _raw_d, lex_d, res_d, id_d in dirs:
            if _paths_alias(lex_o, res_o, id_o, lex_d, res_d, id_d) or _is_strict_ancestor(
                lex_o, res_o, lex_d, res_d
            ):
                msg = f"output path {lo} ({raw_o}) conflicts with reserved directory {ld}"
                raise ValueError(msg)


def _protected_prepared_inputs(
    prepared_path: Path | None,
    *,
    base_dir: Path | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Path] | None:
    if prepared_path is None:
        return None
    resolved_base = (
        base_dir
        if base_dir is not None
        else (prepared_path.parent if prepared_path.is_file() else prepared_path)
    )
    protected: dict[str, Path] = {
        "prepared_system_json": resolved_base / JSON_NAME,
        "prepared_system_npz": resolved_base / NPZ_NAME,
    }
    if prepared_path.is_file():
        protected["prepared_input_file"] = prepared_path
    if metadata is not None:
        for key in ("npz_path", "arrays_path"):
            raw = metadata.get(key)
            if isinstance(raw, (str, Path)) and str(raw):
                candidate = Path(raw)
                protected[f"prepared_metadata_{key}"] = (
                    candidate if candidate.is_absolute() else resolved_base / candidate
                )
    return protected


# Only the CLI installs a stream. A staged run announces the combined plan
# before preparation and consumes the notice before calling the production runner.
_trajectory_notice: ContextVar[TextIO | None] = ContextVar("trajectory_notice", default=None)


def _preflight_trajectory_outputs(
    *,
    n_atoms: int,
    steps: int,
    sample_interval: int,
    diagnostic_interval: int,
    start_step: int,
    has_cell: bool,
    dcd_requested: bool,
    npz_requested: bool,
    max_trajectory_bytes: int | None,
) -> tuple[int | None, int | None]:
    """Return the remaining NPZ budget and the exact stride for a requested DCD."""

    notice = _trajectory_notice.get()
    if max_trajectory_bytes is not None and (
        isinstance(max_trajectory_bytes, bool)
        or not isinstance(max_trajectory_bytes, (int, np.integer))
        or int(max_trajectory_bytes) < 0
    ):
        msg = "max_trajectory_bytes must be a non-negative integer"
        raise ValueError(msg)
    n_frames = planned_sample_count(
        start_step,
        steps,
        sample_interval,
        include_initial=True,
        include_final=True,
    )
    dcd_bytes = 0
    dcd_stride = None
    if dcd_requested:
        # Always emit both endpoints. With two or more interior samples their
        # separation fixes the stride, even for a resume between grid points.
        dcd_stride = sample_interval
        if n_frames > 1:
            dcd_stride = min(steps, sample_interval - start_step % sample_interval)
            if steps != (n_frames - 1) * dcd_stride or (
                n_frames > 3 and dcd_stride != sample_interval
            ):
                raise ValueError("DCD requires uniform step spacing. Use NPZ for irregular frames.")
        dcd_bytes = estimate_export_bytes(
            "dcd",
            n_atoms=n_atoms,
            n_frames=n_frames,
            has_cell=has_cell,
        ).estimated_bytes
    npz_bytes = 0
    if npz_requested:
        npz_bytes = estimate_export_bytes(
            "npz",
            n_atoms=n_atoms,
            n_frames=n_frames,
            has_cell=has_cell,
            include_velocities=True,
            n_diagnostics=planned_sample_count(
                start_step, steps, diagnostic_interval, include_initial=True, include_final=True
            ),
            variable_cell=has_cell,
        ).estimated_bytes
    if notice is not None:
        parts = []
        if dcd_requested:
            parts.append(f"DCD {dcd_bytes:,} bytes (positions)")
        if npz_requested:
            parts.append(
                f"NPZ ~{npz_bytes:,} bytes before compression "
                "(positions, velocities and diagnostics)"
            )
        print(
            f"Trajectory: {n_frames:,} frames x {n_atoms:,} atoms, "
            f"sample interval {sample_interval} steps. " + " + ".join(parts),
            file=notice,
            flush=True,
        )
        _trajectory_notice.set(None)
    if max_trajectory_bytes is None:
        return None, dcd_stride
    total_bytes = dcd_bytes + npz_bytes
    limit = int(max_trajectory_bytes)
    if total_bytes > limit:
        msg = (
            f"planned trajectory export needs approximately {total_bytes:,} bytes "
            f"({n_frames} frames x {n_atoms} atoms), exceeding max_trajectory_bytes {limit:,}"
        )
        raise MemoryError(msg)
    return (limit - dcd_bytes if npz_requested else None), dcd_stride


def _save_trajectory(
    target: str | Path, result: Any, *, max_bytes: int | None, **kwargs: Any
) -> None:
    """Count actual compressed bytes under a cap, including metadata and diagnostics."""
    if max_bytes is None:
        save_npz_trajectory(target, result, **kwargs)
        return
    write_archive(
        target,
        lambda stream: save_npz_trajectory(stream, result, **kwargs),
        max_bytes=max_bytes,
    )


def run_mlx(
    prepared: str | Path | PreparedSystem,
    *,
    out: str | Path | None = None,
    steps: int = 2000,
    sample_interval: int = 10,
    dt: float = 0.001,
    temperature: float = 300.0,
    friction: float = 1.0,
    seed: int | None = 7,
    pressure_atm: float = 1.0,
    barostat_interval: int = 25,
    barostat_mode: str | None = None,
    barostat_axes: tuple[bool, bool, bool] = (True, True, True),
    barostat_max_log_volume_scale: float = 0.02,
    nonbonded_cutoff: float | None = None,
    coulomb_constant: float | None = None,
    restraint_k: float = 5.0,
    receptor_mass_scale: float = 1.0,
    require_production: bool = False,
    minimize_steps: int | None = None,
    equilibration_steps: int | None = None,
    constraint_max_iterations: int | None = None,
    diagnostic_interval: int | None = None,
    neighbor_skin: float | None = None,
    neighbor_check_interval: int = 1,
    eager_nonbonded_pair_limit: int | None = DEFAULT_EAGER_NONBONDED_PAIR_LIMIT,
    rescale_initial_velocities: bool = True,
    protocol_overrides: Mapping[str, Any] | None = None,
    metadata_overrides: dict[str, Any] | None = None,
    runtime_electrostatics_model: str | None = None,
    reporters: RuntimeReporter | list[RuntimeReporter] | tuple[RuntimeReporter, ...] | None = None,
    checkpoint_out: str | Path | None = None,
    resume_checkpoint: str | Path | SimulationCheckpoint | None = None,
    dcd_out: str | Path | None = None,
    xtc_out: str | Path | None = None,
    topology_out: str | Path | None = None,
    thermo_log_out: str | Path | None = None,
    dcd_flush_interval: int = 32,
    thermo_log_flush_interval: int = 32,
    retain_sampled_frames: bool | None = None,
    retain_diagnostics: bool | None = None,
    max_barostat_proposal_history: int | None = None,
    max_trajectory_bytes: int | None = None,
    _capture_outputs: dict[str, Any] | None = None,
):
    """Run prepared MD in memory and write only explicitly requested outputs.

    Fresh NVT runs default to 50 minimization and 100 equilibration steps.
    Direct NPT and checkpoint runs start at the supplied boundary. Use
    ``run_staged_protocol`` for an NPT run with preparation stages.
    """

    del nonbonded_cutoff, coulomb_constant
    if receptor_mass_scale != 1.0:
        msg = "receptor_mass_scale is no longer supported for MLX production runs"
        raise ValueError(msg)
    if isinstance(prepared, (str, Path)):
        prepared_dir = Path(prepared)
        artifact = load_prepared_mlx_artifact(
            prepared_dir,
            require_production=require_production,
        )
        prepared_system = _prepared_system_from_artifact(artifact)
    else:
        prepared_dir = None
        prepared_system = prepared
        artifact = _artifact_from_prepared_system(
            prepared_system,
            require_production=require_production,
        )
    effective_protocol, protocol_identity = _protocol_with_overrides(
        prepared_system.metadata.protocol_metadata,
        protocol_overrides,
    )
    protocol_report = validate_md_protocol_request(
        effective_protocol,
        raise_on_blockers=True,
    )
    use_npt = protocol_report.ensemble == "NPT"
    production_only = use_npt or resume_checkpoint is not None
    if minimize_steps is None:
        minimize_steps = 0 if production_only else 50
    if equilibration_steps is None:
        equilibration_steps = 0 if production_only else 100
    if minimize_steps < 0 or equilibration_steps < 0:
        raise ValueError("minimize_steps and equilibration_steps must be non-negative")
    if production_only and (minimize_steps or equilibration_steps):
        if resume_checkpoint is not None:
            raise ValueError("checkpoint continuation cannot repeat preparation stages")
        raise ValueError(
            "direct NPT requires zero preparation steps. Use run_staged_protocol or --staged "
            "for minimization or equilibration"
        )
    selected_barostat_mode = str(protocol_report.metadata["barostat_mode"])
    if (
        barostat_mode is not None
        and _normalize_barostat_mode(barostat_mode) != selected_barostat_mode
    ):
        msg = "barostat mode does not match the resolved protocol"
        raise ValueError(msg)
    if neighbor_skin is not None and (not np.isfinite(neighbor_skin) or neighbor_skin < 0.0):
        msg = "neighbor_skin must be finite and non-negative"
        raise ValueError(msg)
    if neighbor_check_interval <= 0:
        msg = "neighbor_check_interval must be positive"
        raise ValueError(msg)
    if dcd_flush_interval <= 0:
        msg = "dcd_flush_interval must be positive"
        raise ValueError(msg)
    if thermo_log_flush_interval <= 0:
        msg = "thermo_log_flush_interval must be positive"
        raise ValueError(msg)
    effective_out = None if out is None else Path(out)
    effective_retain_sampled_frames = (
        effective_out is not None if retain_sampled_frames is None else bool(retain_sampled_frames)
    )
    effective_retain_diagnostics = (
        effective_retain_sampled_frames
        if retain_diagnostics is None
        else bool(retain_diagnostics)
    )
    if max_barostat_proposal_history is not None:
        if (
            isinstance(max_barostat_proposal_history, bool)
            or not isinstance(max_barostat_proposal_history, (int, np.integer))
            or int(max_barostat_proposal_history) < 0
        ):
            msg = "max_barostat_proposal_history must be a non-negative integer or None"
            raise ValueError(msg)
        max_barostat_proposal_history = int(max_barostat_proposal_history)
    if effective_out is not None and not effective_retain_sampled_frames:
        msg = "out requires retain_sampled_frames=True"
        raise ValueError(msg)
    if xtc_out is not None and max_trajectory_bytes is not None:
        raise ValueError("max_trajectory_bytes supports DCD and NPZ only, not xtc_out")
    input_base = (
        (prepared_dir.parent if prepared_dir.is_file() else prepared_dir)
        if prepared_dir is not None
        else None
    )
    planned_topology_path: Path | None = None if topology_out is None else Path(topology_out)
    resume_checkpoint_path = (
        None if isinstance(resume_checkpoint, SimulationCheckpoint) else resume_checkpoint
    )
    _validate_output_paths(
        {
            "out": effective_out,
            "dcd_out": dcd_out,
            "xtc_out": xtc_out,
            "topology_out": planned_topology_path,
            "thermo_log_out": thermo_log_out,
            "checkpoint_out": checkpoint_out,
        },
        protected_inputs=_protected_prepared_inputs(
            prepared_dir,
            base_dir=input_base,
            metadata=artifact.metadata,
        ),
        reserved_dirs=({"prepared_dir": input_base} if input_base is not None else None),
        resume_checkpoint=resume_checkpoint_path,
    )
    if resume_checkpoint is not None:
        if dcd_out is not None and Path(dcd_out).exists():
            msg = (
                f"resume_checkpoint cannot overwrite existing dcd_out {dcd_out}, "
                "specify a distinct per-segment DCD output path"
            )
            raise ValueError(msg)
        if xtc_out is not None and Path(xtc_out).exists():
            raise ValueError(
                f"resume_checkpoint cannot overwrite existing xtc_out {xtc_out}, "
                "specify a distinct per-segment XTC output path"
            )
        if thermo_log_out is not None and Path(thermo_log_out).exists():
            msg = (
                f"resume_checkpoint cannot overwrite existing thermo_log_out {thermo_log_out}, "
                "specify a distinct per-segment scalar log path"
            )
            raise ValueError(msg)
    if runtime_electrostatics_model is not None:
        artifact = _artifact_with_runtime_electrostatics(
            artifact,
            runtime_electrostatics_model,
        )
    artifact_readiness = artifact_readiness_report(
        artifact.metadata,
        require_production=require_production,
        arrays=artifact.arrays,
    )
    protocol_readiness = protocol_readiness_report(
        effective_protocol,
    )
    platform_boundary = _platform_boundary_metadata()
    if diagnostic_interval is None:
        diagnostic_interval = sample_interval if require_production else 1
    checkpoint = None
    if resume_checkpoint is not None:
        checkpoint = (
            resume_checkpoint
            if isinstance(resume_checkpoint, SimulationCheckpoint)
            else load_simulation_checkpoint(resume_checkpoint)
        )
    if constraint_max_iterations is None:
        constraint_max_iterations = (
            4
            if checkpoint is None
            else int(checkpoint.metadata.get("constraint_max_iterations", 4))
        )
    system, force_terms, constraints = build_mlx_system_from_artifact(
        artifact,
        restraint_k=restraint_k,
        constraint_max_iterations=constraint_max_iterations,
        eager_nonbonded_pair_limit=eager_nonbonded_pair_limit,
    )
    force_terms = _bind_initial_pme_plans(
        force_terms,
        system.cell,
        require_production=require_production,
    )
    resolved_neighbor_skin = _resolve_run_neighbor_skin(neighbor_skin, force_terms)
    uses_pme = any(getattr(term, "electrostatics", None) == "pme" for term in force_terms)
    bound_pme_plan = any(getattr(term, "pme_plan", None) is not None for term in force_terms)
    lazy_nonbonded = any(
        getattr(getattr(term, "topology", None), "nonbonded_pair_policy", None) == "lazy"
        for term in force_terms
    )
    analytic_virial_supported = not missing_analytic_virial_support(force_terms)
    if artifact.atom_count > PRESSURE_DIAGNOSTIC_ATOM_LIMIT:
        pressure_diagnostics = False
        pressure_diagnostics_reason: str | None = (
            "disabled_large_system_analytic_virial"
            if use_npt
            else "disabled_large_system_finite_difference_virial"
        )
    elif use_npt:
        pressure_diagnostics = analytic_virial_supported and (not uses_pme or lazy_nonbonded)
        pressure_diagnostics_reason = (
            None
            if pressure_diagnostics
            else (
                "disabled_unsupported_analytic_virial_terms"
                if not analytic_virial_supported
                else "disabled_pme_without_compact_pairs"
            )
        )
    else:
        pressure_diagnostics = not bound_pme_plan
        pressure_diagnostics_reason = (
            None if pressure_diagnostics else "disabled_bound_pme_without_analytic_virial"
        )
    hmr_state = artifact.hmr_state
    cmm_interval = center_of_mass_motion_interval(prepared_system.metadata.protocol_metadata)
    compile_force_evaluator = _compile_force_evaluator_safe(force_terms)
    masses = np.asarray(system.masses, dtype=np.float32)
    unit_system = artifact.unit_system
    kinetic_energy_scale = 1.0 if unit_system is None else unit_system.kinetic_energy_scale
    force_to_acceleration_scale = (
        1.0 if unit_system is None else unit_system.force_to_acceleration_scale
    )
    boltzmann_constant = 1.0 if unit_system is None else unit_system.boltzmann_constant
    pressure_internal = _pressure_atm_to_internal(pressure_atm, unit_system)
    run_positions = np.asarray(system.positions, dtype=np.float32)
    run_cell = system.cell
    barostat_state = None
    resume_forces = None
    cell_history_cursor = 0
    initial_step = 0
    initial_time = 0.0
    rng_step_offset = None
    force_identity = None
    if checkpoint_out is not None or resume_checkpoint is not None or _capture_outputs is not None:
        force_identity = _checkpoint_force_identity(
            artifact,
            restraint_k=restraint_k,
            constraint_max_iterations=constraint_max_iterations,
        )
    resume_prng_key = None
    ensemble = "npt" if use_npt else "nvt"
    boundary_key = f"{ensemble}_boundary_sha256"
    if checkpoint is not None:
        if _capture_outputs is not None:
            _capture_outputs["resumed_checkpoint"] = checkpoint
        _validate_resume_checkpoint(
            checkpoint,
            system=system,
            masses=masses,
            force_terms=force_terms,
            fixed_cell=not use_npt,
            dt=dt,
            temperature=temperature,
            friction=friction,
            seed=seed,
            neighbor_skin=resolved_neighbor_skin,
            neighbor_check_interval=neighbor_check_interval,
            hmr_state=hmr_state,
            protocol_identity=protocol_identity,
            force_identity=force_identity,
            pressure_atm=pressure_atm,
            pressure_internal=pressure_internal,
            barostat_interval=barostat_interval,
            barostat_mode=selected_barostat_mode,
            barostat_axes=barostat_axes,
            unit_system=unit_system,
        )
        run_positions = np.asarray(checkpoint.positions, dtype=np.float32)
        velocities = np.asarray(checkpoint.velocities, dtype=np.float32)
        initial_step = checkpoint.step
        initial_time = checkpoint.time
        rng_step_offset = int(checkpoint.thermostat.get("rng_step_offset", checkpoint.step))
        if checkpoint.prng_key is not None:
            resume_prng_key = _prng_key_from_words(checkpoint.prng_key)
        if use_npt:
            run_cell = _checkpoint_cell(checkpoint.cell)
            force_terms = _rebind_pme_plans_for_cell(force_terms, run_cell)
            barostat_state = checkpoint.barostat
            cell_history_cursor = checkpoint.cell_history_cursor
        # Reuse the integration force only if it belongs to this exact boundary.
        if not use_npt and boundary_key not in checkpoint.metadata:
            raise ValueError("NVT resume checkpoint lacks a boundary checksum")
        if boundary_key in checkpoint.metadata:
            observed = _integration_boundary_sha256(
                checkpoint,
                ensemble=ensemble,
                force_identity=force_identity,
                cell=(
                    checkpoint.cell
                    if checkpoint.cell is not None
                    else np.empty(0, dtype=np.float32)
                ),
                neighbor_reference_positions=checkpoint.neighbor_reference_positions,
                neighbor_policy=checkpoint.neighbor_policy,
                neighbor_state=checkpoint.neighbor_state,
            )
            if observed != checkpoint.metadata[boundary_key]:
                raise ValueError(f"{ensemble.upper()} resume checkpoint boundary checksum mismatch")
            resume_forces = checkpoint.forces
    else:
        # An explicit stage boundary can legitimately have zero velocities.
        velocities = (
            _initialize_system_velocities(
                system,
                masses,
                temperature=temperature,
                seed=seed,
                kinetic_energy_scale=kinetic_energy_scale,
                boltzmann_constant=boltzmann_constant,
            )
            if rescale_initial_velocities
            else np.asarray(system.velocities, dtype=np.float32)
        )
        velocities = _project_and_rescale_velocities(
            velocities,
            positions=run_positions,
            masses=masses,
            constraints=constraints,
            cell=run_cell,
            temperature=temperature,
            kinetic_energy_scale=kinetic_energy_scale,
            boltzmann_constant=boltzmann_constant,
            rescale=rescale_initial_velocities,
        )
    runtime_system = replace(system, cell=run_cell)
    neighbor_manager = _production_neighbor_manager(
        runtime_system,
        force_terms,
        require_production=require_production,
        fixed_cell=not use_npt,
        neighbor_skin=resolved_neighbor_skin,
        neighbor_check_interval=neighbor_check_interval,
        recorded_backend=(
            None if checkpoint is None else checkpoint.neighbor_policy.get("backend")
        ),
    )
    if checkpoint is not None:
        _restore_checkpoint_neighbor_state(
            checkpoint,
            neighbor_manager=neighbor_manager,
            positions_shape=run_positions.shape,
            virtual_sites=system.virtual_sites,
        )

    npz_budget = None
    dcd_stride = None
    if dcd_out is not None or effective_out is not None:
        npz_budget, dcd_stride = _preflight_trajectory_outputs(
            n_atoms=artifact.atom_count,
            steps=steps,
            sample_interval=sample_interval,
            start_step=initial_step,
            diagnostic_interval=diagnostic_interval,
            has_cell=run_cell is not None,
            dcd_requested=dcd_out is not None,
            npz_requested=effective_out is not None,
            max_trajectory_bytes=max_trajectory_bytes,
        )

    xtc_reporter = (
        None if xtc_out is None else _StreamingXTCReporter(xtc_out, prepared_system)
    )
    if planned_topology_path is not None:
        planned_topology_path.parent.mkdir(parents=True, exist_ok=True)
        write_view_pdb(planned_topology_path, prepared_system)

    captured_npt_carry: _NPTHotSegmentCarry | None = None
    captured_nvt_carry: _NVTSegmentCarry | None = None
    run_started = time.perf_counter()
    with ExitStack() as reporter_stack:
        streaming_reporters: list[RuntimeReporter] = []
        if xtc_reporter is not None:
            streaming_reporters.append(reporter_stack.enter_context(xtc_reporter))
        if dcd_out is not None:
            streaming_reporters.append(
                reporter_stack.enter_context(
                    StreamingDCDReporter(
                        dcd_out,
                        dt=dt,
                        cell=run_cell,
                        flush_interval=dcd_flush_interval,
                        n_atoms=int(run_positions.shape[0]),
                        istart=initial_step,
                        nsavc=dcd_stride,
                    )
                )
            )
        if thermo_log_out is not None:
            streaming_reporters.append(
                reporter_stack.enter_context(
                    ScalarLogReporter(
                        thermo_log_out,
                        flush_interval=thermo_log_flush_interval,
                    )
                )
            )
        active_reporters = _merge_reporters(reporters, streaming_reporters)
        if use_npt:
            if (
                resume_prng_key is not None
                or checkpoint_out is not None
                or _capture_outputs is not None
            ):
                captured_npt_carry = _NPTHotSegmentCarry(prng_key=resume_prng_key)
            result = _simulate_npt(
                run_positions,
                velocities,
                masses=masses,
                cell=run_cell,
                force_terms=force_terms,
                config=_simulation_config_with_virtual_sites(
                    dt=dt,
                    steps=steps,
                    sample_interval=sample_interval,
                    kinetic_energy_scale=kinetic_energy_scale,
                    force_to_acceleration_scale=force_to_acceleration_scale,
                    boltzmann_constant=boltzmann_constant,
                    diagnostic_interval=diagnostic_interval,
                    compile_force_evaluator=compile_force_evaluator,
                    retain_sampled_frames=effective_retain_sampled_frames,
                    retain_diagnostics=effective_retain_diagnostics,
                    max_barostat_proposal_history=max_barostat_proposal_history,
                    pressure_diagnostics=pressure_diagnostics,
                    pressure_virial_mode="analytic",
                    initial_step=initial_step,
                    initial_time=initial_time,
                    virtual_sites=system.virtual_sites,
                    center_of_mass_motion_interval=cmm_interval,
                ),
                thermostat=LangevinThermostat(
                    temperature=temperature,
                    friction=friction,
                    seed=seed,
                    rng_step_offset=rng_step_offset,
                ),
                barostat=MonteCarloBarostat(
                    pressure=pressure_internal,
                    temperature=temperature,
                    interval=barostat_interval,
                    max_log_volume_scale=barostat_max_log_volume_scale,
                    seed=seed,
                    mode=selected_barostat_mode,
                    axes=barostat_axes,
                ),
                barostat_state=barostat_state,
                _resume_forces=resume_forces,
                segment_carry=captured_npt_carry,
                constraints=constraints,
                neighbor_manager=neighbor_manager,
                molecule_ids=system.molecule_ids,
                reporters=active_reporters,
            )
        elif minimize_steps > 0 or equilibration_steps > 0:
            protocol = MinimizeThenNVTProtocol(
                minimize_steps=minimize_steps,
                equilibration_steps=equilibration_steps,
                production_steps=steps,
                dt=dt,
                sample_interval=sample_interval,
                temperature=temperature,
                friction=friction,
                seed=seed,
                diagnostic_interval=diagnostic_interval,
                compile_force_evaluator=compile_force_evaluator,
                retain_sampled_frames=effective_retain_sampled_frames,
                retain_diagnostics=effective_retain_diagnostics,
                center_of_mass_motion_interval=cmm_interval,
                ensemble=protocol_report.metadata["ensemble"],
                proof_mode=protocol_report.metadata["proof_mode"],
                barostat=protocol_report.metadata["barostat"],
                npt_barostat=protocol_report.metadata["npt_barostat"],
                membrane_barostat=protocol_report.metadata["membrane_barostat"],
            )
            captured_nvt_carry = _NVTSegmentCarry()
            if system.virtual_sites is None:
                protocol_result = run_minimize_then_nvt(
                    run_positions,
                    velocities,
                    masses=masses,
                    force_terms=force_terms,
                    protocol=protocol,
                    cell=system.cell,
                    constraints=constraints,
                    unit_system=unit_system,
                    neighbor_manager=neighbor_manager,
                    pressure_diagnostics=pressure_diagnostics,
                    reporters=active_reporters,
                    segment_carry=captured_nvt_carry,
                )
            else:
                protocol_result = _run_virtual_site_minimize_then_nvt(
                    run_positions,
                    velocities,
                    masses=masses,
                    force_terms=force_terms,
                    protocol=protocol,
                    virtual_sites=system.virtual_sites,
                    cell=run_cell,
                    constraints=constraints,
                    unit_system=unit_system,
                    neighbor_manager=neighbor_manager,
                    pressure_diagnostics=pressure_diagnostics,
                    reporters=active_reporters,
                    segment_carry=captured_nvt_carry,
                )
            minimize_steps = int(protocol_result.minimization.steps)
            result = protocol_result.production
        else:
            captured_nvt_carry = _NVTSegmentCarry(prng_key=resume_prng_key)
            result = _simulate_nvt(
                run_positions,
                velocities,
                masses=masses,
                cell=run_cell,
                force_terms=force_terms,
                config=_simulation_config_with_virtual_sites(
                    dt=dt,
                    steps=steps,
                    sample_interval=sample_interval,
                    kinetic_energy_scale=kinetic_energy_scale,
                    force_to_acceleration_scale=force_to_acceleration_scale,
                    boltzmann_constant=boltzmann_constant,
                    diagnostic_interval=diagnostic_interval,
                    compile_force_evaluator=compile_force_evaluator,
                    retain_sampled_frames=effective_retain_sampled_frames,
                    retain_diagnostics=effective_retain_diagnostics,
                    max_barostat_proposal_history=max_barostat_proposal_history,
                    pressure_diagnostics=pressure_diagnostics,
                    initial_step=initial_step,
                    initial_time=initial_time,
                    virtual_sites=system.virtual_sites,
                    center_of_mass_motion_interval=cmm_interval,
                ),
                thermostat=LangevinThermostat(
                    temperature=temperature,
                    friction=friction,
                    seed=seed,
                    rng_step_offset=rng_step_offset,
                ),
                constraints=constraints,
                neighbor_manager=neighbor_manager,
                reporters=active_reporters,
                segment_carry=captured_nvt_carry,
                resumed_boundary=checkpoint is not None,
                initial_forces=None if resume_forces is None else mx.array(resume_forces),
            )
    elapsed_wall_seconds = time.perf_counter() - run_started
    if use_npt:
        force_terms = result.final_force_terms
    pme_execution_plans = _pme_execution_plan_diagnostics(force_terms)
    constraint_solver_report = _constraint_solver_report(
        constraints, requested_max_iterations=constraint_max_iterations
    )
    nonbonded_report = getattr(result, "nonbonded_report", None)
    if nonbonded_report is None:
        if pme_execution_plans:
            msg = "simulation result must expose nonbonded_report for production PME"
            raise TypeError(msg)
        runtime_execution_contract = {}
    else:
        if pme_execution_plans:
            nonbonded_report["pme_execution_plan_count"] = len(pme_execution_plans)
            nonbonded_report["pme_execution_plans"] = pme_execution_plans
        runtime_execution_contract = _runtime_execution_contract(
            force_terms,
            neighbor_manager=neighbor_manager,
            nonbonded_report=nonbonded_report,
            fixed_cell=not use_npt,
        )
        nonbonded_report.update(runtime_execution_contract)
        nonbonded_report["constraint_solver_report"] = constraint_solver_report
    npt_segment_sample_frames = (
        _npt_sampled_frame_count(
            result,
            retain_sampled_frames=effective_retain_sampled_frames,
        )
        if use_npt
        else 0
    )
    final_state = getattr(result, "final_state", None)
    resolved_rng_offset_end = int(
        getattr(result, "thermostat_metadata", {}).get(
            "rng_step_offset",
            0 if final_state is None else int(final_state.step),
        )
    )
    if checkpoint_out is not None or _capture_outputs is not None:
        carry = captured_npt_carry if use_npt else captured_nvt_carry
        captured_prng_words = (
            None
            if carry is None or carry.prng_key is None
            else _prng_key_to_words(carry.prng_key)
        )
        result_cell_history_cursor = cell_history_cursor
        if use_npt:
            result_cell_history_cursor += max(npt_segment_sample_frames - 1, 0)
        checkpoint_cell = result.final_cell if use_npt else run_cell
        checkpoint_thermostat = {
            "temperature": temperature,
            "friction": friction,
            "seed": seed,
            "rng_step_offset": resolved_rng_offset_end,
        }
        checkpoint_barostat = result.barostat_metadata if use_npt else None
        checkpoint_molecule_ids = system.molecule_ids if use_npt else None
        checkpoint_neighbor_policy = {
            "skin": resolved_neighbor_skin,
            "check_interval": neighbor_check_interval,
            "backend": result.nonbonded_report.get("backend"),
        }
        checkpoint_neighbor_ref = (
            None if neighbor_manager is None else neighbor_manager.reference_positions
        )
        checkpoint_neighbor_state = (
            {}
            if neighbor_manager is None
            else {
                "rebuild_count": neighbor_manager.rebuild_count,
                "last_max_displacement": neighbor_manager.last_max_displacement,
                "updates_since_check": neighbor_manager.updates_since_check,
            }
        )
        checkpoint_force_terms = tuple(
            str(getattr(term, "name", type(term).__name__)) for term in force_terms
        )
        diag_steps_np = np.asarray(result.diagnostic_steps)
        checkpoint_diagnostic_cursor = (
            int(diag_steps_np[-1]) if diag_steps_np.size > 0 else int(result.final_state.step)
        )
        resumed_label = (
            None
            if checkpoint is None
            else (
                "<in-memory>"
                if isinstance(resume_checkpoint, SimulationCheckpoint)
                else str(resume_checkpoint)
            )
        )
        checkpoint_metadata = {
            "kind": "mlx_atomistic.checkpoint",
            "source": "prep.run_mlx",
            "prepared_artifact": (None if prepared_dir is None else str(prepared_dir)),
            "prepared_artifact_version": prepared_system.metadata.artifact_version,
            "parameter_source": prepared_system.metadata.parameter_source,
            "force_identity_sha256": force_identity,
            "constraint_max_iterations": constraint_max_iterations,
            "constraint_solver_report": constraint_solver_report,
            "atom_count": artifact.atom_count,
            "dt": dt,
            "initial_velocity_policy": (
                "checkpoint"
                if checkpoint is not None
                else (
                    "prepared_constraint_projected_rescaled"
                    if rescale_initial_velocities
                    else "prepared_constraint_projected"
                )
            ),
            "initial_step": initial_step,
            "initial_time_ps": initial_time,
            "final_step": int(result.final_state.step),
            "final_time_ps": float(result.final_state.time),
            "fixed_cell": not use_npt,
            "molecule_identity_sha256": (artifact.molecule_identity_sha256 if use_npt else None),
            "resumed_from": resumed_label,
            "run_metadata": dict(metadata_overrides or {}),
            "protocol_identity": protocol_identity,
            "platform_readiness": {
                "artifact": artifact_readiness.to_dict(),
                "protocol": protocol_readiness.to_dict(),
            },
            "platform_boundary": platform_boundary,
            "hydrogen_mass_repartitioning": hmr_state,
            "pme_execution_plans": pme_execution_plans,
            "runtime_execution_contract": runtime_execution_contract,
        }
        checkpoint_metadata[boundary_key] = _integration_boundary_sha256(
            result.final_state,
            ensemble=ensemble,
            force_identity=force_identity,
            cell=_cell_payload(checkpoint_cell),
            neighbor_reference_positions=checkpoint_neighbor_ref,
            neighbor_policy=checkpoint_neighbor_policy,
            neighbor_state=checkpoint_neighbor_state,
        )
        if checkpoint_out is not None:
            save_simulation_checkpoint(
                checkpoint_out,
                result.final_state,
                cell=checkpoint_cell,
                thermostat=checkpoint_thermostat,
                barostat=checkpoint_barostat,
                molecule_ids=checkpoint_molecule_ids,
                neighbor_policy=checkpoint_neighbor_policy,
                neighbor_reference_positions=checkpoint_neighbor_ref,
                neighbor_state=checkpoint_neighbor_state,
                force_terms=checkpoint_force_terms,
                diagnostic_cursor=checkpoint_diagnostic_cursor,
                cell_history_cursor=result_cell_history_cursor,
                metadata=checkpoint_metadata,
                runtime_sync_report=result.runtime_sync_report,
                runtime_nonbonded_report=result.nonbonded_report,
                prng_key=captured_prng_words,
            )
        if _capture_outputs is not None:
            raw_cell = _cell_payload(checkpoint_cell)
            _capture_outputs["checkpoint"] = SimulationCheckpoint(
                positions=np.asarray(result.final_state.positions),
                velocities=np.asarray(result.final_state.velocities),
                masses=np.asarray(result.final_state.masses),
                forces=np.asarray(result.final_state.forces),
                step=int(result.final_state.step),
                time=float(result.final_state.time),
                cell=None if raw_cell.size == 0 else raw_cell,
                thermostat=dict(checkpoint_thermostat),
                barostat=dict(checkpoint_barostat or {}),
                molecule_ids=np.asarray(
                    [] if checkpoint_molecule_ids is None else checkpoint_molecule_ids,
                    dtype=np.int32,
                ),
                neighbor_reference_positions=np.asarray(
                    (
                        np.empty((0, 3), dtype=np.float32)
                        if checkpoint_neighbor_ref is None
                        else checkpoint_neighbor_ref
                    ),
                    dtype=np.float32,
                ),
                neighbor_policy=dict(checkpoint_neighbor_policy),
                neighbor_state=dict(checkpoint_neighbor_state),
                force_terms=checkpoint_force_terms,
                diagnostic_cursor=checkpoint_diagnostic_cursor,
                cell_history_cursor=result_cell_history_cursor,
                metadata=dict(checkpoint_metadata),
                prng_key=captured_prng_words,
            )
    if effective_out is not None:
        metadata: dict[str, Any] = {
            "kind": "mlx_atomistic.prep_nvt",
            "engine": "mlx_atomistic",
            "source": "mlx_atomistic",
            "prepared_artifact_version": prepared_system.metadata.artifact_version,
            "parameter_source": prepared_system.metadata.parameter_source,
            "production_force_field": bool(
                prepared_system.metadata.compatibility_report.get(
                    "production_force_field",
                    False,
                )
            ),
            "dt": dt,
            "steps": steps,
            "sample_interval": sample_interval,
            "temperature": temperature,
            "friction": friction,
            "seed": seed,
            "restraint_k": restraint_k,
            "minimize_steps": minimize_steps,
            "equilibration_steps": equilibration_steps,
            "diagnostic_interval": diagnostic_interval,
            "pressure_diagnostics": pressure_diagnostics,
            "neighbor_skin": resolved_neighbor_skin,
            "neighbor_check_interval": neighbor_check_interval,
            "retain_sampled_frames": effective_retain_sampled_frames,
            "dcd_out": None if dcd_out is None else str(dcd_out),
            "thermo_log_out": None if thermo_log_out is None else str(thermo_log_out),
            "eager_nonbonded_pair_limit": eager_nonbonded_pair_limit,
            "rescale_initial_velocities": rescale_initial_velocities,
            "initial_velocity_policy": (
                "checkpoint"
                if checkpoint is not None
                else (
                    "prepared_constraint_projected_rescaled"
                    if rescale_initial_velocities
                    else "prepared_constraint_projected"
                )
            ),
            "pressure_diagnostics_reason": pressure_diagnostics_reason,
            "elapsed_wall_seconds": elapsed_wall_seconds,
            "integration_steps_per_second": (
                (steps + equilibration_steps) / elapsed_wall_seconds
                if elapsed_wall_seconds > 0.0
                else None
            ),
            "simulated_time_ps": steps * dt,
            "initial_step": initial_step,
            "initial_time_ps": initial_time,
            "final_step": int(result.final_state.step),
            "final_time_ps": float(result.final_state.time),
            "thermostat_rng_step_offset_start": resolved_rng_offset_end - int(steps),
            "thermostat_rng_step_offset_end": resolved_rng_offset_end,
            "fixed_cell": not use_npt,
            "simulated_ps_per_wall_second": (
                (steps * dt) / elapsed_wall_seconds if elapsed_wall_seconds > 0.0 else None
            ),
            "units": prepared_system.metadata.units,
            "electrostatics_model": prepared_system.metadata.compatibility_report.get(
                "electrostatics_model"
            ),
            "warnings": prepared_system.metadata.warnings,
            "nonbonded_runtime": result.nonbonded_report,
            "pme_execution_plans": pme_execution_plans,
            "resume_checkpoint": (
                None
                if resume_checkpoint is None
                else (
                    "<in-memory>"
                    if isinstance(resume_checkpoint, SimulationCheckpoint)
                    else str(resume_checkpoint)
                )
            ),
            "checkpoint_out": None if checkpoint_out is None else str(checkpoint_out),
            "hydrogen_mass_repartitioning": hmr_state,
            "runtime_execution_contract": runtime_execution_contract,
        }
        if metadata_overrides:
            metadata.update(metadata_overrides)
        metadata.update(protocol_report.metadata)
        metadata["protocol_identity"] = protocol_identity
        metadata["constraint_max_iterations"] = constraint_max_iterations
        metadata["constraint_solver_report"] = constraint_solver_report
        if use_npt:
            metadata["kind"] = "mlx_atomistic.prep_npt"
            metadata["barostat_attempts"] = result.barostat_attempts
            metadata["barostat_accepted"] = result.barostat_accepted
            metadata["pressure_atm"] = pressure_atm
            metadata["barostat_pressure_internal"] = pressure_internal
            metadata["barostat_interval"] = barostat_interval
            metadata["barostat_mode"] = selected_barostat_mode
            metadata["barostat_axes"] = list(barostat_axes)
            metadata["barostat_max_log_volume_scale"] = barostat_max_log_volume_scale
            metadata["cell_history_cursor_start"] = cell_history_cursor
            metadata["cell_history_cursor_end"] = cell_history_cursor + max(
                npt_segment_sample_frames - 1,
                0,
            )
        metadata["platform_readiness"] = {
            "artifact": artifact_readiness.to_dict(),
            "protocol": protocol_readiness.to_dict(),
        }
        metadata["platform_boundary"] = platform_boundary
        trajectory_cell = result.final_cell if use_npt else system.cell
        trajectory_symbols = tuple(str(item) for item in prepared_system.symbols.tolist())
        _save_trajectory(
            effective_out,
            result,
            max_bytes=npz_budget,
            symbols=trajectory_symbols,
            cell=trajectory_cell,
            metadata=metadata,
        )
        if _capture_outputs is not None:
            _capture_outputs["trajectory"] = trajectory_record_from_result(
                result,
                symbols=trajectory_symbols,
                cell=trajectory_cell,
                metadata=metadata,
            )
    return result


def simulation_from_prepared(
    prepared: str | Path | PreparedSystem,
    *,
    ensemble: str = "nvt",
    dt: float = 0.001,
    sample_interval: int = 10,
    diagnostic_interval: int | None = None,
    temperature: float = 300.0,
    friction: float = 1.0,
    seed: int | None = 7,
    pressure_atm: float = 1.0,
    barostat_interval: int = 25,
    barostat_mode: str = "isotropic",
    barostat_axes: tuple[bool, bool, bool] = (True, True, True),
    barostat_max_log_volume_scale: float = 0.02,
    restraint_k: float = 0.0,
    require_production: bool = False,
    constraint_max_iterations: int = 4,
    neighbor_skin: float | None = None,
    neighbor_check_interval: int = 1,
    eager_nonbonded_pair_limit: int | None = DEFAULT_EAGER_NONBONDED_PAIR_LIMIT,
    rescale_initial_velocities: bool = True,
    pressure_diagnostics: bool = False,
    retention: Any | None = None,
    sinks: tuple[RuntimeReporter, ...] = (),
):
    """Build a live in-memory `Simulation` (NVT or NPT) from a prepared system."""

    from mlx_atomistic.simulation import Simulation

    normalized_ensemble = ensemble.strip().lower()
    if normalized_ensemble not in {"nvt", "npt"}:
        msg = f"unsupported ensemble {ensemble!r}, expected 'nvt' or 'npt'"
        raise ValueError(msg)
    use_npt = normalized_ensemble == "npt"

    if isinstance(prepared, (str, Path)):
        artifact = load_prepared_mlx_artifact(
            Path(prepared),
            require_production=require_production,
        )
        prepared_system = _prepared_system_from_artifact(artifact)
    else:
        prepared_system = prepared
        artifact = _artifact_from_prepared_system(
            prepared_system,
            require_production=require_production,
        )
    system, force_terms, constraints = build_mlx_system_from_artifact(
        artifact,
        restraint_k=restraint_k,
        constraint_max_iterations=constraint_max_iterations,
        eager_nonbonded_pair_limit=eager_nonbonded_pair_limit,
    )
    force_terms = _bind_initial_pme_plans(
        force_terms,
        system.cell,
        require_production=require_production,
    )
    resolved_skin = _resolve_run_neighbor_skin(neighbor_skin, force_terms)
    masses = np.asarray(system.masses, dtype=np.float32)
    unit_system = artifact.unit_system
    ke_scale = 1.0 if unit_system is None else unit_system.kinetic_energy_scale
    kb = 1.0 if unit_system is None else unit_system.boltzmann_constant
    velocities = (
        _initialize_system_velocities(
            system,
            masses,
            temperature=temperature,
            seed=seed,
            kinetic_energy_scale=ke_scale,
            boltzmann_constant=kb,
        )
        if rescale_initial_velocities
        else np.asarray(system.velocities, dtype=np.float32)
    )
    velocities = _project_and_rescale_velocities(
        velocities,
        positions=np.asarray(system.positions, dtype=np.float32),
        masses=masses,
        constraints=constraints,
        cell=system.cell,
        temperature=temperature,
        kinetic_energy_scale=ke_scale,
        boltzmann_constant=kb,
        rescale=rescale_initial_velocities,
    )
    neighbor_manager = _production_neighbor_manager(
        system,
        force_terms,
        require_production=require_production,
        fixed_cell=not use_npt,
        neighbor_skin=resolved_skin,
        neighbor_check_interval=neighbor_check_interval,
    )
    barostat = (
        MonteCarloBarostat(
            pressure=_pressure_atm_to_internal(pressure_atm, unit_system),
            temperature=temperature,
            interval=barostat_interval,
            max_log_volume_scale=barostat_max_log_volume_scale,
            seed=seed,
            mode=barostat_mode,
            axes=barostat_axes,
        )
        if use_npt
        else None
    )
    cmm_interval = center_of_mass_motion_interval(prepared_system.metadata.protocol_metadata)
    return Simulation(
        system.positions,
        velocities,
        masses=masses,
        cell=system.cell,
        force_terms=force_terms,
        thermostat=LangevinThermostat(temperature=temperature, friction=friction, seed=seed),
        barostat=barostat,
        molecule_ids=system.molecule_ids if use_npt else None,
        constraints=constraints,
        neighbor_manager=neighbor_manager,
        dt=dt,
        sample_interval=sample_interval,
        diagnostic_interval=diagnostic_interval,
        pressure_diagnostics=pressure_diagnostics,
        center_of_mass_motion_interval=cmm_interval,
        compile_force_evaluator=_compile_force_evaluator_safe(force_terms),
        unit_system=unit_system,
        virtual_sites=system.virtual_sites,
        symbols=tuple(str(item) for item in prepared_system.symbols.tolist()),
        retention=retention,
        sinks=sinks,
    )


def _protocol_with_overrides(
    source_protocol: Mapping[str, Any],
    overrides: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    source = deepcopy(dict(source_protocol))
    requested = {} if overrides is None else deepcopy(dict(overrides))
    unknown = sorted(set(requested) - _PROTOCOL_OVERRIDE_FIELDS)
    if unknown:
        msg = "unsupported protocol override fields: " + ", ".join(unknown)
        raise ValueError(msg)
    effective = {**source, **requested}
    source_decision = validate_md_protocol_request(source)
    validation_decision = validate_md_protocol_request(effective)
    # A CLI request matching the source ensemble must retain its source identity.
    if source_decision.accepted and source_decision.metadata == validation_decision.metadata:
        overrides = None
        requested = {}
        effective = source
    differences = {
        name: {
            "source": deepcopy(source.get(name)),
            "validation": deepcopy(effective[name]),
        }
        for name in sorted(requested)
        if source.get(name) != effective[name]
    }
    return effective, {
        "kind": "project_defined_validation" if overrides is not None else "source",
        "source_protocol": source,
        "source_protocol_resolved": deepcopy(source_decision.metadata),
        "validation_protocol": deepcopy(effective),
        "validation_protocol_resolved": deepcopy(validation_decision.metadata),
        "protocol_diff": differences,
    }


def run_gpcrmd_mlx(
    *,
    out: str | Path,
    target_id: str | None = None,
    cache: str | Path | None = None,
    registry_path: str | Path | None = None,
    steps: int = 2000,
    sample_interval: int = 10,
    dt: float = 0.001,
    temperature: float = 300.0,
    friction: float = 1.0,
    seed: int | None = 7,
    restraint_k: float = 5.0,
    minimize_steps: int = 50,
    equilibration_steps: int = 100,
    constraint_max_iterations: int = 4,
    diagnostic_interval: int | None = None,
    neighbor_skin: float = GPCRMD_NEIGHBOR_SKIN,
    neighbor_check_interval: int = 1,
    force: bool = False,
    electrostatics: str = "pme",
    _capture_outputs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Import or load a GPCRmd prepared artifact and run the short MLX NVT path."""

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = out_dir / TRAJECTORY_NAME
    run_report_path = out_dir / GPCRMD_RUN_REPORT_NAME
    import_report_path = out_dir / GPCRMD_IMPORT_REPORT_NAME

    import_payload = None
    compatibility_report = None
    prepared_path = out_dir
    exported = False
    imported = False
    resolved_target_id = target_id
    resolved_dynamics_id = None

    if cache is not None:
        if trajectory_path.exists() and not force:
            payload = _gpcrmd_run_report_payload(
                status="blocked",
                target_id=resolved_target_id,
                dynamics_id=resolved_dynamics_id,
                out_dir=out_dir,
                prepared_path=out_dir if _prepared_artifact_files_exist(out_dir) else None,
                trajectory_path=None,
                planned_trajectory_path=trajectory_path,
                run_report_path=run_report_path,
                import_report_path=import_report_path if import_report_path.exists() else None,
                exported=False,
                imported=False,
                trajectory_written=False,
                blockers=(f"output_exists:{trajectory_path}",),
                compatibility_report=None,
                import_report=None,
                run_metadata=None,
                diagnostic_summary=None,
            )
            _write_gpcrmd_run_report(run_report_path, payload)
            return payload
        try:
            attempt = attempt_gpcrmd_prepared_artifact_import(
                cache,
                out_dir,
                target_id=target_id,
                registry_path=registry_path,
            )
        except (GPCRmdInspectionError, GPCRmdTargetError) as exc:
            _remove_output_file(trajectory_path)
            payload = _gpcrmd_run_report_payload(
                status="blocked",
                target_id=resolved_target_id,
                dynamics_id=resolved_dynamics_id,
                out_dir=out_dir,
                prepared_path=None,
                trajectory_path=None,
                planned_trajectory_path=trajectory_path,
                run_report_path=run_report_path,
                import_report_path=None,
                exported=False,
                imported=False,
                trajectory_written=False,
                blockers=(f"target_selection:{exc}",),
                compatibility_report=None,
                import_report=None,
                run_metadata=None,
                diagnostic_summary=None,
            )
            _write_gpcrmd_run_report(run_report_path, payload)
            return payload
        write_gpcrmd_import_report(import_report_path, attempt)
        import_payload = attempt.to_json_dict()
        compatibility_report = attempt.compatibility_report.to_json_dict()
        resolved_target_id = attempt.target_id
        resolved_dynamics_id = attempt.dynamics_id
        exported = attempt.exported
        imported = attempt.exported
        if not attempt.exported:
            _remove_output_file(trajectory_path)
            payload = _gpcrmd_run_report_payload(
                status="blocked",
                target_id=resolved_target_id,
                dynamics_id=resolved_dynamics_id,
                out_dir=out_dir,
                prepared_path=None,
                trajectory_path=None,
                planned_trajectory_path=trajectory_path,
                run_report_path=run_report_path,
                import_report_path=import_report_path,
                exported=False,
                imported=False,
                trajectory_written=False,
                blockers=attempt.blockers,
                compatibility_report=compatibility_report,
                import_report=import_payload,
                run_metadata=None,
                diagnostic_summary=None,
            )
            _write_gpcrmd_run_report(run_report_path, payload)
            return payload
        prepared_path = Path(str(attempt.prepared_artifact_path))
    else:
        missing = _missing_prepared_artifact_files(out_dir)
        if missing:
            _remove_output_file(trajectory_path)
            payload = _gpcrmd_run_report_payload(
                status="blocked",
                target_id=resolved_target_id,
                dynamics_id=resolved_dynamics_id,
                out_dir=out_dir,
                prepared_path=None,
                trajectory_path=None,
                planned_trajectory_path=trajectory_path,
                run_report_path=run_report_path,
                import_report_path=None,
                exported=False,
                imported=False,
                trajectory_written=False,
                blockers=tuple(f"missing_prepared_artifact:{path}" for path in missing),
                compatibility_report=None,
                import_report=None,
                run_metadata=None,
                diagnostic_summary=None,
            )
            _write_gpcrmd_run_report(run_report_path, payload)
            return payload

    try:
        prepared = load_prepared_system(prepared_path)
    except (FileNotFoundError, ValueError) as exc:
        _remove_output_file(trajectory_path)
        payload = _gpcrmd_run_report_payload(
            status="blocked",
            target_id=resolved_target_id,
            dynamics_id=resolved_dynamics_id,
            out_dir=out_dir,
            prepared_path=prepared_path,
            trajectory_path=None,
            planned_trajectory_path=trajectory_path,
            run_report_path=run_report_path,
            import_report_path=import_report_path if cache is not None else None,
            exported=exported,
            imported=imported,
            trajectory_written=False,
            blockers=(f"prepared_artifact:{exc}",),
            compatibility_report=compatibility_report,
            import_report=import_payload,
            run_metadata=None,
            diagnostic_summary=None,
        )
        _write_gpcrmd_run_report(run_report_path, payload)
        return payload

    identity_blockers, identity = _gpcrmd_artifact_identity_blockers(prepared, target_id=target_id)
    resolved_target_id = str(identity.get("target_id") or resolved_target_id or "")
    resolved_dynamics_id = identity.get("dynamics_id", resolved_dynamics_id)
    artifact_compatibility = prepared.metadata.compatibility_report
    if compatibility_report is None:
        compatibility_report = artifact_compatibility
    if identity_blockers:
        _remove_output_file(trajectory_path)
        payload = _gpcrmd_run_report_payload(
            status="blocked",
            target_id=resolved_target_id or None,
            dynamics_id=resolved_dynamics_id,
            out_dir=out_dir,
            prepared_path=prepared_path,
            trajectory_path=None,
            planned_trajectory_path=trajectory_path,
            run_report_path=run_report_path,
            import_report_path=import_report_path if cache is not None else None,
            exported=exported,
            imported=imported,
            trajectory_written=False,
            blockers=identity_blockers,
            compatibility_report=compatibility_report,
            import_report=import_payload,
            run_metadata=None,
            diagnostic_summary=None,
        )
        _write_gpcrmd_run_report(run_report_path, payload)
        return payload

    if trajectory_path.exists() and not force:
        payload = _gpcrmd_run_report_payload(
            status="blocked",
            target_id=resolved_target_id or None,
            dynamics_id=resolved_dynamics_id,
            out_dir=out_dir,
            prepared_path=prepared_path,
            trajectory_path=None,
            planned_trajectory_path=trajectory_path,
            run_report_path=run_report_path,
            import_report_path=import_report_path if cache is not None else None,
            exported=exported,
            imported=imported,
            trajectory_written=False,
            blockers=(f"output_exists:{trajectory_path}",),
            compatibility_report=compatibility_report,
            import_report=import_payload,
            run_metadata=None,
            diagnostic_summary=None,
        )
        _write_gpcrmd_run_report(run_report_path, payload)
        return payload

    try:
        electrostatics_report = _gpcrmd_electrostatics_report(
            prepared_path,
            requested_electrostatics=electrostatics,
        )
    except (MLXCompatibilityError, FileNotFoundError, ValueError) as exc:
        electrostatics_report = {
            "status": "blocked",
            "route": electrostatics,
            "metadata_model": None,
            "requested_electrostatics": electrostatics,
            "production_ready": False,
            "blockers": (f"readiness_validation:{exc}",),
        }
    electrostatics_blockers = tuple(
        f"electrostatics:{item}" for item in electrostatics_report["blockers"]
    )
    if electrostatics_blockers:
        _remove_output_file(trajectory_path)
        payload = _gpcrmd_run_report_payload(
            status="blocked",
            target_id=resolved_target_id or None,
            dynamics_id=resolved_dynamics_id,
            out_dir=out_dir,
            prepared_path=prepared_path,
            trajectory_path=None,
            planned_trajectory_path=trajectory_path,
            run_report_path=run_report_path,
            import_report_path=import_report_path if cache is not None else None,
            exported=exported,
            imported=imported,
            trajectory_written=False,
            blockers=electrostatics_blockers,
            compatibility_report=compatibility_report,
            import_report=import_payload,
            run_metadata=None,
            diagnostic_summary=None,
            electrostatics_report=electrostatics_report,
        )
        _write_gpcrmd_run_report(run_report_path, payload)
        return payload

    captured_run_outputs: dict[str, Any] = {}
    try:
        run_mlx(
            prepared_path,
            out=trajectory_path,
            steps=steps,
            sample_interval=sample_interval,
            dt=dt,
            temperature=temperature,
            friction=friction,
            seed=seed,
            restraint_k=restraint_k,
            require_production=True,
            minimize_steps=minimize_steps,
            equilibration_steps=equilibration_steps,
            constraint_max_iterations=constraint_max_iterations,
            diagnostic_interval=diagnostic_interval,
            neighbor_skin=neighbor_skin,
            neighbor_check_interval=neighbor_check_interval,
            runtime_electrostatics_model=(
                "cutoff" if electrostatics_report["route"] == "short-range-prototype" else None
            ),
            metadata_overrides={
                "kind": "gpcrmd_mlx_nvt",
                "workflow": "run_gpcrmd_mlx",
                "gpcrmd_target_id": resolved_target_id,
                "gpcrmd_dynamics_id": resolved_dynamics_id,
                "electrostatics_model": electrostatics_report["metadata_model"],
                "electrostatics_route": electrostatics_report["route"],
                "electrostatics_production_ready": electrostatics_report["production_ready"],
                "electrostatics_readiness_status": electrostatics_report["status"],
            },
            _capture_outputs=captured_run_outputs,
        )
    except ProtocolCompatibilityError as exc:
        _remove_output_file(trajectory_path)
        payload = _gpcrmd_run_report_payload(
            status="blocked",
            target_id=resolved_target_id or None,
            dynamics_id=resolved_dynamics_id,
            out_dir=out_dir,
            prepared_path=prepared_path,
            trajectory_path=None,
            planned_trajectory_path=trajectory_path,
            run_report_path=run_report_path,
            import_report_path=import_report_path if cache is not None else None,
            exported=exported,
            imported=imported,
            trajectory_written=False,
            blockers=tuple(f"unsupported_protocol:{item}" for item in exc.blockers),
            compatibility_report=compatibility_report,
            import_report=import_payload,
            run_metadata=None,
            diagnostic_summary=None,
        )
        _write_gpcrmd_run_report(run_report_path, payload)
        return payload
    except (MLXCompatibilityError, FileNotFoundError, ValueError) as exc:
        _remove_output_file(trajectory_path)
        payload = _gpcrmd_run_report_payload(
            status="blocked",
            target_id=resolved_target_id or None,
            dynamics_id=resolved_dynamics_id,
            out_dir=out_dir,
            prepared_path=prepared_path,
            trajectory_path=None,
            planned_trajectory_path=trajectory_path,
            run_report_path=run_report_path,
            import_report_path=import_report_path if cache is not None else None,
            exported=exported,
            imported=imported,
            trajectory_written=False,
            blockers=(f"mlx_run:{exc}",),
            compatibility_report=compatibility_report,
            import_report=import_payload,
            run_metadata=None,
            diagnostic_summary=None,
        )
        _write_gpcrmd_run_report(run_report_path, payload)
        return payload

    record = captured_run_outputs.get("trajectory")
    if record is None:
        record = load_npz_trajectory(trajectory_path)
    if _capture_outputs is not None:
        _capture_outputs["trajectory"] = record
        _capture_outputs["prepared"] = prepared
    payload = _gpcrmd_run_report_payload(
        status="ran",
        target_id=resolved_target_id or None,
        dynamics_id=resolved_dynamics_id,
        out_dir=out_dir,
        prepared_path=prepared_path,
        trajectory_path=trajectory_path,
        planned_trajectory_path=trajectory_path,
        run_report_path=run_report_path,
        import_report_path=import_report_path if cache is not None else None,
        exported=exported,
        imported=imported,
        trajectory_written=True,
        blockers=(),
        compatibility_report=compatibility_report,
        import_report=import_payload,
        run_metadata=record.metadata,
        diagnostic_summary=_trajectory_diagnostic_summary(record),
        electrostatics_report=electrostatics_report,
    )
    _write_gpcrmd_run_report(run_report_path, payload)
    return payload


def _missing_prepared_artifact_files(out_dir: Path) -> tuple[Path, ...]:
    return tuple(path for path in (out_dir / JSON_NAME, out_dir / NPZ_NAME) if not path.exists())


def _artifact_with_runtime_electrostatics(
    artifact: PreparedMLXArtifact,
    model: str,
) -> PreparedMLXArtifact:
    metadata = dict(artifact.metadata)
    report = dict(metadata.get("compatibility_report", {}))
    metadata["electrostatics"] = model
    metadata["electrostatics_model"] = model
    report["electrostatics"] = model
    report["electrostatics_model"] = model
    metadata["compatibility_report"] = report
    return replace(artifact, metadata=metadata)


def _platform_boundary_metadata() -> dict[str, Any]:
    report = get_platform_boundary_report()
    return {
        "product_runtime": report.product_runtime,
        "runtime": report.runtime.to_dict(),
        "sections": [section.name for section in report.sections],
        "reference_engine_policy": dict(report.reference_engine_policy),
    }


def _prepared_artifact_files_exist(out_dir: Path) -> bool:
    return all(path.exists() for path in (out_dir / JSON_NAME, out_dir / NPZ_NAME))


def _gpcrmd_artifact_identity_blockers(
    prepared: PreparedSystem,
    *,
    target_id: str | None,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    source = prepared.metadata.source
    artifact_target_id = source.get("gpcrmd_target_id")
    artifact_dynamics_id = source.get("gpcrmd_dynamics_id")
    blockers: list[str] = []
    if artifact_target_id is None:
        blockers.append("prepared_artifact:not_gpcrmd")
    elif target_id is not None and str(artifact_target_id) != str(target_id):
        blockers.append(f"target_mismatch:requested={target_id}:artifact={artifact_target_id}")
    return tuple(blockers), {
        "target_id": artifact_target_id,
        "dynamics_id": artifact_dynamics_id,
    }


def _gpcrmd_run_report_payload(
    *,
    status: str,
    target_id: str | None,
    dynamics_id: Any,
    out_dir: Path,
    prepared_path: Path | None,
    trajectory_path: Path | None,
    planned_trajectory_path: Path,
    run_report_path: Path,
    import_report_path: Path | None,
    exported: bool,
    imported: bool,
    trajectory_written: bool,
    blockers: tuple[str, ...],
    compatibility_report: dict[str, Any] | None,
    import_report: dict[str, Any] | None,
    run_metadata: dict[str, Any] | None,
    diagnostic_summary: dict[str, Any] | None,
    electrostatics_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "target_id": target_id,
        "dynamics_id": None if dynamics_id is None else int(dynamics_id),
        "out_dir": str(out_dir),
        "prepared_artifact_path": None if prepared_path is None else str(prepared_path),
        "trajectory_path": None if trajectory_path is None else str(trajectory_path),
        "planned_trajectory_path": str(planned_trajectory_path),
        "run_report_path": str(run_report_path),
        "import_report_path": None if import_report_path is None else str(import_report_path),
        "exported": bool(exported),
        "imported": bool(imported),
        "trajectory_written": bool(trajectory_written),
        "blockers": list(blockers),
        "compatibility_report": compatibility_report,
        "import_report": import_report,
        "run_metadata": run_metadata,
        "diagnostic_summary": diagnostic_summary,
        "electrostatics_report": electrostatics_report,
    }


def _gpcrmd_electrostatics_report(
    prepared_path: Path,
    *,
    requested_electrostatics: str,
) -> dict[str, Any]:
    requested = requested_electrostatics.strip().lower().replace("_", "-")
    if requested in {"short-range", "short-range-prototype"}:
        artifact = load_prepared_mlx_artifact(prepared_path, require_production=True)
        artifact_mode = str(
            artifact.metadata.get("electrostatics_model")
            or dict(artifact.metadata.get("compatibility_report", {})).get("electrostatics_model")
            or "cutoff"
        )
        return {
            "status": "prototype_allowed",
            "route": "short-range-prototype",
            "metadata_model": "short_range_electrostatics_prototype",
            "requested_electrostatics": requested_electrostatics,
            "artifact_electrostatics_model": artifact_mode,
            "production_ready": False,
            "blockers": (),
            "warnings": ("short-range-prototype is not production GPCRmd PME electrostatics",),
        }
    if requested != "pme":
        return {
            "status": "blocked",
            "route": requested_electrostatics,
            "metadata_model": None,
            "requested_electrostatics": requested_electrostatics,
            "production_ready": False,
            "blockers": ("unknown_requested_mode:expected_pme_or_short-range-prototype",),
        }

    artifact = load_prepared_mlx_artifact(prepared_path, require_production=True)
    from mlx_atomistic.artifacts import _pme_config_from_artifact  # local private gate reuse
    from mlx_atomistic.topology import Topology

    arrays = artifact.arrays
    config = _pme_config_from_artifact(artifact.metadata, arrays, required=False)
    nonbonded_cutoff = _metadata_nonbonded_cutoff(artifact.metadata)
    topology = Topology.from_sequences(
        n_atoms=artifact.atom_count,
        bonds=np.asarray(arrays["bonds"], dtype=np.int32),
        angles=np.asarray(arrays["angles"], dtype=np.int32),
        dihedrals=np.asarray(arrays["dihedrals"], dtype=np.int32),
        impropers=np.asarray(arrays.get("impropers", np.empty((0, 4))), dtype=np.int32),
        partial_charges=np.asarray(arrays["charges"], dtype=np.float32),
        nonbonded_exception_pairs=np.asarray(
            arrays.get("nonbonded_exception_pairs", np.empty((0, 2))),
            dtype=np.int32,
        ),
        exclude_bonds=True,
        nonbonded_cutoff=nonbonded_cutoff,
    )
    report = pme_readiness_report(
        atom_count=artifact.atom_count,
        charges=arrays["charges"],
        cell_lengths=arrays.get("cell_lengths", np.asarray([])),
        config=config,
        nonbonded_cutoff=nonbonded_cutoff,
        exclusion_count=len(topology.exclusion_set),
        one_four_count=len(topology.one_four_set),
        explicit_exception_count=int(
            np.asarray(arrays.get("nonbonded_exception_pairs", np.empty((0, 2)))).shape[0]
        ),
        cell_matrix=(
            None
            if np.asarray(arrays.get("cell_matrix", np.asarray([]))).size == 0
            else arrays["cell_matrix"]
        ),
    )
    return {
        **report,
        "route": "pme",
        "metadata_model": "pme",
        "requested_electrostatics": requested_electrostatics,
        "production_ready": report["status"] == "ready",
    }


def _trajectory_diagnostic_summary(record: TrajectoryRecord) -> dict[str, Any]:
    positions = np.asarray(record.sampled_positions)
    velocities = np.asarray(record.sampled_velocities)
    total_energy = np.asarray(record.total_energy)
    potential_energy = np.asarray(record.potential_energy)
    kinetic_energy = np.asarray(record.kinetic_energy)
    temperature = np.asarray(record.temperature)
    pressure = np.asarray(record.pressure)
    constraint_error = np.asarray(record.constraint_max_error)
    term_finite = {
        name: bool(np.all(np.isfinite(np.asarray(values))))
        for name, values in record.potential_energy_by_term.items()
    }
    return {
        "sampled_frame_count": int(positions.shape[0]),
        "atom_count": int(positions.shape[1]) if positions.ndim == 3 else None,
        "diagnostic_count": int(total_energy.shape[0]),
        "positions_finite": bool(np.all(np.isfinite(positions))),
        "velocities_finite": bool(np.all(np.isfinite(velocities))),
        "potential_energy_finite": bool(np.all(np.isfinite(potential_energy))),
        "kinetic_energy_finite": bool(np.all(np.isfinite(kinetic_energy))),
        "total_energy_finite": bool(np.all(np.isfinite(total_energy))),
        "temperature_finite": bool(np.all(np.isfinite(temperature))),
        "pressure_finite": bool(np.all(np.isfinite(pressure))),
        "energy_terms_finite": term_finite,
        "final_total_energy": _last_float(total_energy),
        "final_temperature": _last_float(temperature),
        "max_constraint_error_A": (
            float(np.max(constraint_error)) if constraint_error.size else None
        ),
    }


def _last_float(values: np.ndarray) -> float | None:
    return None if values.size == 0 else float(values.reshape(-1)[-1])


def _write_gpcrmd_run_report(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _remove_output_file(path: Path) -> None:
    if path.is_file() or path.is_symlink():
        path.unlink()


def run_steered_mlx(
    prepared: str | Path | PreparedSystem,
    *,
    out: str | Path | None = None,
    steps: int = 25_000,
    sample_interval: int = 50,
    dt: float = 0.001,
    temperature: float = 300.0,
    friction: float = 5.0,
    seed: int | None = 7,
    restraint_k: float = 20.0,
    bias_k: float = 200.0,
    target_velocity: float | None = None,
    direction: np.ndarray | None = None,
    minimize_steps: int = 50,
    equilibration_steps: int = 100,
    constraint_max_iterations: int = 4,
    diagnostic_interval: int | None = None,
    retain_sampled_frames: bool | None = None,
    retain_diagnostics: bool | None = None,
    max_trajectory_bytes: int | None = None,
):
    """Run MLX steered NVT in memory; write an NPZ trajectory only when ``out`` is given."""

    if minimize_steps < 0 or equilibration_steps < 0:
        raise ValueError("minimize_steps and equilibration_steps must be non-negative")
    if isinstance(prepared, (str, Path)):
        prepared_dir = Path(prepared)
        artifact = load_prepared_mlx_artifact(prepared_dir, require_production=False)
        prepared_system = _prepared_system_from_artifact(artifact)
    else:
        prepared_dir = None
        prepared_system = prepared
        artifact = _artifact_from_prepared_system(prepared_system, require_production=False)
    effective_retain_sampled_frames = (
        (out is not None) if retain_sampled_frames is None else bool(retain_sampled_frames)
    )
    effective_retain_diagnostics = (
        (out is not None or effective_retain_sampled_frames)
        if retain_diagnostics is None
        else bool(retain_diagnostics)
    )
    if out is not None and not effective_retain_sampled_frames:
        msg = "out requires retain_sampled_frames=True"
        raise ValueError(msg)
    if prepared_dir is not None and out is not None:
        input_base = prepared_dir.parent if prepared_dir.is_file() else prepared_dir
        _validate_output_paths(
            {"out": out},
            protected_inputs=_protected_prepared_inputs(
                prepared_dir,
                base_dir=input_base,
                metadata=artifact.metadata,
            ),
            reserved_dirs={"prepared_dir": input_base},
        )
    protocol_report = validate_md_protocol_request(
        prepared_system.metadata.protocol_metadata,
        raise_on_blockers=True,
    )
    if diagnostic_interval is None:
        diagnostic_interval = sample_interval

    system, force_terms, constraints = build_mlx_system_from_artifact(
        artifact,
        restraint_k=restraint_k,
        constraint_max_iterations=constraint_max_iterations,
    )
    if system.virtual_sites is not None:
        msg = "steered MLX does not support virtual sites"
        raise ValueError(msg)
    if out is not None and max_trajectory_bytes is not None:
        _preflight_trajectory_outputs(
            max_trajectory_bytes=max_trajectory_bytes,
            n_atoms=int(np.asarray(system.positions).shape[0]),
            start_step=0,
            steps=steps,
            sample_interval=sample_interval,
            diagnostic_interval=diagnostic_interval,
            has_cell=system.cell is not None,
            dcd_requested=False,
            npz_requested=True,
        )
    masses = np.asarray(system.masses, dtype=np.float32)
    unit_system = artifact.unit_system or MDUnitSystem.from_metadata(prepared_system.metadata.units)
    kinetic_energy_scale = unit_system.kinetic_energy_scale
    force_to_acceleration_scale = unit_system.force_to_acceleration_scale
    boltzmann_constant = unit_system.boltzmann_constant
    velocities = _initialize_system_velocities(
        system,
        masses,
        temperature=temperature,
        seed=seed,
        kinetic_energy_scale=kinetic_energy_scale,
        boltzmann_constant=boltzmann_constant,
    )
    velocities = _project_and_rescale_velocities(
        velocities,
        positions=np.asarray(system.positions, dtype=np.float32),
        masses=masses,
        constraints=constraints,
        cell=system.cell,
        temperature=temperature,
        kinetic_energy_scale=kinetic_energy_scale,
        boltzmann_constant=boltzmann_constant,
    )
    ligand_mask = np.asarray(prepared_system.ligand_mask, dtype=bool)
    ligand_indices = np.flatnonzero(ligand_mask).astype(np.int32)
    if ligand_indices.size == 0:
        msg = "steered MLX requires a non-empty ligand_mask"
        raise ValueError(msg)
    if direction is None:
        direction = np.asarray(
            prepared_system.metadata.selections.get(
                "steering_bias_direction",
                prepared_system.metadata.selections.get("steering_exit_vector", [1.0, 0.0, 0.0]),
            ),
            dtype=np.float32,
        )
    if target_velocity is None:
        target_velocity = float(
            prepared_system.metadata.selections.get("recommended_steering_velocity_A_per_ps", 0.35)
        )
    direction = np.asarray(direction, dtype=np.float32)
    direction = direction / np.linalg.norm(direction)

    run_started = time.perf_counter()
    if minimize_steps > 0 or equilibration_steps > 0:
        protocol = MinimizeThenNVTProtocol(
            minimize_steps=minimize_steps,
            equilibration_steps=equilibration_steps,
            production_steps=0,
            dt=dt,
            sample_interval=1,
            temperature=temperature,
            friction=friction,
            seed=seed,
            diagnostic_interval=1,
            compile_force_evaluator=False,
            ensemble=protocol_report.metadata["ensemble"],
            proof_mode=protocol_report.metadata["proof_mode"],
            barostat=protocol_report.metadata["barostat"],
            npt_barostat=protocol_report.metadata["npt_barostat"],
            membrane_barostat=protocol_report.metadata["membrane_barostat"],
        )
        protocol_result = run_minimize_then_nvt(
            np.asarray(system.positions, dtype=np.float32),
            velocities,
            masses=masses,
            force_terms=force_terms,
            protocol=protocol,
            cell=system.cell,
            constraints=constraints,
            unit_system=unit_system,
        )
        minimize_steps = int(protocol_result.minimization.steps)
        start_state = protocol_result.production.final_state
        start_positions = start_state.positions
        start_velocities = start_state.velocities
    else:
        start_positions = system.positions
        start_velocities = velocities

    start_cv = float(
        np.asarray(
            SteeredCOMBiasPotential(
                ligand_indices,
                direction=direction,
                target=0.0,
                k=bias_k,
                masses=masses,
            ).collective_variable(start_positions, cell=system.cell)
        )
    )
    result = simulate_steered_nvt(
        start_positions,
        start_velocities,
        masses=masses,
        ligand_indices=ligand_indices,
        direction=direction,
        target_start=start_cv,
        target_velocity=target_velocity,
        k=bias_k,
        cell=system.cell,
        force_terms=force_terms,
        config=SimulationConfig(
            dt=dt,
            steps=steps,
            sample_interval=sample_interval,
            kinetic_energy_scale=kinetic_energy_scale,
            force_to_acceleration_scale=force_to_acceleration_scale,
            boltzmann_constant=boltzmann_constant,
            diagnostic_interval=diagnostic_interval,
            compile_force_evaluator=False,
            retain_sampled_frames=effective_retain_sampled_frames,
            retain_diagnostics=effective_retain_diagnostics,
        ),
        thermostat=LangevinThermostat(
            temperature=temperature,
            friction=friction,
            seed=seed,
            rng_step_offset=equilibration_steps,
        ),
        constraints=constraints,
    )
    elapsed_wall_seconds = time.perf_counter() - run_started
    if out is not None:
        metadata: dict[str, Any] = {
            "kind": "mlx_steered_md",
            "engine": "mlx_atomistic",
            "prepared_artifact_version": prepared_system.metadata.artifact_version,
            "parameter_source": prepared_system.metadata.parameter_source,
            "production_force_field": False,
            "pdb_id": prepared_system.metadata.source.get("pdb_id"),
            "ligand_resname": prepared_system.metadata.selections.get("ligand_resname"),
            "dt": dt,
            "steps": steps,
            "sample_interval": sample_interval,
            "temperature": temperature,
            "friction": friction,
            "seed": seed,
            "restraint_k": restraint_k,
            "bias_k": bias_k,
            "target_velocity_A_per_ps": target_velocity,
            "steering_direction": direction.astype(float).tolist(),
            "steering_direction_basis": prepared_system.metadata.selections.get(
                "steering_direction_basis",
                "not specified",
            ),
            "start_cv_A": start_cv,
            "minimize_steps": minimize_steps,
            "equilibration_steps": equilibration_steps,
            "constraint_max_iterations": constraint_max_iterations,
            "constraint_solver_report": _constraint_solver_report(
                constraints, requested_max_iterations=constraint_max_iterations
            ),
            "diagnostic_interval": diagnostic_interval,
            "elapsed_wall_seconds": elapsed_wall_seconds,
            "integration_steps_per_second": (
                (steps + equilibration_steps) / elapsed_wall_seconds
                if elapsed_wall_seconds > 0.0
                else None
            ),
            "simulated_time_ps": steps * dt,
            "simulated_ps_per_wall_second": (
                (steps * dt) / elapsed_wall_seconds if elapsed_wall_seconds > 0.0 else None
            ),
            "units": prepared_system.metadata.units,
            "warnings": [
                *prepared_system.metadata.warnings,
                "Trajectory uses a moving harmonic COM restraint; interpret it as steered MD.",
            ],
        }
        metadata.update(protocol_report.metadata)
        _save_trajectory(
            out,
            result,
            max_bytes=max_trajectory_bytes,
            symbols=tuple(str(item) for item in prepared_system.symbols.tolist()),
            cell=system.cell,
            metadata=metadata,
        )
    return result


__all__ = [
    "GPCRMD_RUN_REPORT_NAME",
    "PreparedSimulationBundle",
    "STEERED_TRAJECTORY_NAME",
    "TRAJECTORY_NAME",
    "build_mlx_simulation_bundle",
    "build_mlx_system",
    "configure_prepared_pme",
    "initialize_velocities",
    "run_gpcrmd_mlx",
    "run_mlx",
    "run_steered_mlx",
    "simulation_from_prepared",
]
