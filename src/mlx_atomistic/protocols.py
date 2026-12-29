"""Reusable molecular dynamics protocol runners."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx

from mlx_atomistic._md_thermodynamics import _remove_center_of_mass_velocity, _thermal_dof
from mlx_atomistic.constraints import DistanceConstraints, _require_valid_distances
from mlx_atomistic.core import Cell
from mlx_atomistic.force_evaluation import ForceTerm
from mlx_atomistic.md import (
    LangevinThermostat,
    NVTResult,
    RuntimeReporter,
    SimulationConfig,
    _MDPressureCheck,
    _NVTSegmentCarry,
    _reject_unbudgeted_sample_reporters,
    _resolve_pressure_diagnostics,
    _simulate_nvt,
    kinetic_energy,
)
from mlx_atomistic.minimize import MinimizationResult, minimize_energy
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.runtime import ReadinessReport
from mlx_atomistic.units import MDUnitSystem
from mlx_atomistic.virtual_sites import VirtualSiteManager

NVT_PROOF_MODE = "short_nvt"
NPT_PROOF_MODE = "short_npt"
DEFAULT_PROOF_ENSEMBLE = "nvt"


@dataclass(frozen=True)
class ProtocolCompatibilityReport:
    """Compatibility decision for the GPCRmd MLX proof protocol."""

    accepted: bool
    ensemble: str
    proof_mode: str
    barostat: str
    blockers: tuple[str, ...]
    metadata: dict[str, Any]


class ProtocolCompatibilityError(ValueError):
    """Raised when a requested protocol is outside the GPCRmd MLX proof gate."""

    def __init__(self, report: ProtocolCompatibilityReport) -> None:
        self.report = report
        self.blockers = report.blockers
        blockers = ", ".join(report.blockers)
        super().__init__(f"unsupported protocol blockers: {blockers}")


@dataclass(frozen=True)
class MinimizeThenNVTProtocol:
    """Minimal production-style protocol: minimize, equilibrate, then sample NVT."""

    minimize_steps: int = 200
    minimize_step_size: float = 1e-4
    force_tolerance: float = 1e-3
    equilibration_steps: int = 1000
    production_steps: int = 5000
    dt: float = 0.001
    sample_interval: int = 100
    temperature: float = 300.0
    friction: float = 1.0
    seed: int | None = 7
    diagnostic_interval: int = 1
    compile_force_evaluator: bool = True
    retain_sampled_frames: bool = True
    retain_diagnostics: bool = True
    center_of_mass_motion_interval: int | None = None
    ensemble: str = "NVT"
    proof_mode: str = NVT_PROOF_MODE
    barostat: str | bool | None = None
    npt_barostat: bool = False
    membrane_barostat: str | bool | None = None

    def compatibility_report(
        self,
        *,
        raise_on_blockers: bool = False,
    ) -> ProtocolCompatibilityReport:
        """Return the fail-closed compatibility decision for this NVT runner."""

        report = validate_md_protocol_request(
            {
                "ensemble": self.ensemble,
                "proof_mode": self.proof_mode,
                "barostat": self.barostat,
                "npt_barostat": self.npt_barostat,
                "membrane_barostat": self.membrane_barostat,
            },
            raise_on_blockers=False,
        )
        if report.accepted and report.ensemble == "NPT":
            blocker = "npt_requires_simulate_npt"
            report = ProtocolCompatibilityReport(
                accepted=False,
                ensemble=report.ensemble,
                proof_mode=report.proof_mode,
                barostat=report.barostat,
                blockers=(blocker,),
                metadata={
                    **report.metadata,
                    "required_entry_point": "simulate_npt",
                    "unsupported_protocol_blockers": [blocker],
                },
            )
        if report.blockers and raise_on_blockers:
            raise ProtocolCompatibilityError(report)
        return report

    def protocol_metadata(self) -> dict[str, Any]:
        """Return normalized metadata for accepted NVT proof runs."""

        return self.compatibility_report(raise_on_blockers=True).metadata


@dataclass(frozen=True)
class ProtocolResult:
    """Outputs from a minimize/equilibrate/production workflow."""

    minimization: MinimizationResult
    equilibration: NVTResult | None
    production: NVTResult
    protocol_metadata: dict[str, Any] = field(default_factory=dict)


def validate_md_protocol_request(
    protocol_metadata: Mapping[str, Any] | None = None,
    *,
    ensemble: str | None = None,
    proof_mode: str | None = None,
    barostat: str | bool | None = None,
    npt_barostat: bool | None = None,
    membrane_barostat: str | bool | None = None,
    raise_on_blockers: bool = False,
) -> ProtocolCompatibilityReport:
    """Validate the shared MLX molecular-dynamics proof protocol gate.

    The proof gate accepts NVT and the first orthorhombic Monte Carlo NPT path.
    """

    metadata = dict(protocol_metadata or {})
    raw_ensemble = _first_present(ensemble, metadata.get("ensemble"))
    ensemble_was_explicit = raw_ensemble is not None
    requested_ensemble = str(_first_present(raw_ensemble, "NVT")).strip()
    requested_proof_mode = _first_present(proof_mode, metadata.get("proof_mode"))
    requested_barostat = _first_present(
        barostat,
        metadata.get("barostat"),
        metadata.get("barostat_type"),
    )
    requested_npt_barostat = _first_present(
        npt_barostat,
        metadata.get("npt_barostat"),
        False,
    )
    requested_membrane_barostat = _first_present(
        membrane_barostat,
        metadata.get("membrane_barostat"),
        metadata.get("membrane-barostat"),
    )

    normalized_ensemble = requested_ensemble.lower()
    normalized_proof_mode = (
        "" if requested_proof_mode is None else str(requested_proof_mode).strip().lower()
    )
    npt_barostat_flag = _is_requested(requested_npt_barostat)
    npt_barostat_requested = normalized_ensemble == "npt" or npt_barostat_flag
    barostat_requested = _is_requested(requested_barostat)
    membrane_barostat_requested = _is_requested(requested_membrane_barostat)
    requested_barostat_name = str(requested_barostat).strip().lower().replace("-", "_")
    supported_mc_names = {
        "monte_carlo",
        "montecarlo",
        "mc",
        "isotropic",
        "anisotropic",
        "membrane",
        "semi_isotropic",
        "semiisotropic",
    }
    barostat_is_supported_mc = (
        requested_barostat is True or requested_barostat_name in supported_mc_names
    )
    monte_carlo_npt = npt_barostat_requested and (
        barostat_is_supported_mc
        or (membrane_barostat_requested and not barostat_requested)
    )
    blockers: list[str] = []

    if normalized_ensemble not in {"nvt", "npt"}:
        blockers.append("unsupported_ensemble")
    if ensemble_was_explicit and normalized_ensemble == "nvt" and npt_barostat_flag:
        blockers.append("ensemble_barostat_mismatch")
    if npt_barostat_requested:
        if not monte_carlo_npt:
            blockers.append("barostat")
    elif normalized_ensemble != DEFAULT_PROOF_ENSEMBLE:
        blockers.append("unsupported_ensemble")
    expected_proof_mode = NPT_PROOF_MODE if npt_barostat_requested else NVT_PROOF_MODE
    if not normalized_proof_mode:
        normalized_proof_mode = expected_proof_mode
    if normalized_proof_mode != expected_proof_mode:
        blockers.append("unsupported_proof_mode")
    if barostat_requested and not npt_barostat_requested:
        blockers.append("barostat")
    if membrane_barostat_requested and not npt_barostat_requested:
        blockers.append("membrane_barostat")

    blocker_tuple = tuple(dict.fromkeys(blockers))
    barostat_value = "none"
    if monte_carlo_npt and membrane_barostat_requested:
        barostat_value = "monte_carlo_membrane"
    elif monte_carlo_npt:
        barostat_value = "monte_carlo"
    elif barostat_requested:
        barostat_value = str(requested_barostat)
    elif npt_barostat_requested:
        barostat_value = "missing"
    elif membrane_barostat_requested:
        barostat_value = "membrane"
    barostat_status = (
        "supported_monte_carlo"
        if monte_carlo_npt and not blocker_tuple
        else "unsupported_requested"
        if barostat_requested or membrane_barostat_requested or npt_barostat_requested
        else "not_required_for_nvt_proof"
    )
    normalized_output_ensemble = "NPT" if npt_barostat_requested else "NVT"
    report = ProtocolCompatibilityReport(
        accepted=not blocker_tuple,
        ensemble=normalized_output_ensemble,
        proof_mode=expected_proof_mode,
        barostat=barostat_value,
        blockers=blocker_tuple,
        metadata={
            "ensemble": normalized_output_ensemble,
            "proof_mode": expected_proof_mode,
            "barostat": barostat_value,
            "barostat_status": barostat_status,
            "npt_barostat": npt_barostat_requested,
            "membrane_barostat": membrane_barostat_requested,
            "barostat_mode": "membrane"
            if monte_carlo_npt
            and (
                membrane_barostat_requested
                or requested_barostat_name in {"membrane", "semi_isotropic", "semiisotropic"}
            )
            else requested_barostat_name
            if monte_carlo_npt and requested_barostat_name == "anisotropic"
            else "isotropic"
            if monte_carlo_npt
            else "none",
            "required_entry_point": (
                "simulate_npt" if normalized_output_ensemble == "NPT" else "simulate_nvt"
            ),
            "unsupported_protocol_blockers": list(blocker_tuple),
        },
    )
    if blocker_tuple and raise_on_blockers:
        raise ProtocolCompatibilityError(report)
    return report


def validate_gpcrmd_protocol_request(
    protocol_metadata: Mapping[str, Any] | None = None,
    *,
    ensemble: str | None = None,
    proof_mode: str | None = None,
    barostat: str | bool | None = None,
    npt_barostat: bool | None = None,
    membrane_barostat: str | bool | None = None,
    raise_on_blockers: bool = False,
) -> ProtocolCompatibilityReport:
    """Validate a GPCRmd request through the shared MD protocol gate.

    This compatibility name remains available for callers that predate the
    shared `validate_md_protocol_request` entry point.
    """

    return validate_md_protocol_request(
        protocol_metadata,
        ensemble=ensemble,
        proof_mode=proof_mode,
        barostat=barostat,
        npt_barostat=npt_barostat,
        membrane_barostat=membrane_barostat,
        raise_on_blockers=raise_on_blockers,
    )


def protocol_readiness_report(
    protocol_metadata: Mapping[str, Any] | None = None,
    *,
    ensemble: str | None = None,
    proof_mode: str | None = None,
    barostat: str | bool | None = None,
    npt_barostat: bool | None = None,
    membrane_barostat: str | bool | None = None,
) -> ReadinessReport:
    """Return the protocol gate as a shared readiness report."""

    report = validate_md_protocol_request(
        protocol_metadata,
        ensemble=ensemble,
        proof_mode=proof_mode,
        barostat=barostat,
        npt_barostat=npt_barostat,
        membrane_barostat=membrane_barostat,
    )
    return ReadinessReport(
        name="protocol",
        status="proof-level" if report.accepted else "blocked",
        blockers=report.blockers,
        metadata=report.metadata,
    )


def run_minimize_then_nvt(
    positions,
    velocities,
    masses,
    force_terms: ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...],
    *,
    protocol: MinimizeThenNVTProtocol | None = None,
    cell: Cell | None = None,
    constraints: DistanceConstraints | None = None,
    unit_system: MDUnitSystem | None = None,
    neighbor_manager: NeighborListManager | None = None,
    virtual_sites: VirtualSiteManager | None = None,
    pressure_diagnostics: bool | None = None,
    reporters: RuntimeReporter | list[RuntimeReporter] | tuple[RuntimeReporter, ...] | None = None,
    segment_carry: _NVTSegmentCarry | None = None,
) -> ProtocolResult:
    """Run minimization, optional NVT equilibration, and NVT production in MLX.

    With ``pressure_diagnostics=None``, omit periodic measurements that would
    strain constrained bonds or virtual sites without molecular groups. Set
    ``True`` to require support before minimization or ``False`` to skip them.
    """

    result, _ = _run_nvt_protocol(
        positions, velocities, masses, force_terms,
        protocol=protocol, cell=cell, constraints=constraints, unit_system=unit_system,
        neighbor_manager=neighbor_manager, virtual_sites=virtual_sites,
        pressure_diagnostics=pressure_diagnostics, reporters=reporters, segment_carry=segment_carry,
    )
    return result


def _run_nvt_protocol(
    positions,
    velocities,
    masses,
    force_terms: ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...],
    *,
    protocol: MinimizeThenNVTProtocol | None,
    cell: Cell | None,
    constraints: DistanceConstraints | None,
    unit_system: MDUnitSystem | None,
    pressure_diagnostics: bool | None,
    neighbor_manager: NeighborListManager | None = None,
    virtual_sites: VirtualSiteManager | None = None,
    reporters: RuntimeReporter | list[RuntimeReporter] | tuple[RuntimeReporter, ...] | None = None,
    segment_carry: _NVTSegmentCarry | None = None,
) -> tuple[ProtocolResult, _MDPressureCheck]:
    """Keep the integration clock available for a following steered phase."""
    _reject_unbudgeted_sample_reporters(reporters)
    if protocol is None:
        protocol = MinimizeThenNVTProtocol()
    protocol_report = protocol.compatibility_report(raise_on_blockers=True)
    simulation_units = _simulation_unit_kwargs(unit_system)
    pressure_diagnostics, pressure_reason = _resolve_pressure_diagnostics(
        pressure_diagnostics, cell=cell, constraints=constraints, virtual_sites=virtual_sites
    )

    minimized = minimize_energy(
        positions,
        force_terms,
        cell=cell,
        max_steps=protocol.minimize_steps,
        step_size=protocol.minimize_step_size,
        force_tolerance=protocol.force_tolerance,
        neighbor_manager=neighbor_manager,
        virtual_sites=virtual_sites,
    )

    thermostat = LangevinThermostat(
        temperature=protocol.temperature,
        friction=protocol.friction,
        seed=protocol.seed,
    )
    equilibration = None
    start_positions = minimized.positions
    start_velocities = velocities
    if constraints is not None:
        start_positions, error = constraints.apply_positions(start_positions, masses, cell)
        _require_valid_distances(
            constraints, start_positions, cell, label="minimized state", error=error
        )
        start_velocities = constraints.apply_velocities(
            start_positions,
            start_velocities,
            masses,
            cell,
        )
    start_velocities = _rescale_velocities_to_temperature(
        start_velocities,
        masses,
        remove_com=protocol.center_of_mass_motion_interval is not None,
        temperature=protocol.temperature,
        constraints=constraints,
        unit_system=unit_system,
    )
    active_carry = _NVTSegmentCarry() if segment_carry is None else segment_carry
    pressure_check = _MDPressureCheck("NVT equilibration")
    if protocol.equilibration_steps > 0:
        equilibration = _simulate_nvt(
            start_positions,
            start_velocities,
            masses=masses,
            cell=cell,
            force_terms=force_terms,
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
            neighbor_manager=neighbor_manager,
            segment_carry=active_carry,
            pressure_check=pressure_check,
        )
        if protocol.production_steps > 0:
            pressure_check.before_continuation(equilibration.final_state.step)
        start_positions = equilibration.final_state.positions
        start_velocities = equilibration.final_state.velocities
        if constraints is not None:
            start_velocities = constraints.apply_velocities(
                start_positions,
                start_velocities,
                masses,
                cell,
            )
        start_velocities = _rescale_velocities_to_temperature(
            start_velocities,
            masses,
            remove_com=protocol.center_of_mass_motion_interval is not None,
            temperature=protocol.temperature,
            constraints=constraints,
            unit_system=unit_system,
        )

    production_thermostat = LangevinThermostat(
        temperature=protocol.temperature,
        friction=protocol.friction,
        seed=protocol.seed,
        rng_step_offset=protocol.equilibration_steps,
    )
    if protocol.production_steps > 0:
        pressure_check.phase = "NVT production"
    production = _simulate_nvt(
        start_positions,
        start_velocities,
        masses=masses,
        cell=cell,
        force_terms=force_terms,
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
        neighbor_manager=neighbor_manager,
        reporters=reporters,
        segment_carry=active_carry,
        pressure_check=pressure_check,
    )
    result = ProtocolResult(
        minimization=minimized,
        equilibration=equilibration,
        production=production,
        protocol_metadata={
            **protocol_report.metadata,
            "pressure_diagnostics": pressure_diagnostics,
            "pressure_diagnostics_reason": pressure_reason,
        },
    )
    return result, pressure_check


def _simulation_unit_kwargs(unit_system: MDUnitSystem | None) -> dict[str, float]:
    if unit_system is None:
        return {}
    return {
        "kinetic_energy_scale": unit_system.kinetic_energy_scale,
        "force_to_acceleration_scale": unit_system.force_to_acceleration_scale,
        "boltzmann_constant": unit_system.boltzmann_constant,
    }


def _rescale_velocities_to_temperature(
    velocities,
    masses,
    *,
    temperature: float,
    remove_com: bool,
    constraints: DistanceConstraints | None,
    unit_system: MDUnitSystem | None,
):
    if temperature <= 0.0:
        return velocities
    units = _simulation_unit_kwargs(unit_system)
    kinetic_energy_scale = units.get("kinetic_energy_scale", 1.0)
    boltzmann_constant = units.get("boltzmann_constant", 1.0)
    constraint_count = 0 if constraints is None else int(constraints.pairs.shape[0])
    dof = _thermal_dof(masses.shape[0], constraint_count, remove_com=remove_com)
    thermal = velocities
    if remove_com and masses.shape[0] > 1:
        thermal = _remove_center_of_mass_velocity(velocities, masses)
    current_ke = kinetic_energy(
        thermal,
        masses,
        kinetic_energy_scale=kinetic_energy_scale,
    )
    target_ke = 0.5 * dof * boltzmann_constant * temperature
    scale = mx.sqrt(mx.maximum(target_ke / mx.maximum(current_ke, 1e-12), 0.0))
    return velocities + (scale - 1.0) * thermal if remove_com else velocities * scale


def _first_present(*values):
    for value in values:
        if value is not None:
            return value
    return None


def _is_requested(value) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
        return normalized not in {
            "",
            "0",
            "false",
            "no",
            "none",
            "off",
            "disabled",
            "not_requested",
            "not_required",
        }
    return bool(value)


__all__ = [
    "MinimizeThenNVTProtocol",
    "NVT_PROOF_MODE",
    "ProtocolCompatibilityError",
    "ProtocolCompatibilityReport",
    "ProtocolResult",
    "protocol_readiness_report",
    "run_minimize_then_nvt",
    "validate_md_protocol_request",
    "validate_gpcrmd_protocol_request",
]
