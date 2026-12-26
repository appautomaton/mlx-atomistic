"""Algorithm-specific hot runtime carries and explicit invalidation helpers."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_atomistic._artifact_identity import canonical_json_bytes
from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.force_evaluation import ForceTerm
from mlx_atomistic.io import SimulationCheckpoint, _cell_payload
from mlx_atomistic.lj import LennardJonesPotential
from mlx_atomistic.md import (
    LangevinThermostat,
    NoseHooverThermostat,
    NVTResult,
    RuntimeReporter,
    SimulationConfig,
    SimulationState,
    Thermostat,
    _advance_prng_key,
    _cell_bound_force_terms,
    _local_prng_key,
    _NVTSegmentCarry,
    _prng_key_from_words,
    _prng_key_to_words,
    _simulate_nvt,
)
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.units import MDUnitSystem
from mlx_atomistic.virtual_sites import VirtualSiteManager


def _normalize_force_terms(
    force_terms: ForceTerm | Sequence[ForceTerm] | None,
) -> tuple[ForceTerm, ...]:
    if force_terms is None:
        return (LennardJonesPotential(),)
    if isinstance(force_terms, (list, tuple)):
        return tuple(force_terms)
    return (force_terms,)


def _digest_value(digest: Any, value: Any) -> None:
    if value is None or isinstance(value, (bool, int, float, str)):
        digest.update(canonical_json_bytes([type(value).__name__, value]))
        return
    if isinstance(value, np.generic):
        digest.update(canonical_json_bytes([type(value).__name__, value.item()]))
        return
    if isinstance(value, (np.ndarray, mx.array)):
        arr = np.ascontiguousarray(np.asarray(value))
        digest.update(canonical_json_bytes(["array", arr.dtype.str, list(arr.shape)]))
        if arr.size:
            digest.update(memoryview(arr).cast("B"))
        return
    if isinstance(value, (list, tuple)):
        digest.update(canonical_json_bytes(["seq", len(value)]))
        for item in value:
            _digest_value(digest, item)
        return
    if isinstance(value, dict):
        digest.update(canonical_json_bytes(["dict", len(value)]))
        for key in sorted(value.keys(), key=str):
            digest.update(canonical_json_bytes(str(key)))
            _digest_value(digest, value[key])
        return
    if is_dataclass(value) and not isinstance(value, type):
        digest.update(canonical_json_bytes(["dataclass", type(value).__qualname__]))
        for fld in fields(value):
            if fld.name.startswith("_"):
                continue
            digest.update(canonical_json_bytes(fld.name))
            _digest_value(digest, getattr(value, fld.name))
        return
    digest.update(canonical_json_bytes(["obj", type(value).__qualname__]))


def force_terms_identity(force_terms: Sequence[ForceTerm]) -> list[dict[str, str]]:
    """Compute a structural and parameter fingerprint for a sequence of force terms."""

    identities: list[dict[str, str]] = []
    for term in force_terms:
        digest = hashlib.sha256()
        digest.update(canonical_json_bytes(type(term).__qualname__))
        if is_dataclass(term) and not isinstance(term, type):
            for fld in fields(term):
                if fld.name.startswith("_"):
                    continue
                digest.update(canonical_json_bytes(fld.name))
                _digest_value(digest, getattr(term, fld.name))
        elif hasattr(term, "__dict__"):
            for key in sorted(term.__dict__.keys()):
                if key.startswith("_"):
                    continue
                digest.update(canonical_json_bytes(key))
                _digest_value(digest, term.__dict__[key])
        identities.append(
            {
                "class": type(term).__qualname__,
                "name": str(getattr(term, "name", type(term).__name__)),
                "sha256": digest.hexdigest(),
            }
        )
    return identities


def constraints_identity(constraints: DistanceConstraints | None) -> dict[str, Any] | None:
    """Compute a structural and parameter fingerprint for constraints."""

    if constraints is None:
        return None
    digest = hashlib.sha256()
    _digest_value(digest, constraints)
    pair_count = (
        int(np.asarray(constraints.pairs).shape[0])
        if getattr(constraints, "pairs", None) is not None
        else 0
    )
    return {
        "class": type(constraints).__qualname__,
        "pair_count": pair_count,
        "sha256": digest.hexdigest(),
    }


def unit_system_identity(unit_system: MDUnitSystem | None) -> dict[str, float] | None:
    """Serialize numeric unit-conversion scales for checkpoint verification."""

    if unit_system is None:
        return None
    return {
        "kinetic_energy_scale": float(unit_system.kinetic_energy_scale),
        "force_to_acceleration_scale": float(unit_system.force_to_acceleration_scale),
        "boltzmann_constant": float(unit_system.boltzmann_constant),
    }


def virtual_sites_identity(virtual_sites: VirtualSiteManager | None) -> dict[str, int] | None:
    """Serialize virtual-site atom counts for checkpoint verification."""

    if virtual_sites is None:
        return None
    return {
        "n_total_atoms": int(virtual_sites.n_total_atoms),
        "n_virtual_sites": int(virtual_sites.n_virtual_sites),
    }


def _rebuild_neighbor_manager_for_cell(
    neighbor_manager: NeighborListManager | None,
    cell: Cell | None,
) -> NeighborListManager | None:
    if neighbor_manager is None:
        return None
    if cell is None:
        return None
    neighbor_manager.cell = cell
    neighbor_manager.neighbor_list = None
    neighbor_manager.reference_positions = None
    neighbor_manager.updates_since_check = 0
    return neighbor_manager


@dataclass
class NVTHotCarry:
    """Algorithm-owned hot state for seamless NVT continuation without cold rebuilds."""

    state: SimulationState
    cell: Cell | None
    force_terms: tuple[ForceTerm, ...]
    thermostat: Thermostat
    constraints: DistanceConstraints | None = None
    neighbor_manager: NeighborListManager | None = None
    unit_system: MDUnitSystem | None = None
    virtual_sites: VirtualSiteManager | None = None
    compile_force_evaluator: bool = False
    segment_carry: _NVTSegmentCarry = None  # type: ignore[assignment]
    initialized: bool = False
    resumed_from_checkpoint: bool = False
    boundary_valid: bool = False
    last_result: NVTResult | None = None

    def __post_init__(self) -> None:
        if self.segment_carry is None:
            self.segment_carry = _NVTSegmentCarry()

    @property
    def ensemble(self) -> str:
        """Canonical ensemble label."""

        return "nvt"

    @property
    def n_atoms(self) -> int:
        """Number of integrated particles."""

        return int(self.state.positions.shape[0])

    @classmethod
    def create(
        cls,
        positions: Any,
        velocities: Any,
        *,
        masses: Any | None = None,
        cell: Cell | None = None,
        force_terms: ForceTerm | Sequence[ForceTerm] | None = None,
        thermostat: Thermostat | None = None,
        constraints: DistanceConstraints | None = None,
        neighbor_manager: NeighborListManager | None = None,
        unit_system: MDUnitSystem | None = None,
        virtual_sites: VirtualSiteManager | None = None,
        compile_force_evaluator: bool = False,
        initial_step: int = 0,
        initial_time: float = 0.0,
        prng_key: mx.array | None = None,
        rng_step_offset: int | None = None,
    ) -> NVTHotCarry:
        """Construct a fresh NVT hot carry before its first run segment."""

        pos_mx = as_mx_array(positions)
        vel_mx = as_mx_array(velocities)
        mass_mx = (
            as_mx_array([1.0] * int(pos_mx.shape[0]))
            if masses is None
            else as_mx_array(masses)
        )
        active_thermostat = LangevinThermostat() if thermostat is None else thermostat
        terms = _normalize_force_terms(force_terms)
        if cell is not None:
            terms = _cell_bound_force_terms(terms, cell, rebuild_plans=False)

        resolved_offset: int | None = None
        live_key = prng_key
        if isinstance(active_thermostat, LangevinThermostat):
            if rng_step_offset is not None:
                resolved_offset = int(rng_step_offset)
            elif active_thermostat.rng_step_offset is not None:
                resolved_offset = int(active_thermostat.rng_step_offset)
            else:
                resolved_offset = int(initial_step)
            active_thermostat = replace(active_thermostat, rng_step_offset=resolved_offset)
            if live_key is None:
                live_key = _advance_prng_key(
                    _local_prng_key(active_thermostat.seed),
                    resolved_offset,
                )
                mx.eval(live_key)

        state = SimulationState(
            positions=pos_mx,
            velocities=vel_mx,
            masses=mass_mx,
            forces=mx.zeros_like(pos_mx),
            step=int(initial_step),
            time=float(initial_time),
        )
        return cls(
            state=state,
            cell=cell,
            force_terms=terms,
            thermostat=active_thermostat,
            constraints=constraints,
            neighbor_manager=neighbor_manager,
            unit_system=unit_system,
            virtual_sites=virtual_sites,
            compile_force_evaluator=compile_force_evaluator,
            segment_carry=_NVTSegmentCarry(
                prng_key=live_key,
                rng_step_offset=resolved_offset,
            ),
            initialized=False,
            resumed_from_checkpoint=False,
            boundary_valid=False,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: SimulationCheckpoint,
        *,
        force_terms: ForceTerm | Sequence[ForceTerm],
        thermostat: Thermostat | None = None,
        constraints: DistanceConstraints | None = None,
        neighbor_manager: NeighborListManager | None = None,
        unit_system: MDUnitSystem | None = None,
        virtual_sites: VirtualSiteManager | None = None,
        compile_force_evaluator: bool = False,
    ) -> NVTHotCarry:
        """Restore an NVT carry from a cold checkpoint with strict validation and O(1) PRNG."""

        session_meta = dict(checkpoint.metadata.get("session") or {})
        terms = _normalize_force_terms(force_terms)
        actual_names = tuple(
            str(getattr(term, "name", type(term).__name__)) for term in terms
        )
        if checkpoint.force_terms and actual_names != checkpoint.force_terms:
            msg = (
                f"checkpoint force terms {checkpoint.force_terms} do not match "
                f"provided force terms {actual_names}"
            )
            raise ValueError(msg)
        saved_terms_id = session_meta.get("force_terms_identity")
        if saved_terms_id is not None and force_terms_identity(terms) != saved_terms_id:
            msg = "checkpoint force-term parameters do not match the provided force_terms"
            raise ValueError(msg)
        if (
            "constraints_identity" in session_meta
            and constraints_identity(constraints) != session_meta["constraints_identity"]
        ):
            msg = "checkpoint constraints do not match the provided constraints"
            raise ValueError(msg)
        if (
            "unit_system_identity" in session_meta
            and unit_system_identity(unit_system) != session_meta["unit_system_identity"]
        ):
            msg = "checkpoint unit_system does not match the provided unit_system"
            raise ValueError(msg)
        if (
            "virtual_sites_identity" in session_meta
            and virtual_sites_identity(virtual_sites) != session_meta["virtual_sites_identity"]
        ):
            msg = "checkpoint virtual_sites do not match the provided virtual_sites"
            raise ValueError(msg)

        cell = None
        if checkpoint.cell is not None:
            raw_cell = np.asarray(checkpoint.cell, dtype=np.float32)
            if raw_cell.shape == (3,):
                cell = Cell.orthorhombic(raw_cell)
            elif raw_cell.shape == (3, 3):
                cell = Cell.triclinic(raw_cell)
            else:
                msg = f"unsupported checkpoint cell shape {raw_cell.shape}"
                raise ValueError(msg)

        ckpt_thermo = dict(checkpoint.thermostat or {})
        if thermostat is None:
            if ckpt_thermo.get("family") == "nose_hoover":
                active_thermostat: Thermostat = NoseHooverThermostat(
                    temperature=float(ckpt_thermo["temperature"]),
                    relaxation_time=float(ckpt_thermo.get("relaxation_time", 0.1)),
                    thermal_mass=(
                        None
                        if ckpt_thermo.get("thermal_mass") is None
                        else float(ckpt_thermo["thermal_mass"])
                    ),
                    chain_position=float(ckpt_thermo.get("chain_position", 0.0)),
                    chain_velocity=float(ckpt_thermo.get("chain_velocity", 0.0)),
                )
            else:
                active_thermostat = LangevinThermostat(
                    temperature=float(ckpt_thermo.get("temperature", 1.0)),
                    friction=float(ckpt_thermo.get("friction", 1.0)),
                    seed=ckpt_thermo.get("seed"),
                    rng_step_offset=int(ckpt_thermo.get("rng_step_offset", checkpoint.step)),
                )
        else:
            active_thermostat = thermostat
            if isinstance(active_thermostat, LangevinThermostat):
                offset = int(ckpt_thermo.get("rng_step_offset", checkpoint.step))
                active_thermostat = replace(active_thermostat, rng_step_offset=offset)
            elif isinstance(active_thermostat, NoseHooverThermostat):
                active_thermostat = replace(
                    active_thermostat,
                    chain_position=float(
                        ckpt_thermo.get("chain_position", active_thermostat.chain_position)
                    ),
                    chain_velocity=float(
                        ckpt_thermo.get("chain_velocity", active_thermostat.chain_velocity)
                    ),
                )

        live_key: mx.array | None = None
        resolved_offset: int | None = None
        if isinstance(active_thermostat, LangevinThermostat):
            resolved_offset = int(
                ckpt_thermo.get(
                    "rng_step_offset",
                    active_thermostat.rng_step_offset
                    if active_thermostat.rng_step_offset is not None
                    else checkpoint.step,
                )
            )
            active_thermostat = replace(active_thermostat, rng_step_offset=resolved_offset)
            if checkpoint.prng_key is not None:
                live_key = _prng_key_from_words(checkpoint.prng_key)
            else:
                live_key = _advance_prng_key(
                    _local_prng_key(active_thermostat.seed),
                    resolved_offset,
                )
            mx.eval(live_key)

        if cell is not None:
            terms = _cell_bound_force_terms(terms, cell, rebuild_plans=False)

        if neighbor_manager is not None and checkpoint.neighbor_reference_positions.size > 0:
            ref = np.asarray(checkpoint.neighbor_reference_positions, dtype=np.float32)
            neighbor_manager.rebuild(ref)
            nstate = dict(checkpoint.neighbor_state or {})
            if "rebuild_count" in nstate:
                neighbor_manager.rebuild_count = int(nstate["rebuild_count"])
            if "updates_since_check" in nstate:
                neighbor_manager.updates_since_check = int(nstate["updates_since_check"])
            if "last_max_displacement" in nstate:
                neighbor_manager.last_max_displacement = float(nstate["last_max_displacement"])

        if "initialized" in session_meta:
            initialized = bool(session_meta["initialized"])
        else:
            initialized = int(checkpoint.step) > 0
        if "boundary_valid" in session_meta:
            boundary_valid = bool(session_meta["boundary_valid"]) and initialized
        else:
            boundary_valid = bool(
                initialized and np.any(np.asarray(checkpoint.forces) != 0.0)
            )

        state = checkpoint.state()
        return cls(
            state=state,
            cell=cell,
            force_terms=terms,
            thermostat=active_thermostat,
            constraints=constraints,
            neighbor_manager=neighbor_manager,
            unit_system=unit_system,
            virtual_sites=virtual_sites,
            compile_force_evaluator=compile_force_evaluator,
            segment_carry=_NVTSegmentCarry(
                prng_key=live_key,
                rng_step_offset=resolved_offset,
                last_diagnostic_step=int(checkpoint.diagnostic_cursor),
            ),
            initialized=initialized,
            resumed_from_checkpoint=True,
            boundary_valid=boundary_valid,
        )

    def invalidate_compiled_blocks(self) -> None:
        """Drop compiled Langevin blocks so updated noise or friction takes effect."""

        self.segment_carry.langevin_block_executor = None
        self.segment_carry.langevin_block_signature = None

    def invalidate_forces(self) -> None:
        """Invalidate cached forces, prepared force pipeline, and compiled blocks."""

        self.boundary_valid = False
        self.segment_carry.prepared_force_pipeline = None
        self.segment_carry.boundary_potential_energy = None
        self.invalidate_compiled_blocks()

    def set_temperature(self, temperature: float) -> None:
        """Update target temperature while preserving live PRNG state and forces."""

        value = float(temperature)
        if isinstance(self.thermostat, LangevinThermostat):
            if value < 0.0 or not np.isfinite(value):
                msg = "temperature must be finite and non-negative"
                raise ValueError(msg)
            self.thermostat = replace(self.thermostat, temperature=value)
        else:
            if value <= 0.0 or not np.isfinite(value):
                msg = "Nose-Hoover temperature must be finite and positive"
                raise ValueError(msg)
            self.thermostat = replace(self.thermostat, temperature=value)
        self.invalidate_compiled_blocks()

    def set_cell(self, cell: Cell | None) -> None:
        """Update periodic cell and invalidate cell-bound forces, PME plans, and neighbors."""

        self.cell = cell
        if cell is not None:
            self.force_terms = _cell_bound_force_terms(
                self.force_terms,
                cell,
                rebuild_plans=True,
            )
        self.neighbor_manager = _rebuild_neighbor_manager_for_cell(self.neighbor_manager, cell)
        self.invalidate_forces()

    def set_force_terms(self, force_terms: ForceTerm | Sequence[ForceTerm]) -> None:
        """Replace force terms (e.g. restraint changes) and invalidate cached forces/bindings."""

        terms = _normalize_force_terms(force_terms)
        if self.cell is not None:
            terms = _cell_bound_force_terms(terms, self.cell, rebuild_plans=False)
        self.force_terms = terms
        self.invalidate_forces()

    def update_state(
        self,
        *,
        positions: Any | None = None,
        velocities: Any | None = None,
        reset_neighbors: bool = True,
    ) -> None:
        """Update coordinates or velocities (e.g. after minimization) and invalidate forces."""

        new_pos = self.state.positions if positions is None else as_mx_array(positions)
        new_vel = self.state.velocities if velocities is None else as_mx_array(velocities)
        self.state = SimulationState(
            positions=new_pos,
            velocities=new_vel,
            masses=self.state.masses,
            forces=mx.zeros_like(new_pos),
            step=self.state.step,
            time=self.state.time,
        )
        if reset_neighbors and self.neighbor_manager is not None:
            self.neighbor_manager.neighbor_list = None
            self.neighbor_manager.reference_positions = None
            self.neighbor_manager.updates_since_check = 0
        self.invalidate_forces()

    def advance(
        self,
        steps: int,
        *,
        dt: float,
        sample_interval: int,
        diagnostic_interval: int,
        evaluation_interval: int = 25,
        block_size: int = 1,
        pressure_diagnostics: bool = False,
        center_of_mass_motion_interval: int | None = None,
        wrap_positions: bool = True,
        reporters: tuple[RuntimeReporter, ...] = (),
        record_final_frame: bool = False,
        retain_sampled_frames: bool = False,
        retain_diagnostics: bool = False,
    ) -> NVTResult:
        """Advance NVT dynamics by ``steps`` while preserving hot state across segments."""

        if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or int(steps) < 0:
            msg = "steps must be a non-negative integer"
            raise ValueError(msg)
        steps_int = int(steps)

        unit_kwargs: dict[str, float] = {}
        if self.unit_system is not None:
            unit_kwargs = {
                "kinetic_energy_scale": self.unit_system.kinetic_energy_scale,
                "force_to_acceleration_scale": self.unit_system.force_to_acceleration_scale,
                "boltzmann_constant": self.unit_system.boltzmann_constant,
            }
        config = SimulationConfig(
            dt=dt,
            steps=steps_int,
            sample_interval=sample_interval,
            diagnostic_interval=diagnostic_interval,
            evaluation_interval=evaluation_interval,
            compile_force_evaluator=self.compile_force_evaluator,
            pressure_diagnostics=pressure_diagnostics,
            initial_step=self.state.step,
            initial_time=self.state.time,
            virtual_sites=self.virtual_sites,
            block_size=block_size,
            center_of_mass_motion_interval=center_of_mass_motion_interval,
            wrap_positions=wrap_positions,
            retain_sampled_frames=retain_sampled_frames,
            retain_diagnostics=retain_diagnostics,
            **unit_kwargs,
        )

        active_thermostat = self.thermostat
        if (
            isinstance(active_thermostat, LangevinThermostat)
            and self.segment_carry.rng_step_offset is not None
        ):
            active_thermostat = replace(
                active_thermostat,
                rng_step_offset=self.segment_carry.rng_step_offset,
            )

        is_first_segment = not self.initialized
        result = _simulate_nvt(
            self.state.positions,
            self.state.velocities,
            masses=self.state.masses,
            cell=self.cell,
            force_terms=self.force_terms,
            neighbor_manager=self.neighbor_manager,
            config=config,
            thermostat=active_thermostat,
            constraints=self.constraints,
            reporters=reporters,
            initial_forces=self.state.forces if self.boundary_valid else None,
            initial_constraint_error=(
                self.segment_carry.boundary_constraint_error if self.boundary_valid else None
            ),
            resumed_boundary=self.initialized,
            record_initial_frame=is_first_segment,
            record_final_frame_always=record_final_frame,
            segment_carry=self.segment_carry,
        )

        self.state = result.final_state
        if isinstance(self.thermostat, LangevinThermostat):
            offset = result.thermostat_metadata.get("rng_step_offset")
            if offset is not None:
                self.segment_carry.rng_step_offset = int(offset)
                self.thermostat = replace(self.thermostat, rng_step_offset=int(offset))
        elif isinstance(self.thermostat, NoseHooverThermostat):
            self.thermostat = replace(
                self.thermostat,
                chain_position=float(result.thermostat_metadata["chain_position"]),
                chain_velocity=float(result.thermostat_metadata["chain_velocity"]),
            )
        self.initialized = True
        self.boundary_valid = True
        self.last_result = result
        return result

    def to_checkpoint(
        self,
        *,
        diagnostic_cursor: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SimulationCheckpoint:
        """Build an in-memory cold checkpoint containing only scientific state."""

        mx.eval(
            self.state.positions,
            self.state.velocities,
            self.state.masses,
            self.state.forces,
        )
        prng_words: np.ndarray | None = None
        if isinstance(self.thermostat, LangevinThermostat):
            if self.segment_carry.prng_key is not None:
                mx.eval(self.segment_carry.prng_key)
                prng_words = _prng_key_to_words(self.segment_carry.prng_key)
            offset = (
                self.segment_carry.rng_step_offset
                if self.segment_carry.rng_step_offset is not None
                else (
                    self.thermostat.rng_step_offset
                    if self.thermostat.rng_step_offset is not None
                    else int(self.state.step)
                )
            )
            thermostat_payload: dict[str, Any] = {
                "family": "langevin_baoab",
                "integrator": "baoab",
                "temperature": float(self.thermostat.temperature),
                "friction": float(self.thermostat.friction),
                "seed": self.thermostat.seed,
                "rng_step_offset": int(offset),
            }
        else:
            thermostat_payload = {
                "family": "nose_hoover",
                "integrator": "nose_hoover_velocity_verlet",
                "deterministic_state": True,
                "temperature": float(self.thermostat.temperature),
                "relaxation_time": float(self.thermostat.relaxation_time),
                "thermal_mass": self.thermostat.thermal_mass,
                "chain_position": float(self.thermostat.chain_position),
                "chain_velocity": float(self.thermostat.chain_velocity),
            }

        neighbor_policy: dict[str, Any] = {}
        neighbor_state: dict[str, Any] = {}
        neighbor_ref = np.empty((0, 3), dtype=np.float32)
        if self.neighbor_manager is not None:
            neighbor_policy = {
                "skin": float(self.neighbor_manager.skin),
                "check_interval": int(self.neighbor_manager.check_interval),
                "backend": (
                    None
                    if self.last_result is None
                    else self.last_result.nonbonded_report.get("backend")
                ),
            }
            if self.neighbor_manager.reference_positions is not None:
                neighbor_ref = np.asarray(
                    self.neighbor_manager.reference_positions,
                    dtype=np.float32,
                ).copy()
            neighbor_state = {
                "rebuild_count": int(self.neighbor_manager.rebuild_count),
                "last_max_displacement": float(self.neighbor_manager.last_max_displacement),
                "updates_since_check": int(self.neighbor_manager.updates_since_check),
            }

        raw_cell = _cell_payload(self.cell)
        cursor = (
            int(diagnostic_cursor)
            if diagnostic_cursor is not None
            else (
                int(self.segment_carry.last_diagnostic_step)
                if self.segment_carry.last_diagnostic_step is not None
                else int(self.state.step)
            )
        )
        merged_metadata = dict(metadata or {})
        session_meta = dict(merged_metadata.get("session") or {})
        session_meta.update(
            {
                "ensemble": self.ensemble,
                "initialized": bool(self.initialized),
                "boundary_valid": bool(self.boundary_valid),
                "compile_force_evaluator": bool(self.compile_force_evaluator),
                "force_terms_identity": force_terms_identity(self.force_terms),
                "constraints_identity": constraints_identity(self.constraints),
                "unit_system_identity": unit_system_identity(self.unit_system),
                "virtual_sites_identity": virtual_sites_identity(self.virtual_sites),
            }
        )
        merged_metadata["session"] = session_meta
        return SimulationCheckpoint(
            positions=np.asarray(self.state.positions).copy(),
            velocities=np.asarray(self.state.velocities).copy(),
            masses=np.asarray(self.state.masses).copy(),
            forces=(
                np.asarray(self.state.forces).copy()
                if self.boundary_valid
                else np.zeros_like(np.asarray(self.state.positions))
            ),
            step=int(self.state.step),
            time=float(self.state.time),
            cell=None if raw_cell.size == 0 else raw_cell.copy(),
            thermostat=thermostat_payload,
            neighbor_policy=neighbor_policy,
            force_terms=tuple(
                str(getattr(term, "name", type(term).__name__)) for term in self.force_terms
            ),
            diagnostic_cursor=cursor,
            metadata=merged_metadata,
            neighbor_reference_positions=neighbor_ref,
            neighbor_state=neighbor_state,
            prng_key=prng_words,
        )
