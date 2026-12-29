"""Algorithm-specific hot runtime carries and explicit invalidation helpers."""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from math import isfinite
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_atomistic._artifact_identity import canonical_json_bytes
from mlx_atomistic._session.model_contracts import model_inputs, require_verifiable_models
from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.force_evaluation import ForceTerm
from mlx_atomistic.forcefields import NonbondedPotential
from mlx_atomistic.io import SimulationCheckpoint, _cell_payload
from mlx_atomistic.lj import LennardJonesPotential
from mlx_atomistic.md import (
    _DEFAULT_STREAMING_BAROSTAT_PROPOSAL_HISTORY_CAP,
    Barostat,
    CRescaleBarostat,
    LangevinThermostat,
    MonteCarloBarostat,
    NoseHooverThermostat,
    NPTResult,
    NVTResult,
    RuntimeReporter,
    SimulationConfig,
    SimulationState,
    Thermostat,
    _advance_prng_key,
    _barostat_metadata,
    _cell_bound_force_terms,
    _cell_volume_float64,
    _continuous_molecule_positions,
    _local_prng_key,
    _NPTHotSegmentCarry,
    _NVTSegmentCarry,
    _pme_plan_fingerprints,
    _prepare_barostat_topology,
    _prng_key_from_words,
    _prng_key_to_words,
    _require_finite_boundary,
    _restore_barostat_state,
    _simulate_npt,
    _simulate_nvt,
    _validate_barostat_cell_support,
    _validate_dynamic_cell_cutoffs,
    _validate_pressure_virial_support,
    missing_analytic_virial_support,
    validate_analytic_virial_support,
)
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.runtime import (
    VIRIAL_SUPPORT_ANALYTIC,
    VIRIAL_SUPPORT_FINITE_DIFFERENCE_ORACLE,
)
from mlx_atomistic.steering import (
    SteeredCOMBiasPotential,
    SteeredNVTResult,
    _simulate_steered_nvt,
    _SteeredSegmentCarry,
)
from mlx_atomistic.units import MDUnitSystem
from mlx_atomistic.virtual_sites import VirtualSiteManager


def _pressure_mode(
    enabled: bool, terms: tuple[ForceTerm, ...], sites: VirtualSiteManager | None
) -> str:
    """Use the full analytic tensor only when every term supports the current geometry."""
    if enabled and not (sites and sites.n_virtual_sites) and not missing_analytic_virial_support(
        terms
    ):
        return VIRIAL_SUPPORT_ANALYTIC
    return VIRIAL_SUPPORT_FINITE_DIFFERENCE_ORACLE


def _validate_pressure_terms(
    terms: tuple[ForceTerm, ...], sites: VirtualSiteManager | None
) -> None:
    """Check the same virial route the next segment will use before changing live state."""
    _validate_pressure_virial_support(terms, virial_mode=_pressure_mode(True, terms, sites))


def _validate_steered_pressure(requested: bool) -> None:
    if requested:
        raise ValueError("steered NVT does not support pressure diagnostics")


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
    if (inputs := model_inputs(value)) is not None:
        digest.update(canonical_json_bytes(["model", type(value).__qualname__]))
        _digest_value(digest, inputs)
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


def _session_masses(masses: Any | None, n_atoms: int) -> mx.array:
    """Return the masses of a session. They never change, so one check at setup is enough."""

    if masses is None:
        return as_mx_array([1.0] * n_atoms)
    values = as_mx_array(masses)
    if not bool(mx.all(mx.isfinite(values))):
        raise ValueError("masses must be finite")
    return values


def _session_boundary_identity(checkpoint: SimulationCheckpoint) -> str:
    """Bind restart arrays, control state and physical identities to one boundary."""
    digest = hashlib.sha256(b"mlx-atomistic.session-boundary.v1")
    for fld in fields(checkpoint):
        # User annotations outside the session are independent of integration.
        value = (
            checkpoint.metadata.get("session")
            if fld.name == "metadata"
            else getattr(checkpoint, fld.name)
        )
        if fld.name == "barostat" and value.get("proposal_history"):
            # A rejected proposal can record an infinite energy, which strict JSON cannot hold.
            history = [
                {
                    key: repr(item) if isinstance(item, float) and not isfinite(item) else item
                    for key, item in record.items()
                }
                for record in value["proposal_history"]
            ]
            value = {**value, "proposal_history": history}
        _digest_value(digest, value)
    return digest.hexdigest()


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
                # The cell-bound plan is rebuilt and validated separately. The
                # charges, cutoff and complete PME configuration remain physical inputs.
                if isinstance(term, NonbondedPotential) and fld.name == "pme_plan":
                    continue
                digest.update(canonical_json_bytes(fld.name))
                _digest_value(digest, getattr(term, fld.name))
        elif hasattr(term, "__dict__"):
            inputs = model_inputs(term)
            if inputs is None:
                inputs = {k: v for k, v in vars(term).items() if not k.startswith("_")}
            for key in sorted(inputs):
                digest.update(canonical_json_bytes(key))
                _digest_value(digest, inputs[key])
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
    target = getattr(constraints, "_inner", constraints)
    digest = hashlib.sha256()
    _digest_value(digest, target)
    pair_count = (
        int(np.asarray(target.pairs).shape[0])
        if getattr(target, "pairs", None) is not None
        else 0
    )
    return {
        "class": type(target).__qualname__,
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


def virtual_sites_identity(virtual_sites: VirtualSiteManager | None) -> dict[str, Any] | None:
    """Bind the ordered site definitions, including parents and weights."""

    if virtual_sites is None:
        return None
    digest = hashlib.sha256()
    _digest_value(digest, virtual_sites.virtual_sites)
    return {
        "sha256": digest.hexdigest(),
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
        mass_mx = _session_masses(masses, int(pos_mx.shape[0]))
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

        raw_session = checkpoint.metadata.get("session")
        session_meta = dict(raw_session) if isinstance(raw_session, dict) else {}
        if "ensemble" in session_meta and session_meta["ensemble"] != "nvt":
            msg = f"checkpoint ensemble {session_meta['ensemble']!r} is not 'nvt'"
            raise ValueError(msg)

        terms = _validate_checkpoint_force_terms(checkpoint, force_terms)
        _validate_checkpoint_constraints_and_virtual_sites(
            session_meta,
            constraints=constraints,
            virtual_sites=virtual_sites,
        )
        resolved_unit_system = _restore_and_validate_unit_system(session_meta, unit_system)

        cell = _restore_cell_from_checkpoint(checkpoint, required=False)
        active_thermostat, live_key, resolved_offset = _restore_thermostat_and_prng(
            checkpoint,
            thermostat,
            allow_nose_hoover=True,
        )
        if cell is not None:
            terms = _cell_bound_force_terms(terms, cell, rebuild_plans=False)

        if session_meta.get("pressure_diagnostics"):
            _validate_pressure_terms(terms, virtual_sites)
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
        _restore_neighbor_manager_from_checkpoint(neighbor_manager, checkpoint, cell=cell)
        return cls(
            state=state,
            cell=cell,
            force_terms=terms,
            thermostat=active_thermostat,
            constraints=constraints,
            neighbor_manager=neighbor_manager,
            unit_system=resolved_unit_system,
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

    def set_cell(self, cell: Cell | None, *, pressure_diagnostics: bool = False) -> None:
        """Update periodic cell and invalidate cell-bound forces, PME plans, and neighbors."""

        terms = self.force_terms
        if cell is not None:
            terms = _cell_bound_force_terms(terms, cell, rebuild_plans=True)
        if pressure_diagnostics:
            _validate_pressure_terms(terms, self.virtual_sites)
        self.neighbor_manager = _rebuild_neighbor_manager_for_cell(self.neighbor_manager, cell)
        self.cell, self.force_terms = cell, terms
        self.invalidate_forces()

    def set_force_terms(
        self, force_terms: ForceTerm | Sequence[ForceTerm], *, pressure_diagnostics: bool = False
    ) -> None:
        """Replace force terms (e.g. restraint changes) and invalidate cached forces/bindings."""

        terms = _normalize_force_terms(force_terms)
        if self.cell is not None:
            terms = _cell_bound_force_terms(terms, self.cell, rebuild_plans=False)
        if pressure_diagnostics:
            _validate_pressure_terms(terms, self.virtual_sites)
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
            pressure_virial_mode=_pressure_mode(
                pressure_diagnostics, self.force_terms, self.virtual_sites
            ),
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

        _require_finite_boundary(self.segment_carry.boundary_finite, result.final_state)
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

        neighbor_policy, neighbor_state, neighbor_ref = _build_neighbor_checkpoint_payload(
            self.neighbor_manager
        )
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
        merged_metadata = _merge_session_metadata(
            metadata,
            ensemble=self.ensemble,
            initialized=self.initialized,
            boundary_valid=self.boundary_valid,
            constraints=self.constraints,
            virtual_sites=self.virtual_sites,
            unit_system=self.unit_system,
            force_terms=self.force_terms,
            compile_force_evaluator=self.compile_force_evaluator,
        )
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


def _unit_system_payload(unit_system: MDUnitSystem | None) -> dict[str, Any] | None:
    if unit_system is None:
        return None
    return {
        "coordinates": unit_system.coordinates,
        "mass": unit_system.mass,
        "charge": unit_system.charge,
        "energy": unit_system.energy,
        "time": unit_system.time,
        "temperature": unit_system.temperature,
        "coulomb_constant": (
            None
            if unit_system.coulomb_constant is None
            else float(unit_system.coulomb_constant)
        ),
        "boltzmann_constant": float(unit_system.boltzmann_constant),
    }


def _restore_and_validate_unit_system(
    session_meta: dict[str, Any],
    unit_system: MDUnitSystem | None,
) -> MDUnitSystem | None:
    if "unit_system" not in session_meta:
        return unit_system
    saved = session_meta["unit_system"]
    if saved is None:
        if unit_system is not None:
            msg = "checkpoint was created without a unit_system and cannot resume with one"
            raise ValueError(msg)
        return None
    if not isinstance(saved, dict):
        msg = "checkpoint session unit_system metadata must be a mapping or None"
        raise ValueError(msg)
    restored = MDUnitSystem(
        coordinates=str(saved["coordinates"]),
        mass=str(saved["mass"]),
        charge=str(saved["charge"]),
        energy=str(saved["energy"]),
        time=str(saved["time"]),
        temperature=str(saved["temperature"]),
        coulomb_constant=(
            None
            if saved.get("coulomb_constant") is None
            else float(saved["coulomb_constant"])
        ),
        boltzmann_constant=float(saved["boltzmann_constant"]),
    )
    if unit_system is None:
        return restored
    actual_payload = _unit_system_payload(unit_system)
    saved_payload = _unit_system_payload(restored)
    assert actual_payload is not None and saved_payload is not None
    for key in ("coordinates", "mass", "charge", "energy", "time", "temperature"):
        if actual_payload[key] != saved_payload[key]:
            msg = f"unit_system.{key} does not match checkpoint session metadata"
            raise ValueError(msg)
    for key in ("coulomb_constant", "boltzmann_constant"):
        actual_val = actual_payload[key]
        saved_val = saved_payload[key]
        if (actual_val is None) != (saved_val is None) or (
            actual_val is not None
            and saved_val is not None
            and not np.isclose(float(actual_val), float(saved_val), rtol=1e-12, atol=1e-12)
        ):
            msg = f"unit_system.{key} does not match checkpoint session metadata"
            raise ValueError(msg)
    return unit_system


def _validate_checkpoint_force_terms(
    checkpoint: SimulationCheckpoint,
    force_terms: ForceTerm | Sequence[ForceTerm] | None,
) -> tuple[ForceTerm, ...]:
    if force_terms is None:
        msg = "force_terms must be provided explicitly when resuming from a checkpoint"
        raise ValueError(msg)
    terms = _normalize_force_terms(force_terms)
    actual_names = tuple(str(getattr(term, "name", type(term).__name__)) for term in terms)
    expected_names: tuple[str, ...] = tuple(str(name) for name in checkpoint.force_terms)
    session_meta = checkpoint.metadata.get("session")
    if not expected_names and isinstance(session_meta, dict) and session_meta.get("force_terms"):
        expected_names = tuple(str(name) for name in session_meta["force_terms"])
    if expected_names and actual_names != expected_names:
        msg = (
            f"force_terms {actual_names!r} do not match checkpoint "
            f"force_terms {expected_names!r}"
        )
        raise ValueError(msg)
    if not isinstance(session_meta, dict) or "force_terms_identity" not in session_meta:
        raise ValueError(
            "missing Simulation force identity. Resume prepared checkpoints with run_mlx"
        )
    require_verifiable_models(terms)
    if force_terms_identity(terms) != session_meta["force_terms_identity"]:
        msg = "checkpoint force-term parameters do not match the provided force_terms"
        raise ValueError(msg)
    return terms


def _validate_checkpoint_constraints_and_virtual_sites(
    session_meta: dict[str, Any],
    *,
    constraints: DistanceConstraints | None,
    virtual_sites: VirtualSiteManager | None,
) -> None:
    if "has_constraints" in session_meta:
        expected_constraints = bool(session_meta["has_constraints"])
        if expected_constraints and constraints is None:
            msg = "checkpoint requires distance constraints matching the saved simulation"
            raise ValueError(msg)
        if not expected_constraints and constraints is not None:
            msg = "checkpoint was created without constraints and cannot resume with them"
            raise ValueError(msg)
        if expected_constraints and "constraint_pair_count" in session_meta:
            assert constraints is not None
            expected_count = int(session_meta["constraint_pair_count"])
            actual_count = int(len(constraints.pairs))
            if actual_count != expected_count:
                msg = (
                    f"constraint pair count {actual_count} does not match "
                    f"checkpoint count {expected_count}"
                )
                raise ValueError(msg)
    if (
        "constraints_identity" in session_meta
        and constraints_identity(constraints) != session_meta["constraints_identity"]
    ):
        msg = "checkpoint constraints do not match the provided constraints"
        raise ValueError(msg)
    if "has_virtual_sites" in session_meta:
        expected_vs = bool(session_meta["has_virtual_sites"])
        actual_vs = virtual_sites is not None and virtual_sites.n_virtual_sites > 0
        if actual_vs != expected_vs:
            msg = "virtual_sites configuration does not match checkpoint"
            raise ValueError(msg)
    if (
        "virtual_sites_identity" in session_meta
        and virtual_sites_identity(virtual_sites) != session_meta["virtual_sites_identity"]
    ):
        msg = "checkpoint virtual_sites do not match the provided virtual_sites"
        raise ValueError(msg)


def _merge_session_metadata(
    metadata: dict[str, Any] | None,
    *,
    ensemble: str,
    initialized: bool,
    boundary_valid: bool,
    constraints: DistanceConstraints | None,
    virtual_sites: VirtualSiteManager | None,
    unit_system: MDUnitSystem | None,
    force_terms: tuple[ForceTerm, ...],
    compile_force_evaluator: bool = False,
) -> dict[str, Any]:
    merged = dict(metadata or {})
    existing_session = merged.get("session")
    session = dict(existing_session) if isinstance(existing_session, dict) else {}
    session.update(
        {
            "ensemble": ensemble,
            "initialized": bool(initialized),
            "boundary_valid": bool(boundary_valid),
            "compile_force_evaluator": bool(compile_force_evaluator),
            "has_constraints": constraints is not None,
            "constraint_pair_count": 0 if constraints is None else int(len(constraints.pairs)),
            "constraints_identity": constraints_identity(constraints),
            "has_virtual_sites": (
                virtual_sites is not None and virtual_sites.n_virtual_sites > 0
            ),
            "virtual_sites_identity": virtual_sites_identity(virtual_sites),
            "unit_system": _unit_system_payload(unit_system),
            "unit_system_identity": unit_system_identity(unit_system),
            "force_terms": [
                str(getattr(term, "name", type(term).__name__)) for term in force_terms
            ],
            "force_terms_identity": force_terms_identity(force_terms),
        }
    )
    merged["session"] = session
    return merged


def _restore_cell_from_checkpoint(
    checkpoint: SimulationCheckpoint,
    *,
    required: bool = False,
) -> Cell | None:
    if checkpoint.cell is None:
        if required:
            msg = "NPT checkpoint requires a periodic cell"
            raise ValueError(msg)
        return None
    raw_cell = np.asarray(checkpoint.cell, dtype=np.float32)
    if raw_cell.shape == (3,):
        return Cell.orthorhombic(raw_cell)
    if raw_cell.shape == (3, 3):
        return Cell.triclinic(raw_cell)
    msg = f"unsupported checkpoint cell shape {raw_cell.shape}"
    raise ValueError(msg)


def _restore_thermostat_and_prng(
    checkpoint: SimulationCheckpoint,
    thermostat: Thermostat | None,
    *,
    allow_nose_hoover: bool = True,
) -> tuple[Thermostat, mx.array | None, int | None]:
    ckpt_thermo = dict(checkpoint.thermostat or {})
    if thermostat is None:
        if ckpt_thermo.get("family") == "nose_hoover":
            if not allow_nose_hoover:
                msg = "steered NVT requires a LangevinThermostat"
                raise TypeError(msg)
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
        if not allow_nose_hoover and not isinstance(thermostat, LangevinThermostat):
            msg = "steered NVT requires a LangevinThermostat"
            raise TypeError(msg)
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
    return active_thermostat, live_key, resolved_offset


def _neighbor_policy(manager: NeighborListManager) -> dict[str, Any]:
    """Capture configured candidate selection, independent of the last executed route."""
    policy = {
        "cutoff": float(manager.cutoff),
        "skin": float(manager.skin),
        "inner_skin": None if manager.inner_skin is None else float(manager.inner_skin),
        "check_interval": int(manager.check_interval),
        "backend": manager.backend,
        "sort_pairs": bool(manager.sort_pairs),
        "displacement_check_backend": manager.displacement_check_backend,
        "block_size": int(manager.block_size),
        "max_mlx_dense_atoms": int(manager.max_mlx_dense_atoms),
    }
    if manager.backend == "mlx_interaction32":
        digest = hashlib.sha256()
        _digest_value(digest, manager.interaction32_exclusion_pairs)
        _digest_value(digest, manager.interaction32_one_four_pairs)
        policy["pair_rules"] = digest.hexdigest()
        policy["ordinary_tiles_per_group"] = int(manager.interaction32_ordinary_tiles_per_group)
    return policy


def _restore_neighbor_manager_from_checkpoint(
    neighbor_manager: NeighborListManager | None,
    checkpoint: SimulationCheckpoint,
    *,
    cell: Cell | None,
) -> None:
    policy = checkpoint.neighbor_policy
    state = checkpoint.neighbor_state
    reference = np.asarray(checkpoint.neighbor_reference_positions, dtype=np.float32)
    if neighbor_manager is None:
        if policy or state or reference.size:
            raise ValueError("checkpoint requires a matching neighbor manager")
        return
    if cell is None or _neighbor_policy(neighbor_manager) != policy:
        raise ValueError("neighbor policy does not match checkpoint")
    cursor = state.get("updates_since_check")
    count = state.get("rebuild_count")
    displacement = float(state.get("last_max_displacement", np.nan))
    if type(cursor) is not int or not 0 <= cursor < neighbor_manager.check_interval:
        raise ValueError("invalid checkpoint neighbor cursor")
    if type(count) is not int or count < 0 or not np.isfinite(displacement) or displacement < 0:
        raise ValueError("invalid checkpoint neighbor rebuild state")
    session = checkpoint.metadata["session"]
    if reference.size:
        sites = session.get("virtual_sites_identity")
        atoms = checkpoint.positions.shape[0] if sites is None else sites["n_total_atoms"]
        if count == 0 or reference.shape != (atoms, 3) or not np.isfinite(reference).all():
            raise ValueError("invalid checkpoint neighbor reference positions")
        # Build privately so a failure cannot damage the caller's manager.
        candidate = neighbor_manager.build_cell_candidate(reference, cell)
        candidate._restore_checkpoint_schedule(state, displacement)
        neighbor_manager.commit_cell_candidate(candidate)
    else:
        if session["boundary_valid"] or cursor or reference.shape != (0, 3):
            raise ValueError("missing checkpoint neighbor reference positions")
        _rebuild_neighbor_manager_for_cell(neighbor_manager, cell)
    neighbor_manager.rebuild_count = count
    neighbor_manager.updates_since_check = cursor
    neighbor_manager.last_max_displacement = displacement


def _build_thermostat_checkpoint_payload(
    thermostat: Thermostat,
    *,
    prng_key: mx.array | None,
    rng_step_offset: int | None,
    step: int,
) -> tuple[dict[str, Any], np.ndarray | None]:
    prng_words: np.ndarray | None = None
    if isinstance(thermostat, LangevinThermostat):
        if prng_key is not None:
            mx.eval(prng_key)
            prng_words = _prng_key_to_words(prng_key)
        offset = (
            rng_step_offset
            if rng_step_offset is not None
            else (
                thermostat.rng_step_offset
                if thermostat.rng_step_offset is not None
                else int(step)
            )
        )
        payload: dict[str, Any] = {
            "family": "langevin_baoab",
            "integrator": "baoab",
            "temperature": float(thermostat.temperature),
            "friction": float(thermostat.friction),
            "seed": thermostat.seed,
            "rng_step_offset": int(offset),
        }
        return payload, prng_words
    payload = {
        "family": "nose_hoover",
        "integrator": "nose_hoover_velocity_verlet",
        "deterministic_state": True,
        "temperature": float(thermostat.temperature),
        "relaxation_time": float(thermostat.relaxation_time),
        "thermal_mass": thermostat.thermal_mass,
        "chain_position": float(thermostat.chain_position),
        "chain_velocity": float(thermostat.chain_velocity),
    }
    return payload, None


def _build_neighbor_checkpoint_payload(
    neighbor_manager: NeighborListManager | None,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    neighbor_policy: dict[str, Any] = {}
    neighbor_state: dict[str, Any] = {}
    neighbor_ref = np.empty((0, 3), dtype=np.float32)
    if neighbor_manager is not None:
        neighbor_policy = _neighbor_policy(neighbor_manager)
        if neighbor_manager.reference_positions is not None:
            neighbor_ref = np.asarray(
                neighbor_manager.reference_positions,
                dtype=np.float32,
            ).copy()
        neighbor_state = neighbor_manager._checkpoint_state()
    return neighbor_policy, neighbor_state, neighbor_ref


def _restore_barostat_from_checkpoint(
    checkpoint: SimulationCheckpoint,
    barostat: Barostat | None,
) -> Barostat:
    if barostat is not None:
        if not isinstance(barostat, (MonteCarloBarostat, CRescaleBarostat)):
            msg = "barostat must be a MonteCarloBarostat or CRescaleBarostat"
            raise TypeError(msg)
        return barostat
    ckpt_baro = dict(checkpoint.barostat or {})
    if not ckpt_baro:
        msg = "NPT checkpoint is missing barostat metadata"
        raise ValueError(msg)
    axes_raw = ckpt_baro.get("axes")
    axes = (
        (True, True, True)
        if not isinstance(axes_raw, dict)
        else (bool(axes_raw["x"]), bool(axes_raw["y"]), bool(axes_raw["z"]))
    )
    family = ckpt_baro.get("family", "monte_carlo")
    if family == "c_rescale":
        return CRescaleBarostat(
            pressure=float(ckpt_baro["pressure"]),
            temperature=float(ckpt_baro["temperature"]),
            tau_p=float(ckpt_baro["tau_p"]),
            compressibility=float(ckpt_baro["compressibility"]),
            mode=str(ckpt_baro.get("mode", "isotropic")),
            axes=axes,
            interval=int(ckpt_baro.get("interval", 1)),
            seed=ckpt_baro.get("seed", 11),
            membrane_plane=str(ckpt_baro.get("membrane_plane", "xy")),
            normal_axis=str(ckpt_baro.get("normal_axis", "z")),
        )
    if family == "monte_carlo":
        return MonteCarloBarostat(
            pressure=float(ckpt_baro["pressure"]),
            temperature=float(ckpt_baro["temperature"]),
            interval=int(ckpt_baro.get("interval", 25)),
            max_log_volume_scale=float(ckpt_baro.get("max_log_volume_scale", 0.02)),
            seed=ckpt_baro.get("seed", 11),
            mode=str(ckpt_baro.get("mode", "isotropic")),
            axes=axes,
            membrane_plane=str(ckpt_baro.get("membrane_plane", "xy")),
            normal_axis=str(ckpt_baro.get("normal_axis", "z")),
        )
    msg = f"unsupported checkpoint barostat family {family!r}"
    raise ValueError(msg)


@dataclass
class NPTHotCarry:
    """Algorithm-owned hot state for seamless NPT continuation without cold rebuilds."""

    state: SimulationState
    cell: Cell
    force_terms: tuple[ForceTerm, ...]
    thermostat: Thermostat
    barostat: Barostat
    molecule_ids: np.ndarray | None = None
    constraints: DistanceConstraints | None = None
    neighbor_manager: NeighborListManager | None = None
    unit_system: MDUnitSystem | None = None
    virtual_sites: VirtualSiteManager | None = None
    compile_force_evaluator: bool = False
    center_of_mass_motion_interval: int | None = None
    segment_carry: _NPTHotSegmentCarry = None  # type: ignore[assignment]
    initialized: bool = False
    resumed_from_checkpoint: bool = False
    boundary_valid: bool = False
    last_result: NPTResult | None = None

    def __post_init__(self) -> None:
        if self.segment_carry is None:
            self.segment_carry = _NPTHotSegmentCarry()

    @property
    def ensemble(self) -> str:
        """Canonical ensemble label."""

        return "npt"

    @property
    def n_atoms(self) -> int:
        """Number of integrated particles."""

        return int(self.state.positions.shape[0])

    @property
    def barostat_attempts(self) -> int:
        """Total barostat proposals attempted so far."""

        return int(self.segment_carry.attempts)

    @property
    def barostat_accepted(self) -> int:
        """Total barostat proposals accepted so far."""

        return int(self.segment_carry.accepted_count)

    def barostat_metadata(self) -> dict[str, Any]:
        """Return bounded JSON-serializable barostat metadata matching NPT checkpoints."""

        carry = self.segment_carry
        assert carry.barostat_rng is not None
        assert carry.barostat_topology is not None
        attempts = int(carry.attempts)
        accepted = int(carry.accepted_count)
        history_list = [] if carry.proposal_history is None else list(carry.proposal_history)
        dropped_count = attempts - len(history_list)
        history_mode = str(carry.proposal_history_mode)
        history_cap = carry.proposal_history_max_entries
        if history_mode == "full" and dropped_count > 0:
            history_mode = "bounded"
            history_cap = len(history_list)
        elif (
            history_mode == "bounded"
            and history_cap is not None
            and history_cap > 0
            and attempts > 0
            and len(history_list) == 0
        ):
            history_cap = 0
        volume_now = _cell_volume_float64(self.cell)
        proposal_volume_step = (
            0.0
            if carry.proposal_volume_step is None
            else float(carry.proposal_volume_step)
        )
        proposal_volume_steps = (
            {axis: proposal_volume_step for axis in "xyz"}
            if carry.proposal_volume_steps is None
            else dict(carry.proposal_volume_steps)
        )
        axis_attempts = (
            {axis: 0 for axis in "xyz"}
            if carry.axis_attempts is None
            else dict(carry.axis_attempts)
        )
        axis_accepted = (
            {axis: 0 for axis in "xyz"}
            if carry.axis_accepted is None
            else dict(carry.axis_accepted)
        )
        adaptation_attempts = (
            {axis: 0 for axis in "xyz"}
            if carry.adaptation_attempts is None
            else dict(carry.adaptation_attempts)
        )
        adaptation_accepted = (
            {axis: 0 for axis in "xyz"}
            if carry.adaptation_accepted is None
            else dict(carry.adaptation_accepted)
        )
        metadata = _barostat_metadata(self.barostat)
        metadata.update(
            {
                "attempts": attempts,
                "accepted": accepted,
                "target_pressure": self.barostat.pressure,
                "initial_volume": (
                    volume_now if carry.initial_volume is None else float(carry.initial_volume)
                ),
                "final_volume": volume_now,
                "molecule_count": int(carry.barostat_topology.molecule_count),
                "sampled_frame_count": int(carry.emitted_sample_count),
                "proposal_volume_step": proposal_volume_step,
                "proposal_volume_steps": proposal_volume_steps,
                "axis_attempts": axis_attempts,
                "axis_accepted": axis_accepted,
                "adaptation_attempts": adaptation_attempts,
                "adaptation_accepted": adaptation_accepted,
                "proposal_history_schema_version": 2,
                "proposal_history_mode": history_mode,
                "proposal_history_max_entries": history_cap,
                "proposal_history_dropped_count": dropped_count,
                "proposal_history": history_list,
                "rng_state": dict(carry.barostat_rng.bit_generator.state),
                "center_of_mass_motion_interval": self.center_of_mass_motion_interval,
                "final_pme_plan_fingerprints": list(_pme_plan_fingerprints(self.force_terms)),
            }
        )
        return metadata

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
        barostat: Barostat | None = None,
        molecule_ids: object | None = None,
        barostat_state: dict[str, Any] | None = None,
        constraints: DistanceConstraints | None = None,
        neighbor_manager: NeighborListManager | None = None,
        unit_system: MDUnitSystem | None = None,
        virtual_sites: VirtualSiteManager | None = None,
        compile_force_evaluator: bool = False,
        center_of_mass_motion_interval: int | None = None,
        initial_step: int = 0,
        initial_time: float = 0.0,
        prng_key: mx.array | None = None,
        rng_step_offset: int | None = None,
    ) -> NPTHotCarry:
        """Construct a fresh NPT hot carry before its first run segment."""

        if cell is None:
            msg = "NPT simulation requires a periodic cell"
            raise ValueError(msg)
        pos_mx = as_mx_array(positions)
        vel_mx = as_mx_array(velocities)
        mass_mx = _session_masses(masses, int(pos_mx.shape[0]))
        active_thermostat = LangevinThermostat() if thermostat is None else thermostat
        active_barostat = (
            MonteCarloBarostat(temperature=active_thermostat.temperature)
            if barostat is None
            else barostat
        )
        if not isinstance(active_barostat, (MonteCarloBarostat, CRescaleBarostat)):
            msg = "barostat must be a MonteCarloBarostat or CRescaleBarostat"
            raise TypeError(msg)
        terms = _normalize_force_terms(force_terms)
        for term in terms:
            if getattr(term, "supports_npt", None) is False:
                name = getattr(term, "name", type(term).__name__)
                raise ValueError(f"{name} does not support NPT")
        if isinstance(active_barostat, CRescaleBarostat):
            validate_analytic_virial_support(terms)
            if virtual_sites is not None and virtual_sites.n_virtual_sites > 0:
                msg = (
                    "CRescaleBarostat does not support virtual sites without "
                    "analytic virtual-site virial"
                )
                raise ValueError(msg)
        _validate_barostat_cell_support(cell, active_barostat)
        terms = _cell_bound_force_terms(terms, cell, rebuild_plans=False)
        _validate_dynamic_cell_cutoffs(terms, cell, neighbor_manager=neighbor_manager)

        barostat_topology = _prepare_barostat_topology(
            molecule_ids,
            particle_count=int(pos_mx.shape[0]),
            dtype=pos_mx.dtype,
            constraints=constraints,
        )
        if isinstance(active_barostat, CRescaleBarostat) and (
            barostat_topology.constraint_projection_required
        ):
            msg = (
                "CRescaleBarostat requires molecule_ids covering all constrained bonds "
                "so intramolecular constraint virials cancel identically in the molecular "
                "pressure tensor. Pass molecule_ids covering every constrained bond or "
                "use MonteCarloBarostat."
            )
            raise ValueError(msg)

        pos_mx = _continuous_molecule_positions(
            pos_mx,
            cell=cell,
            force_terms=terms,
            constraints=constraints,
            topology=barostat_topology,
        )
        barostat_rng = np.random.default_rng(active_barostat.seed)
        current_volume = _cell_volume_float64(cell)
        (
            attempts,
            accepted_count,
            proposal_volume_step,
            proposal_volume_steps,
            axis_attempts,
            axis_accepted,
            adaptation_attempts,
            adaptation_accepted,
            restored_history,
        ) = _restore_barostat_state(
            active_barostat,
            barostat_rng,
            barostat_state,
            current_volume=current_volume,
            molecule_count=barostat_topology.molecule_count,
            center_of_mass_motion_interval=center_of_mass_motion_interval,
        )
        if barostat_state is not None and barostat_state.get(
            "final_pme_plan_fingerprints", []
        ) != list(_pme_plan_fingerprints(terms)):
            msg = "barostat checkpoint PME plan does not match the restored cell and force terms"
            raise ValueError(msg)

        history_cap = _DEFAULT_STREAMING_BAROSTAT_PROPOSAL_HISTORY_CAP
        proposal_history: deque[dict[str, Any]] = deque(restored_history, maxlen=history_cap)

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

        next_barostat_step = (
            (int(initial_step) // active_barostat.interval) + 1
        ) * active_barostat.interval
        state = SimulationState(
            positions=pos_mx,
            velocities=vel_mx,
            masses=mass_mx,
            forces=mx.zeros_like(pos_mx),
            step=int(initial_step),
            time=float(initial_time),
        )
        carry = _NPTHotSegmentCarry(
            prng_key=live_key,
            rng_step_offset=resolved_offset,
            barostat_rng=barostat_rng,
            next_barostat_step=int(next_barostat_step),
            attempts=int(attempts),
            accepted_count=int(accepted_count),
            proposal_volume_step=float(proposal_volume_step),
            proposal_volume_steps=dict(proposal_volume_steps),
            axis_attempts=dict(axis_attempts),
            axis_accepted=dict(axis_accepted),
            adaptation_attempts=dict(adaptation_attempts),
            adaptation_accepted=dict(adaptation_accepted),
            proposal_history=proposal_history,
            proposal_history_mode="bounded",
            proposal_history_max_entries=history_cap,
            barostat_topology=barostat_topology,
            cell_history_cursor=0,
            emitted_sample_count=(
                0
                if barostat_state is None
                else int(barostat_state.get("sampled_frame_count", 0))
            ),
            initial_volume=(
                current_volume
                if barostat_state is None
                else float(barostat_state.get("initial_volume", current_volume))
            ),
            barostat_state_initialized=True,
        )
        return cls(
            state=state,
            cell=cell,
            force_terms=terms,
            thermostat=active_thermostat,
            barostat=active_barostat,
            molecule_ids=barostat_topology.molecule_labels.copy(),
            constraints=constraints,
            neighbor_manager=neighbor_manager,
            unit_system=unit_system,
            virtual_sites=virtual_sites,
            compile_force_evaluator=compile_force_evaluator,
            center_of_mass_motion_interval=center_of_mass_motion_interval,
            segment_carry=carry,
            initialized=False,
            resumed_from_checkpoint=False,
            boundary_valid=False,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: SimulationCheckpoint,
        *,
        force_terms: ForceTerm | Sequence[ForceTerm] | None = None,
        thermostat: Thermostat | None = None,
        barostat: Barostat | None = None,
        molecule_ids: object | None = None,
        barostat_state: dict[str, Any] | None = None,
        constraints: DistanceConstraints | None = None,
        neighbor_manager: NeighborListManager | None = None,
        unit_system: MDUnitSystem | None = None,
        virtual_sites: VirtualSiteManager | None = None,
        compile_force_evaluator: bool = False,
        center_of_mass_motion_interval: int | None = None,
    ) -> NPTHotCarry:
        """Restore an NPT carry from a cold checkpoint with O(1) PRNG key recovery."""

        raw_session = checkpoint.metadata.get("session")
        session_meta = dict(raw_session) if isinstance(raw_session, dict) else {}
        if "ensemble" in session_meta and session_meta["ensemble"] != "npt":
            msg = f"checkpoint ensemble {session_meta['ensemble']!r} is not 'npt'"
            raise ValueError(msg)

        terms = _validate_checkpoint_force_terms(checkpoint, force_terms)
        _validate_checkpoint_constraints_and_virtual_sites(
            session_meta,
            constraints=constraints,
            virtual_sites=virtual_sites,
        )
        resolved_unit_system = _restore_and_validate_unit_system(session_meta, unit_system)

        cell = _restore_cell_from_checkpoint(checkpoint, required=True)
        assert cell is not None
        active_thermostat, live_key, resolved_offset = _restore_thermostat_and_prng(
            checkpoint,
            thermostat,
            allow_nose_hoover=True,
        )
        active_barostat = _restore_barostat_from_checkpoint(checkpoint, barostat)
        for term in terms:
            if getattr(term, "supports_npt", None) is False:
                name = getattr(term, "name", type(term).__name__)
                raise ValueError(f"{name} does not support NPT")
        if isinstance(active_barostat, CRescaleBarostat):
            validate_analytic_virial_support(terms)
            if virtual_sites is not None and virtual_sites.n_virtual_sites > 0:
                msg = (
                    "CRescaleBarostat does not support virtual sites without "
                    "analytic virtual-site virial"
                )
                raise ValueError(msg)
        _validate_barostat_cell_support(cell, active_barostat)
        terms = _cell_bound_force_terms(terms, cell, rebuild_plans=False)

        if session_meta.get("pressure_diagnostics"):
            _validate_pressure_terms(terms, virtual_sites)
        _validate_dynamic_cell_cutoffs(terms, cell, neighbor_manager=neighbor_manager)

        state = checkpoint.state()
        if molecule_ids is None:
            resolved_mol_ids: object | None = (
                None if checkpoint.molecule_ids.size == 0 else checkpoint.molecule_ids.copy()
            )
        else:
            resolved_mol_ids = molecule_ids
        barostat_topology = _prepare_barostat_topology(
            resolved_mol_ids,
            particle_count=int(state.positions.shape[0]),
            dtype=state.positions.dtype,
            constraints=constraints,
        )
        if checkpoint.molecule_ids.size > 0 and not np.array_equal(
            barostat_topology.molecule_labels,
            np.asarray(checkpoint.molecule_ids, dtype=np.int32),
        ):
            msg = "molecule_ids do not match checkpoint molecule_ids"
            raise ValueError(msg)
        # Checkpoints written before NPT rejoined molecules can hold split ones.
        state = replace(
            state,
            positions=_continuous_molecule_positions(
                state.positions,
                cell=cell,
                force_terms=terms,
                constraints=constraints,
                topology=barostat_topology,
            ),
        )
        if isinstance(active_barostat, CRescaleBarostat) and (
            barostat_topology.constraint_projection_required
        ):
            msg = (
                "CRescaleBarostat requires molecule_ids covering all constrained bonds "
                "so intramolecular constraint virials cancel identically in the molecular "
                "pressure tensor. Pass molecule_ids covering every constrained bond or "
                "use MonteCarloBarostat."
            )
            raise ValueError(msg)

        resolved_barostat_state = (
            dict(barostat_state)
            if barostat_state is not None
            else (dict(checkpoint.barostat) if checkpoint.barostat else None)
        )
        if center_of_mass_motion_interval is None:
            if "center_of_mass_motion_interval" in session_meta:
                resolved_com = session_meta["center_of_mass_motion_interval"]
            elif resolved_barostat_state is not None:
                resolved_com = resolved_barostat_state.get("center_of_mass_motion_interval")
            else:
                resolved_com = None
        else:
            resolved_com = center_of_mass_motion_interval

        barostat_rng = np.random.default_rng(active_barostat.seed)
        current_volume = _cell_volume_float64(cell)
        (
            attempts,
            accepted_count,
            proposal_volume_step,
            proposal_volume_steps,
            axis_attempts,
            axis_accepted,
            adaptation_attempts,
            adaptation_accepted,
            restored_history,
        ) = _restore_barostat_state(
            active_barostat,
            barostat_rng,
            resolved_barostat_state,
            current_volume=current_volume,
            molecule_count=barostat_topology.molecule_count,
            center_of_mass_motion_interval=resolved_com,
        )
        if resolved_barostat_state is not None and resolved_barostat_state.get(
            "final_pme_plan_fingerprints", []
        ) != list(_pme_plan_fingerprints(terms)):
            msg = "barostat checkpoint PME plan does not match the restored cell and force terms"
            raise ValueError(msg)

        history_cap = _DEFAULT_STREAMING_BAROSTAT_PROPOSAL_HISTORY_CAP
        if resolved_barostat_state is not None:
            saved_cap = resolved_barostat_state.get("proposal_history_max_entries")
            if isinstance(saved_cap, int) and not isinstance(saved_cap, bool) and saved_cap >= 0:
                history_cap = saved_cap
        proposal_history: deque[dict[str, Any]] = deque(restored_history, maxlen=history_cap)

        initialized = (
            bool(session_meta["initialized"])
            if "initialized" in session_meta
            else int(checkpoint.step) > 0
        )
        boundary_valid = (
            bool(session_meta["boundary_valid"]) and initialized
            if "boundary_valid" in session_meta
            else bool(initialized and np.any(np.asarray(checkpoint.forces) != 0.0))
        )
        next_barostat_step = (
            (int(checkpoint.step) // active_barostat.interval) + 1
        ) * active_barostat.interval
        carry = _NPTHotSegmentCarry(
            prng_key=live_key,
            rng_step_offset=resolved_offset,
            barostat_rng=barostat_rng,
            next_barostat_step=int(next_barostat_step),
            attempts=int(attempts),
            accepted_count=int(accepted_count),
            proposal_volume_step=float(proposal_volume_step),
            proposal_volume_steps=dict(proposal_volume_steps),
            axis_attempts=dict(axis_attempts),
            axis_accepted=dict(axis_accepted),
            adaptation_attempts=dict(adaptation_attempts),
            adaptation_accepted=dict(adaptation_accepted),
            proposal_history=proposal_history,
            proposal_history_mode="bounded",
            proposal_history_max_entries=history_cap,
            boundary_forces=state.forces if boundary_valid else None,
            barostat_topology=barostat_topology,
            cell_history_cursor=int(checkpoint.cell_history_cursor),
            last_diagnostic_step=int(checkpoint.diagnostic_cursor),
            emitted_sample_count=(
                0
                if resolved_barostat_state is None
                else int(resolved_barostat_state.get("sampled_frame_count", 0))
            ),
            initial_volume=(
                current_volume
                if resolved_barostat_state is None
                else float(resolved_barostat_state.get("initial_volume", current_volume))
            ),
            barostat_state_initialized=True,
        )
        _restore_neighbor_manager_from_checkpoint(neighbor_manager, checkpoint, cell=cell)
        return cls(
            state=state,
            cell=cell,
            force_terms=terms,
            thermostat=active_thermostat,
            barostat=active_barostat,
            molecule_ids=barostat_topology.molecule_labels.copy(),
            constraints=constraints,
            neighbor_manager=neighbor_manager,
            unit_system=resolved_unit_system,
            virtual_sites=virtual_sites,
            compile_force_evaluator=compile_force_evaluator,
            center_of_mass_motion_interval=resolved_com,
            segment_carry=carry,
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
        self.segment_carry.boundary_forces = None
        self.segment_carry.boundary_constraint_error = None
        self.segment_carry.prepared_force_pipeline = None
        self.invalidate_compiled_blocks()

    def set_temperature(self, temperature: float) -> None:
        """Update thermostat and barostat temperature while preserving live RNGs and forces."""

        value = float(temperature)
        if not np.isfinite(value) or value <= 0.0:
            msg = "NPT temperature must be finite and positive"
            raise ValueError(msg)
        self.thermostat = replace(self.thermostat, temperature=value)
        self.barostat = replace(self.barostat, temperature=value)
        self.invalidate_compiled_blocks()

    def set_cell(self, cell: Cell | None, *, pressure_diagnostics: bool = False) -> None:
        """Update periodic cell and invalidate cell-bound forces, PME plans, and neighbors."""

        if cell is None:
            msg = "NPT simulation requires a periodic cell"
            raise ValueError(msg)
        _validate_barostat_cell_support(cell, self.barostat)
        # Validation must precede mutation of the live manager or its reference list.
        _validate_dynamic_cell_cutoffs(
            self.force_terms, cell, neighbor_manager=self.neighbor_manager
        )
        terms = _cell_bound_force_terms(self.force_terms, cell, rebuild_plans=True)
        if pressure_diagnostics:
            _validate_pressure_terms(terms, self.virtual_sites)
        self.neighbor_manager = _rebuild_neighbor_manager_for_cell(self.neighbor_manager, cell)
        self.cell, self.force_terms = cell, terms
        self.invalidate_forces()

    def set_force_terms(
        self, force_terms: ForceTerm | Sequence[ForceTerm], *, pressure_diagnostics: bool = False
    ) -> None:
        """Replace force terms and invalidate cached forces and pipeline bindings."""

        terms = _normalize_force_terms(force_terms)
        for term in terms:
            if getattr(term, "supports_npt", None) is False:
                name = getattr(term, "name", type(term).__name__)
                raise ValueError(f"{name} does not support NPT")
        if isinstance(self.barostat, CRescaleBarostat):
            validate_analytic_virial_support(terms)
        terms = _cell_bound_force_terms(terms, self.cell, rebuild_plans=False)
        if pressure_diagnostics:
            _validate_pressure_terms(terms, self.virtual_sites)
        _validate_dynamic_cell_cutoffs(
            terms,
            self.cell,
            neighbor_manager=self.neighbor_manager,
        )
        self.force_terms = terms
        self.segment_carry.boundary_term_names = None
        self.invalidate_forces()

    def update_state(
        self,
        *,
        positions: Any | None = None,
        velocities: Any | None = None,
        reset_neighbors: bool = True,
    ) -> None:
        """Update coordinates or velocities and invalidate cached boundary forces."""

        new_pos = self.state.positions
        if positions is not None:
            new_pos = _continuous_molecule_positions(
                as_mx_array(positions),
                cell=self.cell,
                force_terms=self.force_terms,
                constraints=self.constraints,
                topology=self.segment_carry.barostat_topology,
            )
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
    ) -> NPTResult:
        """Advance NPT dynamics by ``steps`` while preserving hot state across segments."""

        del wrap_positions  # NPT keeps continuous molecule images across barostat sub-segments.
        if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or int(steps) < 0:
            msg = "steps must be a non-negative integer"
            raise ValueError(msg)
        steps_int = int(steps)
        self.center_of_mass_motion_interval = center_of_mass_motion_interval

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
            pressure_virial_mode=_pressure_mode(
                pressure_diagnostics, self.force_terms, self.virtual_sites
            ),
            initial_step=self.state.step,
            initial_time=self.state.time,
            virtual_sites=self.virtual_sites,
            block_size=block_size,
            center_of_mass_motion_interval=center_of_mass_motion_interval,
            wrap_positions=False,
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

        if not self.boundary_valid:
            self.segment_carry.boundary_forces = None
            self.segment_carry.boundary_constraint_error = None

        is_first_segment = not self.initialized
        result = _simulate_npt(
            self.state.positions,
            self.state.velocities,
            masses=self.state.masses,
            cell=self.cell,
            force_terms=self.force_terms,
            neighbor_manager=self.neighbor_manager,
            config=config,
            thermostat=active_thermostat,
            barostat=self.barostat,
            constraints=self.constraints,
            molecule_ids=self.molecule_ids,
            reporters=reporters,
            record_initial_frame=is_first_segment,
            record_final_frame_always=record_final_frame,
            resumed_boundary=self.initialized,
            segment_carry=self.segment_carry,
        )

        _require_finite_boundary(self.segment_carry.boundary_finite, result.final_state)
        self.state = result.final_state
        self.cell = result.final_cell
        self.force_terms = result.final_force_terms
        if isinstance(self.thermostat, LangevinThermostat):
            offset = result.production.thermostat_metadata.get("rng_step_offset")
            if offset is not None:
                self.segment_carry.rng_step_offset = int(offset)
                self.thermostat = replace(self.thermostat, rng_step_offset=int(offset))
        elif isinstance(self.thermostat, NoseHooverThermostat):
            self.thermostat = replace(
                self.thermostat,
                chain_position=float(result.production.thermostat_metadata["chain_position"]),
                chain_velocity=float(result.production.thermostat_metadata["chain_velocity"]),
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
        """Build an in-memory cold checkpoint containing scientific NPT state."""

        mx.eval(
            self.state.positions,
            self.state.velocities,
            self.state.masses,
            self.state.forces,
        )
        thermostat_payload, prng_words = _build_thermostat_checkpoint_payload(
            self.thermostat,
            prng_key=self.segment_carry.prng_key,
            rng_step_offset=self.segment_carry.rng_step_offset,
            step=int(self.state.step),
        )
        neighbor_policy, neighbor_state, neighbor_ref = _build_neighbor_checkpoint_payload(
            self.neighbor_manager,
        )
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
        merged_metadata = _merge_session_metadata(
            metadata,
            ensemble=self.ensemble,
            initialized=self.initialized,
            boundary_valid=self.boundary_valid,
            constraints=self.constraints,
            virtual_sites=self.virtual_sites,
            unit_system=self.unit_system,
            force_terms=self.force_terms,
            compile_force_evaluator=self.compile_force_evaluator,
        )
        mol_ids = (
            np.asarray([], dtype=np.int32)
            if self.molecule_ids is None
            else np.asarray(self.molecule_ids, dtype=np.int32).copy()
        )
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
            barostat=self.barostat_metadata(),
            molecule_ids=mol_ids,
            cell_history_cursor=int(self.segment_carry.cell_history_cursor),
            neighbor_reference_positions=neighbor_ref,
            neighbor_state=neighbor_state,
            prng_key=prng_words,
        )


def _validate_real_scalar(value: Any, *, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        msg = f"{name} must be a finite real number"
        raise ValueError(msg)
    scalar = float(value)
    if not np.isfinite(scalar):
        msg = f"{name} must be finite"
        raise ValueError(msg)
    return scalar


@dataclass
class SteeredHotCarry:
    """Algorithm-owned hot state for seamless steered NVT continuation."""

    state: SimulationState
    cell: Cell | None
    force_terms: tuple[ForceTerm, ...]
    thermostat: LangevinThermostat
    ligand_indices: tuple[int, ...]
    direction: tuple[float, float, float]
    target_start: float
    target_velocity: float
    bias_k: float
    reference_indices: tuple[int, ...] | None = None
    constraints: DistanceConstraints | None = None
    neighbor_manager: NeighborListManager | None = None
    unit_system: MDUnitSystem | None = None
    virtual_sites: VirtualSiteManager | None = None
    compile_force_evaluator: bool = False
    segment_carry: _SteeredSegmentCarry = None  # type: ignore[assignment]
    initialized: bool = False
    resumed_from_checkpoint: bool = False
    boundary_valid: bool = False
    last_result: SteeredNVTResult | None = None

    def __post_init__(self) -> None:
        if self.segment_carry is None:
            self.segment_carry = _SteeredSegmentCarry()

    @property
    def ensemble(self) -> str:
        """Canonical ensemble label."""

        return "steered_nvt"

    @property
    def n_atoms(self) -> int:
        """Number of integrated particles."""

        return int(self.state.positions.shape[0])

    @property
    def accumulated_work(self) -> float:
        """Current cumulative external steering work."""

        work = self.segment_carry.accumulated_work
        work_f64 = self.segment_carry.accumulated_work_f64
        if work is None:
            return 0.0 if work_f64 is None else float(work_f64)
        if isinstance(work, (int, float, np.integer, np.floating)):
            return float(work)
        work_mx = as_mx_array(work)
        mx.eval(work_mx)
        work_np = np.asarray(work_mx)
        work_val = float(work_np.item())
        if work_f64 is not None and (
            float(np.asarray(work_f64, dtype=work_np.dtype)) == work_val
        ):
            return float(work_f64)
        return work_val

    @property
    def previous_target(self) -> float:
        """Latest steering collective-variable target value."""

        if self.segment_carry.previous_target is None:
            return float(self.target_start)
        return float(self.segment_carry.previous_target)

    @property
    def protocol_time(self) -> float:
        """Elapsed steering protocol time across all segments."""

        return float(self.segment_carry.protocol_time)

    def steering_summary(self) -> dict[str, Any]:
        """Return JSON-serializable steering progress and protocol metadata."""

        payload: dict[str, Any] = {
            "accumulated_work": self.accumulated_work,
            "previous_target": self.previous_target,
            "protocol_time": self.protocol_time,
            "target_start": float(self.target_start),
            "target_velocity": float(self.target_velocity),
            "bias_k": float(self.bias_k),
            "direction": [float(x) for x in self.direction],
            "ligand_indices": [int(i) for i in self.ligand_indices],
        }
        if self.reference_indices is not None:
            payload["reference_indices"] = [int(i) for i in self.reference_indices]
        return payload

    @classmethod
    def create(
        cls,
        positions: Any,
        velocities: Any,
        *,
        ligand_indices: Any,
        direction: Any,
        target_start: float,
        target_velocity: float,
        bias_k: float,
        reference_indices: Sequence[int] | None = None,
        masses: Any | None = None,
        cell: Cell | None = None,
        force_terms: ForceTerm | Sequence[ForceTerm] | None = None,
        thermostat: LangevinThermostat | None = None,
        constraints: DistanceConstraints | None = None,
        neighbor_manager: NeighborListManager | None = None,
        unit_system: MDUnitSystem | None = None,
        virtual_sites: VirtualSiteManager | None = None,
        compile_force_evaluator: bool = False,
        initial_step: int = 0,
        initial_time: float = 0.0,
        prng_key: mx.array | None = None,
        rng_step_offset: int | None = None,
    ) -> SteeredHotCarry:
        """Construct a fresh steered NVT hot carry before its first run segment."""

        if virtual_sites is not None and virtual_sites.n_virtual_sites > 0:
            msg = "steered NVT does not support virtual sites"
            raise ValueError(msg)
        pos_mx = as_mx_array(positions)
        vel_mx = as_mx_array(velocities)
        mass_mx = _session_masses(masses, int(pos_mx.shape[0]))
        active_thermostat = LangevinThermostat() if thermostat is None else thermostat
        if not isinstance(active_thermostat, LangevinThermostat):
            msg = "steered NVT requires a LangevinThermostat"
            raise TypeError(msg)

        target_start_f = _validate_real_scalar(target_start, name="target_start")
        target_velocity_f = _validate_real_scalar(target_velocity, name="target_velocity")
        bias_k_f = _validate_real_scalar(bias_k, name="bias_k")
        # Validate indices, direction, masses, and k eagerly via SteeredCOMBiasPotential.
        validated_bias = SteeredCOMBiasPotential(
            ligand_indices=ligand_indices,
            direction=direction,
            target=target_start_f,
            k=bias_k_f,
            masses=np.asarray(mass_mx, dtype=np.float32),
            reference_indices=reference_indices,
        )
        validated_bias._validate_positions(pos_mx)
        lig_tuple = tuple(int(idx) for idx in np.asarray(validated_bias.ligand_indices).tolist())
        ref_tuple = (
            None
            if validated_bias.reference_indices is None
            else tuple(int(idx) for idx in np.asarray(validated_bias.reference_indices).tolist())
        )
        dir_np = np.asarray(direction, dtype=np.float64)
        dir_tuple = (float(dir_np[0]), float(dir_np[1]), float(dir_np[2]))

        terms = _normalize_force_terms(force_terms)
        if cell is not None:
            terms = _cell_bound_force_terms(terms, cell, rebuild_plans=False)

        if rng_step_offset is not None:
            resolved_offset = int(rng_step_offset)
        elif active_thermostat.rng_step_offset is not None:
            resolved_offset = int(active_thermostat.rng_step_offset)
        else:
            resolved_offset = int(initial_step)
        active_thermostat = replace(active_thermostat, rng_step_offset=resolved_offset)
        live_key = prng_key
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
        carry = _SteeredSegmentCarry(
            prng_key=live_key,
            rng_step_offset=resolved_offset,
            accumulated_work=mx.array(0.0, dtype=pos_mx.dtype),
            accumulated_work_f64=0.0,
            previous_target=target_start_f,
            protocol_time=0.0,
        )
        return cls(
            state=state,
            cell=cell,
            force_terms=terms,
            thermostat=active_thermostat,
            ligand_indices=lig_tuple,
            direction=dir_tuple,
            target_start=target_start_f,
            target_velocity=target_velocity_f,
            bias_k=bias_k_f,
            reference_indices=ref_tuple,
            constraints=constraints,
            neighbor_manager=neighbor_manager,
            unit_system=unit_system,
            virtual_sites=virtual_sites,
            compile_force_evaluator=compile_force_evaluator,
            segment_carry=carry,
            initialized=False,
            resumed_from_checkpoint=False,
            boundary_valid=False,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: SimulationCheckpoint,
        *,
        force_terms: ForceTerm | Sequence[ForceTerm] | None = None,
        thermostat: Thermostat | None = None,
        ligand_indices: Any | None = None,
        direction: Any | None = None,
        target_start: float | None = None,
        target_velocity: float | None = None,
        bias_k: float | None = None,
        reference_indices: Sequence[int] | None = None,
        constraints: DistanceConstraints | None = None,
        neighbor_manager: NeighborListManager | None = None,
        unit_system: MDUnitSystem | None = None,
        virtual_sites: VirtualSiteManager | None = None,
        compile_force_evaluator: bool = False,
    ) -> SteeredHotCarry:
        """Restore a steered NVT carry from a cold checkpoint with O(1) PRNG recovery."""

        if virtual_sites is not None and virtual_sites.n_virtual_sites > 0:
            msg = "steered NVT does not support virtual sites"
            raise ValueError(msg)
        raw_session = checkpoint.metadata.get("session")
        session_meta = dict(raw_session) if isinstance(raw_session, dict) else {}
        ckpt_steering = dict(checkpoint.steering or {})
        if ckpt_steering and "ensemble" in session_meta and (
            session_meta["ensemble"] != "steered_nvt"
        ):
            msg = f"checkpoint ensemble {session_meta['ensemble']!r} is not 'steered_nvt'"
            raise ValueError(msg)

        terms = _validate_checkpoint_force_terms(checkpoint, force_terms)
        _validate_checkpoint_constraints_and_virtual_sites(
            session_meta,
            constraints=constraints,
            virtual_sites=virtual_sites,
        )
        resolved_unit_system = _restore_and_validate_unit_system(session_meta, unit_system)

        cell = _restore_cell_from_checkpoint(checkpoint, required=False)
        active_thermostat, live_key, resolved_offset = _restore_thermostat_and_prng(
            checkpoint,
            thermostat,
            allow_nose_hoover=False,
        )
        assert isinstance(active_thermostat, LangevinThermostat)

        raw_lig = ckpt_steering.get("ligand_indices") if ligand_indices is None else ligand_indices
        raw_dir = ckpt_steering.get("direction") if direction is None else direction
        raw_start = ckpt_steering.get("target_start") if target_start is None else target_start
        raw_vel = (
            ckpt_steering.get("target_velocity") if target_velocity is None else target_velocity
        )
        raw_k = ckpt_steering.get("bias_k") if bias_k is None else bias_k
        raw_ref = (
            ckpt_steering.get("reference_indices")
            if reference_indices is None
            else reference_indices
        )
        missing = [
            name
            for name, val in (
                ("ligand_indices", raw_lig),
                ("direction", raw_dir),
                ("target_start", raw_start),
                ("target_velocity", raw_vel),
                ("bias_k", raw_k),
            )
            if val is None
        ]
        if missing:
            msg = f"steered checkpoint is missing required parameters: {', '.join(missing)}"
            raise ValueError(msg)

        target_start_f = _validate_real_scalar(raw_start, name="target_start")
        target_velocity_f = _validate_real_scalar(raw_vel, name="target_velocity")
        bias_k_f = _validate_real_scalar(raw_k, name="bias_k")

        state = checkpoint.state()
        validated_bias = SteeredCOMBiasPotential(
            ligand_indices=raw_lig,
            direction=raw_dir,
            target=target_start_f,
            k=bias_k_f,
            masses=np.asarray(state.masses, dtype=np.float32),
            reference_indices=raw_ref,
        )
        validated_bias._validate_positions(state.positions)
        lig_tuple = tuple(int(idx) for idx in np.asarray(validated_bias.ligand_indices).tolist())
        ref_tuple = (
            None
            if validated_bias.reference_indices is None
            else tuple(int(idx) for idx in np.asarray(validated_bias.reference_indices).tolist())
        )
        dir_np = np.asarray(raw_dir, dtype=np.float64)
        dir_tuple = (float(dir_np[0]), float(dir_np[1]), float(dir_np[2]))

        # Validate explicit overrides against saved steering metadata when present.
        if "ligand_indices" in ckpt_steering:
            saved_lig = tuple(int(i) for i in ckpt_steering["ligand_indices"])
            if lig_tuple != saved_lig:
                msg = "ligand_indices do not match checkpoint steering metadata"
                raise ValueError(msg)
        if "reference_indices" in ckpt_steering:
            saved_ref_raw = ckpt_steering["reference_indices"]
            saved_ref = None if saved_ref_raw is None else tuple(int(i) for i in saved_ref_raw)
            if ref_tuple != saved_ref:
                msg = "reference_indices do not match checkpoint steering metadata"
                raise ValueError(msg)
        elif reference_indices is not None and ckpt_steering:
            msg = "reference_indices do not match checkpoint steering metadata"
            raise ValueError(msg)
        if "direction" in ckpt_steering:
            saved_dir = np.asarray(ckpt_steering["direction"], dtype=np.float64)
            saved_unit = saved_dir / float(np.linalg.norm(saved_dir))
            actual_unit = dir_np / float(np.linalg.norm(dir_np))
            if not np.allclose(actual_unit, saved_unit, rtol=1e-6, atol=1e-6):
                msg = "direction does not match checkpoint steering metadata"
                raise ValueError(msg)
        for key, actual_val in (
            ("target_start", target_start_f),
            ("target_velocity", target_velocity_f),
            ("bias_k", bias_k_f),
        ):
            if key in ckpt_steering and not np.isclose(
                actual_val,
                float(ckpt_steering[key]),
                rtol=1e-12,
                atol=1e-12,
            ):
                msg = f"{key} does not match checkpoint steering metadata"
                raise ValueError(msg)

        accumulated_work_f64 = _validate_real_scalar(
            ckpt_steering.get("accumulated_work", 0.0),
            name="accumulated_work",
        )
        accumulated_work = mx.array(
            accumulated_work_f64,
            dtype=state.positions.dtype,
        )
        protocol_time = float(ckpt_steering.get("protocol_time", 0.0))
        previous_target = float(
            ckpt_steering.get(
                "previous_target",
                target_start_f + target_velocity_f * protocol_time,
            )
        )

        if cell is not None:
            terms = _cell_bound_force_terms(terms, cell, rebuild_plans=False)

        initialized = (
            bool(session_meta["initialized"])
            if "initialized" in session_meta
            else int(checkpoint.step) > 0
        )
        if ckpt_steering:
            boundary_valid = (
                bool(session_meta["boundary_valid"]) and initialized
                if "boundary_valid" in session_meta
                else bool(initialized and np.any(np.asarray(checkpoint.forces) != 0.0))
            )
        else:
            # Adding a new steering bias onto a non-steered checkpoint invalidates saved forces.
            boundary_valid = False
        carry = _SteeredSegmentCarry(
            prng_key=live_key,
            rng_step_offset=resolved_offset,
            accumulated_work=accumulated_work,
            accumulated_work_f64=accumulated_work_f64,
            previous_target=previous_target,
            protocol_time=protocol_time,
            last_diagnostic_step=int(checkpoint.diagnostic_cursor),
        )
        _restore_neighbor_manager_from_checkpoint(neighbor_manager, checkpoint, cell=cell)
        return cls(
            state=state,
            cell=cell,
            force_terms=terms,
            thermostat=active_thermostat,
            ligand_indices=lig_tuple,
            direction=dir_tuple,
            target_start=target_start_f,
            target_velocity=target_velocity_f,
            bias_k=bias_k_f,
            reference_indices=ref_tuple,
            constraints=constraints,
            neighbor_manager=neighbor_manager,
            unit_system=resolved_unit_system,
            virtual_sites=virtual_sites,
            compile_force_evaluator=compile_force_evaluator,
            segment_carry=carry,
            initialized=initialized,
            resumed_from_checkpoint=True,
            boundary_valid=boundary_valid,
        )

    def invalidate_forces(self) -> None:
        """Invalidate cached boundary forces so the next segment recomputes them."""

        self.boundary_valid = False
        self.segment_carry.boundary_constraint_error = None

    def set_temperature(self, temperature: float) -> None:
        """Update target temperature while preserving PRNG, steering work, and forces."""

        value = float(temperature)
        if value < 0.0 or not np.isfinite(value):
            msg = "temperature must be finite and non-negative"
            raise ValueError(msg)
        self.thermostat = replace(self.thermostat, temperature=value)

    def set_cell(self, cell: Cell | None, *, pressure_diagnostics: bool = False) -> None:
        """Update periodic cell and invalidate cell-bound forces and neighbor state."""

        _validate_steered_pressure(pressure_diagnostics)
        terms = self.force_terms
        if cell is not None:
            terms = _cell_bound_force_terms(terms, cell, rebuild_plans=True)
        self.neighbor_manager = _rebuild_neighbor_manager_for_cell(self.neighbor_manager, cell)
        self.cell, self.force_terms = cell, terms
        self.invalidate_forces()

    def set_force_terms(
        self, force_terms: ForceTerm | Sequence[ForceTerm], *, pressure_diagnostics: bool = False
    ) -> None:
        """Replace base force terms and invalidate cached boundary forces."""

        _validate_steered_pressure(pressure_diagnostics)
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
        """Update coordinates or velocities and invalidate cached forces."""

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
    ) -> SteeredNVTResult:
        """Advance steered NVT dynamics by ``steps`` while preserving protocol continuity."""

        del block_size
        _validate_steered_pressure(pressure_diagnostics)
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
            center_of_mass_motion_interval=center_of_mass_motion_interval,
            dt=dt,
            steps=steps_int,
            sample_interval=sample_interval,
            diagnostic_interval=diagnostic_interval,
            evaluation_interval=evaluation_interval,
            compile_force_evaluator=self.compile_force_evaluator,
            initial_step=self.state.step,
            initial_time=self.state.time,
            virtual_sites=self.virtual_sites,
            wrap_positions=wrap_positions,
            retain_sampled_frames=retain_sampled_frames,
            retain_diagnostics=retain_diagnostics,
            **unit_kwargs,
        )

        active_thermostat = self.thermostat
        if self.segment_carry.rng_step_offset is not None:
            active_thermostat = replace(
                active_thermostat,
                rng_step_offset=self.segment_carry.rng_step_offset,
            )

        is_first_segment = not self.initialized
        result = _simulate_steered_nvt(
            self.state.positions,
            self.state.velocities,
            masses=self.state.masses,
            ligand_indices=self.ligand_indices,
            direction=self.direction,
            target_start=self.target_start,
            target_velocity=self.target_velocity,
            k=self.bias_k,
            reference_indices=self.reference_indices,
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
            retain_sampled_frames=retain_sampled_frames,
            retain_diagnostics=retain_diagnostics,
            segment_carry=self.segment_carry,
        )

        _require_finite_boundary(self.segment_carry.boundary_finite, result.final_state)
        self.state = result.final_state
        if self.segment_carry.rng_step_offset is not None:
            self.thermostat = replace(
                self.thermostat,
                rng_step_offset=int(self.segment_carry.rng_step_offset),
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
        """Build an in-memory cold checkpoint containing scientific steered-MD state."""

        mx.eval(
            self.state.positions,
            self.state.velocities,
            self.state.masses,
            self.state.forces,
        )
        thermostat_payload, prng_words = _build_thermostat_checkpoint_payload(
            self.thermostat,
            prng_key=self.segment_carry.prng_key,
            rng_step_offset=self.segment_carry.rng_step_offset,
            step=int(self.state.step),
        )
        neighbor_policy, neighbor_state, neighbor_ref = _build_neighbor_checkpoint_payload(
            self.neighbor_manager,
        )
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
        merged_metadata = _merge_session_metadata(
            metadata,
            ensemble=self.ensemble,
            initialized=self.initialized,
            boundary_valid=self.boundary_valid,
            constraints=self.constraints,
            virtual_sites=self.virtual_sites,
            unit_system=self.unit_system,
            force_terms=self.force_terms,
            compile_force_evaluator=self.compile_force_evaluator,
        )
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
            steering=self.steering_summary(),
        )
