"""Lightweight interactive simulation session with zero default disk writes.

`Simulation` wraps an algorithm-specific hot carry (NVT, NPT, or steered NVT),
bounded in-memory frame and diagnostic retention, and explicit opt-in export
helpers. It intentionally has no dependency on `mlx_atomistic.prep` or optional
visualization libraries.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any, BinaryIO, TextIO
from weakref import WeakSet

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._admission import admit
from mlx_atomistic._session.carry import (
    NPTHotCarry,
    NVTHotCarry,
    SteeredHotCarry,
    _normalize_force_terms,
    _restore_and_validate_unit_system,
    _session_boundary_identity,
    _validate_checkpoint_constraints_and_virtual_sites,
    _validate_checkpoint_force_terms,
    _validate_pressure_terms,
    _validate_steered_pressure,
)
from mlx_atomistic._session.memory import SessionMemory
from mlx_atomistic._session.model_contracts import require_model_units
from mlx_atomistic._session.npz import plan_cell_export
from mlx_atomistic._session.observation import BoundedDiagnosticSummary
from mlx_atomistic._session.retention import (
    BoundedFrameStore,
    ExportEstimate,
    RetentionPolicy,
    _validate_positive_int,
    estimate_export_bytes,
    planned_sample_count,
)
from mlx_atomistic._session.sinks import (
    export_checkpoint,
    export_dcd,
    export_npz,
    export_summary_json,
)
from mlx_atomistic.constraints import DistanceConstraints, _require_valid_distances
from mlx_atomistic.core import Cell
from mlx_atomistic.force_evaluation import ForceTerm, _validate_neighbor_coverage
from mlx_atomistic.io import SimulationCheckpoint, _require_finite_checkpoint
from mlx_atomistic.lj import _lj_workspace_bytes
from mlx_atomistic.md import (
    Barostat,
    LangevinThermostat,
    RuntimeReporter,
    SimulationState,
    Thermostat,
    _preflight_sample_reporters,
    _resolve_pressure_diagnostics,
    _stored_restraint_force_is_unverifiable,
)
from mlx_atomistic.minimize import MinimizationResult, minimize_energy
from mlx_atomistic.neighbors import NeighborListManager, _bounded_metal_md_cache
from mlx_atomistic.units import MDUnitSystem
from mlx_atomistic.virtual_sites import VirtualSiteManager

# Untouched slots of a NumPy ring need not appear in the process footprint.
# Track storage, not sessions, since snapshots can keep the frames alive.
_frame_stores: WeakSet[BoundedFrameStore] = WeakSet()


def _resolve_session_setting(
    name: str,
    explicit: Any,
    session_meta: dict[str, Any],
    default: Any,
    *,
    is_float: bool = False,
) -> Any:
    if explicit is None:
        return session_meta.get(name, default)
    if name in session_meta:
        saved = session_meta[name]
        if is_float:
            if saved is None or not np.isclose(
                float(explicit),
                float(saved),
                rtol=1e-12,
                atol=1e-12,
            ):
                msg = f"{name}={explicit!r} does not match checkpoint session value {saved!r}"
                raise ValueError(msg)
        elif explicit != saved:
            msg = f"{name}={explicit!r} does not match checkpoint session value {saved!r}"
            raise ValueError(msg)
    return explicit


def _live_checkpoint_bytes(
    carry: NVTHotCarry | NPTHotCarry | SteeredHotCarry, symbols: tuple[str, ...] | None
) -> int:
    """Estimate variable payloads from shapes and host metadata without evaluating MLX."""
    import json

    state = carry.state
    total = state.positions.nbytes + state.velocities.nbytes + state.masses.nbytes
    total += state.forces.nbytes if carry.boundary_valid else state.positions.nbytes
    total += 4 * 8  # Step, time and the two checkpoint cursors.
    if carry.cell is not None:
        total += 12 if carry.cell.is_orthorhombic else 36
    if carry.segment_carry.prng_key is not None:
        total += 8
    if carry.neighbor_manager is not None:
        ref = carry.neighbor_manager.reference_positions
        if ref is not None:
            total += ref.size * 4  # The list may also contain virtual sites.
    if symbols is not None:
        total += 6 * len(symbols)  # Two-character element symbols in a JSON list.
    names = [str(getattr(term, "name", type(term).__name__)) for term in carry.force_terms]
    total += len(names) * (4 * max(map(len, names), default=0) + 64)  # UTF-32 and SHA-256.
    if isinstance(carry, NPTHotCarry):
        if carry.molecule_ids is not None:
            total += carry.molecule_ids.size * 4
        # Fixed metadata fits the archive allowance. Only history scales with steps.
        for proposal in carry.segment_carry.proposal_history or ():
            total += len(json.dumps(proposal)) + 2
    elif isinstance(carry, SteeredHotCarry):
        indices = len(carry.ligand_indices) + len(carry.reference_indices or ())
        total += indices * (len(str(carry.n_atoms)) + 2)
    return total


@dataclass(frozen=True)
class SegmentSummary:
    """Compact bounded summary returned by each ``Simulation.run`` call."""

    ensemble: str
    start_step: int
    end_step: int
    steps: int
    time: float
    retained_frames: int
    total_seen_frames: int
    dropped_frames: int
    retained_bytes: int
    diagnostics: dict[str, Any]


@dataclass(frozen=True)
class SimulationSnapshot:
    """Lightweight in-memory inspection view of a live ``Simulation``."""

    ensemble: str
    step: int
    time: float
    state: SimulationState
    cell: Cell | None
    frames: BoundedFrameStore
    diagnostics: BoundedDiagnosticSummary
    summary: dict[str, Any]


class Simulation:
    """Interactive in-memory molecular dynamics session with zero default disk writes.

    By default, ``Simulation`` retains only the live simulation state and a
    bounded diagnostic summary (``RetentionPolicy.none()``). Pass
    ``RetentionPolicy.strict(max_bytes=...)`` or
    ``RetentionPolicy.ring(max_bytes=...)`` to retain sampled coordinates in
    host NumPy memory for later inspection or export, or attach streaming sinks
    with `attach_sink` for long trajectories.

    Args:
        positions: Initial atomic positions, shape ``(n_atoms, 3)``.
        velocities: Initial atomic velocities, shape ``(n_atoms, 3)``.
        masses: Per-atom masses, shape ``(n_atoms,)``. Defaults to unit masses.
        cell: Optional periodic simulation cell. Defaults to ``None``.
        force_terms: Force term or sequence of force terms. Defaults to
            `LennardJonesPotential`.
        thermostat: Thermostat instance (`LangevinThermostat` or
            `NoseHooverThermostat`). Defaults to `LangevinThermostat()`.
        barostat: Optional `MonteCarloBarostat` or `CRescaleBarostat`. When
            provided, the session runs in the NPT ensemble with an `NPTHotCarry`.
            Defaults to ``None`` (NVT ensemble).
        molecule_ids: Contiguous per-atom molecule identifiers for NPT scaling.
            Required for constrained NPT, with both atoms of each constrained
            pair in one molecule. Defaults to ``None`` for independent atoms.
        barostat_state: Optional serialized persistent barostat state used to
            initialize an NPT session. Defaults to ``None``.
        constraints: Optional distance constraints. Defaults to ``None``.
        neighbor_manager: Optional `NeighborListManager` reused across segments.
            It must share ``cell`` and cover the interaction cutoff of every
            term. Defaults to ``None``.
        dt: Default integration timestep. Defaults to ``0.001``.
        sample_interval: Default sampling stride in steps. Defaults to ``10``.
        diagnostic_interval: Default diagnostic stride in steps. Defaults to
            ``sample_interval``.
        evaluation_interval: MLX graph materialization cadence. Defaults to ``25``.
        block_size: Compiled Langevin block size when eligible. Defaults to ``1``.
        pressure_diagnostics: Enable configurational virial and pressure
            diagnostics when ``True``. Defaults to ``False``.
        center_of_mass_motion_interval: Optional COM drift removal cadence.
            Defaults to ``None``.
        wrap_positions: Wrap coordinates into the periodic cell when ``True``.
            Defaults to ``True``.
        compile_force_evaluator: Compile force evaluation when eligible.
            Defaults to ``False``.
        unit_system: Optional `MDUnitSystem`. Physical units reject a built-in
            model passed directly in ``force_terms`` that is set up for other
            units, such as AceFF energies in eV, and an ML/MM term whose
            ``units`` name another length unit. Defaults to ``None``.
        virtual_sites: Optional `VirtualSiteManager`. Defaults to ``None``.
        symbols: Optional element symbols used for exports. Defaults to ``None``.
        retention: Explicit `RetentionPolicy` for in-memory frame and diagnostic
            storage. Defaults to ``RetentionPolicy.none()``.
        sinks: Optional initial streaming `RuntimeReporter` callbacks.
        initial_step: Initial integration step index. Defaults to ``0``.
        initial_time: Initial simulation time. Defaults to ``0.0``.
        rng_step_offset: Optional explicit Langevin PRNG step offset.
            Defaults to ``None``.
    """

    def __init__(
        self,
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
        dt: float = 0.001,
        sample_interval: int = 10,
        diagnostic_interval: int | None = None,
        evaluation_interval: int = 25,
        block_size: int = 1,
        pressure_diagnostics: bool = False,
        center_of_mass_motion_interval: int | None = None,
        wrap_positions: bool = True,
        compile_force_evaluator: bool = False,
        unit_system: MDUnitSystem | None = None,
        virtual_sites: VirtualSiteManager | None = None,
        symbols: Sequence[str] | None = None,
        retention: RetentionPolicy | None = None,
        sinks: Sequence[RuntimeReporter] = (),
        initial_step: int = 0,
        initial_time: float = 0.0,
        rng_step_offset: int | None = None,
        _carry: Any | None = None,
    ) -> None:
        if not np.isfinite(dt) or dt <= 0.0:
            msg = "dt must be finite and positive"
            raise ValueError(msg)
        if sample_interval <= 0:
            msg = "sample_interval must be positive"
            raise ValueError(msg)
        resolved_diag = sample_interval if diagnostic_interval is None else int(diagnostic_interval)
        if resolved_diag <= 0:
            msg = "diagnostic_interval must be positive"
            raise ValueError(msg)

        if _carry is None:
            require_model_units(_normalize_force_terms(force_terms), unit_system)
            if barostat is not None:
                carry: Any = NPTHotCarry.create(
                    positions,
                    velocities,
                    masses=masses,
                    cell=cell,
                    force_terms=force_terms,
                    thermostat=thermostat,
                    barostat=barostat,
                    molecule_ids=molecule_ids,
                    barostat_state=barostat_state,
                    constraints=constraints,
                    neighbor_manager=neighbor_manager,
                    unit_system=unit_system,
                    virtual_sites=virtual_sites,
                    compile_force_evaluator=compile_force_evaluator,
                    center_of_mass_motion_interval=center_of_mass_motion_interval,
                    initial_step=initial_step,
                    initial_time=initial_time,
                    rng_step_offset=rng_step_offset,
                )
            else:
                if barostat_state is not None:
                    msg = "barostat_state requires an explicit barostat"
                    raise ValueError(msg)
                if molecule_ids is not None:
                    msg = "molecule_ids require an explicit barostat"
                    raise ValueError(msg)
                carry = NVTHotCarry.create(
                    positions,
                    velocities,
                    masses=masses,
                    cell=cell,
                    force_terms=force_terms,
                    thermostat=thermostat,
                    constraints=constraints,
                    neighbor_manager=neighbor_manager,
                    unit_system=unit_system,
                    virtual_sites=virtual_sites,
                    compile_force_evaluator=compile_force_evaluator,
                    initial_step=initial_step,
                    initial_time=initial_time,
                    rng_step_offset=rng_step_offset,
                )
        else:
            carry = _carry
        _validate_neighbor_coverage(
            carry.force_terms, cell=carry.cell, neighbor_manager=carry.neighbor_manager
        )

        if pressure_diagnostics:
            if isinstance(carry, SteeredHotCarry):
                _validate_steered_pressure(pressure_diagnostics)
            _resolve_pressure_diagnostics(
                True,
                cell=carry.cell,
                constraints=carry.constraints,
                virtual_sites=carry.virtual_sites,
                topology=(
                    carry.segment_carry.barostat_topology
                    if isinstance(carry, NPTHotCarry) else None
                ),
            )
            _validate_pressure_terms(carry.force_terms, carry.virtual_sites)
        self._carry = carry
        self._advance_incomplete = False
        self._dt = float(dt)
        self._sample_interval = int(sample_interval)
        self._diagnostic_interval = int(resolved_diag)
        self._evaluation_interval = _validate_positive_int(
            evaluation_interval, "evaluation_interval"
        )
        self._block_size = int(block_size)
        self._pressure_diagnostics = bool(pressure_diagnostics)
        self._center_of_mass_motion_interval = center_of_mass_motion_interval
        self._wrap_positions = bool(wrap_positions)
        self._symbols: tuple[str, ...] | None = (
            None if symbols is None else tuple(str(item) for item in symbols)
        )
        self._retention = RetentionPolicy.none() if retention is None else retention
        self._memory = SessionMemory()
        self._frames = BoundedFrameStore(
            n_atoms=self._carry.n_atoms,
            policy=self._retention,
            store_cells=self._carry.cell is not None,
            fixed_cell=(
                None if isinstance(carry, NPTHotCarry) or self._retention.mode == "none"
                else carry.cell
            ),
        )
        self._diagnostics = BoundedDiagnosticSummary(
            max_records=self._retention.max_diagnostic_records,
            block_size=self._retention.diagnostic_block_size,
            measure_pressure=self._pressure_diagnostics,
        )
        self._sinks: list[RuntimeReporter] = list(sinks)

    @classmethod
    def steered(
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
        dt: float = 0.001,
        sample_interval: int = 10,
        diagnostic_interval: int | None = None,
        evaluation_interval: int = 25,
        pressure_diagnostics: bool = False,
        wrap_positions: bool = True,
        compile_force_evaluator: bool = False,
        unit_system: MDUnitSystem | None = None,
        symbols: Sequence[str] | None = None,
        retention: RetentionPolicy | None = None,
        sinks: Sequence[RuntimeReporter] = (),
        initial_step: int = 0,
        initial_time: float = 0.0,
        rng_step_offset: int | None = None,
    ) -> Simulation:
        """Create an interactive steered Langevin NVT session with continuous work tracking.

        Args:
            positions: Initial atomic positions, shape ``(n_atoms, 3)``.
            velocities: Initial atomic velocities, shape ``(n_atoms, 3)``.
            ligand_indices: Non-empty 1D integer atom indices of the steered
                group.
            direction: Non-zero 3D steering axis vector.
            target_start: Initial collective-variable target value at protocol
                time zero.
            target_velocity: Rate of change of the steering target per unit
                time.
            bias_k: Non-negative harmonic steering spring constant.
            reference_indices: Optional disjoint reference atom indices for
                relative center-of-mass steering. Defaults to ``None``.
            masses: Per-atom masses, shape ``(n_atoms,)``. Defaults to unit
                masses.
            cell: Optional periodic simulation cell. Defaults to ``None``.
            force_terms: Base force term or sequence of force terms. Defaults to
                `LennardJonesPotential`.
            thermostat: `LangevinThermostat` instance. Defaults to
                `LangevinThermostat()`.
            constraints: Optional distance constraints. Defaults to ``None``.
            neighbor_manager: Optional `NeighborListManager` reused across
                segments. Defaults to ``None``.
            dt: Default integration timestep. Defaults to ``0.001``.
            sample_interval: Default sampling stride in steps. Defaults to
                ``10``.
            diagnostic_interval: Default diagnostic stride in steps. Defaults to
                ``sample_interval``.
            evaluation_interval: MLX graph materialization cadence. Defaults to
                ``25``.
            pressure_diagnostics: Must be ``False``. Steered NVT cannot measure pressure.
            wrap_positions: Wrap coordinates into the periodic cell when
                ``True``. Without ``reference_indices`` the target is an absolute
                position, so only sampled frames are wrapped and the live state
                stays continuous. Defaults to ``True``.
            compile_force_evaluator: Compile force evaluation when eligible.
                Defaults to ``False``.
            unit_system: Optional `MDUnitSystem`. Defaults to ``None``.
            symbols: Optional element symbols used for exports. Defaults to
                ``None``.
            retention: Explicit `RetentionPolicy` for in-memory frame and
                diagnostic storage. Defaults to ``RetentionPolicy.none()``.
            sinks: Optional initial streaming `RuntimeReporter` callbacks.
            initial_step: Initial integration step index. Defaults to ``0``.
            initial_time: Initial simulation time. Defaults to ``0.0``.
            rng_step_offset: Optional explicit Langevin PRNG step offset.
                Defaults to ``None``.

        Returns:
            A live steered-MD `Simulation` backed by `SteeredHotCarry`.
        """

        _validate_steered_pressure(pressure_diagnostics)
        require_model_units(_normalize_force_terms(force_terms), unit_system)
        carry = SteeredHotCarry.create(
            positions,
            velocities,
            ligand_indices=ligand_indices,
            direction=direction,
            target_start=target_start,
            target_velocity=target_velocity,
            bias_k=bias_k,
            reference_indices=reference_indices,
            masses=masses,
            cell=cell,
            force_terms=force_terms,
            thermostat=thermostat,
            constraints=constraints,
            neighbor_manager=neighbor_manager,
            unit_system=unit_system,
            compile_force_evaluator=compile_force_evaluator,
            initial_step=initial_step,
            initial_time=initial_time,
            rng_step_offset=rng_step_offset,
        )
        return cls(
            positions=positions,
            velocities=velocities,
            dt=dt,
            sample_interval=sample_interval,
            diagnostic_interval=diagnostic_interval,
            evaluation_interval=evaluation_interval,
            wrap_positions=wrap_positions,
            symbols=symbols,
            retention=retention,
            sinks=sinks,
            _carry=carry,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: SimulationCheckpoint,
        *,
        force_terms: ForceTerm | Sequence[ForceTerm],
        thermostat: Thermostat | None = None,
        barostat: Barostat | None = None,
        molecule_ids: object | None = None,
        barostat_state: dict[str, Any] | None = None,
        ligand_indices: Any | None = None,
        direction: Any | None = None,
        target_start: float | None = None,
        target_velocity: float | None = None,
        bias_k: float | None = None,
        reference_indices: Sequence[int] | None = None,
        constraints: DistanceConstraints | None = None,
        neighbor_manager: NeighborListManager | None = None,
        dt: float | None = None,
        sample_interval: int | None = None,
        diagnostic_interval: int | None = None,
        evaluation_interval: int | None = None,
        block_size: int | None = None,
        pressure_diagnostics: bool | None = None,
        center_of_mass_motion_interval: int | None = None,
        wrap_positions: bool | None = None,
        compile_force_evaluator: bool | None = None,
        unit_system: MDUnitSystem | None = None,
        virtual_sites: VirtualSiteManager | None = None,
        symbols: Sequence[str] | None = None,
        retention: RetentionPolicy | None = None,
        sinks: Sequence[RuntimeReporter] = (),
    ) -> Simulation:
        """Create a live ``Simulation`` resumed from an in-memory ``SimulationCheckpoint``.

        Persisted integration settings (``dt``, intervals, ``block_size``,
        ``wrap_positions``, ``pressure_diagnostics``, and
        ``center_of_mass_motion_interval``) are restored from
        ``checkpoint.metadata["session"]`` and validated against explicit
        overrides. ``force_terms`` is required and verified against the
        checkpoint's force-term identity.

        Args:
            checkpoint: Scientific checkpoint state to resume from.
            force_terms: Force term or sequence of force terms matching the
                checkpoint (required; no implicit default is substituted).
            thermostat: Optional thermostat override. Defaults to restoring from
                ``checkpoint.thermostat``.
            barostat: Optional barostat for NPT checkpoints. Defaults to
                restoring from ``checkpoint.barostat`` when present.
            molecule_ids: Optional per-atom molecule identifiers for NPT
                checkpoints. Defaults to ``checkpoint.molecule_ids``.
            barostat_state: Optional serialized barostat state override.
                Defaults to ``checkpoint.barostat``.
            ligand_indices: Optional steered ligand atom indices. Defaults to
                restoring from ``checkpoint.steering``.
            direction: Optional 3D steering axis vector. Defaults to restoring
                from ``checkpoint.steering``.
            target_start: Optional initial steering target. Defaults to
                restoring from ``checkpoint.steering``.
            target_velocity: Optional steering target velocity. Defaults to
                restoring from ``checkpoint.steering``.
            bias_k: Optional harmonic steering spring constant. Defaults to
                restoring from ``checkpoint.steering``.
            reference_indices: Optional reference atom indices for relative COM
                steering. Defaults to restoring from ``checkpoint.steering``.
            constraints: Optional distance constraints matching the checkpoint.
                Defaults to ``None``.
            neighbor_manager: Supply a manager with the same search policy if
                the saved session used one. Otherwise leave this unset.
            dt: Optional integration timestep override verified against saved
                session metadata. Defaults to restoring from checkpoint.
            sample_interval: Optional sampling stride verified against saved
                session metadata. Defaults to restoring from checkpoint.
            diagnostic_interval: Optional diagnostic stride verified against
                saved session metadata. Defaults to restoring from checkpoint.
            evaluation_interval: Optional MLX graph materialization cadence
                verified against saved session metadata. Defaults to restoring
                from checkpoint.
            block_size: Optional compiled Langevin block size verified against
                saved session metadata. Defaults to restoring from checkpoint.
            pressure_diagnostics: Optional virial and pressure diagnostics flag
                verified against saved session metadata. Defaults to restoring
                from checkpoint.
            center_of_mass_motion_interval: Optional COM drift removal cadence
                verified against saved session metadata. Defaults to restoring
                from checkpoint.
            wrap_positions: Optional coordinate wrapping flag verified against
                saved session metadata. Defaults to restoring from checkpoint.
            compile_force_evaluator: Optional force-compilation flag. Defaults to
                the checkpoint's recorded setting.
            unit_system: Optional `MDUnitSystem` verified against saved session
                metadata. Defaults to restoring from checkpoint.
            virtual_sites: Optional `VirtualSiteManager` verified against saved
                session metadata. Defaults to ``None``.
            symbols: Optional element symbols used for exports. Defaults to
                restoring from checkpoint session metadata when present.
            retention: Explicit `RetentionPolicy`. Defaults to
                ``RetentionPolicy.none()``.
            sinks: Optional initial streaming `RuntimeReporter` callbacks.

        Returns:
            A resumed `Simulation` whose next `run` continues from the exact
            scientific state with O(1) PRNG key restoration when present.

        Raises:
            ValueError: If ``force_terms`` is ``None`` or mismatches the
                checkpoint, if session settings or physics constraints disagree
                with the checkpoint, if a built-in model or ML/MM term is set up
                for other units, if NPT and steering are combined, or if a restart
                value is not finite.
        """

        expected = checkpoint.metadata.get("session_boundary_sha256")
        if expected is None:
            raise ValueError(
                "missing Simulation boundary checksum. Resume prepared checkpoints with run_mlx"
            )
        _require_finite_checkpoint(checkpoint)
        if expected != _session_boundary_identity(checkpoint):
            raise ValueError("Simulation checkpoint boundary checksum mismatch")
        raw_session = checkpoint.metadata.get("session")
        session_meta = dict(raw_session) if isinstance(raw_session, dict) else {}
        if "dt" not in session_meta and "dt" in checkpoint.metadata:
            session_meta["dt"] = checkpoint.metadata["dt"]

        resolved_dt = float(
            _resolve_session_setting("dt", dt, session_meta, 0.001, is_float=True)
        )
        resolved_sample_interval = int(
            _resolve_session_setting("sample_interval", sample_interval, session_meta, 10)
        )
        resolved_diag_interval = int(
            _resolve_session_setting(
                "diagnostic_interval",
                diagnostic_interval,
                session_meta,
                resolved_sample_interval,
            )
        )
        resolved_eval_interval = int(
            _resolve_session_setting(
                "evaluation_interval",
                evaluation_interval,
                session_meta,
                25,
            )
        )
        resolved_block_size = int(
            _resolve_session_setting("block_size", block_size, session_meta, 1)
        )
        resolved_pressure_diag = bool(
            _resolve_session_setting(
                "pressure_diagnostics",
                pressure_diagnostics,
                session_meta,
                False,
            )
        )
        com_default = (
            checkpoint.barostat.get("center_of_mass_motion_interval")
            if checkpoint.barostat
            else None
        )
        resolved_com_interval = _resolve_session_setting(
            "center_of_mass_motion_interval",
            center_of_mass_motion_interval,
            session_meta,
            com_default,
        )
        resolved_wrap = bool(
            _resolve_session_setting("wrap_positions", wrap_positions, session_meta, True)
        )
        resolved_compile = bool(
            session_meta.get("compile_force_evaluator", False)
            if compile_force_evaluator is None
            else compile_force_evaluator
        )
        resolved_symbols = (
            symbols if symbols is not None else session_meta.get("symbols")
        )

        validated_terms = _validate_checkpoint_force_terms(checkpoint, force_terms)
        _validate_checkpoint_constraints_and_virtual_sites(
            session_meta,
            constraints=constraints,
            virtual_sites=virtual_sites,
        )
        resolved_unit_system = _restore_and_validate_unit_system(session_meta, unit_system)
        require_model_units(validated_terms, resolved_unit_system)

        has_explicit_steering = any(
            item is not None
            for item in (
                ligand_indices,
                direction,
                target_start,
                target_velocity,
                bias_k,
                reference_indices,
            )
        )
        saved_ensemble = session_meta.get("ensemble")
        is_steered = (
            bool(checkpoint.steering)
            or has_explicit_steering
            or saved_ensemble == "steered_nvt"
        )
        is_npt = (
            barostat is not None
            or bool(checkpoint.barostat)
            or barostat_state is not None
            or saved_ensemble == "npt"
        )
        if is_steered and is_npt:
            msg = "cannot combine NPT barostat and steered MD in the same checkpoint resume"
            raise ValueError(msg)

        if is_steered:
            # Reject before restoring the caller's neighbor manager.
            _validate_steered_pressure(resolved_pressure_diag)
            carry: Any = SteeredHotCarry.from_checkpoint(
                checkpoint,
                force_terms=validated_terms,
                thermostat=thermostat,
                ligand_indices=ligand_indices,
                direction=direction,
                target_start=target_start,
                target_velocity=target_velocity,
                bias_k=bias_k,
                reference_indices=reference_indices,
                constraints=constraints,
                neighbor_manager=neighbor_manager,
                unit_system=resolved_unit_system,
                virtual_sites=virtual_sites,
                compile_force_evaluator=resolved_compile,
            )
        elif is_npt:
            carry = NPTHotCarry.from_checkpoint(
                checkpoint,
                force_terms=validated_terms,
                thermostat=thermostat,
                barostat=barostat,
                molecule_ids=molecule_ids,
                barostat_state=barostat_state,
                constraints=constraints,
                neighbor_manager=neighbor_manager,
                unit_system=resolved_unit_system,
                virtual_sites=virtual_sites,
                compile_force_evaluator=resolved_compile,
                center_of_mass_motion_interval=resolved_com_interval,
            )
        else:
            carry = NVTHotCarry.from_checkpoint(
                checkpoint,
                force_terms=validated_terms,
                thermostat=thermostat,
                constraints=constraints,
                neighbor_manager=neighbor_manager,
                unit_system=resolved_unit_system,
                virtual_sites=virtual_sites,
                compile_force_evaluator=resolved_compile,
            )
        if _stored_restraint_force_is_unverifiable(
            carry.force_terms, checkpoint.positions, carry.cell
        ):
            carry.invalidate_forces()

        return cls(
            positions=checkpoint.positions,
            velocities=checkpoint.velocities,
            dt=resolved_dt,
            sample_interval=resolved_sample_interval,
            diagnostic_interval=resolved_diag_interval,
            evaluation_interval=resolved_eval_interval,
            block_size=resolved_block_size,
            pressure_diagnostics=resolved_pressure_diag,
            center_of_mass_motion_interval=resolved_com_interval,
            wrap_positions=resolved_wrap,
            symbols=resolved_symbols,
            retention=retention,
            sinks=sinks,
            _carry=carry,
        )

    @property
    def ensemble(self) -> str:
        """Active ensemble label."""

        return str(self._carry.ensemble)

    @property
    def advance_incomplete(self) -> bool:
        """Whether a segment is in progress or failed before its state was committed.

        A memory stop at a completed step leaves this false. After an interrupted
        advance, restore a checkpoint taken before the failure.
        """
        return self._advance_incomplete

    @property
    def step(self) -> int:
        """Current integration step."""

        return int(self._carry.state.step)

    @property
    def time(self) -> float:
        """Current simulation time."""

        return float(self._carry.state.time)

    @property
    def state(self) -> SimulationState:
        """Current live ``SimulationState``."""

        self._require_committed_state()
        return self._carry.state

    @property
    def cell(self) -> Cell | None:
        """Current periodic cell, or ``None`` for non-periodic runs."""

        self._require_committed_state()
        return self._carry.cell

    @property
    def frames(self) -> BoundedFrameStore:
        """Bounded host-memory frame store."""

        self._require_committed_state()
        return self._frames

    @property
    def diagnostics(self) -> BoundedDiagnosticSummary:
        """Bounded running scalar diagnostic summary."""

        self._require_committed_state()
        return self._diagnostics

    @property
    def dt(self) -> float:
        """Default integration timestep."""

        return self._dt

    def memory_usage(self) -> dict[str, int]:
        """Sample MLX active and cached bytes plus this session's allocated frame arrays.

        MLX counters are process-wide. The sampled peak covers observed boundaries,
        not transient kernel workspaces, Python object overhead or operating system swap.
        """
        return self._memory.sample(self._frames.allocated_bytes)

    def attach_sink(self, sink: RuntimeReporter) -> None:
        """Attach a streaming reporter callback invoked on subsequent segments.

        Args:
            sink: Callable accepting a `ReporterEvent`.
        """

        if sink not in self._sinks:
            self._sinks.append(sink)

    def detach_sink(self, sink: RuntimeReporter) -> None:
        """Remove a previously attached streaming reporter callback.

        Args:
            sink: Reporter previously registered via `attach_sink`.
        """

        self._sinks = [item for item in self._sinks if item is not sink]

    def set_temperature(self, temperature: float) -> None:
        """Update target temperature and invalidate captured noise coefficients.

        Args:
            temperature: New thermostat target temperature.
        """

        self._require_committed_state()
        self._carry.set_temperature(temperature)

    def set_cell(self, cell: Cell | None) -> None:
        """Update the periodic cell and invalidate cached forces and bindings.

        Args:
            cell: New periodic `Cell`, or ``None``.
        """

        self._require_committed_state()
        if self._pressure_diagnostics and cell is not None and self.cell is None:
            _resolve_pressure_diagnostics(
                True, cell=cell, constraints=self._carry.constraints,
                virtual_sites=self._carry.virtual_sites,
            )
        replacement = None
        if (
            self._retention.mode != "none"
            and not isinstance(self._carry, NPTHotCarry)
            and (self.cell is None) != (cell is None)
        ):
            if self._frames.retained_count:
                raise ValueError("clear retained frames before changing periodicity")
            replacement = BoundedFrameStore(
                n_atoms=self._carry.n_atoms, policy=self._retention, fixed_cell=cell
            )
        # The frame store materializes fixed cells on the first differing sample.
        self._carry.set_cell(cell, pressure_diagnostics=self._pressure_diagnostics)
        if replacement is not None:
            self._frames = replacement
        self._diagnostics.invalidate_latest()

    def set_force_terms(self, force_terms: ForceTerm | Sequence[ForceTerm]) -> None:
        """Replace force terms (for example restraint changes) and invalidate cached forces.

        Args:
            force_terms: New force term or sequence of force terms.

        Raises:
            ValueError: If a built-in model or ML/MM term is set up for other units
                than ``unit_system``, or a term does not support this session.
        """

        self._require_committed_state()
        require_model_units(_normalize_force_terms(force_terms), self._carry.unit_system)
        self._carry.set_force_terms(force_terms, pressure_diagnostics=self._pressure_diagnostics)
        self._diagnostics.invalidate_latest()

    def minimize(
        self,
        *,
        max_steps: int = 200,
        step_size: float = 1e-4,
        force_tolerance: float = 1e-3,
    ) -> MinimizationResult:
        """Minimize current coordinates in place without writing any files.

        Args:
            max_steps: Maximum minimization iterations. Defaults to ``200``.
            step_size: Initial minimization step size. Defaults to ``1e-4``.
            force_tolerance: Force convergence tolerance. Defaults to ``1e-3``.

        Returns:
            The `MinimizationResult` for the executed relaxation.
        """

        self._require_committed_state()
        result = minimize_energy(
            self._carry.state.positions,
            self._carry.force_terms,
            cell=self._carry.cell,
            max_steps=max_steps,
            step_size=step_size,
            force_tolerance=force_tolerance,
            neighbor_manager=self._carry.neighbor_manager,
            virtual_sites=self._carry.virtual_sites,
        )
        new_pos = result.positions
        keeps_images = isinstance(self._carry, NPTHotCarry) or (
            isinstance(self._carry, SteeredHotCarry) and self._carry.reference_indices is None
        )
        if keeps_images and self._carry.cell is not None:
            # The minimizer wraps atoms. Volume moves and absolute steering need their images.
            start = self._carry.state.positions
            new_pos = start + self._carry.cell.minimum_image(new_pos - start)
        new_vel = self._carry.state.velocities
        if self._carry.constraints is not None:
            new_pos, error = self._carry.constraints.apply_positions(
                new_pos,
                self._carry.state.masses,
                self._carry.cell,
            )
            _require_valid_distances(
                self._carry.constraints, new_pos, self._carry.cell,
                label="minimized state", error=error,
            )
            new_vel = self._carry.constraints.apply_velocities(
                new_pos,
                new_vel,
                self._carry.state.masses,
                self._carry.cell,
            )
        mx.eval(new_pos, new_vel)
        self._carry.update_state(positions=new_pos, velocities=new_vel, reset_neighbors=True)
        self._diagnostics.invalidate_latest()
        return result

    def _require_committed_state(self) -> None:
        if self._advance_incomplete:
            raise RuntimeError(
                "simulation advance is incomplete. After a failed advance, restore a "
                "checkpoint taken before the failure"
            )

    @_admission.workspace_scope()
    def run(
        self,
        steps: int,
        *,
        sample_interval: int | None = None,
        diagnostic_interval: int | None = None,
        record_final_frame: bool = False,
        max_working_set_bytes: int | None = None,
        reporters: Sequence[RuntimeReporter] = (),
    ) -> SegmentSummary:
        """Advance the live simulation by ``steps`` strictly in memory.

        Pausing between segments does not insert off-stride frames unless
        ``record_final_frame=True`` is explicitly requested.
        Process admission covers observed MLX storage, planned frame buffers
        and the known pair workspace of Lennard-Jones and nonbonded forces that
        run without a neighbor list. For Interaction32 it also forecasts
        overlapping current and replacement schedules. Growth is checked at evaluation
        boundaries. Long runs also recheck host pressure at the first such
        boundary after a second, before advancing another block. Force terms
        and neighbor rebuilds can require more memory.

        Args:
            steps: Number of integration steps to advance.
            sample_interval: Optional per-segment sampling stride override.
                Defaults to the session's ``sample_interval``.
            diagnostic_interval: Optional per-segment diagnostic stride override.
                Defaults to the session's ``diagnostic_interval``.
            record_final_frame: Emit an off-stride final frame at segment end
                when ``True``. Defaults to ``False`` so misaligned segments
                preserve exact sample parity with an unbroken run.
            max_working_set_bytes: Optional boundary limit for MLX active and cached
                memory, projected frame buffers, Interaction32 schedules, dense
                Metal neighbor builds and declared sample analysis scratch.
                Checks run before stepping and at most every ``evaluation_interval``
                steps. If usage grows past the limit, the last completed step
                stays available. Transient allocations between observations
                can exceed this limit.
            reporters: Optional one-segment `RuntimeReporter` callbacks.

        Returns:
            A bounded `SegmentSummary` describing the completed segment.

        Raises:
            FloatingPointError: If the state that the next segment needs is not
                finite. The advance is not committed. Restore a checkpoint taken
                before it.
            MemoryError: If the planned segment does not fit. A refusal before the
                first step leaves the session ready for another call.
        """

        self._require_committed_state()
        if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 0:
            raise ValueError("steps must be a non-negative integer")
        stride = self._sample_interval if sample_interval is None else int(sample_interval)
        diag_stride = (
            self._diagnostic_interval if diagnostic_interval is None else int(diagnostic_interval)
        )
        if stride <= 0:
            msg = "sample_interval must be positive"
            raise ValueError(msg)
        if diag_stride <= 0:
            msg = "diagnostic_interval must be positive"
            raise ValueError(msg)
        if self._pressure_diagnostics:
            _validate_pressure_terms(self._carry.force_terms, self._carry.virtual_sites)

        start_step = self.step
        include_initial = not self._carry.initialized
        planned_frames = planned_sample_count(
            start_step,
            steps,
            stride,
            include_initial=include_initial,
            include_final=record_final_frame,
        )
        limit = (
            None
            if max_working_set_bytes is None
            else _validate_positive_int(max_working_set_bytes, "max_working_set_bytes")
        )
        projected = self._frames.projected_bytes(planned_frames)
        if self._frames.capacity:
            _frame_stores.add(self._frames)
        other_frames = sum(s.allocated_bytes for s in _frame_stores if s is not self._frames)
        sites = self._carry.virtual_sites
        effective_atoms = self._carry.n_atoms + (0 if sites is None else sites.n_virtual_sites)
        force_bytes = _lj_workspace_bytes(
            effective_atoms,
            self._carry.force_terms,
            neighbor_manager=self._carry.neighbor_manager,
            cell=self._carry.cell,
        )

        active_reporters = (self._frames, self._diagnostics, *self._sinks, *reporters)
        workspaces = _preflight_sample_reporters(
            active_reporters,
            n_atoms=self._carry.n_atoms,
            cell=self._carry.cell,
            start_step=start_step,
            steps=int(steps),
            sample_interval=stride,
            include_initial=include_initial,
        )
        reporter_bytes = max(workspaces.values(), default=0)
        recheck_at = 0.0

        def check_boundary(grant: int | None = None, *, final: bool = False) -> tuple[int, int]:
            nonlocal recheck_at
            # A caller ceiling is fixed. A process grant can grow at a committed
            # boundary, for example after the first neighbor list is built.
            usage = self.memory_usage()
            manager = self._carry.neighbor_manager
            schedule_bytes = 0
            if not final and manager is not None:
                schedule_bytes = manager._schedule_growth_bytes(
                    effective_atoms, advancing=steps > 0,
                )
            if limit is not None:
                self._memory.check(
                    usage,
                    step=self.step,
                    projected_bytes=projected + (0 if final else reporter_bytes + schedule_bytes),
                    limit=limit,
                )
            growth = 0 if final else max(0, projected - usage["frame_bytes"])
            if not final:
                growth += force_bytes + reporter_bytes + schedule_bytes
            planned = usage["total_bytes"] + growth + other_frames
            now = monotonic()
            growing = grant is None or planned > grant
            if growing or (not final and now >= recheck_at):
                grant = admit(
                    planned,
                    additional_bytes=growth if growing else 0,
                    refresh=grant is None or not growing,
                    mlx_sample=(usage["mlx_active_bytes"], usage["mlx_cache_bytes"]),
                )
                recheck_at = now + 1.0
            available = grant - other_frames
            if limit is not None:
                available = min(available, limit)
            scratch = force_bytes + reporter_bytes + schedule_bytes
            return grant, max(0, available - usage["mlx_active_bytes"] - projected - scratch)

        grant, cache_limit = check_boundary()
        _admission.cover_workspace(force_bytes)
        if self._carry.neighbor_manager is not None:
            self._carry.neighbor_manager._cover_dense_pairs(effective_atoms, advancing=steps > 0)
        for workspace, size in workspaces.items():
            workspace.cover(size)
        self._frames.preflight_segment(planned_frames)
        remaining = int(steps)
        while True:
            count = min(remaining, self._evaluation_interval)
            with _bounded_metal_md_cache(max_cache_bytes=cache_limit):
                # A failing reporter can leave random streams and observations ahead of
                # the physical state. Never resume or publish that partial boundary.
                self._advance_incomplete = True
                self._carry.advance(
                    count,
                    dt=self._dt,
                    sample_interval=stride,
                    diagnostic_interval=diag_stride,
                    evaluation_interval=self._evaluation_interval,
                    block_size=self._block_size,
                    pressure_diagnostics=self._pressure_diagnostics,
                    center_of_mass_motion_interval=self._center_of_mass_motion_interval,
                    wrap_positions=self._wrap_positions,
                    reporters=active_reporters,
                    record_final_frame=record_final_frame and count == remaining,
                    retain_sampled_frames=False,
                    retain_diagnostics=False,
                )
                self._advance_incomplete = False
            remaining -= count
            grant, cache_limit = check_boundary(grant, final=not remaining)
            if not remaining:
                break
        return SegmentSummary(
            ensemble=self.ensemble,
            start_step=start_step,
            end_step=self.step,
            steps=int(steps),
            time=self.time,
            retained_frames=self._frames.retained_count,
            total_seen_frames=self._frames.total_seen,
            dropped_frames=self._frames.dropped_frames,
            retained_bytes=self._frames.allocated_bytes,
            diagnostics=self._diagnostics.summary(),
        )

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable bounded summary of current session state.

        Returns:
            Dict containing step, time, ensemble, atom count, frame retention
            metadata, running diagnostic summary statistics, and optional NPT
            barostat or steered-MD progress metadata.
        """

        self._require_committed_state()
        payload: dict[str, Any] = {
            "ensemble": self.ensemble,
            "n_atoms": self._carry.n_atoms,
            "step": self.step,
            "time": self.time,
            "dt": self._dt,
            "has_cell": self.cell is not None,
            "frames": self._frames.metadata(),
            "diagnostics": self._diagnostics.summary(),
        }
        if isinstance(self._carry, NPTHotCarry):
            payload["barostat_attempts"] = int(self._carry.barostat_attempts)
            payload["barostat_accepted"] = int(self._carry.barostat_accepted)
            payload["barostat_metadata"] = self._carry.barostat_metadata()
        elif isinstance(self._carry, SteeredHotCarry):
            payload["steering"] = self._carry.steering_summary()
        return payload

    def inspect(self) -> SimulationSnapshot:
        """Return an in-memory snapshot for interactive inspection before deciding next steps.

        Returns:
            A `SimulationSnapshot` exposing live state, cell, retained frames,
            and bounded diagnostic statistics without writing to disk.
        """

        return SimulationSnapshot(
            ensemble=self.ensemble,
            step=self.step,
            time=self.time,
            state=self.state,
            cell=self.cell,
            frames=self._frames,
            diagnostics=self._diagnostics,
            summary=self.summary(),
        )

    def checkpoint(self, *, metadata: dict[str, Any] | None = None) -> SimulationCheckpoint:
        """Capture an in-memory cold ``SimulationCheckpoint`` for exact continuation.

        Args:
            metadata: Optional JSON-serializable metadata attached to the checkpoint.

        Returns:
            A `SimulationCheckpoint` containing scientific state, integration
            settings, force/constraint identities, and the live two-word MLX
            PRNG key when using a Langevin thermostat.

        Raises:
            ValueError: If a restart value is not finite.
        """

        self._require_committed_state()
        merged = dict(metadata or {})
        session_meta = dict(merged.get("session") or {})
        session_meta.update(
            {
                "dt": float(self._dt),
                "sample_interval": int(self._sample_interval),
                "diagnostic_interval": int(self._diagnostic_interval),
                "evaluation_interval": int(self._evaluation_interval),
                "block_size": int(self._block_size),
                "pressure_diagnostics": bool(self._pressure_diagnostics),
                "center_of_mass_motion_interval": self._center_of_mass_motion_interval,
                "wrap_positions": bool(self._wrap_positions),
                "symbols": None if self._symbols is None else list(self._symbols),
            }
        )
        merged["session"] = session_meta
        checkpoint = self._carry.to_checkpoint(
            diagnostic_cursor=self._diagnostics.last_step,
            metadata=merged,
        )
        _require_finite_checkpoint(checkpoint)
        checkpoint.metadata["session_boundary_sha256"] = _session_boundary_identity(checkpoint)
        return checkpoint

    def estimate_export_bytes(self, fmt: str) -> ExportEstimate:
        """Estimate byte size for an explicit export before touching disk.

        Args:
            fmt: Target format (``"dcd"``, ``"npz"``, ``"checkpoint"``, or
                ``"json"``).

        Returns:
            An `ExportEstimate` with payload size and budget-checking support.
        """

        import json

        self._require_committed_state()
        normalized = fmt.strip().lower().lstrip(".")
        if normalized == "json":
            text = self.summary()
            size = len((json.dumps(text, indent=2, sort_keys=True) + "\n").encode("utf-8"))
            return ExportEstimate(
                format="json",
                estimated_bytes=size,
                frame_count=0,
                atom_count=self._carry.n_atoms,
                includes_velocities=False,
                includes_cells=self.cell is not None,
                note="exact UTF-8 JSON summary bytes",
            )
        meta_bytes = 0
        checkpoint_bytes = None
        if normalized == "npz":
            meta_bytes = len(
                json.dumps(
                    {
                        "retention": self._frames.metadata(),
                        "diagnostics_summary": self._diagnostics.summary(),
                    },
                    sort_keys=True,
                ).encode("utf-8")
            )
        elif normalized in {"checkpoint", "ckpt"}:
            checkpoint_bytes = _live_checkpoint_bytes(self._carry, self._symbols)
        return estimate_export_bytes(
            "checkpoint" if normalized == "ckpt" else normalized,
            checkpoint_payload_bytes=checkpoint_bytes,
            n_atoms=self._carry.n_atoms,
            n_frames=self._frames.retained_count,
            has_cell=self.cell is not None,
            include_velocities=self._retention.retain_velocities,
            n_diagnostics=self._diagnostics.retained_records,
            has_neighbor_ref=(
                self._carry.neighbor_manager is not None
                and self._carry.neighbor_manager.reference_positions is not None
            ),
            variable_cell=normalized == "npz" and plan_cell_export(self._frames, self.cell)[1],
            metadata_bytes=meta_bytes,
        )

    def export(
        self,
        target: str | Path | BinaryIO | TextIO,
        *,
        fmt: str | None = None,
        max_bytes: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Explicitly export retained frames, checkpoint state, or summary to a target.

        Args:
            target: Destination file path or writable in-memory stream.
            fmt: Export format (``"dcd"``, ``"npz"``, ``"checkpoint"``, or
                ``"json"``). Inferred from ``target`` suffix for file paths;
                required for streams.
            max_bytes: Optional hard byte budget verified before writing.
            metadata: Optional extra metadata included in NPZ or checkpoint
                exports.

        Returns:
            Dict describing the written artifact and frame/byte provenance.

        Raises:
            ValueError: If format cannot be inferred or is unsupported, or if
                exporting trajectory frames when none are retained.
            MemoryError: If estimated export bytes exceed ``max_bytes``.
        """

        self._require_committed_state()
        if fmt is not None:
            resolved = fmt.strip().lower().lstrip(".")
        elif not hasattr(target, "write"):
            suffix = Path(target).suffix.lower().lstrip(".")
            resolved = suffix
        else:
            msg = "fmt is required when exporting to an in-memory stream"
            raise ValueError(msg)

        if resolved == "dcd":
            return export_dcd(
                target,  # type: ignore[arg-type]
                self._frames,
                dt=self._dt,
                default_cell=self.cell,
                max_bytes=max_bytes,
            )
        if resolved == "npz":
            return export_npz(
                target,  # type: ignore[arg-type]
                self._frames,
                self._diagnostics,
                symbols=self._symbols,
                cell=self.cell,
                metadata=metadata,
                max_bytes=max_bytes,
            )
        if resolved in {"checkpoint", "ckpt"}:
            return export_checkpoint(
                target,  # type: ignore[arg-type]
                self.checkpoint(metadata=metadata),
                max_bytes=max_bytes,
            )
        if resolved == "json":
            return export_summary_json(
                target,  # type: ignore[arg-type]
                self.summary(),
                max_bytes=max_bytes,
            )
        msg = (
            f"unsupported export format {resolved!r}; "
            "expected 'dcd', 'npz', 'checkpoint', or 'json'"
        )
        raise ValueError(msg)


__all__ = [
    "ExportEstimate",
    "RetentionPolicy",
    "SegmentSummary",
    "Simulation",
    "SimulationSnapshot",
]
