"""Lightweight interactive simulation session with zero default disk writes.

`Simulation` wraps an algorithm-specific hot carry (starting with NVT, with NPT
and steered MD added via the same carry protocol), bounded in-memory frame and
diagnostic retention, and explicit opt-in export helpers. It intentionally has
no dependency on `mlx_atomistic.prep` or optional visualization libraries.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, TextIO

import mlx.core as mx
import numpy as np

from mlx_atomistic._session.carry import NVTHotCarry
from mlx_atomistic._session.retention import (
    BoundedDiagnosticSummary,
    BoundedFrameStore,
    ExportEstimate,
    RetentionPolicy,
    estimate_export_bytes,
    planned_sample_count,
)
from mlx_atomistic._session.sinks import (
    export_checkpoint,
    export_dcd,
    export_npz,
    export_summary_json,
)
from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.core import Cell
from mlx_atomistic.force_evaluation import ForceTerm
from mlx_atomistic.io import SimulationCheckpoint
from mlx_atomistic.md import (
    RuntimeReporter,
    SimulationState,
    Thermostat,
)
from mlx_atomistic.minimize import MinimizationResult, minimize_energy
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.units import MDUnitSystem
from mlx_atomistic.virtual_sites import VirtualSiteManager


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
        constraints: Optional distance constraints. Defaults to ``None``.
        neighbor_manager: Optional `NeighborListManager` reused across segments.
            Defaults to ``None``.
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
        unit_system: Optional `MDUnitSystem`. Defaults to ``None``.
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

        self._carry = carry
        self._dt = float(dt)
        self._sample_interval = int(sample_interval)
        self._diagnostic_interval = int(resolved_diag)
        self._evaluation_interval = int(evaluation_interval)
        self._block_size = int(block_size)
        self._pressure_diagnostics = bool(pressure_diagnostics)
        self._center_of_mass_motion_interval = center_of_mass_motion_interval
        self._wrap_positions = bool(wrap_positions)
        self._symbols: tuple[str, ...] | None = (
            None if symbols is None else tuple(str(item) for item in symbols)
        )
        self._retention = RetentionPolicy.none() if retention is None else retention
        self._frames = BoundedFrameStore(
            n_atoms=self._carry.n_atoms,
            policy=self._retention,
            store_cells=self._carry.cell is not None,
        )
        self._diagnostics = BoundedDiagnosticSummary(
            max_records=self._retention.max_diagnostic_records,
        )
        self._sinks: list[RuntimeReporter] = list(sinks)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: SimulationCheckpoint,
        *,
        force_terms: ForceTerm | Sequence[ForceTerm] | None = None,
        thermostat: Thermostat | None = None,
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
    ) -> Simulation:
        """Create a live ``Simulation`` resumed from an in-memory ``SimulationCheckpoint``.

        Args:
            checkpoint: Scientific checkpoint state to resume from.
            force_terms: Force term or sequence of force terms matching the
                checkpoint. Defaults to `LennardJonesPotential`.
            thermostat: Optional thermostat override. Defaults to restoring from
                ``checkpoint.thermostat``.
            constraints: Optional distance constraints. Defaults to ``None``.
            neighbor_manager: Optional `NeighborListManager` to restore neighbor
                reference state into. Defaults to ``None``.
            dt: Integration timestep. Defaults to ``0.001``.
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
            unit_system: Optional `MDUnitSystem`. Defaults to ``None``.
            virtual_sites: Optional `VirtualSiteManager`. Defaults to ``None``.
            symbols: Optional element symbols used for exports. Defaults to ``None``.
            retention: Explicit `RetentionPolicy`. Defaults to
                ``RetentionPolicy.none()``.
            sinks: Optional initial streaming `RuntimeReporter` callbacks.

        Returns:
            A resumed `Simulation` whose next `run` continues strictly from
            ``checkpoint.step + 1`` with O(1) PRNG key restoration when present.
        """

        carry = NVTHotCarry.from_checkpoint(
            checkpoint,
            force_terms=force_terms,
            thermostat=thermostat,
            constraints=constraints,
            neighbor_manager=neighbor_manager,
            unit_system=unit_system,
            virtual_sites=virtual_sites,
            compile_force_evaluator=compile_force_evaluator,
        )
        return cls(
            positions=checkpoint.positions,
            velocities=checkpoint.velocities,
            dt=dt,
            sample_interval=sample_interval,
            diagnostic_interval=diagnostic_interval,
            evaluation_interval=evaluation_interval,
            block_size=block_size,
            pressure_diagnostics=pressure_diagnostics,
            center_of_mass_motion_interval=center_of_mass_motion_interval,
            wrap_positions=wrap_positions,
            symbols=symbols,
            retention=retention,
            sinks=sinks,
            _carry=carry,
        )

    @property
    def ensemble(self) -> str:
        """Active ensemble label."""

        return str(self._carry.ensemble)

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

        return self._carry.state

    @property
    def cell(self) -> Cell | None:
        """Current periodic cell, or ``None`` for non-periodic runs."""

        return self._carry.cell

    @property
    def frames(self) -> BoundedFrameStore:
        """Bounded host-memory frame store."""

        return self._frames

    @property
    def diagnostics(self) -> BoundedDiagnosticSummary:
        """Bounded running scalar diagnostic summary."""

        return self._diagnostics

    @property
    def dt(self) -> float:
        """Default integration timestep."""

        return self._dt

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

        self._carry.set_temperature(temperature)

    def set_cell(self, cell: Cell | None) -> None:
        """Update the periodic cell and invalidate cached forces and bindings.

        Args:
            cell: New periodic `Cell`, or ``None``.
        """

        self._carry.set_cell(cell)

    def set_force_terms(self, force_terms: ForceTerm | Sequence[ForceTerm]) -> None:
        """Replace force terms (for example restraint changes) and invalidate cached forces.

        Args:
            force_terms: New force term or sequence of force terms.
        """

        self._carry.set_force_terms(force_terms)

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

        result = minimize_energy(
            self._carry.state.positions,
            self._carry.force_terms,
            cell=self._carry.cell,
            max_steps=max_steps,
            step_size=step_size,
            force_tolerance=force_tolerance,
            neighbor_manager=self._carry.neighbor_manager,
        )
        new_pos = result.positions
        new_vel = self._carry.state.velocities
        if self._carry.constraints is not None:
            new_pos, _ = self._carry.constraints.apply_positions(
                new_pos,
                self._carry.state.masses,
                self._carry.cell,
            )
            new_vel = self._carry.constraints.apply_velocities(
                new_pos,
                new_vel,
                self._carry.state.masses,
                self._carry.cell,
            )
        mx.eval(new_pos, new_vel)
        self._carry.update_state(positions=new_pos, velocities=new_vel, reset_neighbors=True)
        return result

    def run(
        self,
        steps: int,
        *,
        sample_interval: int | None = None,
        diagnostic_interval: int | None = None,
        record_final_frame: bool = False,
        reporters: Sequence[RuntimeReporter] = (),
    ) -> SegmentSummary:
        """Advance the live simulation by ``steps`` strictly in memory.

        Pausing between segments does not insert off-stride frames unless
        ``record_final_frame=True`` is explicitly requested.

        Args:
            steps: Number of integration steps to advance.
            sample_interval: Optional per-segment sampling stride override.
                Defaults to the session's ``sample_interval``.
            diagnostic_interval: Optional per-segment diagnostic stride override.
                Defaults to the session's ``diagnostic_interval``.
            record_final_frame: Emit an off-stride final frame at segment end
                when ``True``. Defaults to ``False`` so misaligned segments
                preserve exact sample parity with an unbroken run.
            reporters: Optional one-segment `RuntimeReporter` callbacks.

        Returns:
            A bounded `SegmentSummary` describing the completed segment.
        """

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

        start_step = self.step
        include_initial = not self._carry.initialized
        planned_frames = planned_sample_count(
            start_step,
            steps,
            stride,
            include_initial=include_initial,
            include_final=record_final_frame,
        )
        self._frames.preflight_segment(planned_frames)

        active_reporters: tuple[RuntimeReporter, ...] = (
            self._frames,
            self._diagnostics,
            *self._sinks,
            *reporters,
        )
        self._carry.advance(
            steps,
            dt=self._dt,
            sample_interval=stride,
            diagnostic_interval=diag_stride,
            evaluation_interval=self._evaluation_interval,
            block_size=self._block_size,
            pressure_diagnostics=self._pressure_diagnostics,
            center_of_mass_motion_interval=self._center_of_mass_motion_interval,
            wrap_positions=self._wrap_positions,
            reporters=active_reporters,
            record_final_frame=record_final_frame,
            retain_sampled_frames=False,
            retain_diagnostics=False,
        )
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
            metadata, and running diagnostic summary statistics.
        """

        return {
            "ensemble": self.ensemble,
            "n_atoms": self._carry.n_atoms,
            "step": self.step,
            "time": self.time,
            "dt": self._dt,
            "has_cell": self.cell is not None,
            "frames": self._frames.metadata(),
            "diagnostics": self._diagnostics.summary(),
        }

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
            A `SimulationCheckpoint` containing scientific state and the live
            two-word MLX PRNG key when using a Langevin thermostat.
        """

        return self._carry.to_checkpoint(
            diagnostic_cursor=self._diagnostics.last_step,
            metadata=metadata,
        )

    def estimate_export_bytes(self, fmt: str) -> ExportEstimate:
        """Estimate byte size for an explicit export before touching disk.

        Args:
            fmt: Target format (``"dcd"``, ``"npz"``, ``"checkpoint"``, or
                ``"json"``).

        Returns:
            An `ExportEstimate` with payload size and budget-checking support.
        """

        normalized = fmt.strip().lower().lstrip(".")
        if normalized == "json":
            text = self.summary()
            import json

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
        return estimate_export_bytes(
            normalized,
            n_atoms=self._carry.n_atoms,
            n_frames=self._frames.retained_count,
            has_cell=self.cell is not None,
            include_velocities=self._retention.retain_velocities,
            n_diagnostics=self._diagnostics.retained_records,
            has_neighbor_ref=(
                self._carry.neighbor_manager is not None
                and self._carry.neighbor_manager.reference_positions is not None
            ),
            variable_cell=self._frames.store_cells and self._frames.retained_count > 0,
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
