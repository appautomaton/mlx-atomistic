"""Structure and trajectory I/O helpers."""

from __future__ import annotations

import csv
import json
import math
import os
import struct
import tempfile
from collections.abc import Generator, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, BinaryIO, TextIO

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._array_io import (
    _DCD_HEADER_BYTES,
    _DCD_INT_MAX,
    _DCD_MAGIC,
    _DCD_TITLE_LINE_BYTES,
    _DCD_UNIT_CELL_BYTES,
    _dcd_frame_count,
    _DCDHeader,
    _read_dcd_frame,
    _read_dcd_header,
)
from mlx_atomistic._artifact_identity import _fsync_descriptor
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.force_evaluation import ForceTerm
from mlx_atomistic.md import ReporterEvent, SimulationState


@dataclass(frozen=True)
class TrajectoryRecord:
    """Native loaded trajectory record."""

    sampled_positions: np.ndarray
    sampled_velocities: np.ndarray
    sampled_steps: np.ndarray
    sampled_time: np.ndarray
    diagnostic_steps: np.ndarray
    diagnostic_time: np.ndarray
    potential_energy: np.ndarray
    kinetic_energy: np.ndarray
    total_energy: np.ndarray
    potential_energy_by_term: dict[str, np.ndarray]
    temperature: np.ndarray
    pair_count: np.ndarray
    rebuild_count: np.ndarray
    constraint_max_error: np.ndarray
    symbols: tuple[str, ...]
    cell: np.ndarray | None
    metadata: dict[str, Any]
    virial_tensor: np.ndarray | None = None
    pressure_tensor: np.ndarray | None = None
    pressure: np.ndarray | None = None
    cell_history: np.ndarray | None = None
    virial_measured: bool = True
    pressure_measured: bool = True


def _broadcast_np_zeros(count: int, *tail_shape: int) -> np.ndarray:
    """Return an O(1)-memory read-only zero broadcast view."""

    base = np.zeros((), dtype=np.float32)
    base.setflags(write=False)
    return np.broadcast_to(base, (int(count), *tail_shape))


@dataclass
class RuntimeTraceReporter:
    """Collect scalar runtime reporter events for parity and diagnostics traces."""

    _needs_energy_by_term = False

    include_samples: bool = True
    include_diagnostics: bool = True
    events: list[dict[str, Any]] = field(default_factory=list)

    def __call__(self, event: ReporterEvent) -> None:
        """Record a reporter event, honoring the include-sample/diagnostic flags.

        Args:
            event: The reporter event to record.
        """

        if event.event_type == "sample" and not self.include_samples:
            return
        if event.event_type == "diagnostic" and not self.include_diagnostics:
            return
        self.events.append(
            {
                "ensemble": event.ensemble,
                "event_type": event.event_type,
                "step": int(event.step),
                "time": float(event.time),
                "potential_energy": _scalar_or_none(event.potential_energy),
                "kinetic_energy": _scalar_or_none(event.kinetic_energy),
                "total_energy": _scalar_or_none(event.total_energy),
                "temperature": _scalar_or_none(event.temperature),
                "pressure": _scalar_or_none(event.pressure),
                "pair_count": _scalar_or_none(event.pair_count),
                "rebuild_count": _scalar_or_none(event.rebuild_count),
                "constraint_max_error": _scalar_or_none(event.constraint_max_error),
                "thermostat": dict(event.thermostat),
                "barostat": dict(event.barostat),
            }
        )

    def to_jsonable(self) -> list[dict[str, Any]]:
        """Return the collected events as a list of JSON-serializable dicts.

        Returns:
            One dict per recorded reporter event, in arrival order.
        """

        return list(self.events)


@dataclass(frozen=True)
class SimulationCheckpoint:
    """Serializable boundary for resuming a production MD run."""

    positions: np.ndarray
    velocities: np.ndarray
    masses: np.ndarray
    forces: np.ndarray
    step: int
    time: float
    cell: np.ndarray | None
    thermostat: dict[str, Any]
    neighbor_policy: dict[str, Any]
    force_terms: tuple[str, ...]
    diagnostic_cursor: int
    metadata: dict[str, Any]
    barostat: dict[str, Any] = field(default_factory=dict)
    molecule_ids: np.ndarray = field(
        default_factory=lambda: np.asarray([], dtype=np.int32)
    )
    cell_history_cursor: int = 0
    neighbor_reference_positions: np.ndarray = field(
        default_factory=lambda: np.empty((0, 3), dtype=np.float32)
    )
    neighbor_state: dict[str, Any] = field(default_factory=dict)
    prng_key: np.ndarray | None = None
    steering: dict[str, Any] = field(default_factory=dict)

    def state(self) -> SimulationState:
        """Rebuild the in-memory simulation state from this checkpoint.

        Returns:
            A `SimulationState` with MLX-backed arrays.

        Raises:
            ValueError: If a restart value is not finite. The checkpoint fields
                stay readable for inspection.
        """

        _require_finite_checkpoint(self)
        return SimulationState(
            positions=as_mx_array(self.positions),
            velocities=as_mx_array(self.velocities),
            masses=as_mx_array(self.masses),
            forces=as_mx_array(self.forces),
            step=self.step,
            time=self.time,
        )

    @property
    def hmr_state(self) -> dict[str, Any]:
        """Hydrogen-mass-repartitioning state recovered from the checkpoint metadata."""

        return _hmr_state_from_metadata(self.metadata)


def _require_finite_checkpoint(
    checkpoint: SimulationCheckpoint, *, label: str = "checkpoint"
) -> None:
    """Refuse nonfinite arrays and control values, which cannot continue a run.

    The history of volume proposals is an observation. A rejected proposal can hold an
    infinite energy there.
    """

    names = ("positions", "velocities", "forces", "masses", "time", "cell")
    for name in (*names, "neighbor_reference_positions"):
        values = getattr(checkpoint, name)
        if values is not None and not np.isfinite(values).all():
            raise ValueError(f"{label} {name} must be finite")
    for section in ("thermostat", "barostat", "steering"):
        for name, value in getattr(checkpoint, section).items():
            if name != "proposal_history" and not _control_is_finite(value):
                raise ValueError(f"{label} {section} {name} must be finite")


def _control_is_finite(value: Any) -> bool:
    if isinstance(value, dict):
        return all(map(_control_is_finite, value.values()))
    if isinstance(value, (list, tuple)):
        return all(map(_control_is_finite, value))
    return not isinstance(value, (float, np.floating)) or math.isfinite(value)


def _hmr_state_from_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    raw_state = metadata.get("hydrogen_mass_repartitioning") or metadata.get("hmr")
    if isinstance(raw_state, dict):
        state = dict(raw_state)
        state.setdefault("status", "represented_by_masses")
        state.setdefault("provenance_available", True)
        policy = dict(state.get("policy", {}))
        policy.setdefault("virtual_sites_supported", False)
        state["policy"] = policy
        return state
    return {
        "status": "absent",
        "provenance_available": False,
        "policy": {"virtual_sites_supported": False},
    }


def _encode_npz_json(payload: dict[str, Any] | None) -> np.ndarray:
    encoded = json.dumps(payload or {}, sort_keys=True).encode("utf-8")
    return np.frombuffer(encoded, dtype=np.uint8)


def _decode_npz_json(raw: Any) -> dict[str, Any]:
    array = np.asarray(raw)
    if array.dtype == np.uint8:
        text = array.tobytes().decode("utf-8")
    elif array.dtype.kind == "S":
        raw_bytes = array.item() if array.ndim == 0 else array.tobytes()
        text = raw_bytes.decode("utf-8")
    else:
        text = str(array.item() if array.ndim == 0 else array)
    return json.loads(text)


def _scalar_or_none(value: Any) -> float | int | None:
    if value is None:
        return None
    array = np.asarray(value)
    if array.shape != ():
        return None
    scalar = array.item()
    if isinstance(scalar, int | np.integer):
        return int(scalar)
    return float(scalar)


def _cell_payload(cell: Cell | None) -> np.ndarray:
    if cell is None:
        return np.asarray([], dtype=np.float32)
    if cell.is_orthorhombic:
        return np.asarray(cell.lengths, dtype=np.float32)
    return np.asarray(cell.matrix, dtype=np.float32)


def _cell_matrix_payload(cell: Cell | None) -> np.ndarray | None:
    if cell is None:
        return None
    return np.asarray(cell.matrix, dtype=np.float32)


def _cell_history_payload(result, cell: Cell | None) -> np.ndarray:
    sampled_count = int(np.asarray(result.sampled_positions).shape[0])
    history = getattr(result, "cell_history", None)
    if history is not None:
        values = np.asarray(history, dtype=np.float32)
        if values.shape != (sampled_count, 3, 3):
            msg = "cell_history must align one-for-one with sampled positions"
            raise ValueError(msg)
        return values
    matrix = _cell_matrix_payload(cell)
    if matrix is None:
        return np.asarray([], dtype=np.float32)
    return np.broadcast_to(matrix, (sampled_count, 3, 3))


def _load_cell_history(
    data,
    *,
    cell_data: np.ndarray,
    sampled_count: int,
) -> np.ndarray | None:
    if "cell_history" in data.files:
        history = np.asarray(data["cell_history"], dtype=np.float32)
        if history.size == 0:
            return None
        if history.shape != (sampled_count, 3, 3):
            msg = "stored cell_history does not align with sampled positions"
            raise ValueError(msg)
        return history
    if cell_data.size == 0:
        return None
    matrix = (
        np.diag(cell_data)
        if cell_data.shape == (3,)
        else np.asarray(cell_data, dtype=np.float32)
    )
    if matrix.shape != (3, 3):
        msg = "stored trajectory cell must have shape (3,) or (3, 3)"
        raise ValueError(msg)
    return np.broadcast_to(matrix, (sampled_count, 3, 3))


def read_xyz(path: str | Path) -> tuple[tuple[str, ...], np.ndarray, str]:
    """Read a single-frame XYZ file.

    Args:
        path: Path to the ``.xyz`` file.

    Returns:
        A ``(symbols, positions, comment)`` tuple: element symbols, an
            ``(n_atoms, 3)`` float array of coordinates, and the comment line.

    Raises:
        ValueError: If the file has fewer than two lines or the declared atom
            count does not match the number of coordinate lines.
    """

    lines = Path(path).read_text().splitlines()
    if len(lines) < 2:
        msg = "XYZ file must contain atom count and comment lines"
        raise ValueError(msg)
    atom_count = int(lines[0].strip())
    comment = lines[1]
    if len(lines) != atom_count + 2:
        msg = "XYZ atom count does not match coordinate lines"
        raise ValueError(msg)
    symbols: list[str] = []
    positions: list[list[float]] = []
    for line in lines[2:]:
        fields = line.split()
        if len(fields) < 4:
            msg = "XYZ coordinate lines must contain symbol x y z"
            raise ValueError(msg)
        symbols.append(fields[0])
        positions.append([float(fields[1]), float(fields[2]), float(fields[3])])
    return tuple(symbols), np.asarray(positions, dtype=np.float32), comment


def write_xyz(
    path: str | Path,
    symbols: list[str] | tuple[str, ...],
    positions,
    *,
    comment: str = "",
) -> None:
    """Write a single-frame XYZ file.

    Args:
        path: Destination path for the ``.xyz`` file.
        symbols: Element symbols, one per atom.
        positions: Atomic coordinates, shape ``(n_atoms, 3)``.
        comment: Comment written as the file's second line. Defaults to ``""``.

    Raises:
        ValueError: If ``positions`` does not have shape ``(len(symbols), 3)``.
    """

    positions_np = np.asarray(positions, dtype=np.float32)
    if positions_np.shape != (len(symbols), 3):
        msg = "positions must have shape (n_symbols, 3)"
        raise ValueError(msg)
    lines = [str(len(symbols)), comment]
    for symbol, position in zip(symbols, positions_np, strict=True):
        lines.append(
            f"{symbol} {position[0]:.8f} {position[1]:.8f} {position[2]:.8f}"
        )
    Path(path).write_text("\n".join(lines) + "\n")


def _diagnostic_arrays(result) -> dict[str, np.ndarray]:
    """Build each array once, allocating missing axes only when needed."""
    total = np.asarray(result.total_energy)
    steps = getattr(result, "diagnostic_steps", None)
    times = getattr(result, "diagnostic_time", None)
    error = getattr(result, "constraint_max_error", None)
    return {
        "total_energy": total,
        "diagnostic_steps": (
            np.arange(len(total), dtype=np.int32) if steps is None else np.asarray(steps)
        ),
        "diagnostic_time": (
            np.arange(len(total), dtype=np.float32) if times is None else np.asarray(times)
        ),
        "constraint_max_error": (
            _broadcast_np_zeros(len(total)) if error is None else np.asarray(error)
        ),
    }


def save_npz_trajectory(
    path: str | Path | BinaryIO,
    result,
    *,
    symbols: list[str] | tuple[str, ...] | None = None,
    cell: Cell | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save a native trajectory record to a compressed ``.npz`` file or stream.

    Args:
        path: Destination ``.npz`` path or writable binary stream.
        result: A finished simulation result (e.g. `NVEResult`) to serialize.
        symbols: Optional element symbols stored with the trajectory. Defaults to ``None``.
        cell: Optional periodic cell stored with the frames. Defaults to ``None``.
        metadata: Optional JSON-serializable metadata dict. Defaults to ``None``.
    """

    payload = {
        "sampled_positions": np.asarray(result.sampled_positions),
        "sampled_velocities": np.asarray(result.sampled_velocities),
        "sampled_steps": np.asarray(result.sampled_steps),
        "sampled_time": np.asarray(result.sampled_time),
        **_diagnostic_arrays(result),
        "potential_energy": np.asarray(result.potential_energy),
        "kinetic_energy": np.asarray(result.kinetic_energy),
        "temperature": np.asarray(result.temperature),
        "pair_count": np.asarray(result.pair_count),
        "rebuild_count": np.asarray(result.rebuild_count),
        "symbols": np.asarray([] if symbols is None else list(symbols), dtype=str),
        "cell": _cell_payload(cell),
        "metadata_json": _encode_npz_json(metadata),
        "energy_term_names": np.asarray(
            list(getattr(result, "potential_energy_by_term", {}).keys()),
            dtype=str,
        ),
    }
    if getattr(result, "cell_history", None) is not None:
        payload["cell_history"] = _cell_history_payload(result, cell)
    virial_measured = getattr(result, "virial_measured", None)
    pressure_measured = getattr(result, "pressure_measured", None)
    for name, measured_flag in (
        ("virial_tensor", virial_measured),
        ("pressure_tensor", pressure_measured),
        ("pressure", pressure_measured),
    ):
        if measured_flag is False:
            continue
        value = getattr(result, name, None)
        if value is not None:
            payload[name] = np.asarray(value)
    for name, values in getattr(result, "potential_energy_by_term", {}).items():
        payload[f"energy_term::{name}"] = np.asarray(values)
    for name in [
        "sampled_cv",
        "sampled_target",
        "sampled_bias_energy",
        "sampled_work",
        "diagnostic_cv",
        "diagnostic_target",
        "diagnostic_bias_energy",
        "diagnostic_work",
    ]:
        if hasattr(result, name):
            payload[name] = np.asarray(getattr(result, name))
    if hasattr(path, "write"):
        np.savez_compressed(path, **payload)
    else:
        _atomic_savez_compressed(Path(path), payload)


def trajectory_record_from_result(
    result,
    *,
    symbols: list[str] | tuple[str, ...] | None = None,
    cell: Cell | None = None,
    metadata: dict[str, Any] | None = None,
) -> TrajectoryRecord:
    """Create a native loaded-record view from an in-memory simulation result.

    Args:
        result: A finished simulation result to convert.
        symbols: Optional element symbols. Defaults to ``None``.
        cell: Optional periodic cell. Defaults to ``None``.
        metadata: Optional JSON-serializable metadata dict. Defaults to ``None``.

    Returns:
        A `TrajectoryRecord` mirroring what `load_npz_trajectory`
            would return for the same run.
    """

    diagnostics = _diagnostic_arrays(result)
    diag_count = len(diagnostics["total_energy"])
    virial_flag = getattr(result, "virial_measured", None)
    pressure_flag = getattr(result, "pressure_measured", None)
    raw_virial = None if virial_flag is False else getattr(result, "virial_tensor", None)
    raw_ptensor = None if pressure_flag is False else getattr(result, "pressure_tensor", None)
    raw_pressure = None if pressure_flag is False else getattr(result, "pressure", None)
    has_virial = raw_virial is not None
    has_pressure = raw_pressure is not None or raw_ptensor is not None
    return TrajectoryRecord(
        sampled_positions=np.asarray(result.sampled_positions),
        sampled_velocities=np.asarray(result.sampled_velocities),
        sampled_steps=np.asarray(result.sampled_steps),
        sampled_time=np.asarray(result.sampled_time),
        **diagnostics,
        potential_energy=np.asarray(result.potential_energy),
        kinetic_energy=np.asarray(result.kinetic_energy),
        potential_energy_by_term={
            name: np.asarray(values)
            for name, values in getattr(result, "potential_energy_by_term", {}).items()
        },
        temperature=np.asarray(result.temperature),
        pair_count=np.asarray(result.pair_count),
        rebuild_count=np.asarray(result.rebuild_count),
        symbols=tuple() if symbols is None else tuple(str(item) for item in symbols),
        cell=None if cell is None else _cell_payload(cell),
        metadata=dict(metadata or {}),
        virial_tensor=(
            _broadcast_np_zeros(diag_count, 3, 3)
            if raw_virial is None
            else np.asarray(raw_virial)
        ),
        pressure_tensor=(
            _broadcast_np_zeros(diag_count, 3, 3)
            if raw_ptensor is None
            else np.asarray(raw_ptensor)
        ),
        pressure=(
            _broadcast_np_zeros(diag_count)
            if raw_pressure is None
            else np.asarray(raw_pressure)
        ),
        cell_history=_cell_history_payload(result, cell),
        virial_measured=has_virial,
        pressure_measured=has_pressure,
    )


def load_npz_trajectory(path: str | Path | BinaryIO) -> TrajectoryRecord:
    """Load a native trajectory record from a ``.npz`` file or stream.

    Args:
        path: Path to a file written by `save_npz_trajectory` or a readable
            binary stream.

    Returns:
        The reconstructed `TrajectoryRecord`.
    """

    with np.load(path, allow_pickle=False) as data:
        term_names = tuple(str(item) for item in data["energy_term_names"].tolist())
        terms = {name: np.asarray(data[f"energy_term::{name}"]) for name in term_names}
        cell_data = np.asarray(data["cell"], dtype=np.float32)
        sampled_positions = np.asarray(data["sampled_positions"])
        symbols = tuple(str(item) for item in data["symbols"].tolist())
        metadata = _decode_npz_json(data["metadata_json"])
        total_energy = np.asarray(data["total_energy"])
        count = len(total_energy)
        diagnostic_steps, diagnostic_time = _load_diagnostic_axis(data, metadata, count)
        return TrajectoryRecord(
            sampled_positions=sampled_positions,
            sampled_velocities=np.asarray(data["sampled_velocities"]),
            sampled_steps=np.asarray(data["sampled_steps"]),
            sampled_time=np.asarray(data["sampled_time"]),
            diagnostic_steps=diagnostic_steps,
            diagnostic_time=diagnostic_time,
            potential_energy=np.asarray(data["potential_energy"]),
            kinetic_energy=np.asarray(data["kinetic_energy"]),
            total_energy=total_energy,
            potential_energy_by_term=terms,
            temperature=np.asarray(data["temperature"]),
            pair_count=np.asarray(data["pair_count"]),
            rebuild_count=np.asarray(data["rebuild_count"]),
            constraint_max_error=np.asarray(data["constraint_max_error"]),
            symbols=symbols,
            cell=None if cell_data.size == 0 else cell_data,
            metadata=metadata,
            virial_tensor=_load_diagnostic(data, "virial_tensor", count, 3, 3),
            pressure_tensor=_load_diagnostic(data, "pressure_tensor", count, 3, 3),
            pressure=_load_diagnostic(data, "pressure", count),
            cell_history=_load_cell_history(
                data,
                cell_data=cell_data,
                sampled_count=int(sampled_positions.shape[0]),
            ),
            virial_measured="virial_tensor" in data.files,
            pressure_measured=("pressure" in data.files or "pressure_tensor" in data.files),
        )


def save_simulation_checkpoint(
    path: str | Path | BinaryIO,
    state: SimulationState,
    *,
    cell: Cell | None = None,
    thermostat: dict[str, Any] | None = None,
    barostat: dict[str, Any] | None = None,
    molecule_ids: object | None = None,
    neighbor_policy: dict[str, Any] | None = None,
    neighbor_reference_positions: object | None = None,
    neighbor_state: dict[str, Any] | None = None,
    force_terms: tuple[str, ...] | list[str] | None = None,
    diagnostic_cursor: int | None = None,
    cell_history_cursor: int | None = None,
    metadata: dict[str, Any] | None = None,
    runtime_sync_report: dict[str, int | float] | None = None,
    runtime_nonbonded_report: dict[str, int | float | str | None] | None = None,
    prng_key: object | None = None,
    steering: dict[str, Any] | None = None,
) -> None:
    """Write a restart checkpoint for a runner-level continuation.

    Args:
        path: Destination checkpoint path or writable binary stream.
        state: The `SimulationState` to serialize.
        cell: Optional periodic cell. Defaults to ``None``.
        thermostat: Optional thermostat state (RNG offset or Nose-Hoover state).
            Defaults to ``None``.
        barostat: Optional persistent barostat configuration, RNG, counters,
            and proposal state. Defaults to ``None``.
        molecule_ids: Optional exact per-particle molecule identifiers.
            Defaults to ``None``.
        neighbor_policy: Optional neighbor-list policy dict. Defaults to ``None``.
        neighbor_reference_positions: Optional positions at the last neighbor
            rebuild. Defaults to ``None``.
        neighbor_state: Optional neighbor-list counters and displacement state.
            Defaults to ``None``.
        force_terms: Optional names of the force terms in effect. Defaults to ``None``.
        diagnostic_cursor: Optional index into the diagnostic series for exact
            resumption. Defaults to ``None``.
        cell_history_cursor: Optional count of committed sampled-cell
            transitions. Defaults to ``None``.
        metadata: Optional JSON-serializable metadata dict. Defaults to ``None``.
        runtime_sync_report: Optional runtime-sync counters to persist. Defaults to ``None``.
        runtime_nonbonded_report: Optional nonbonded-runtime report to persist.
            Defaults to ``None``.
        prng_key: Optional two-word uint32 MLX PRNG key for O(1) thermostat
            stream recovery. Defaults to ``None``.
        steering: Optional steered-MD continuation state (cumulative work,
            previous target, protocol time). Defaults to ``None``.

    Raises:
        ValueError: If the state, cell or a thermostat, barostat or steering
            control value is not finite. Nothing is written.
    """

    materialization_start = perf_counter()
    checkpoint = SimulationCheckpoint(
        positions=np.asarray(state.positions),
        velocities=np.asarray(state.velocities),
        masses=np.asarray(state.masses),
        forces=np.asarray(state.forces),
        step=int(state.step),
        time=float(state.time),
        cell=None if cell is None else _cell_payload(cell),
        thermostat=thermostat or {},
        barostat=barostat or {},
        steering=steering or {},
        molecule_ids=np.asarray([] if molecule_ids is None else molecule_ids, dtype=np.int32),
        neighbor_reference_positions=(
            np.empty((0, 3), dtype=np.float32)
            if neighbor_reference_positions is None
            else np.asarray(neighbor_reference_positions, dtype=np.float32)
        ),
        neighbor_policy=neighbor_policy or {},
        neighbor_state=neighbor_state or {},
        prng_key=None if prng_key is None else np.asarray(prng_key, dtype=np.uint32),
        force_terms=tuple(force_terms) if force_terms is not None else (),
        diagnostic_cursor=int(state.step if diagnostic_cursor is None else diagnostic_cursor),
        cell_history_cursor=int(0 if cell_history_cursor is None else cell_history_cursor),
        metadata={} if metadata is None else metadata,
    )
    materialization_elapsed = perf_counter() - materialization_start
    _record_checkpoint_runtime_attribution(
        runtime_sync_report,
        runtime_nonbonded_report,
        elapsed=materialization_elapsed,
    )
    payload = _simulation_checkpoint_payload(checkpoint)
    if hasattr(path, "write"):
        np.savez_compressed(path, **payload)
    else:
        _atomic_savez_compressed(Path(path), payload)


def _simulation_checkpoint_payload(checkpoint: SimulationCheckpoint) -> dict[str, np.ndarray]:
    """Build the NPZ columns once, borrowing the host checkpoint's state arrays."""
    _require_finite_checkpoint(checkpoint)
    thermostat = dict(checkpoint.thermostat)
    if thermostat.get("family") == "nose_hoover":
        thermostat.setdefault("deterministic_state", True)
    else:
        thermostat.setdefault("rng_step_offset", int(checkpoint.step))
    key = (
        np.empty(0, dtype=np.uint32)
        if checkpoint.prng_key is None
        else np.asarray(checkpoint.prng_key, dtype=np.uint32).reshape(-1)
    )
    if key.size not in {0, 2}:
        raise ValueError(f"prng_key must have 2 uint32 words, got shape {key.shape}")
    return {
        "positions": checkpoint.positions,
        "velocities": checkpoint.velocities,
        "masses": checkpoint.masses,
        "forces": checkpoint.forces,
        "molecule_ids": np.asarray(checkpoint.molecule_ids, dtype=np.int32),
        "neighbor_reference_positions": np.asarray(
            checkpoint.neighbor_reference_positions, dtype=np.float32
        ),
        "prng_key": key,
        "step": np.asarray([checkpoint.step], dtype=np.int64),
        "time": np.asarray([checkpoint.time], dtype=np.float64),
        "cell": np.asarray([] if checkpoint.cell is None else checkpoint.cell, dtype=np.float32),
        "thermostat_json": _encode_npz_json(thermostat),
        "barostat_json": _encode_npz_json(checkpoint.barostat),
        "steering_json": _encode_npz_json(checkpoint.steering),
        "neighbor_policy_json": _encode_npz_json(checkpoint.neighbor_policy),
        "neighbor_state_json": _encode_npz_json(checkpoint.neighbor_state),
        "force_terms": np.asarray(checkpoint.force_terms, dtype=str),
        "diagnostic_cursor": np.asarray([checkpoint.diagnostic_cursor], dtype=np.int64),
        "cell_history_cursor": np.asarray([checkpoint.cell_history_cursor], dtype=np.int64),
        "metadata_json": _encode_npz_json(checkpoint.metadata),
    }


def _record_checkpoint_runtime_attribution(
    *reports: dict[str, int | float | str | None] | None,
    elapsed: float,
) -> None:
    seen: set[int] = set()
    for report in reports:
        if report is None:
            continue
        report_id = id(report)
        if report_id in seen:
            continue
        seen.add(report_id)
        _increment_runtime_count(report, "runtime_sync_total_count")
        _increment_runtime_wall_seconds(report, "runtime_sync_total_wall_seconds", elapsed)
        _increment_runtime_count(report, "runtime_sync_checkpoint_count")
        _increment_runtime_wall_seconds(report, "runtime_sync_checkpoint_wall_seconds", elapsed)
        _increment_runtime_count(report, "runtime_materialization_total_count")
        _increment_runtime_wall_seconds(
            report,
            "runtime_materialization_total_wall_seconds",
            elapsed,
        )
        _increment_runtime_count(report, "runtime_materialization_checkpoint_count")
        _increment_runtime_wall_seconds(
            report,
            "runtime_materialization_checkpoint_wall_seconds",
            elapsed,
        )


def _increment_runtime_count(
    report: dict[str, int | float | str | None],
    key: str,
) -> None:
    report[key] = int(report.get(key) or 0) + 1


def _increment_runtime_wall_seconds(
    report: dict[str, int | float | str | None],
    key: str,
    elapsed: float,
) -> None:
    report[key] = float(report.get(key) or 0.0) + elapsed


def load_simulation_checkpoint(path: str | Path | BinaryIO) -> SimulationCheckpoint:
    """Load a restart checkpoint written by `save_simulation_checkpoint`.

    Args:
        path: Path to a checkpoint file or a readable binary stream.

    Returns:
        The reconstructed `SimulationCheckpoint`.
    """

    with np.load(path, allow_pickle=False) as data:
        cell = np.asarray(data["cell"], dtype=np.float32)
        raw_prng_key = (
            np.asarray(data["prng_key"], dtype=np.uint32).reshape(-1)
            if "prng_key" in data.files
            else np.empty((0,), dtype=np.uint32)
        )
        if raw_prng_key.size not in {0, 2}:
            msg = f"stored checkpoint prng_key must have 2 uint32 words, got {raw_prng_key.shape}"
            raise ValueError(msg)
        return SimulationCheckpoint(
            positions=np.asarray(data["positions"]),
            velocities=np.asarray(data["velocities"]),
            masses=np.asarray(data["masses"]),
            forces=np.asarray(data["forces"]),
            step=int(np.asarray(data["step"])[0]),
            time=float(np.asarray(data["time"])[0]),
            cell=None if cell.size == 0 else cell,
            thermostat=_decode_npz_json(data["thermostat_json"]),
            neighbor_policy=_decode_npz_json(data["neighbor_policy_json"]),
            force_terms=tuple(str(item) for item in data["force_terms"].tolist()),
            diagnostic_cursor=int(np.asarray(data["diagnostic_cursor"])[0]),
            metadata=_decode_npz_json(data["metadata_json"]),
            barostat=(
                {}
                if "barostat_json" not in data.files
                else _decode_npz_json(data["barostat_json"])
            ),
            molecule_ids=(
                np.asarray([], dtype=np.int32)
                if "molecule_ids" not in data.files
                else np.asarray(data["molecule_ids"], dtype=np.int32)
            ),
            cell_history_cursor=(
                0
                if "cell_history_cursor" not in data.files
                else int(np.asarray(data["cell_history_cursor"])[0])
            ),
            neighbor_reference_positions=(
                np.empty((0, 3), dtype=np.float32)
                if "neighbor_reference_positions" not in data.files
                else np.asarray(
                    data["neighbor_reference_positions"],
                    dtype=np.float32,
                )
            ),
            neighbor_state=(
                {}
                if "neighbor_state_json" not in data.files
                else _decode_npz_json(data["neighbor_state_json"])
            ),
            prng_key=None if raw_prng_key.size == 0 else raw_prng_key.copy(),
            steering=(
                {}
                if "steering_json" not in data.files
                else _decode_npz_json(data["steering_json"])
            ),
        )


def _atomic_savez_compressed(path: Path, payload: dict[str, Any]) -> None:
    with _atomic_binary_writer(path) as handle:
        np.savez_compressed(handle, **payload)


@contextmanager
def _atomic_binary_writer(path: Path) -> Iterator[BinaryIO]:
    """Publish one complete binary stream by renaming its sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.tmp-",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            yield handle
            handle.flush()
            _fsync_descriptor(handle.fileno())
        tmp_path.replace(path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _load_diagnostic_axis(
    data, metadata: dict[str, Any], count: int
) -> tuple[np.ndarray, np.ndarray]:
    if "diagnostic_steps" in data.files:
        diagnostic_steps = np.asarray(data["diagnostic_steps"])
    else:
        diagnostic_steps = np.arange(count, dtype=np.int32)
    if "diagnostic_time" in data.files:
        diagnostic_time = np.asarray(data["diagnostic_time"])
    else:
        dt = float(metadata.get("dt", 1.0))
        diagnostic_time = diagnostic_steps.astype(np.float32) * dt
    return diagnostic_steps, diagnostic_time


def _load_diagnostic(data, name: str, count: int, *shape: int) -> np.ndarray:
    if name in data.files:
        return np.asarray(data[name])
    return _broadcast_np_zeros(count, *shape)


def restart_state_from_trajectory(
    record: TrajectoryRecord,
    masses,
    force_terms: ForceTerm | list[ForceTerm] | tuple[ForceTerm, ...],
    *,
    cell: Cell | None = None,
    frame: int = -1,
) -> SimulationState:
    """Recompute forces for a continuation-ready state from a trajectory frame.

    Args:
        record: The `TrajectoryRecord` to restart from.
        masses: Per-particle masses, shape ``(n_particles,)``.
        force_terms: One or more force terms used to recompute forces at the frame.
        cell: Optional periodic cell. Defaults to ``None``.
        frame: Frame index into the sampled trajectory. Defaults to ``-1`` (last frame).

    Returns:
        A `SimulationState` with the frame's positions/velocities and
            freshly recomputed forces.

    Raises:
        ValueError: If ``force_terms`` is empty.
    """

    positions = as_mx_array(record.sampled_positions[frame])
    velocities = as_mx_array(record.sampled_velocities[frame])
    masses = as_mx_array(masses)
    terms = tuple(force_terms) if isinstance(force_terms, (list, tuple)) else (force_terms,)
    total_forces = None
    for term in terms:
        _, forces = term.energy_forces(positions, cell=cell)
        total_forces = forces if total_forces is None else total_forces + forces
    if total_forces is None:
        msg = "force_terms must not be empty"
        raise ValueError(msg)
    return SimulationState(
        positions=positions,
        velocities=velocities,
        masses=masses,
        forces=total_forces,
        step=int(record.sampled_steps[frame]),
        time=float(record.sampled_time[frame]),
    )


_DCD_CHARMM_VERSION = 24


def _dcd_int(
    value: int, field: str, *, minimum: int = -(2**31), maximum: int = _DCD_INT_MAX
) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"DCD {field} must be an integer")
    value = int(value)
    if not minimum <= value <= maximum:
        raise ValueError(f"DCD {field} must fit the signed 32-bit format ({minimum}..{maximum})")
    return value


def _validate_dcd_schedule(*, n_atoms: int, istart: int, nsavc: int, n_frames: int) -> None:
    """Check both header endpoints and the per-axis Fortran record length."""
    _dcd_int(n_atoms, "n_atoms", minimum=1, maximum=_DCD_INT_MAX // 4)
    start = _dcd_int(istart, "istart")
    stride = _dcd_int(nsavc, "nsavc", minimum=1)
    count = _dcd_int(n_frames, "frame count", minimum=1)
    _dcd_int(start + (count - 1) * stride, "final step")


@dataclass(frozen=True)
class DCDTrajectory:
    """A full CHARMM/NAMD-compatible DCD trajectory or one block of frames.

    Full reads preserve the source timing fields. Blocks report the nominal
    first and last sampled steps in ``istart`` and ``nstep``, respectively.
    """

    positions: np.ndarray
    unit_cell_lengths: np.ndarray | None
    unit_cell_angles: np.ndarray | None
    n_frames: int
    n_atoms: int
    istart: int
    nsavc: int
    nstep: int
    dt: float
    titles: tuple[str, ...] = ()


def _dcd_unit_cell_parameters(cell: Cell) -> tuple[float, float, float, float, float, float]:
    """Convert a row-vector cell matrix into CHARMM DCD ``[A, gamma, B, beta, alpha, C]``."""

    matrix = np.asarray(cell.matrix, dtype=np.float64)
    # Readers reconstruct a canonical box from lengths and angles. They cannot
    # recover a rotated basis in the reference frame of the saved coordinates.
    if (
        not np.isfinite(matrix).all()
        or np.any(np.diag(matrix) <= 0)
        or np.any(np.triu(matrix, 1) != 0)
    ):
        raise ValueError("DCD cell must be finite and lower triangular with positive diagonal")
    vec_a, vec_b, vec_c = matrix[0], matrix[1], matrix[2]
    len_a = float(np.linalg.norm(vec_a))
    len_b = float(np.linalg.norm(vec_b))
    len_c = float(np.linalg.norm(vec_c))
    if len_a <= 0.0 or len_b <= 0.0 or len_c <= 0.0:
        msg = "DCD unit-cell vectors must have positive lengths"
        raise ValueError(msg)
    cos_alpha = float(np.clip(np.dot(vec_b, vec_c) / (len_b * len_c), -1.0, 1.0))
    cos_beta = float(np.clip(np.dot(vec_a, vec_c) / (len_a * len_c), -1.0, 1.0))
    cos_gamma = float(np.clip(np.dot(vec_a, vec_b) / (len_a * len_b), -1.0, 1.0))
    alpha_deg = float(np.degrees(np.arccos(cos_alpha)))
    beta_deg = float(np.degrees(np.arccos(cos_beta)))
    gamma_deg = float(np.degrees(np.arccos(cos_gamma)))
    return len_a, gamma_deg, len_b, beta_deg, alpha_deg, len_c


def _decode_dcd_unit_cell(
    raw_values: tuple[float, float, float, float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Decode CHARMM ``[A, gamma, B, beta, alpha, C]`` into lengths and degree angles."""

    len_a, raw_gamma, len_b, raw_beta, raw_alpha, len_c = raw_values
    if abs(raw_gamma) <= 1.0 and abs(raw_beta) <= 1.0 and abs(raw_alpha) <= 1.0:
        alpha_deg = float(np.degrees(np.arccos(np.clip(raw_alpha, -1.0, 1.0))))
        beta_deg = float(np.degrees(np.arccos(np.clip(raw_beta, -1.0, 1.0))))
        gamma_deg = float(np.degrees(np.arccos(np.clip(raw_gamma, -1.0, 1.0))))
    else:
        alpha_deg = float(raw_alpha)
        beta_deg = float(raw_beta)
        gamma_deg = float(raw_gamma)
    return (float(len_a), float(len_b), float(len_c)), (alpha_deg, beta_deg, gamma_deg)


class StreamingDCDReporter:
    """Stream sampled MD coordinates directly to a standard 32-bit binary DCD file.

    Writes little-endian CHARMM/NAMD-compatible ``.dcd`` files readable by VMD,
    MDAnalysis, and MDTraj without external dependencies. Each frame is written
    directly to disk as it arrives, and the header frame count (``NSET`` at byte
    offset 8), ``ISTART``, ``NSAVC``, and ``NSTEP`` are updated in place on
    flush and close so active or interrupted runs remain readable.
    """

    _needs_energy_by_term = False

    def __init__(
        self,
        path: str | Path | BinaryIO,
        *,
        dt: float = 0.001,
        cell: Cell | None = None,
        title: str = "Created by mlx_atomistic StreamingDCDReporter",
        flush_interval: int = 32,
        n_atoms: int | None = None,
        has_unit_cell: bool | None = None,
        istart: int | None = None,
        nsavc: int | None = None,
    ) -> None:
        """Initialize a streaming DCD trajectory reporter.

        Args:
            path: Destination ``.dcd`` file path or seekable writable binary
                stream. Parent directories are created automatically for paths.
            dt: Timestep stored in the DCD header ``DELTA`` field.
                Defaults to ``0.001``.
            cell: Optional default periodic cell used when a frame event does
                not carry its own cell. Defaults to ``None``.
            title: Title line stored in the DCD title block. Defaults to
                ``"Created by mlx_atomistic StreamingDCDReporter"``.
            flush_interval: Update header counters and flush the stream every
                ``flush_interval`` written frames. Defaults to ``32``.
            n_atoms: Optional expected atom count validated on each frame.
                Defaults to ``None`` (inferred from the first frame).
            has_unit_cell: Optional explicit override for whether the DCD
                crystal unit-cell block is written per frame. Defaults to
                ``None`` (inferred from the first frame's cell).
            istart: Optional starting step written into header ``ISTART``.
                Defaults to ``None`` (inferred from the first frame step).
            nsavc: Optional frame stride written into header ``NSAVC``.
                Defaults to ``None`` (inferred from the first two frame steps).

        Raises:
            ValueError: If ``dt``, ``flush_interval``, ``n_atoms``, or ``nsavc``
                is not positive.
        """

        if (
            isinstance(dt, bool)
            or not isinstance(dt, (float, int, np.floating, np.integer))
            or not 0.0 < dt <= float(np.finfo(np.float32).max)
            or np.float32(dt) == 0
        ):
            msg = "dt must be finite and positive in the DCD float32 header"
            raise ValueError(msg)
        if (
            isinstance(flush_interval, bool)
            or not isinstance(flush_interval, (int, np.integer))
            or flush_interval < 1
        ):
            msg = "flush_interval must be a positive integer"
            raise ValueError(msg)
        self._stream: BinaryIO | None = path if hasattr(path, "write") else None
        self._owns_handle = self._stream is None
        self._path: Path | None = None if self._stream is not None else Path(path)
        self._dt = float(dt)
        self._default_cell = cell
        self._title = str(title)
        self._flush_interval = int(flush_interval)
        self._n_atoms = (
            None
            if n_atoms is None
            else _dcd_int(n_atoms, "n_atoms", minimum=1, maximum=_DCD_INT_MAX // 4)
        )
        self._has_unit_cell = has_unit_cell
        self._istart = None if istart is None else _dcd_int(istart, "istart")
        self._nsavc = None if nsavc is None else _dcd_int(nsavc, "nsavc", minimum=1)
        self._frame_count = 0
        self._header_dirty = False
        self._handle: BinaryIO | None = None
        self._closed = False

    @property
    def path(self) -> Path | None:
        """Destination path for the DCD file, or ``None`` for an in-memory stream."""

        return self._path

    @property
    def frame_count(self) -> int:
        """Number of frames written so far."""

        return self._frame_count

    @property
    def closed(self) -> bool:
        """Whether the reporter has been closed."""

        return self._closed

    def __enter__(self) -> StreamingDCDReporter:
        """Enter a context manager scope for automatic file finalization.

        Returns:
            This reporter instance.
        """

        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Finalize and close the DCD stream on context exit.

        Args:
            exc_type: Exception type if raised in the managed block.
            exc: Exception instance if raised in the managed block.
            tb: Traceback object if raised in the managed block.
        """

        del exc_type, exc, tb
        self.close()

    def _open_and_write_header(
        self,
        *,
        n_atoms: int,
        has_unit_cell: bool,
        istart: int,
    ) -> None:
        nsavc = 1 if self._nsavc is None else self._nsavc
        header = struct.pack(
            "<i4s9if10ii",
            _DCD_HEADER_BYTES,
            _DCD_MAGIC,
            0,
            int(istart),
            int(nsavc),
            int(istart),
            0,
            0,
            0,
            0,
            0,
            float(self._dt),
            1 if has_unit_cell else 0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            _DCD_CHARMM_VERSION,
            _DCD_HEADER_BYTES,
        )
        raw_lines = [line for line in self._title.splitlines() if line] or [
            "Created by mlx_atomistic StreamingDCDReporter"
        ]
        encoded_lines = [
            line.encode("ascii", errors="replace")[:_DCD_TITLE_LINE_BYTES].ljust(
                _DCD_TITLE_LINE_BYTES,
                b" ",
            )
            for line in raw_lines
        ]
        title_payload_bytes = _dcd_int(4 + _DCD_TITLE_LINE_BYTES * len(encoded_lines), "title size")
        title_header = struct.pack("<ii", title_payload_bytes, len(encoded_lines))
        tail = struct.pack("<4i", title_payload_bytes, 4, n_atoms, 4)
        # A live trajectory is visible immediately. Pack every header field before
        # opening an existing path in truncating mode.
        if self._stream is not None:
            handle = self._stream
        else:
            assert self._path is not None
            self._path.parent.mkdir(parents=True, exist_ok=True)
            handle = self._path.open("w+b")
        handle.write(header)
        handle.write(title_header)
        for line_bytes in encoded_lines:
            handle.write(line_bytes)
        handle.write(tail)
        handle.flush()
        self._handle = handle

    def _update_header_counts(self) -> None:
        if self._handle is None:
            return
        istart = 0 if self._istart is None else self._istart
        nsavc = 1 if self._nsavc is None else self._nsavc
        nstep = istart + max(0, self._frame_count - 1) * nsavc
        self._handle.seek(8, os.SEEK_SET)
        self._handle.write(struct.pack("<4i", self._frame_count, istart, nsavc, nstep))
        self._handle.seek(0, os.SEEK_END)
        self._handle.flush()
        self._header_dirty = False

    def write_frame(
        self,
        positions: Any,
        *,
        cell: Cell | None = None,
        step: int | None = None,
    ) -> None:
        """Append one coordinate frame (and optional unit cell) to the DCD file.

        Args:
            positions: Atomic coordinates in Angstroms, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for this frame. Falls back to the
                reporter's default ``cell`` when ``None``. Defaults to ``None``.
            step: Optional integer step index used to populate header
                ``ISTART``, ``NSAVC``, and ``NSTEP``. Defaults to ``None``.

        Raises:
            ValueError: If the reporter is closed, coordinates have invalid
                shape or non-finite values, atom count changes between frames,
                or unit-cell presence conflicts with the DCD header.
        """

        if self._closed:
            msg = "cannot write to a closed StreamingDCDReporter"
            raise ValueError(msg)
        coords = np.asarray(positions)
        if coords.ndim != 2 or coords.shape[1] != 3 or coords.shape[0] <= 0:
            msg = "positions must have shape (n_atoms, 3) with n_atoms > 0"
            raise ValueError(msg)
        if coords.dtype.kind not in "iuf":
            raise ValueError("DCD positions must be real numeric coordinates")

        # A DCD has no per-frame timestamps. Validate before opening or appending.
        if step is not None:
            step = _dcd_int(step, "step")
        stride = self._nsavc or 1
        if step is not None and self._istart is not None:
            if self._frame_count == 1 and self._nsavc is None:
                stride = int(step) - self._istart
            if stride <= 0 or int(step) != self._istart + self._frame_count * stride:
                raise ValueError("DCD requires uniform step spacing. Use NPZ for irregular frames.")

        n_atoms = int(coords.shape[0])
        _validate_dcd_schedule(
            n_atoms=n_atoms,
            istart=self._istart if self._istart is not None else (step or 0),
            nsavc=stride,
            n_frames=self._frame_count + 1,
        )
        with np.errstate(over="ignore"):
            coords = np.asarray(coords, dtype="<f4")
        if not np.all(np.isfinite(coords)):
            raise ValueError("positions written to DCD must be finite in float32")

        frame_cell = cell if cell is not None else self._default_cell
        unit_cell = (
            None
            if frame_cell is None or self._has_unit_cell is False
            else _dcd_unit_cell_parameters(frame_cell)
        )
        if self._handle is None:
            if self._n_atoms is not None and self._n_atoms != n_atoms:
                msg = f"expected {self._n_atoms} atoms for DCD stream, got {n_atoms}"
                raise ValueError(msg)
            self._n_atoms = n_atoms
            if self._has_unit_cell is None:
                self._has_unit_cell = frame_cell is not None
            elif self._has_unit_cell and frame_cell is None:
                msg = "DCD stream configured with unit cells requires a periodic cell"
                raise ValueError(msg)
            if self._istart is None:
                self._istart = 0 if step is None else int(step)
            self._open_and_write_header(
                n_atoms=self._n_atoms,
                has_unit_cell=bool(self._has_unit_cell),
                istart=self._istart,
            )
        else:
            if n_atoms != self._n_atoms:
                msg = f"DCD frame atom count {n_atoms} does not match header count {self._n_atoms}"
                raise ValueError(msg)
            if self._has_unit_cell and frame_cell is None:
                msg = "periodic DCD stream requires a cell for every frame"
                raise ValueError(msg)

        assert self._handle is not None
        coord_bytes = n_atoms * 4
        marker = struct.pack("<i", coord_bytes)
        frame_buf = bytearray()
        if self._has_unit_cell:
            assert unit_cell is not None
            frame_buf.extend(
                struct.pack(
                    "<i6di",
                    _DCD_UNIT_CELL_BYTES,
                    *unit_cell,
                    _DCD_UNIT_CELL_BYTES,
                )
            )
        for axis in range(3):
            axis_values = np.ascontiguousarray(coords[:, axis], dtype="<f4")
            frame_buf.extend(marker)
            frame_buf.extend(axis_values.tobytes())
            frame_buf.extend(marker)
        self._handle.write(frame_buf)

        self._frame_count += 1
        if self._frame_count == 2:
            self._nsavc = stride
        self._header_dirty = True
        if self._frame_count % self._flush_interval == 0:
            self._update_header_counts()

    def __call__(self, event: ReporterEvent) -> None:
        """Consume a runtime reporter event, streaming ``"sample"`` frames to disk.

        Args:
            event: Runtime event emitted by `simulate_nve`, `simulate_nvt`, or
                `simulate_npt`.
        """

        if event.event_type != "sample":
            return
        self.write_frame(
            event.state.positions,
            cell=event.cell,
            step=event.step,
        )

    def flush(self) -> None:
        """Update DCD header frame counts in place and flush buffered bytes."""

        if not self._closed and self._handle is not None:
            if self._header_dirty:
                self._update_header_counts()
            else:
                self._handle.flush()

    def close(self) -> None:
        """Finalize DCD header counts and close the underlying binary file."""

        if self._closed:
            return
        handle = self._handle
        try:
            if handle is not None:
                try:
                    if self._header_dirty or self._frame_count == 0:
                        self._update_header_counts()
                    else:
                        handle.flush()
                finally:
                    if self._owns_handle:
                        handle.close()
        finally:
            self._handle = None
            self._header_dirty = False
            self._closed = True


def _dcd_source(path: str | Path | BinaryIO):
    return nullcontext(path) if hasattr(path, "read") else Path(path).open("rb")


def _admit_dcd(header: _DCDHeader, capacity: int) -> None:
    # One frame of raw records plus room to assemble a short-read axis.
    frame_bytes = 12 * header.n_atoms + (_DCD_UNIT_CELL_BYTES if header.has_unit_cell else 0)
    _admission.admit(additional_bytes=(capacity + 2) * frame_bytes)


def _read_dcd_block(
    handle: BinaryIO, header: _DCDHeader, capacity: int, *, first: int | None = None
) -> DCDTrajectory:
    """Fill one independent batch, or read through EOF when first is None."""
    whole = first is None
    offset = 0 if first is None else first
    # Validate an actual frame before sizing arrays from a pipe's atom count.
    frame = _read_dcd_frame(handle, header)
    if frame is None:
        capacity = 0
    positions = np.empty((capacity, header.n_atoms, 3), dtype=np.float32)
    lengths = np.empty((capacity, 3), dtype=np.float64) if header.has_unit_cell else None
    angles = np.empty((capacity, 3), dtype=np.float64) if header.has_unit_cell else None
    used = 0
    while frame is not None:
        if header.nset and offset + used >= header.nset:
            raise ValueError(f"DCD header declares {header.nset} frames, but file contains more")
        if used == capacity:
            # Only full reads from sources of unknown length need to grow.
            capacity = max(1, 2 * capacity)
            if header.nset:
                capacity = min(capacity, header.nset)
            _admit_dcd(header, capacity)
            positions.resize((capacity, header.n_atoms, 3))
            if lengths is not None and angles is not None:
                lengths.resize((capacity, 3))
                angles.resize((capacity, 3))
        if frame[0] is not None:
            assert lengths is not None and angles is not None
            lengths[used], angles[used] = _decode_dcd_unit_cell(struct.unpack("<6d", frame[0]))
        for axis in range(3):
            positions[used, :, axis] = np.frombuffer(frame[1][axis], dtype="<f4")
        del frame
        used += 1
        if not whole and used == capacity:
            break
        frame = _read_dcd_frame(handle, header)
    else:
        header.check_count(offset + used)
    if used < capacity:
        positions.resize((used, header.n_atoms, 3))
        if lengths is not None and angles is not None:
            lengths.resize((used, 3))
            angles.resize((used, 3))
    istart = header.istart + offset * header.nsavc
    return DCDTrajectory(
        positions=positions,
        unit_cell_lengths=lengths,
        unit_cell_angles=angles,
        n_frames=used,
        n_atoms=header.n_atoms,
        istart=istart,
        nsavc=header.nsavc,
        nstep=header.nstep if whole else istart + (used - 1) * header.nsavc,
        dt=header.dt,
        titles=header.titles,
    )


def read_dcd_frames(path: str | Path | BinaryIO) -> DCDTrajectory:
    """Read all coordinates and optional unit cells from a 32-bit binary DCD trajectory.

    Ordinary files and ``BytesIO`` supply the length for one allocation. On a
    pipe or wrapped stream, arrays grow geometrically as frames arrive, even
    if the stream supports seeking. Use ``iter_dcd_chunks`` when the full
    trajectory may exceed available memory.

    Args:
        path: Path to a CHARMM/NAMD-compatible ``.dcd`` file or borrowed binary stream.

    Returns:
        A `DCDTrajectory` containing ``(n_frames, n_atoms, 3)`` float32
        coordinates, optional ``(n_frames, 3)`` float64 cell lengths and degree
        angles, and the original header timing fields.

    Raises:
        ValueError: If the DCD header or frame records are malformed or truncated.
        MemoryError: If the shared compute budget refuses the projected allocation.
    """
    with _dcd_source(path) as handle:
        header = _read_dcd_header(handle)
        capacity = _dcd_frame_count(handle, header)
        if capacity is None:
            # Limit unverified initial capacity to 64 KiB of coordinates or one frame.
            capacity = min(64, max(1, (64 << 10) // (12 * header.n_atoms)))
            if header.nset:
                capacity = min(capacity, header.nset)
        _admit_dcd(header, capacity)
        return _read_dcd_block(handle, header, capacity)


def iter_dcd_chunks(
    path: str | Path | BinaryIO, *, chunk_size: int
) -> Generator[DCDTrajectory]:
    """Yield independent blocks of DCD coordinates in source order on the CPU.

    Exhaust the iterator to validate the final frame count. Zero in the header
    means the count is unknown. Closing early leaves the unread suffix unchecked.
    Files opened here close on exhaustion, failure or explicit ``close()``.
    Borrowed streams stay open at the end of the last record read.

    Args:
        path: Path to a CHARMM/NAMD-compatible ``.dcd`` file or readable binary stream.
        chunk_size: Positive maximum number of frames per block.

    Yields:
        A `DCDTrajectory` per block with float32 positions, optional float64 cell
        lengths and degree angles, and the source titles, stride and timestep.
        Block ``istart`` and ``nstep`` are the first and last nominal steps using
        header ``ISTART + i * NSAVC`` for zero-based source frame ``i``.
        The reader never overwrites returned arrays. Retained blocks use caller memory.

    Raises:
        ValueError: If the chunk size is invalid or the data is malformed or truncated.
        MemoryError: If the shared compute budget refuses the projected allocation.
    """
    chunk_size = _dcd_int(chunk_size, "chunk_size", minimum=1)
    with _dcd_source(path) as handle:
        header = _read_dcd_header(handle)
        capacity = min(chunk_size, header.nset or chunk_size)
        _admit_dcd(header, capacity)
        first = 0
        while True:
            block = _read_dcd_block(handle, header, capacity, first=first)
            if not block.n_frames:
                return
            yield block
            if block.n_frames < capacity:
                return
            first += block.n_frames
            del block


def _json_log_value(value: Any) -> Any:
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _prepare_log_append(stream: TextIO, fields: tuple[str, ...] | None) -> bool:
    """Check one tail character and the optional CSV header. Return whether empty."""
    if not stream.seekable():
        raise ValueError("append=True requires a seekable scalar log stream")
    end = stream.seek(0, os.SEEK_END)
    if end == 0:
        return True
    if not stream.readable():
        raise ValueError("appending to a nonempty scalar log requires a readable stream")
    try:
        stream.seek(end - 1)
        if stream.read(1) != "\n":
            raise ValueError("cannot append to a scalar log missing its final newline")
        if fields is not None:
            stream.seek(0)
            expected = ",".join(fields)
            header = stream.readline(len(expected) + 2)
            if header not in (expected + "\n", expected + "\r\n"):
                raise ValueError("existing CSV header does not match requested fields")
    finally:
        stream.seek(0, os.SEEK_END)
    return False


class ScalarLogReporter:
    """Stream scalar thermodynamic diagnostics incrementally to CSV or JSONL.

    Records one row per diagnostic event emitted by `simulate_nve`,
    `simulate_nvt`, or `simulate_npt`, flushing to disk at ``flush_interval``
    so long runs retain readable logs without buffering the whole trajectory.
    """

    CSV_FIELDS: tuple[str, ...] = (
        "step",
        "time",
        "ensemble",
        "potential_energy",
        "kinetic_energy",
        "total_energy",
        "temperature",
        "pressure",
        "volume",
        "pair_count",
        "rebuild_count",
        "constraint_max_error",
    )

    def __init__(
        self,
        path: str | Path | TextIO,
        *,
        file_format: str | None = None,
        flush_interval: int = 32,
        append: bool = False,
        include_stage: bool = False,
        stage: str | None = None,
    ) -> None:
        """Initialize an incremental scalar diagnostic reporter.

        Args:
            path: Destination ``.csv`` or ``.jsonl`` log file path or writable
                text stream.
            file_format: Explicit output format, either ``"csv"`` or
                ``"jsonl"``. Defaults to ``None``, which infers the format from
                the path suffix (required for text streams).
            flush_interval: Flush buffered rows every ``flush_interval``
                written records. Defaults to ``32``.
            append: When ``True``, append to an existing log file instead of
                truncating it. Defaults to ``False``.
            include_stage: Include a leading ``stage`` field in emitted rows.
                Defaults to ``False`` (automatically enabled when ``stage`` is set).
            stage: Optional initial stage label for staged workflows.
                Defaults to ``None``.

        Raises:
            ValueError: If ``file_format`` is unsupported or ``flush_interval``
                is less than 1.
        """

        if flush_interval < 1:
            msg = "flush_interval must be a positive integer"
            raise ValueError(msg)
        self._stream: TextIO | None = path if hasattr(path, "write") else None
        self._owns_handle = self._stream is None
        self._path: Path | None = None if self._stream is not None else Path(path)
        if file_format is not None:
            resolved_format = file_format.strip().lower()
        elif self._path is not None:
            resolved_format = self._path.suffix.lower().lstrip(".")
        else:
            msg = "file_format ('csv' or 'jsonl') is required for in-memory text streams"
            raise ValueError(msg)
        if resolved_format == "ndjson":
            resolved_format = "jsonl"
        if resolved_format not in {"csv", "jsonl"}:
            msg = f"unsupported scalar log format {resolved_format!r}, expected 'csv' or 'jsonl'"
            raise ValueError(msg)
        self._format = resolved_format
        self._flush_interval = int(flush_interval)
        self._append = bool(append)
        self._include_stage = bool(include_stage or stage is not None)
        self._stage = stage
        self._record_count = 0
        self._handle: TextIO | None = None
        self._csv_writer: csv.DictWriter[str] | None = None
        self._closed = False

    def set_stage(self, stage: str) -> None:
        """Update the stage label recorded on subsequent diagnostic rows.

        Args:
            stage: Stage identifier such as ``"heat_1"`` or ``"production"``.
        """

        if self._csv_writer is not None and not self._include_stage:
            raise ValueError("CSV header already written. Set include_stage=True before logging.")
        self._include_stage = True
        self._stage = str(stage)

    @property
    def path(self) -> Path | None:
        """Destination path for the scalar log file, or ``None`` for a stream."""

        return self._path

    @property
    def file_format(self) -> str:
        """Normalized output format, either ``'csv'`` or ``'jsonl'``."""

        return self._format

    @property
    def _needs_energy_by_term(self) -> bool:
        return self._format == "jsonl"

    @property
    def record_count(self) -> int:
        """Number of diagnostic records written so far."""

        return self._record_count

    @property
    def closed(self) -> bool:
        """Whether the reporter has been closed."""

        return self._closed

    def __enter__(self) -> ScalarLogReporter:
        """Enter a context manager scope for automatic file finalization.

        Returns:
            This reporter instance.
        """

        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Flush and close the scalar log stream on context exit.

        Args:
            exc_type: Exception type if raised in the managed block.
            exc: Exception instance if raised in the managed block.
            tb: Traceback object if raised in the managed block.
        """

        del exc_type, exc, tb
        self.close()

    def _ensure_open(self) -> None:
        if self._handle is not None:
            return
        if self._stream is not None:
            handle = self._stream
        else:
            assert self._path is not None
            self._path.parent.mkdir(parents=True, exist_ok=True)
            mode = "a+" if self._append else "w"
            handle = self._path.open(mode, encoding="utf-8", newline="")
        fields = ("stage", *self.CSV_FIELDS) if self._include_stage else self.CSV_FIELDS
        try:
            write_header = not self._append or _prepare_log_append(
                handle, fields if self._format == "csv" else None
            )
        except Exception:
            if self._owns_handle:
                handle.close()
            raise
        self._handle = handle
        if self._format == "csv":
            self._csv_writer = csv.DictWriter(
                self._handle,
                fieldnames=list(fields),
            )
            if write_header:
                self._csv_writer.writeheader()
                self._handle.flush()

    def __call__(self, event: ReporterEvent) -> None:
        """Consume a runtime reporter event and log ``"diagnostic"`` records.

        Args:
            event: Runtime event emitted by `simulate_nve`, `simulate_nvt`, or
                `simulate_npt`.

        Raises:
            ValueError: If called after the reporter has been closed.
        """

        if event.event_type != "diagnostic":
            return
        if self._closed:
            msg = "cannot write to a closed ScalarLogReporter"
            raise ValueError(msg)
        self._ensure_open()
        volume = None if event.cell is None else _scalar_or_none(event.cell.volume)
        record: dict[str, Any] = {
            "step": int(event.step),
            "time": float(event.time),
            "ensemble": str(event.ensemble),
            "potential_energy": _scalar_or_none(event.potential_energy),
            "kinetic_energy": _scalar_or_none(event.kinetic_energy),
            "total_energy": _scalar_or_none(event.total_energy),
            "temperature": _scalar_or_none(event.temperature),
            "pressure": _scalar_or_none(event.pressure),
            "volume": volume,
            "pair_count": _scalar_or_none(event.pair_count),
            "rebuild_count": _scalar_or_none(event.rebuild_count),
            "constraint_max_error": _scalar_or_none(event.constraint_max_error),
        }
        if self._include_stage:
            record = {"stage": self._stage or "", **record}
        assert self._handle is not None
        if self._format == "csv":
            assert self._csv_writer is not None
            self._csv_writer.writerow(record)
        else:
            record = {name: _json_log_value(value) for name, value in record.items()}
            if event.energy_by_term:
                record["energy_by_term"] = {
                    str(name): _json_log_value(_scalar_or_none(val))
                    for name, val in event.energy_by_term.items()
                }
            self._handle.write(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")
        self._record_count += 1
        if self._record_count % self._flush_interval == 0:
            self._handle.flush()

    def flush(self) -> None:
        """Flush buffered scalar log records to disk."""

        if not self._closed and self._handle is not None:
            self._handle.flush()

    def close(self) -> None:
        """Flush and close the underlying log file."""

        if self._closed:
            return
        handle = self._handle
        try:
            if handle is not None:
                try:
                    handle.flush()
                finally:
                    if self._owns_handle:
                        handle.close()
        finally:
            self._handle = None
            self._csv_writer = None
            self._closed = True


__all__ = [
    "DCDTrajectory",
    "RuntimeTraceReporter",
    "ScalarLogReporter",
    "SimulationCheckpoint",
    "StreamingDCDReporter",
    "TrajectoryRecord",
    "iter_dcd_chunks",
    "load_simulation_checkpoint",
    "load_npz_trajectory",
    "read_dcd_frames",
    "read_xyz",
    "restart_state_from_trajectory",
    "save_npz_trajectory",
    "save_simulation_checkpoint",
    "trajectory_record_from_result",
    "write_xyz",
]
