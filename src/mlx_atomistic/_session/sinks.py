"""Explicit opt-in exporters for simulation frames, checkpoints, and summaries."""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, BinaryIO, TextIO

import numpy as np

from mlx_atomistic._session.retention import (
    BoundedDiagnosticSummary,
    BoundedFrameStore,
    ExportEstimate,
    estimate_export_bytes,
)
from mlx_atomistic.core import Cell
from mlx_atomistic.io import (
    SimulationCheckpoint,
    StreamingDCDReporter,
    save_npz_trajectory,
    save_simulation_checkpoint,
)


def _cell_from_matrix(matrix: np.ndarray) -> Cell | None:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.shape != (3, 3) or np.all(arr == 0.0):
        return None
    if np.allclose(arr, np.diag(np.diag(arr)), atol=1e-6):
        return Cell.orthorhombic(np.diag(arr))
    return Cell.triclinic(arr)


class _BudgetedBytesIO(io.BytesIO):
    """In-memory binary buffer enforcing a hard maximum byte limit during writes."""

    def __init__(self, *, max_bytes: int | None, fmt: str) -> None:
        super().__init__()
        self._max_bytes = max_bytes
        self._fmt = fmt
        self._max_end = 0

    def write(self, b) -> int:
        pos = self.tell()
        end = pos + len(b)
        if self._max_bytes is not None and end > self._max_bytes:
            msg = (
                f"{self._fmt} export exceeded hard max_bytes budget "
                f"({end:,} > {self._max_bytes:,} bytes)"
            )
            raise MemoryError(msg)
        written = super().write(b)
        if end > self._max_end:
            self._max_end = end
        return written

    @property
    def actual_bytes(self) -> int:
        return self._max_end


def _commit_binary_payload(target: str | Path | BinaryIO, buf: _BudgetedBytesIO) -> int:
    data = buf.getbuffer()
    n_bytes = len(data)
    if hasattr(target, "write"):
        target.write(data)
        return n_bytes
    path = Path(target)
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
            handle.write(data)
            handle.flush()
        tmp_path.replace(path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return n_bytes


def export_dcd(
    target: str | Path | BinaryIO,
    frame_store: BoundedFrameStore,
    *,
    dt: float,
    default_cell: Cell | None = None,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """Export retained frames chunk-by-chunk to a DCD file or binary stream.

    Streams directly from retained chunk views without copying the full
    trajectory array. Writes zero companion PDB or auxiliary files.
    """

    if frame_store.retained_count == 0:
        msg = (
            "cannot export DCD with zero retained frames: configure RetentionPolicy.strict(...) "
            "or RetentionPolicy.ring(...), or attach StreamingDCDReporter during run()"
        )
        raise ValueError(msg)

    has_cell = default_cell is not None or frame_store.has_nonzero_cells()
    estimate = estimate_export_bytes(
        "dcd",
        n_atoms=frame_store.n_atoms,
        n_frames=frame_store.retained_count,
        has_cell=has_cell,
    )
    estimate.check_budget(max_bytes)

    first_step, _ = frame_store.first_and_last_steps()
    nsavc = frame_store.first_step_stride()
    with StreamingDCDReporter(
        target,
        dt=dt,
        cell=default_cell,
        n_atoms=frame_store.n_atoms,
        has_unit_cell=has_cell,
        istart=0 if first_step is None else first_step,
        nsavc=nsavc,
    ) as writer:
        for pos_chunk, _, cell_chunk, step_chunk, _ in frame_store.iter_chunk_views():
            for idx in range(pos_chunk.shape[0]):
                frame_cell = default_cell
                if cell_chunk is not None:
                    parsed = _cell_from_matrix(cell_chunk[idx])
                    if parsed is not None:
                        frame_cell = parsed
                writer.write_frame(pos_chunk[idx], cell=frame_cell, step=int(step_chunk[idx]))
        written = writer.frame_count

    return {
        "format": "dcd",
        "target": None if hasattr(target, "write") else str(Path(target)),
        "written_frames": written,
        "estimated_bytes": estimate.estimated_bytes,
        "written_bytes": estimate.estimated_bytes,
        **frame_store.metadata(),
    }


def export_npz(
    target: str | Path | BinaryIO,
    frame_store: BoundedFrameStore,
    diagnostics: BoundedDiagnosticSummary,
    *,
    symbols: tuple[str, ...] | list[str] | None = None,
    cell: Cell | None = None,
    metadata: dict[str, Any] | None = None,
    max_bytes: int | None = None,
    include_pressure: bool = False,
) -> dict[str, Any]:
    """Export retained frames and bounded scalar diagnostics to an NPZ file or stream.

    Rejects empty trajectories (zero retained frames), omits unmeasured
    virial/pressure tensors instead of fabricating zeros, and enforces
    ``max_bytes`` strictly against actual serialized bytes before committing.
    """

    if frame_store.retained_count == 0:
        msg = (
            "cannot export NPZ with zero retained frames: configure RetentionPolicy.strict(...) "
            "or RetentionPolicy.ring(...) before exporting a trajectory archive"
        )
        raise ValueError(msg)

    merged_metadata = {
        **(metadata or {}),
        "retention": frame_store.metadata(),
        "diagnostics_summary": diagnostics.summary(),
    }
    meta_bytes = len(json.dumps(merged_metadata, sort_keys=True).encode("utf-8"))
    variable_cell = frame_store.store_cells and frame_store.has_nonzero_cells()
    estimate = estimate_export_bytes(
        "npz",
        n_atoms=frame_store.n_atoms,
        n_frames=frame_store.retained_count,
        has_cell=cell is not None or variable_cell,
        include_velocities=frame_store.policy.retain_velocities,
        n_diagnostics=diagnostics.retained_records,
        variable_cell=variable_cell,
        metadata_bytes=meta_bytes,
    )
    estimate.check_budget(max_bytes)

    positions = frame_store.positions()
    velocities = frame_store.velocities()
    if velocities is None:
        velocities = np.empty((0, frame_store.n_atoms, 3), dtype=np.float32)
    steps = frame_store.steps().astype(np.int32)
    times = frame_store.times().astype(np.float32)
    cells = frame_store.cells() if variable_cell else None

    records = diagnostics.records()
    n_diag = len(records)
    diag_steps = np.asarray([int(r["step"]) for r in records], dtype=np.int32)
    diag_time = np.asarray([float(r["time"]) for r in records], dtype=np.float32)

    def _col(name: str, dtype=np.float32) -> np.ndarray:
        return np.asarray(
            [0.0 if r[name] is None else r[name] for r in records],
            dtype=dtype,
        )

    payload_obj = SimpleNamespace(
        sampled_positions=positions,
        sampled_velocities=velocities,
        sampled_steps=steps,
        sampled_time=times,
        diagnostic_steps=diag_steps,
        diagnostic_time=diag_time,
        potential_energy=_col("potential_energy"),
        kinetic_energy=_col("kinetic_energy"),
        total_energy=_col("total_energy"),
        temperature=_col("temperature"),
        virial_tensor=None,
        pressure_tensor=None,
        pressure=(
            _col("pressure")
            if (include_pressure or diagnostics.has_pressure_measurements)
            else None
        ),
        pair_count=_col("pair_count", dtype=np.int32),
        rebuild_count=_col("rebuild_count", dtype=np.int32),
        constraint_max_error=_col("constraint_max_error"),
        potential_energy_by_term={},
    )
    if cells is not None:
        payload_obj.cell_history = cells

    if max_bytes is None:
        save_npz_trajectory(
            target,
            payload_obj,
            symbols=symbols,
            cell=cell,
            metadata=merged_metadata,
        )
        written_bytes: int | None = None
    else:
        staging = _BudgetedBytesIO(max_bytes=max_bytes, fmt="npz")
        save_npz_trajectory(
            staging,
            payload_obj,
            symbols=symbols,
            cell=cell,
            metadata=merged_metadata,
        )
        written_bytes = _commit_binary_payload(target, staging)

    return {
        "format": "npz",
        "target": None if hasattr(target, "write") else str(Path(target)),
        "written_frames": frame_store.retained_count,
        "written_diagnostics": n_diag,
        "estimated_bytes": estimate.estimated_bytes,
        "written_bytes": written_bytes,
        **frame_store.metadata(),
    }


def export_checkpoint(
    target: str | Path | BinaryIO,
    checkpoint: SimulationCheckpoint,
    *,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """Serialize an in-memory ``SimulationCheckpoint`` to an explicit file or stream."""

    n_atoms = int(checkpoint.positions.shape[0])
    meta_bytes = len(json.dumps(checkpoint.metadata or {}, sort_keys=True).encode("utf-8"))
    estimate = estimate_export_bytes(
        "checkpoint",
        n_atoms=n_atoms,
        has_cell=checkpoint.cell is not None,
        has_neighbor_ref=checkpoint.neighbor_reference_positions.size > 0,
        metadata_bytes=meta_bytes,
    )
    estimate.check_budget(max_bytes)

    cell = None
    if checkpoint.cell is not None:
        raw = np.asarray(checkpoint.cell, dtype=np.float32)
        cell = Cell.orthorhombic(raw) if raw.shape == (3,) else Cell.triclinic(raw)

    kwargs: dict[str, Any] = {
        "cell": cell,
        "thermostat": checkpoint.thermostat,
        "barostat": checkpoint.barostat or None,
        "molecule_ids": (
            None if checkpoint.molecule_ids.size == 0 else checkpoint.molecule_ids
        ),
        "neighbor_policy": checkpoint.neighbor_policy,
        "neighbor_reference_positions": (
            None
            if checkpoint.neighbor_reference_positions.size == 0
            else checkpoint.neighbor_reference_positions
        ),
        "neighbor_state": checkpoint.neighbor_state,
        "force_terms": checkpoint.force_terms,
        "diagnostic_cursor": checkpoint.diagnostic_cursor,
        "cell_history_cursor": checkpoint.cell_history_cursor,
        "metadata": checkpoint.metadata,
        "prng_key": checkpoint.prng_key,
        "steering": checkpoint.steering or None,
    }
    if max_bytes is None:
        save_simulation_checkpoint(target, checkpoint.state(), **kwargs)
        written_bytes: int | None = None
    else:
        staging = _BudgetedBytesIO(max_bytes=max_bytes, fmt="checkpoint")
        save_simulation_checkpoint(staging, checkpoint.state(), **kwargs)
        written_bytes = _commit_binary_payload(target, staging)

    return {
        "format": "checkpoint",
        "target": None if hasattr(target, "write") else str(Path(target)),
        "step": int(checkpoint.step),
        "time": float(checkpoint.time),
        "estimated_bytes": estimate.estimated_bytes,
        "written_bytes": written_bytes,
    }


def export_summary_json(
    target: str | Path | TextIO,
    summary: dict[str, Any],
    *,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """Write a JSON summary to an explicit file path (atomically) or text stream."""

    text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    encoded_bytes = len(text.encode("utf-8"))
    estimate = ExportEstimate(
        format="json",
        estimated_bytes=encoded_bytes,
        frame_count=0,
        atom_count=int(summary.get("n_atoms", 0)),
        includes_velocities=False,
        includes_cells=bool(summary.get("has_cell", False)),
        note="exact UTF-8 JSON summary bytes",
    )
    estimate.check_budget(max_bytes)

    if hasattr(target, "write"):
        target.write(text)
    else:
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.tmp-",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                handle.write(text)
                handle.flush()
            tmp_path.replace(path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
    return {
        "format": "json",
        "target": None if hasattr(target, "write") else str(Path(target)),
        "estimated_bytes": encoded_bytes,
        "written_bytes": encoded_bytes,
    }
