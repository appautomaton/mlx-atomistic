"""Optional trajectory adapters for analysis libraries.

These helpers intentionally import MDAnalysis and MDTraj lazily so the core
MLX engine remains dependency-light.
"""

from __future__ import annotations

from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol

import numpy as np

from mlx_atomistic.units import MDUnitSystem

if TYPE_CHECKING:
    from mlx_atomistic.md import ReporterEvent


class _TopologyMetadata(Protocol):
    @property
    def units(self) -> dict: ...


class _TopologyArrays(Protocol):
    """Structural input so viewer code never imports the preparation layer."""

    positions: np.ndarray
    symbols: np.ndarray
    atom_names: np.ndarray
    atom_types: np.ndarray
    masses: np.ndarray
    charges: np.ndarray
    chain_ids: np.ndarray
    residue_names: np.ndarray
    residue_ids: np.ndarray
    ligand_mask: np.ndarray
    bonds: np.ndarray
    cell_lengths: np.ndarray
    cell_matrix: np.ndarray

    @property
    def atom_count(self) -> int: ...

    @property
    def metadata(self) -> _TopologyMetadata: ...

    def validate(self) -> None: ...


class _FrameTopology(NamedTuple):
    """Real-atom topology in the order used by trajectory frames."""

    positions: np.ndarray
    symbols: np.ndarray
    atom_names: np.ndarray
    atom_types: np.ndarray
    masses: np.ndarray
    charges: np.ndarray
    chain_ids: np.ndarray
    residue_names: np.ndarray
    residue_ids: np.ndarray
    ligand_mask: np.ndarray
    bonds: np.ndarray

    @property
    def atom_count(self) -> int:
        return len(self.symbols)


def _frame_topology(prepared: _TopologyArrays) -> _TopologyArrays | _FrameTopology:
    """Drop massless sites and remap bonds without altering the prepared input."""
    prepared.validate()
    parents = getattr(prepared, "virtual_site_parent_atoms", None)
    if parents is None or not len(parents):
        return prepared
    from mlx_atomistic.artifacts import _virtual_site_layout

    layout = _virtual_site_layout(vars(prepared))
    real_count = prepared.atom_count - len(parents)
    real = layout["permutation"][:real_count]
    bonds = layout["inverse"][prepared.bonds]
    return _FrameTopology(
        **{
            field: getattr(prepared, field)[real]
            for field in _FrameTopology._fields
            if field != "bonds"
        },
        bonds=bonds[np.all(bonds < real_count, axis=1)],
    )


class _SampledFrames(Protocol):
    """Columns shared by native trajectory records and lightweight notebook records."""

    sampled_positions: np.ndarray
    sampled_time: np.ndarray
    symbols: tuple[str, ...]
    cell: np.ndarray | None
    cell_history: np.ndarray | None
    metadata: dict


class OptionalTrajectoryDependencyError(RuntimeError):
    """Raised when an optional trajectory analysis dependency is unavailable."""


def _import_mdanalysis():
    try:
        import MDAnalysis as mda
    except ImportError as exc:
        msg = "MDAnalysis support requires the optional viz extra: uv sync --extra viz"
        raise OptionalTrajectoryDependencyError(msg) from exc
    return mda


def _import_mdtraj():
    try:
        import mdtraj as md
    except ImportError as exc:
        msg = "MDTraj support requires the optional viz extra: uv sync --extra viz"
        raise OptionalTrajectoryDependencyError(msg) from exc
    return md


def load_mdanalysis_universe(
    topology_path: str | Path,
    trajectory_path: str | Path | None = None,
    **kwargs,
):
    """Load a topology/trajectory pair as an MDAnalysis Universe."""

    mda = _import_mdanalysis()
    if trajectory_path is None:
        return mda.Universe(str(topology_path), **kwargs)
    return mda.Universe(str(topology_path), str(trajectory_path), **kwargs)


def _topology_starts(
    prepared: _TopologyArrays | _FrameTopology,
) -> tuple[np.ndarray, np.ndarray]:
    """Mark contiguous chains and residues without sorting or merging reused IDs."""

    chain = np.r_[True, prepared.chain_ids[1:] != prepared.chain_ids[:-1]]
    residue = chain.copy()
    residue[1:] |= prepared.residue_ids[1:] != prepared.residue_ids[:-1]
    residue[1:] |= prepared.residue_names[1:] != prepared.residue_names[:-1]
    return chain, residue


def _mdanalysis_topology(mda, prepared: _TopologyArrays):
    prepared = _frame_topology(prepared)
    chain, residue = _topology_starts(prepared)
    universe = mda.Universe.empty(
        prepared.atom_count,
        n_residues=int(residue.sum()),
        n_segments=int(chain.sum()),
        atom_resindex=np.cumsum(residue) - 1,
        residue_segindex=np.cumsum(chain[residue]) - 1,
    )
    for name, values in (
        ("ids", np.arange(1, prepared.atom_count + 1)),
        ("names", prepared.atom_names),
        ("types", prepared.atom_types),
        ("elements", prepared.symbols),
        ("masses", prepared.masses.copy()),
        ("charges", prepared.charges.copy()),
        ("chainIDs", prepared.chain_ids),
        ("segids", prepared.chain_ids[chain]),
        ("resnames", prepared.residue_names[residue]),
        ("resids", prepared.residue_ids[residue]),
        ("resnums", prepared.residue_ids[residue]),
        ("record_types", np.where(prepared.ligand_mask, "HETATM", "ATOM")),
        ("bonds", prepared.bonds),
    ):
        universe.add_TopologyAttr(name, values)
    return universe


def mdtraj_topology_from_prepared(prepared: _TopologyArrays):
    """Build an MDTraj topology in prepared atom order, including the explicit bonds."""

    md = _import_mdtraj()
    prepared = _frame_topology(prepared)
    chain_start, residue_start = _topology_starts(prepared)
    topology = md.Topology()
    for i, symbol in enumerate(prepared.symbols):
        if chain_start[i]:
            chain = topology.add_chain(chain_id=str(prepared.chain_ids[i]))
        if residue_start[i]:
            residue = topology.add_residue(
                str(prepared.residue_names[i]), chain, resSeq=int(prepared.residue_ids[i])
            )
        try:
            element = md.element.get_by_symbol(str(symbol))
        except KeyError as exc:
            msg = f"MDTraj does not recognize element {symbol!r} at atom index {i}"
            raise ValueError(msg) from exc
        topology.add_atom(str(prepared.atom_names[i]), element, residue, serial=i + 1)
    for left, right in prepared.bonds:
        topology.add_bond(topology.atom(int(left)), topology.atom(int(right)))
    return topology


def _coordinates(positions_angstrom: np.ndarray, atom_count: int) -> np.ndarray:
    coordinates = np.asarray(positions_angstrom)
    if coordinates.ndim != 3 or coordinates.shape[2] != 3 or not len(coordinates):
        msg = "positions_angstrom must have shape (n_frames, n_atoms, 3) with at least one frame"
        raise ValueError(msg)
    if coordinates.shape[1] != atom_count:
        msg = (
            "topology atom count does not match trajectory atom count: "
            f"{atom_count} != {coordinates.shape[1]}"
        )
        raise ValueError(msg)
    # Both readers let callers edit coordinates. Never alias retained simulation frames.
    coordinates = coordinates.astype(np.float32, order="C", copy=True)
    if not np.isfinite(coordinates.min()) or not np.isfinite(coordinates.max()):
        raise ValueError("positions_angstrom must be finite")
    return coordinates


def _frame_times(
    count: int, time_ps: np.ndarray | None, dt_ps: float | None, *, uniform: bool
) -> tuple[np.ndarray, float]:
    dt = 1.0 if dt_ps is None else float(dt_ps)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt_ps must be finite and positive")
    if time_ps is None:
        return np.arange(count, dtype=np.float64) * dt, dt
    source = np.asarray(time_ps)
    times = source.astype(np.float64)
    if times.shape != (count,) or not np.isfinite(times).all():
        raise ValueError("time_ps must contain one finite time per frame")
    if np.any(np.diff(times) <= 0):
        raise ValueError("time_ps must be strictly increasing")
    if count > 1 and (uniform or dt_ps is not None):
        if dt_ps is None:
            dt = float((times[-1] - times[0]) / (count - 1))
        expected = times[0] + np.arange(count) * dt
        # Sampled float32 times can differ by a rounding unit from the ideal grid.
        spacing = np.spacing(source if source.dtype.kind == "f" else times)
        tolerance = np.maximum(np.abs(spacing), dt * 1e-7)
        if np.any(np.abs(times - expected) > tolerance):
            msg = "time_ps must be uniformly spaced for MDAnalysis or when dt_ps is supplied"
            raise ValueError(msg)
    return times, dt


def _angstrom_scale(units: dict) -> float:
    unit = units.get("coordinates") or units.get("length") or "angstrom"
    if unit == "angstrom_like_reduced":
        return 1.0
    return MDUnitSystem(coordinates=unit).coordinate_scale_to_angstrom


def _dimensions(
    topology: str | Path | _TopologyArrays, cell_angstrom: np.ndarray | None, count: int
) -> np.ndarray | None:
    if cell_angstrom is None and not isinstance(topology, (str, PathLike)):
        cell_angstrom = topology.cell_matrix if topology.cell_matrix.size else topology.cell_lengths
        if not cell_angstrom.size:
            return None
        cell_angstrom = cell_angstrom * _angstrom_scale(topology.metadata.units)
    if cell_angstrom is None:
        return None
    cells = np.asarray(cell_angstrom, dtype=np.float64)
    if cells.shape == (3,):
        cells = np.diag(cells)
    if cells.shape == (3, 3):
        cells = cells[None, ...]
    elif cells.shape != (count, 3, 3):
        raise ValueError("cell_angstrom must have shape (3,), (3, 3) or (n_frames, 3, 3)")
    # Both libraries reconstruct a canonical box from lengths and angles. A
    # rotated box would silently change the images of the unrotated coordinates.
    if (
        not np.isfinite(cells).all()
        or np.any(np.diagonal(cells, axis1=1, axis2=2) <= 0)
        or np.any(np.triu(cells, 1) != 0)
    ):
        msg = "cell_angstrom must be finite and lower triangular with positive diagonal"
        raise ValueError(msg)
    lengths = np.linalg.norm(cells, axis=2)
    unit = cells / lengths[:, :, None]
    cosines = (unit[:, [1, 2, 0]] * unit[:, [2, 0, 1]]).sum(axis=2)
    angles = np.degrees(np.arccos(np.clip(cosines, -1, 1)))
    return np.broadcast_to(np.column_stack((lengths, angles)), (count, 6)).astype(np.float32)


def mdanalysis_universe_from_arrays(
    topology_path: str | Path | _TopologyArrays,
    positions_angstrom: np.ndarray,
    *,
    time_ps: np.ndarray | None = None,
    dt_ps: float | None = None,
    cell_angstrom: np.ndarray | None = None,
):
    """Attach independent frames to a prepared system or an explicit topology file.

    MDAnalysis requires evenly spaced frames. The first time may be nonzero.
    Supply three box lengths, a lower-triangular row-vector matrix or one such
    matrix per frame. The prepared box is the default when available.
    """

    mda = _import_mdanalysis()
    universe = (
        _mdanalysis_topology(mda, topology_path)
        if not isinstance(topology_path, (str, PathLike))
        else mda.Universe(str(topology_path))
    )
    coordinates = _coordinates(positions_angstrom, len(universe.atoms))
    times, dt = _frame_times(len(coordinates), time_ps, dt_ps, uniform=True)
    universe.load_new(
        coordinates,
        order="fac",
        dt=dt,
        time_offset=float(times[0]),
        dimensions=_dimensions(topology_path, cell_angstrom, len(coordinates)),
    )
    return universe


def mdtraj_trajectory_from_arrays(
    topology_path: str | Path | _TopologyArrays,
    positions_angstrom: np.ndarray,
    *,
    time_ps: np.ndarray | None = None,
    dt_ps: float | None = None,
    cell_angstrom: np.ndarray | None = None,
):
    """Build an MDTraj trajectory from Angstrom positions and optional periodic cells.

    Supply a prepared system or an explicit topology file. Cells follow the same
    conventions as `mdanalysis_universe_from_arrays`. MDTraj supports irregular
    frame times when `time_ps` is supplied without `dt_ps`.
    """

    md = _import_mdtraj()
    topology = (
        mdtraj_topology_from_prepared(topology_path)
        if not isinstance(topology_path, (str, PathLike))
        else md.load(str(topology_path)).topology
    )
    xyz = _coordinates(positions_angstrom, topology.n_atoms)
    xyz /= 10.0
    times, _ = _frame_times(len(xyz), time_ps, dt_ps, uniform=False)
    dimensions = _dimensions(topology_path, cell_angstrom, len(xyz))
    return md.Trajectory(
        xyz=xyz,
        topology=topology,
        time=times,
        unitcell_lengths=None if dimensions is None else dimensions[:, :3] / 10.0,
        unitcell_angles=None if dimensions is None else dimensions[:, 3:],
    )


def _record_arrays(
    topology: str | Path | _TopologyArrays, record: _SampledFrames
) -> tuple[np.ndarray, np.ndarray | None]:
    units = {}
    if not isinstance(topology, (str, PathLike)):
        if record.symbols:
            symbols = topology.symbols
            if len(symbols) != len(record.symbols):
                symbols = _frame_topology(topology).symbols
            if tuple(symbols) != record.symbols:
                raise ValueError("prepared system symbols do not match trajectory symbols")
        units = topology.metadata.units
    cell = record.cell
    if record.cell_history is not None and record.cell_history.size:
        if record.cell_history.shape != (len(record.sampled_positions), 3, 3):
            raise ValueError("cell_history must have shape (n_frames, 3, 3)")
        cell = record.cell_history
    scale = _angstrom_scale(record.metadata.get("units") or units)
    if scale == 1.0:
        return record.sampled_positions, cell
    return record.sampled_positions * scale, None if cell is None else cell * scale


def trajectory_record_to_mdanalysis(
    topology_path: str | Path | _TopologyArrays,
    record: _SampledFrames,
):
    """Convert a native MLX trajectory record into an MDAnalysis Universe."""

    positions, cell = _record_arrays(topology_path, record)
    return mdanalysis_universe_from_arrays(
        topology_path,
        positions,
        time_ps=record.sampled_time,
        cell_angstrom=cell,
    )


def trajectory_record_to_mdtraj(
    topology_path: str | Path | _TopologyArrays,
    record: _SampledFrames,
):
    """Convert native positions and periodic cells to MDTraj's nanometer convention."""

    positions, cell = _record_arrays(topology_path, record)
    return mdtraj_trajectory_from_arrays(
        topology_path,
        positions,
        time_ps=record.sampled_time,
        cell_angstrom=cell,
    )


class _StreamingXTCReporter:
    """Write one frame at a time without staging topology files or trajectory arrays."""

    _needs_energy_by_term = False

    def __init__(self, path: str | Path, prepared: _TopologyArrays, *, n_atoms: int):
        self._writer = _import_mdtraj().formats.XTCTrajectoryFile
        self._path = Path(path)
        self._scale = np.float32(_angstrom_scale(prepared.metadata.units) / 10.0)
        self._xyz = np.empty((1, n_atoms, 3), dtype=np.float32)
        self._box = np.zeros((1, 3, 3), dtype=np.float32)
        self._time = np.empty(1, dtype=np.float32)
        self._step = np.empty(1, dtype=np.int32)

    def __enter__(self):
        if not self._path.parent.is_dir():
            self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self._writer(str(self._path), mode="w")
        return self

    def __exit__(self, *exc):
        self._file.close()

    def __call__(self, event: ReporterEvent) -> None:
        if event.event_type != "sample":
            return
        np.multiply(np.asarray(event.state.positions), self._scale, out=self._xyz[0])
        if event.cell is None:
            self._box.fill(0)
        else:
            np.multiply(np.asarray(event.cell.matrix), self._scale, out=self._box[0])
        self._time[0] = event.time
        self._step[0] = event.step
        self._file.write(self._xyz, time=self._time, step=self._step, box=self._box)


def write_mdtraj_trajectory(
    topology_path: str | Path | _TopologyArrays,
    record: _SampledFrames,
    trajectory_path: str | Path,
    *,
    file_format: str | None = None,
) -> Path:
    """Write a native MLX trajectory record through MDTraj.

    Supported output formats are DCD and XTC. `trajectory_record_to_mdtraj`
    converts lengths to nanometers before writing.
    """

    output_path = Path(trajectory_path)
    suffix = output_path.suffix.lower().lstrip(".")
    selected_format = (file_format or suffix).lower()
    trajectory = trajectory_record_to_mdtraj(topology_path, record)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if selected_format == "dcd":
        trajectory.save_dcd(str(output_path))
    elif selected_format == "xtc":
        trajectory.save_xtc(str(output_path))
    else:
        msg = f"unsupported trajectory output format {selected_format!r}; expected dcd or xtc"
        raise ValueError(msg)
    return output_path


__all__ = [
    "OptionalTrajectoryDependencyError",
    "load_mdanalysis_universe",
    "mdanalysis_universe_from_arrays",
    "mdtraj_topology_from_prepared",
    "mdtraj_trajectory_from_arrays",
    "trajectory_record_to_mdanalysis",
    "trajectory_record_to_mdtraj",
    "write_mdtraj_trajectory",
]
