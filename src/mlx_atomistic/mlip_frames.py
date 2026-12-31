"""Labeled structures for training interatomic potentials on graphs.

`MLIPDataset` holds frames of one atom count in rectangular arrays. The frames of this module
can differ in atom count, elements, and periodicity. Energies are in eV, lengths in Angstrom.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_atomistic.mlip_graph import _host_cell, _periodic_axes, build_candidate_graph
from mlx_atomistic.mlip_train import (
    _ENERGY_ALIASES,
    _ENERGY_TO_KJ_MOL,
    _LENGTH_ALIASES,
    _LENGTH_TO_ANGSTROM,
    MLIPDataset,
    _normalize_unit,
    _parse_atomic_numbers,
    _require_f64,
    _require_float,
    _set_frozen,
    _solve_reference_energies,
)

_HEADER_ITEM = re.compile(r"""([^\s=]+)=(?:"([^"]*)"|'([^']*)'|(\S+))""")
# The core package must not import the tables of the preparation and quantum chemistry layers.
_SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se "
    "Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb "
    "Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm "
    "Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
)
_TRUE, _FALSE = {"T", "TRUE", "1"}, {"F", "FALSE", "0"}


@dataclass(frozen=True)
class LabeledFrame:
    """One structure with its energy and forces.

    Attributes:
        atomic_numbers: Atomic number of each atom, shape ``(N,)``.
        positions: Positions in Angstrom, shape ``(N, 3)``.
        energy: Total energy in eV.
        forces: Forces in eV/Angstrom, shape ``(N, 3)``.
        group: Name of the trajectory or other source that the frame belongs to. Frames of one
            group are correlated, so `split_frames` never separates them.
        cell: Row-vector cell in Angstrom, or ``None`` for a molecule.
        pbc: Periodicity of each axis. The default is periodic along all axes with a cell.
        weight: Factor of this frame in the loss.
    """

    atomic_numbers: np.ndarray
    positions: np.ndarray
    energy: float
    forces: np.ndarray
    group: str
    cell: np.ndarray | None = None
    pbc: tuple[bool, bool, bool] | None = None
    weight: float = 1.0

    def __post_init__(self) -> None:
        """Copy the arrays in FP64 and check them."""

        numbers = _parse_atomic_numbers(self.atomic_numbers)
        if numbers.ndim != 1:
            raise ValueError("atomic_numbers must be a vector")
        if not isinstance(self.group, str) or not self.group.strip():
            raise ValueError("group must be a non-blank string")
        shape = (numbers.size, 3)
        pbc = (self.cell is not None,) * 3 if self.pbc is None else self.pbc
        pbc = tuple(bool(axis) for axis in _periodic_axes(pbc))
        cell = None if self.cell is None else _require_f64(self.cell, "cell", (3, 3))
        _host_cell(cell, pbc)
        values = {
            "atomic_numbers": numbers,
            "positions": _require_f64(self.positions, "positions", shape),
            "forces": _require_f64(self.forces, "forces", shape),
            "cell": cell,
        }
        for array in values.values():
            if array is not None:
                array.setflags(write=False)
        _set_frozen(
            self,
            **values,
            energy=_require_float(self.energy, "energy"),
            pbc=pbc,
            weight=_require_float(self.weight, "weight", nonneg=True),
        )

    def structure_digest(self) -> str:
        """Return a SHA-256 digest of the elements, positions, cell and periodicity."""

        digest = hashlib.sha256(self.atomic_numbers.astype("<i4").tobytes())
        digest.update(bytes(self.pbc))
        for array in (self.positions, self.cell):
            digest.update(b"-" if array is None else array.astype("<f8").tobytes())
        return digest.hexdigest()


def frames_from_dataset(dataset: MLIPDataset) -> list[LabeledFrame]:
    """Convert a rectangular dataset of any unit to frames.

    Args:
        dataset: Dataset with one atom count.

    Returns:
        One frame for each entry, in the same order and with the same groups.
    """

    converted = dataset.convert_units(length_unit="angstrom", energy_unit="eV")
    numbers = converted.atomic_numbers_matrix()
    return [
        LabeledFrame(
            atomic_numbers=numbers[index],
            positions=converted.positions[index],
            energy=float(converted.energies[index]),
            forces=converted.forces[index],
            group=str(converted.group_ids[index]),
            cell=None if converted.cells is None else converted.cells[index],
        )
        for index in range(len(converted))
    ]


def read_extxyz(
    path: str | Path,
    *,
    length_unit: str,
    energy_unit: str,
    energy_key: str = "energy",
    forces_key: str = "forces",
    group_key: str | None = None,
) -> list[LabeledFrame]:
    """Read labeled structures from an extended XYZ file.

    The format does not record units, so both are required. The unit of the forces is the energy
    unit divided by the length unit.

    Args:
        path: File to read.
        length_unit: ``"angstrom"``, ``"bohr"`` or ``"nm"``.
        energy_unit: ``"eV"``, ``"hartree"``, ``"kJ/mol"`` or ``"kcal/mol"``.
        energy_key: Name of the total energy in the comment line.
        forces_key: Name of the force columns.
        group_key: Name in the comment line that identifies the trajectory of a frame. Without
            it, the file is one group with the name of the file.

    Returns:
        The frames in file order.

    Raises:
        ValueError: If a unit is unknown or a frame is incomplete. The message names the frame.
    """

    source = Path(path)
    length = _LENGTH_TO_ANGSTROM[_normalize_unit(length_unit, _LENGTH_ALIASES, "length_unit")]
    energy = _ENERGY_TO_KJ_MOL[_normalize_unit(energy_unit, _ENERGY_ALIASES, "energy_unit")]
    energy /= _ENERGY_TO_KJ_MOL["eV"]
    frames = []
    with source.open(encoding="utf-8") as file:
        while line := file.readline():
            if not line.strip():
                continue
            try:
                header = file.readline()
                rows = [file.readline().split() for _ in range(int(line))]
                info = {key: a or b or c for key, a, b, c in _HEADER_ITEM.findall(header)}
                numbers, columns = _read_columns(info.get("Properties", ""), rows, forces_key)
                if energy_key not in info:
                    raise ValueError(f"the comment line has no {energy_key!r}")
                if group_key is not None and group_key not in info:
                    raise ValueError(f"the comment line has no {group_key!r}")
                cell = None
                if "Lattice" in info:
                    cell = np.array(info["Lattice"].split(), dtype=np.float64).reshape(3, 3)
                    cell *= length
                frames.append(
                    LabeledFrame(
                        atomic_numbers=numbers,
                        positions=columns["pos"] * length,
                        energy=float(info[energy_key]) * energy,
                        forces=columns[forces_key] * (energy / length),
                        group=source.stem if group_key is None else info[group_key],
                        cell=cell,
                        pbc=_read_flags(info["pbc"]) if "pbc" in info else None,
                    )
                )
            except ValueError as error:
                raise ValueError(f"{source}, frame {len(frames)}: {error}") from error
    if not frames:
        raise ValueError(f"{source} holds no frames")
    return frames


def _read_columns(
    properties: str, rows: Sequence[Sequence[str]], forces_key: str
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return the atomic numbers and the position and force columns of one frame."""

    parts = properties.split(":")
    if len(parts) % 3 or len(parts) < 3:
        raise ValueError(f"invalid Properties {properties!r}")
    start, places = 0, {}
    for name, _, count in zip(*[iter(parts)] * 3, strict=True):
        places[name] = slice(start, start + int(count))
        start += int(count)
    if any(len(row) != start for row in rows) or not rows:
        raise ValueError(f"every atom line must have {start} columns")
    columns = {}
    for name in ("pos", forces_key):
        if name not in places or places[name].stop - places[name].start != 3:
            raise ValueError(f"Properties has no three columns {name!r}")
        columns[name] = np.array([row[places[name]] for row in rows], dtype=np.float64)
    if "species" in places:
        symbols = [row[places["species"].start] for row in rows]
        known = _SYMBOLS.split()
        if unknown := sorted(set(symbols) - set(known)):
            raise ValueError(f"unknown elements {unknown}")
        numbers = np.array([known.index(symbol) + 1 for symbol in symbols])
    elif "Z" in places:
        numbers = np.array([int(row[places["Z"].start]) for row in rows])
    else:
        raise ValueError("Properties has neither 'species' nor 'Z'")
    return numbers, columns


def _read_flags(text: str) -> tuple[bool, ...]:
    flags = [item.upper() for item in text.split()]
    if len(flags) != 3 or not set(flags) <= _TRUE | _FALSE:
        raise ValueError(f"invalid pbc {text!r}")
    return tuple(flag in _TRUE for flag in flags)


def split_frames(
    frames: Sequence[LabeledFrame],
    *,
    validation_groups: Iterable[str] | None = None,
    validation_fraction: float | None = None,
    seed: int = 0,
) -> tuple[list[LabeledFrame], list[LabeledFrame]]:
    """Split frames into a training and a validation set without separating a group.

    Give the validation groups by name, or give a fraction. The fraction draws whole groups in
    random order until they hold at least this part of all frames.

    Args:
        frames: Frames of at least two groups.
        validation_groups: Names of the groups for validation.
        validation_fraction: Fraction of the frames for validation.
        seed: Seed of the random order.

    Returns:
        Training frames and validation frames, both in their original order.

    Raises:
        ValueError: If a set would be empty, a name is unknown, or the same structure occurs in
            both sets.
    """

    if (validation_groups is None) == (validation_fraction is None):
        raise ValueError("give either validation_groups or validation_fraction")
    names = list(dict.fromkeys(frame.group for frame in frames))
    if validation_groups is None:
        fraction = _require_float(validation_fraction, "validation_fraction", positive=True)
        held: set[str] = set()
        count = 0
        for index in np.random.default_rng(seed).permutation(len(names)):
            if count >= fraction * len(frames):
                break
            held.add(names[index])
            count += sum(frame.group == names[index] for frame in frames)
    else:
        held = {validation_groups} if isinstance(validation_groups, str) else set(validation_groups)
        if unknown := sorted(held - set(names)):
            raise ValueError(f"unknown groups {unknown}")
    training = [frame for frame in frames if frame.group not in held]
    validation = [frame for frame in frames if frame.group in held]
    if not training or not validation:
        raise ValueError(
            f"the split leaves one set empty, because the frames have the groups {names[:10]}. "
            "Name the trajectory of each frame, for example with group_key in read_extxyz"
        )
    seen = {frame.structure_digest() for frame in training}
    if repeated := sorted({f.group for f in validation if f.structure_digest() in seen}):
        raise ValueError(f"structures of the validation groups {repeated} are also in training")
    return training, validation


@dataclass(frozen=True)
class FrameStatistics:
    """Numbers that normalize a model for a set of frames.

    Attributes:
        elements: Atomic numbers that occur, in increasing order.
        reference_energies: Energy of an isolated atom of each element in eV.
        scale: Root mean square of the force components in eV/Angstrom.
        shift: Mean energy of an atom in eV after subtracting the reference energies.
        cutoff: Largest neighbor distance in Angstrom.
        mean_neighbors: Mean number of neighbors of an atom within the cutoff, at least one.
    """

    elements: tuple[int, ...]
    reference_energies: tuple[float, ...]
    scale: float
    shift: float
    cutoff: float
    mean_neighbors: float

    def settings(self) -> dict[str, Any]:
        """Return the values by name. `mlx_atomistic.mace.MACEConfig` accepts all of them."""

        return asdict(self)


def frame_statistics(
    frames: Sequence[LabeledFrame],
    *,
    cutoff: float,
    reference_energies: Mapping[int, float] | None = None,
) -> FrameStatistics:
    """Collect the numbers that normalize a model from training frames, in FP64.

    Args:
        frames: Training frames. Leave out the validation frames.
        cutoff: Largest neighbor distance of the model in Angstrom.
        reference_energies: Energy of an isolated atom in eV for each atomic number, computed
            with the method of the training data. Without it, a least-squares fit of the
            energies to the composition replaces them.

    Returns:
        The statistics.

    Raises:
        ValueError: If there are no frames, an energy is missing, or all forces are zero.
    """

    if not frames:
        raise ValueError("at least one frame is needed")
    elements = tuple(sorted({int(z) for frame in frames for z in np.unique(frame.atomic_numbers)}))
    counts = np.array([[np.sum(f.atomic_numbers == z) for z in elements] for f in frames], float)
    energies = np.array([frame.energy for frame in frames])
    if reference_energies is None:
        references = _solve_reference_energies(counts, energies)
    else:
        if missing := sorted(set(elements) - set(reference_energies)):
            raise ValueError(f"reference_energies has no value for elements {missing}")
        references = np.array([float(reference_energies[z]) for z in elements])
    forces = np.concatenate([frame.forces for frame in frames])
    scale = float(np.sqrt(np.mean(forces**2)))
    if scale == 0.0:
        raise ValueError("all forces are zero, so they cannot set the scale of the model")
    edges = 0
    for f in frames:
        graph = build_candidate_graph(f.positions, f.cell, cutoff=cutoff, skin=0.0, pbc=f.pbc)
        edges += int(mx.sum(graph.mask).item())
    return FrameStatistics(
        elements=elements,
        reference_energies=tuple(references.tolist()),
        scale=scale,
        shift=float(np.mean((energies - counts @ references) / counts.sum(axis=1))),
        cutoff=float(cutoff),
        mean_neighbors=max(edges / counts.sum(), 1.0),
    )


__all__ = [
    "FrameStatistics",
    "LabeledFrame",
    "frame_statistics",
    "frames_from_dataset",
    "read_extxyz",
    "split_frames",
]
