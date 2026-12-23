"""Pure-MLX trainable interatomic potentials, grouped datasets, and ensembles.

This module provides a self-contained MLX workflow for training, inspecting,
and evaluating atomistic machine-learning potentials without external ML
frameworks or external simulation engines. It includes:

- ``MLIPDataset`` with CODATA 2018 unit conversion, trajectory-grouped splits
  that prevent consecutive-frame leakage, warmup step filtering, and FP64
  rank-aware atomic reference energy fitting.
- ``BehlerParrinelloMLP`` implementing per-species radial and angular symmetry
  functions (Gaussian ``G2``/``G4`` or Chebyshev polynomial basis), one MLP per
  atomic species with exact FP32 Metal matrix products, full per-atom energy
  and activation inspection, and safetensors serialization.
- ``DirectForceMLP`` implementing a compact multi-body equivariant direct-force
  model with exact zero net force and non-zero curl for conservative versus
  non-conservative diagnostics.
- ``train_mlip`` and ``evaluate_mlip`` supporting energy and force training,
  warm-start continuation, step-indexed weight snapshots, and both MAE and
  per-component RMSE metrics.
- ``MLIPEnsemble`` for multi-model uncertainty quantification across single or
  batched molecular geometries.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils as mutils
import numpy as np

from mlx_atomistic._metal_precision import linear_fp32
from mlx_atomistic.core import Cell, _bounded_metal_limit_bytes, as_mx_array
from mlx_atomistic.mlip import MLIPForceTerm, MLIPGraph

# CODATA 2018 physical conversion constants.
BOHR_TO_ANGSTROM: float = 0.529177210903
HARTREE_TO_KJ_MOL: float = 2625.4996394798254
EV_TO_KJ_MOL: float = 96.48533212331002
KCAL_TO_KJ_MOL: float = 4.184

_LENGTH_UNIT_ALIASES: dict[str, str] = {
    "angstrom": "angstrom",
    "bohr": "bohr",
    "nm": "nm",
}
_LENGTH_TO_ANGSTROM: dict[str, float] = {
    "angstrom": 1.0,
    "bohr": BOHR_TO_ANGSTROM,
    "nm": 10.0,
}

_ENERGY_UNIT_ALIASES: dict[str, str] = {
    "kj/mol": "kJ/mol",
    "hartree": "hartree",
    "ev": "eV",
    "kcal/mol": "kcal/mol",
}
_ENERGY_TO_KJ_MOL: dict[str, float] = {
    "kJ/mol": 1.0,
    "hartree": HARTREE_TO_KJ_MOL,
    "eV": EV_TO_KJ_MOL,
    "kcal/mol": KCAL_TO_KJ_MOL,
}

_ELEMENT_SYMBOLS: tuple[str, ...] = (
    "",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
    "Rf",
    "Db",
    "Sg",
    "Bh",
    "Hs",
    "Mt",
    "Ds",
    "Rg",
    "Cn",
    "Nh",
    "Fl",
    "Mc",
    "Lv",
    "Ts",
    "Og",
)
_SYMBOL_TO_Z: dict[str, int] = {
    symbol: z for z, symbol in enumerate(_ELEMENT_SYMBOLS) if z > 0
}

_SAFETENSORS_FORMAT_TAG = "mlx_atomistic.behler_parrinello.v1"
_ANGULAR_CHUNK_THRESHOLD = 64
_ANGULAR_CHUNK_SIZE = 16


def _normalize_length_unit(unit: str) -> str:
    if not isinstance(unit, str):
        raise ValueError(f"length_unit must be a string, got {unit!r}")
    normalized = _LENGTH_UNIT_ALIASES.get(unit.strip().lower())
    if normalized is None:
        supported = sorted(_LENGTH_TO_ANGSTROM)
        raise ValueError(f"unsupported length_unit {unit!r}, expected one of {supported}")
    return normalized


def _normalize_energy_unit(unit: str) -> str:
    if not isinstance(unit, str):
        raise ValueError(f"energy_unit must be a string, got {unit!r}")
    normalized = _ENERGY_UNIT_ALIASES.get(unit.strip().lower())
    if normalized is None:
        supported = sorted(_ENERGY_TO_KJ_MOL)
        raise ValueError(f"unsupported energy_unit {unit!r}, expected one of {supported}")
    return normalized


def _parse_atomic_number_scalar(value: object) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"atomic number cannot be a boolean: {value!r}")
    if isinstance(value, (int, np.integer)):
        z = int(value)
        if z < 1 or z > 118:
            raise ValueError(f"atomic number must lie in [1, 118], got {z}")
        return z
    if isinstance(value, (bytes, np.bytes_)):
        text = value.decode("utf-8").strip()
    elif isinstance(value, (str, np.str_)):
        text = str(value).strip()
    else:
        raise ValueError(f"unsupported atomic species entry: {value!r}")
    if not text:
        raise ValueError("atomic species symbol must not be empty")
    if text.isdigit():
        z = int(text)
        if z < 1 or z > 118:
            raise ValueError(f"atomic number must lie in [1, 118], got {z}")
        return z
    symbol = text[0].upper() + text[1:].lower()
    z_lookup = _SYMBOL_TO_Z.get(symbol)
    if z_lookup is None:
        raise ValueError(f"unknown element symbol {text!r}")
    return z_lookup


def _parse_atomic_numbers(values: Sequence[Any] | np.ndarray | mx.array) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim not in (1, 2) or arr.size == 0:
        raise ValueError("atomic_numbers must be a nonempty 1D or 2D array")
    if arr.dtype == np.bool_:
        raise ValueError("atomic_numbers must not be boolean")
    if np.issubdtype(arr.dtype, np.integer):
        out = np.asarray(arr, dtype=np.int32)
        if np.any((out < 1) | (out > 118)):
            raise ValueError("atomic_numbers must lie in [1, 118]")
        return out.copy()
    if np.issubdtype(arr.dtype, np.floating):
        raise ValueError("atomic_numbers must be integers or element symbols, not floats")
    parsed = np.array(
        [_parse_atomic_number_scalar(item) for item in arr.reshape(-1)],
        dtype=np.int32,
    )
    return parsed.reshape(arr.shape)


def _require_positive_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return out


def _require_nonneg_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite nonnegative number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative, got {value!r}")
    return out


def _require_int(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    out = int(value)
    if out < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {out}")
    return out


@contextmanager
def _bounded_metal_cache() -> Iterator[None]:
    """Bound the MLX Metal buffer cache during GPU training and restore it."""

    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        yield
        return
    limit = _bounded_metal_limit_bytes(
        cap_bytes=1_000_000_000,
        fraction=0.10,
        floor_bytes=128_000_000,
    )
    previous = mx.set_cache_limit(limit)
    try:
        yield
    finally:
        mx.set_cache_limit(previous)


@dataclass(frozen=True)
class MLIPDataset:
    """Trajectory-grouped atomistic dataset in float64 precision.

    Every frame carries an explicit ``group_ids`` trajectory label so train and
    validation splits can keep entire trajectories disjoint and prevent
    consecutive-frame leakage.

    Attributes:
        atomic_numbers: Atomic numbers in int32, shape ``(n_atoms,)`` for fixed
            composition or ``(n_frames, n_atoms)`` for per-frame compositions.
        positions: Cartesian coordinates in float64, shape ``(n_frames, n_atoms, 3)``.
        energies: Total potential energies in float64, shape ``(n_frames,)``.
        forces: Atomic forces in float64, shape ``(n_frames, n_atoms, 3)``.
        group_ids: Per-frame trajectory or run identifier strings, shape ``(n_frames,)``.
        step_indices: Optional per-frame step index within each trajectory,
            shape ``(n_frames,)`` in int64.
        cells: Optional per-frame periodic cell matrices in float64, shape
            ``(n_frames, 3, 3)``.
        length_unit: Length unit of ``positions``, ``cells``, and force
            denominators. One of ``"angstrom"``, ``"bohr"``, or ``"nm"``.
        energy_unit: Energy unit of ``energies`` and force numerators. One of
            ``"kJ/mol"``, ``"hartree"``, ``"eV"``, or ``"kcal/mol"``.
    """

    atomic_numbers: np.ndarray
    positions: np.ndarray
    energies: np.ndarray
    forces: np.ndarray
    group_ids: np.ndarray
    step_indices: np.ndarray | None = None
    cells: np.ndarray | None = None
    length_unit: str = "angstrom"
    energy_unit: str = "kJ/mol"

    def __post_init__(self) -> None:
        length_unit = _normalize_length_unit(self.length_unit)
        energy_unit = _normalize_energy_unit(self.energy_unit)

        positions = np.array(self.positions, dtype=np.float64, copy=True)
        if positions.ndim != 3 or positions.shape[0] < 1 or positions.shape[1] < 1:
            raise ValueError("positions must have shape (n_frames, n_atoms, 3) with >= 1 frame")
        if positions.shape[2] != 3:
            raise ValueError(f"positions last dimension must be 3, got {positions.shape}")
        if not np.all(np.isfinite(positions)):
            raise ValueError("positions must contain only finite values")

        n_frames, n_atoms, _ = positions.shape
        atomic_numbers = _parse_atomic_numbers(self.atomic_numbers)
        if atomic_numbers.ndim == 1:
            if atomic_numbers.shape != (n_atoms,):
                raise ValueError(
                    f"1D atomic_numbers shape {atomic_numbers.shape} does not match "
                    f"n_atoms={n_atoms}"
                )
        elif atomic_numbers.shape != (n_frames, n_atoms):
            raise ValueError(
                f"2D atomic_numbers shape {atomic_numbers.shape} does not match "
                f"(n_frames, n_atoms)=({n_frames}, {n_atoms})"
            )

        energies = np.array(self.energies, dtype=np.float64, copy=True)
        if energies.shape != (n_frames,):
            raise ValueError(f"energies must have shape ({n_frames},), got {energies.shape}")
        if not np.all(np.isfinite(energies)):
            raise ValueError("energies must contain only finite values")

        forces = np.array(self.forces, dtype=np.float64, copy=True)
        if forces.shape != (n_frames, n_atoms, 3):
            raise ValueError(
                f"forces must have shape ({n_frames}, {n_atoms}, 3), got {forces.shape}"
            )
        if not np.all(np.isfinite(forces)):
            raise ValueError("forces must contain only finite values")

        raw_groups = np.asarray(self.group_ids)
        if raw_groups.ndim != 1 or raw_groups.shape != (n_frames,):
            raise ValueError(f"group_ids must have shape ({n_frames},), got {raw_groups.shape}")
        group_list = [str(item) for item in raw_groups.tolist()]
        if any(not item for item in group_list):
            raise ValueError("group_ids entries must be nonempty strings")
        group_ids = np.array(group_list, dtype=str)

        step_indices: np.ndarray | None
        if self.step_indices is None:
            step_indices = None
        else:
            raw_steps = np.asarray(self.step_indices)
            if (
                raw_steps.ndim != 1
                or raw_steps.shape != (n_frames,)
                or raw_steps.dtype == np.bool_
                or not np.issubdtype(raw_steps.dtype, np.integer)
            ):
                raise ValueError(f"step_indices must be an int array of shape ({n_frames},)")
            step_indices = np.array(raw_steps, dtype=np.int64, copy=True)

        cells: np.ndarray | None
        if self.cells is None:
            cells = None
        else:
            cells = np.array(self.cells, dtype=np.float64, copy=True)
            if cells.shape != (n_frames, 3, 3):
                raise ValueError(f"cells must have shape ({n_frames}, 3, 3), got {cells.shape}")
            if not np.all(np.isfinite(cells)):
                raise ValueError("cells must contain only finite values")

        for arr in (atomic_numbers, positions, energies, forces, group_ids):
            arr.setflags(write=False)
        if step_indices is not None:
            step_indices.setflags(write=False)
        if cells is not None:
            cells.setflags(write=False)

        object.__setattr__(self, "atomic_numbers", atomic_numbers)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "energies", energies)
        object.__setattr__(self, "forces", forces)
        object.__setattr__(self, "group_ids", group_ids)
        object.__setattr__(self, "step_indices", step_indices)
        object.__setattr__(self, "cells", cells)
        object.__setattr__(self, "length_unit", length_unit)
        object.__setattr__(self, "energy_unit", energy_unit)

    def __len__(self) -> int:
        """Return the number of frames in the dataset."""

        return int(self.positions.shape[0])

    @property
    def n_frames(self) -> int:
        """Number of frames stored in the dataset."""

        return int(self.positions.shape[0])

    @property
    def n_atoms(self) -> int:
        """Number of atoms per frame."""

        return int(self.positions.shape[1])

    @property
    def unique_groups(self) -> tuple[str, ...]:
        """Unique trajectory group IDs in first-appearance order."""

        return tuple(dict.fromkeys(self.group_ids.tolist()))

    @property
    def species(self) -> tuple[int, ...]:
        """Sorted unique atomic numbers present in the dataset."""

        return tuple(int(z) for z in np.unique(self.atomic_numbers))

    def atomic_numbers_matrix(self) -> np.ndarray:
        """Return atomic numbers broadcast to shape ``(n_frames, n_atoms)``."""

        if self.atomic_numbers.ndim == 2:
            return self.atomic_numbers
        return np.broadcast_to(self.atomic_numbers[None, :], (self.n_frames, self.n_atoms))

    def convert_units(
        self,
        *,
        length_unit: str = "angstrom",
        energy_unit: str = "kJ/mol",
    ) -> MLIPDataset:
        """Convert coordinates, cells, energies, and forces using CODATA 2018 factors.

        Args:
            length_unit: Target length unit (``"angstrom"``, ``"bohr"``, or ``"nm"``).
            energy_unit: Target energy unit (``"kJ/mol"``, ``"hartree"``, ``"eV"``,
                or ``"kcal/mol"``).

        Returns:
            A new ``MLIPDataset`` scaled consistently in float64.
        """

        dst_length = _normalize_length_unit(length_unit)
        dst_energy = _normalize_energy_unit(energy_unit)
        length_scale = _LENGTH_TO_ANGSTROM[self.length_unit] / _LENGTH_TO_ANGSTROM[dst_length]
        energy_scale = _ENERGY_TO_KJ_MOL[self.energy_unit] / _ENERGY_TO_KJ_MOL[dst_energy]
        force_scale = energy_scale / length_scale

        return MLIPDataset(
            atomic_numbers=self.atomic_numbers,
            positions=self.positions * length_scale,
            energies=self.energies * energy_scale,
            forces=self.forces * force_scale,
            group_ids=self.group_ids,
            step_indices=self.step_indices,
            cells=None if self.cells is None else self.cells * length_scale,
            length_unit=dst_length,
            energy_unit=dst_energy,
        )

    @classmethod
    def from_arrays(
        cls,
        atomic_numbers: Sequence[int | str] | np.ndarray,
        positions: np.ndarray,
        energies: np.ndarray,
        forces: np.ndarray,
        *,
        group_ids: Sequence[str] | np.ndarray | None = None,
        step_indices: Sequence[int] | np.ndarray | None = None,
        cells: np.ndarray | None = None,
        length_unit: str = "angstrom",
        energy_unit: str = "kJ/mol",
    ) -> MLIPDataset:
        """Build a dataset from in-memory arrays with an explicit default group label.

        Args:
            atomic_numbers: Atomic numbers or element symbols of shape ``(n_atoms,)``
                or ``(n_frames, n_atoms)``.
            positions: Cartesian positions of shape ``(n_frames, n_atoms, 3)``.
            energies: Potential energies of shape ``(n_frames,)``.
            forces: Atomic forces of shape ``(n_frames, n_atoms, 3)``.
            group_ids: Per-frame trajectory labels. Defaults to ``"run_0"`` for
                every frame when omitted.
            step_indices: Optional per-frame step indices. Defaults to
                ``0..n_frames-1`` when ``group_ids`` is omitted.
            cells: Optional periodic cells of shape ``(n_frames, 3, 3)``.
            length_unit: Input length unit. Defaults to ``"angstrom"``.
            energy_unit: Input energy unit. Defaults to ``"kJ/mol"``.

        Returns:
            Validated ``MLIPDataset`` instance.
        """

        pos_arr = np.asarray(positions, dtype=np.float64)
        if pos_arr.ndim != 3 or pos_arr.shape[0] < 1:
            raise ValueError("positions must have shape (n_frames, n_atoms, 3)")
        n_frames = pos_arr.shape[0]
        if group_ids is None:
            resolved_groups: Sequence[str] | np.ndarray = np.full(n_frames, "run_0")
            if step_indices is None:
                step_indices = np.arange(n_frames, dtype=np.int64)
        else:
            resolved_groups = group_ids
        return cls(
            atomic_numbers=np.asarray(atomic_numbers),
            positions=pos_arr,
            energies=np.asarray(energies, dtype=np.float64),
            forces=np.asarray(forces, dtype=np.float64),
            group_ids=np.asarray(resolved_groups),
            step_indices=None if step_indices is None else np.asarray(step_indices),
            cells=None if cells is None else np.asarray(cells, dtype=np.float64),
            length_unit=length_unit,
            energy_unit=energy_unit,
        )

    @classmethod
    def from_grouped_npz(
        cls,
        path: str | Path,
        *,
        run_prefixes: Sequence[str] | None = None,
        species_key: str = "kinds",
        positions_suffix: str = "_x",
        energy_suffix: str = "_E",
        forces_suffix: str = "_F",
        length_unit: str = "bohr",
        energy_unit: str = "hartree",
        target_length_unit: str = "angstrom",
        target_energy_unit: str = "kJ/mol",
    ) -> MLIPDataset:
        """Load a multi-trajectory ``.npz`` archive without pickle and convert units.

        Args:
            path: Path to the ``.npz`` file.
            run_prefixes: Explicit ordered trajectory prefixes to load. When
                ``None``, prefixes are discovered in archive order from keys
                matching ``positions_suffix``, ``energy_suffix``, and
                ``forces_suffix``.
            species_key: Archive key containing element symbols or atomic
                numbers of shape ``(n_atoms,)``.
            positions_suffix: Key suffix for positions arrays.
            energy_suffix: Key suffix for energy arrays.
            forces_suffix: Key suffix for force arrays.
            length_unit: Source length unit stored in the archive.
            energy_unit: Source energy unit stored in the archive.
            target_length_unit: Converted length unit for the returned dataset.
            target_energy_unit: Converted energy unit for the returned dataset.

        Returns:
            Combined ``MLIPDataset`` with per-run ``group_ids`` and per-run
            ``step_indices`` converted to target units.
        """

        npz_path = Path(path)
        with np.load(npz_path, allow_pickle=False) as archive:
            files = list(archive.files)
            file_set = set(files)
            if species_key not in file_set:
                raise ValueError(f"species key {species_key!r} not found in {npz_path}")
            atomic_numbers = _parse_atomic_numbers(archive[species_key])
            if atomic_numbers.ndim != 1:
                raise ValueError(f"{species_key!r} must be a 1D species array")

            if run_prefixes is None:
                prefixes: list[str] = []
                for key in files:
                    if not key.endswith(positions_suffix):
                        continue
                    prefix = key[: -len(positions_suffix)]
                    if not prefix:
                        continue
                    if (
                        f"{prefix}{energy_suffix}" in file_set
                        and f"{prefix}{forces_suffix}" in file_set
                    ):
                        prefixes.append(prefix)
                if not prefixes:
                    raise ValueError(
                        f"no grouped trajectories found in {npz_path} matching suffixes "
                        f"{positions_suffix!r}, {energy_suffix!r}, {forces_suffix!r}"
                    )
            else:
                prefixes = [str(prefix) for prefix in run_prefixes]
                if not prefixes or len(set(prefixes)) != len(prefixes):
                    raise ValueError("run_prefixes must be nonempty and unique")
                for prefix in prefixes:
                    for suffix in (positions_suffix, energy_suffix, forces_suffix):
                        key = f"{prefix}{suffix}"
                        if key not in file_set:
                            raise ValueError(f"missing required archive key {key!r}")

            pos_blocks: list[np.ndarray] = []
            ene_blocks: list[np.ndarray] = []
            frc_blocks: list[np.ndarray] = []
            group_blocks: list[np.ndarray] = []
            step_blocks: list[np.ndarray] = []
            for prefix in prefixes:
                pos = np.asarray(archive[f"{prefix}{positions_suffix}"], dtype=np.float64)
                ene = np.asarray(archive[f"{prefix}{energy_suffix}"], dtype=np.float64)
                frc = np.asarray(archive[f"{prefix}{forces_suffix}"], dtype=np.float64)
                if pos.ndim != 3 or pos.shape[1:] != (atomic_numbers.size, 3):
                    raise ValueError(
                        f"positions for {prefix!r} must have shape (T, {atomic_numbers.size}, 3), "
                        f"got {pos.shape}"
                    )
                n_steps = pos.shape[0]
                if ene.shape != (n_steps,):
                    raise ValueError(
                        f"energies for {prefix!r} must have shape ({n_steps},), got {ene.shape}"
                    )
                if frc.shape != pos.shape:
                    raise ValueError(
                        f"forces for {prefix!r} must have shape {pos.shape}, got {frc.shape}"
                    )
                pos_blocks.append(pos)
                ene_blocks.append(ene)
                frc_blocks.append(frc)
                group_blocks.append(np.full(n_steps, prefix))
                step_blocks.append(np.arange(n_steps, dtype=np.int64))

        dataset = cls(
            atomic_numbers=atomic_numbers,
            positions=np.concatenate(pos_blocks, axis=0),
            energies=np.concatenate(ene_blocks, axis=0),
            forces=np.concatenate(frc_blocks, axis=0),
            group_ids=np.concatenate(group_blocks, axis=0),
            step_indices=np.concatenate(step_blocks, axis=0),
            cells=None,
            length_unit=length_unit,
            energy_unit=energy_unit,
        )
        return dataset.convert_units(
            length_unit=target_length_unit,
            energy_unit=target_energy_unit,
        )

    def _subset(self, indices: np.ndarray) -> MLIPDataset:
        idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim != 1 or idx.size == 0:
            raise ValueError("dataset subset must select at least one frame")
        atomic_numbers = (
            self.atomic_numbers[idx] if self.atomic_numbers.ndim == 2 else self.atomic_numbers
        )
        return MLIPDataset(
            atomic_numbers=atomic_numbers,
            positions=self.positions[idx],
            energies=self.energies[idx],
            forces=self.forces[idx],
            group_ids=self.group_ids[idx],
            step_indices=None if self.step_indices is None else self.step_indices[idx],
            cells=None if self.cells is None else self.cells[idx],
            length_unit=self.length_unit,
            energy_unit=self.energy_unit,
        )

    def split_by_group(
        self,
        train_groups: Sequence[str],
        val_groups: Sequence[str],
    ) -> tuple[MLIPDataset, MLIPDataset]:
        """Split the dataset into disjoint training and validation trajectory groups.

        Args:
            train_groups: Trajectory group labels assigned to the training split.
            val_groups: Trajectory group labels assigned to the validation split.

        Returns:
            Tuple ``(train_dataset, val_dataset)`` with strictly disjoint
            trajectory groups.
        """

        train_list = [str(g) for g in train_groups]
        val_list = [str(g) for g in val_groups]
        if not train_list or not val_list:
            raise ValueError("train_groups and val_groups must both be nonempty")
        train_set = set(train_list)
        val_set = set(val_list)
        overlap = sorted(train_set & val_set)
        if overlap:
            raise ValueError(f"train_groups and val_groups must be disjoint, overlap: {overlap}")
        available = set(self.unique_groups)
        missing = sorted((train_set | val_set) - available)
        if missing:
            raise ValueError(f"unknown group(s) not present in dataset: {missing}")

        train_idx = np.flatnonzero(np.isin(self.group_ids, list(train_set)))
        val_idx = np.flatnonzero(np.isin(self.group_ids, list(val_set)))
        return self._subset(train_idx), self._subset(val_idx)

    def leave_one_group_out(
        self,
        groups: Sequence[str] | None = None,
    ) -> list[tuple[str, MLIPDataset, MLIPDataset]]:
        """Generate leave-one-trajectory-out cross-validation folds.

        Args:
            groups: Optional subset of trajectory group labels to include in
                cross-validation. Any unlisted group (such as a sealed final
                test run) is excluded from all folds. Defaults to all groups in
                the dataset.

        Returns:
            List of ``(held_out_group, train_dataset, val_dataset)`` tuples.
        """

        if groups is None:
            selected = list(self.unique_groups)
        else:
            selected = [str(g) for g in groups]
            if len(set(selected)) != len(selected):
                raise ValueError("groups must not contain duplicates")
            missing = sorted(set(selected) - set(self.unique_groups))
            if missing:
                raise ValueError(f"unknown group(s) not present in dataset: {missing}")
        if len(selected) < 2:
            raise ValueError("leave_one_group_out requires at least 2 groups")

        folds: list[tuple[str, MLIPDataset, MLIPDataset]] = []
        for held_out in selected:
            train_groups = [g for g in selected if g != held_out]
            train_ds, val_ds = self.split_by_group(train_groups, [held_out])
            folds.append((held_out, train_ds, val_ds))
        return folds

    def filter_by_step(self, min_step: int) -> MLIPDataset:
        """Keep frames whose per-trajectory step index is at least ``min_step``.

        Args:
            min_step: Inclusive minimum step index (for example to skip a
                shared initial warmup window).

        Returns:
            Filtered ``MLIPDataset`` containing only frames with
            ``step_indices >= min_step``.
        """

        min_step_int = _require_int(min_step, "min_step", minimum=0)
        if self.step_indices is None:
            raise ValueError("step_indices must be present to call filter_by_step")
        keep = np.flatnonzero(self.step_indices >= min_step_int)
        if keep.size == 0:
            raise ValueError(f"no frames remain with step_indices >= {min_step_int}")
        return self._subset(keep)


def fit_atomic_reference_energies(dataset: MLIPDataset) -> dict[int, float]:
    """Fit rank-aware per-species reference energies in float64.

    For single-stoichiometry datasets (rank-1 composition matrix), every
    present species receives the uniform per-atom baseline ``mean(E / N_atoms)``
    so large total energies are removed cleanly without canceling offsets. For
    multi-stoichiometry datasets (rank > 1), a float64 minimum-norm least
    squares fit is used.

    Args:
        dataset: Training dataset in float64 precision.

    Returns:
        Mapping from atomic number ``Z`` to float64 atomic reference energy in
        ``dataset.energy_unit``.
    """

    species = dataset.species
    z_matrix = dataset.atomic_numbers_matrix()
    stoich = np.stack(
        [np.sum(z_matrix == z, axis=1, dtype=np.float64) for z in species],
        axis=1,
    )
    energies = np.asarray(dataset.energies, dtype=np.float64)
    rank = int(np.linalg.matrix_rank(stoich))
    if rank <= 1:
        atoms_per_frame = np.sum(stoich, axis=1)
        per_atom = float(np.mean(energies / atoms_per_frame))
        return {int(z): per_atom for z in species}
    coeffs, *_ = np.linalg.lstsq(stoich, energies, rcond=None)
    return {int(z): float(c) for z, c in zip(species, coeffs, strict=True)}


@dataclass(frozen=True)
class DescriptorChannel:
    """Metadata describing one contiguous column slice of atomic descriptors.

    Attributes:
        kind: Symmetry function kind, ``"radial"`` or ``"angular"``.
        basis: Basis family, ``"gaussian"`` or ``"chebyshev"``.
        neighbor_species: Neighbor atomic number(s) summed by this slice.
            Length 1 for radial channels and length 2 sorted ``(z_a, z_b)``
            for angular channels.
        start: Inclusive start column index.
        stop: Exclusive stop column index.
        parameters: Dictionary of basis parameters for this slice.
    """

    kind: Literal["radial", "angular"]
    basis: Literal["gaussian", "chebyshev"]
    neighbor_species: tuple[int, ...]
    start: int
    stop: int
    parameters: dict[str, Any] = field(default_factory=dict)

    @property
    def slice(self) -> slice:
        """Return ``slice(start, stop)`` for indexing descriptor matrices."""

        return slice(self.start, self.stop)

    @property
    def size(self) -> int:
        """Number of descriptor columns in this channel."""

        return self.stop - self.start


def _default_radial_parameters(cutoff: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
    n_radial = 10
    r_min = min(0.65, 0.2 * cutoff)
    r_max = max(cutoff - 0.5, 0.85 * cutoff)
    if r_max <= r_min:
        r_min = 0.2 * cutoff
        r_max = 0.85 * cutoff
    shifts = np.linspace(r_min, r_max, n_radial, dtype=np.float64)
    dr = float(shifts[1] - shifts[0]) if n_radial > 1 else cutoff * 0.2
    eta = 1.0 / (2.0 * dr * dr)
    return tuple(float(eta) for _ in range(n_radial)), tuple(float(r) for r in shifts)


def _default_angular_etas(cutoff: float) -> tuple[float, ...]:
    scale = (6.0 / cutoff) ** 2
    return (0.01 * scale, 0.08 * scale)


@dataclass(frozen=True)
class BehlerParrinelloConfig:
    """Configuration for ``BehlerParrinelloMLP`` and ``DirectForceMLP``.

    Attributes:
        species: Unique atomic numbers supported by the model, stored sorted.
        cutoff: Physical interaction cutoff radius in simulation length units.
        basis: Descriptor basis family, ``"gaussian"`` (Behler-Parrinello
            ``G2`` and ``G4``) or ``"chebyshev"``.
        radial_etas: Gaussian radial widths ``eta`` in inverse squared length
            units. When omitted, defaults are chosen automatically for
            ``cutoff``.
        radial_shifts: Gaussian radial centers ``r_s`` in length units. Must
            match ``radial_etas`` length or broadcast from length 1.
        angular_etas: Gaussian angular radial-decay parameters ``eta``.
        angular_zetas: Gaussian angular sharpness exponents ``zeta >= 1``.
        angular_lambdas: Gaussian angular phase factors ``lambda`` (typically
            ``(-1.0, 1.0)``).
        chebyshev_radial_order: Number of radial Chebyshev polynomials when
            ``basis="chebyshev"``.
        chebyshev_angular_order: Number of angular Chebyshev polynomials when
            ``basis="chebyshev"``.
        hidden_dims: Hidden layer widths for each per-species MLP.
        activation: Smooth activation function, ``"silu"`` or ``"tanh"``.
        cutoff_envelope: Cutoff function, ``"cosine"`` (smooth) or ``"hard"``
            (step indicator for diagnostics).
        atomic_reference_energies: Optional per-species FP64 reference energies
            added to the learned interaction energies so
            ``E_total = E_ref + E_interaction``.
        exact_fp32_metal: Route linear layers through exact FP32 matrix
            products on Metal GPU to prevent TF32 precision loss.
    """

    species: tuple[int, ...]
    cutoff: float = 6.0
    basis: Literal["gaussian", "chebyshev"] = "gaussian"
    radial_etas: tuple[float, ...] | None = None
    radial_shifts: tuple[float, ...] | None = None
    angular_etas: tuple[float, ...] | None = None
    angular_zetas: tuple[float, ...] = (1.0, 4.0)
    angular_lambdas: tuple[float, ...] = (-1.0, 1.0)
    chebyshev_radial_order: int = 8
    chebyshev_angular_order: int = 4
    hidden_dims: tuple[int, ...] = (32, 32)
    activation: Literal["silu", "tanh"] = "silu"
    cutoff_envelope: Literal["cosine", "hard"] = "cosine"
    atomic_reference_energies: Mapping[int, float] | None = None
    exact_fp32_metal: bool = True

    def __post_init__(self) -> None:
        parsed_species = _parse_atomic_numbers(list(self.species))
        if parsed_species.ndim != 1 or parsed_species.size == 0:
            raise ValueError("species must be a nonempty 1D sequence of atomic numbers")
        unique_species = tuple(sorted({int(z) for z in parsed_species.tolist()}))
        cutoff = _require_positive_float(self.cutoff, "cutoff")
        if self.basis not in ("gaussian", "chebyshev"):
            raise ValueError(f"basis must be 'gaussian' or 'chebyshev', got {self.basis!r}")
        if self.activation not in ("silu", "tanh"):
            raise ValueError(f"activation must be 'silu' or 'tanh', got {self.activation!r}")
        if self.cutoff_envelope not in ("cosine", "hard"):
            raise ValueError(
                f"cutoff_envelope must be 'cosine' or 'hard', got {self.cutoff_envelope!r}"
            )
        if not isinstance(self.exact_fp32_metal, bool):
            raise TypeError("exact_fp32_metal must be a bool")

        hidden_dims = tuple(_require_int(h, "hidden_dims", minimum=1) for h in self.hidden_dims)
        cheb_rad = _require_int(self.chebyshev_radial_order, "chebyshev_radial_order", minimum=1)
        cheb_ang = _require_int(self.chebyshev_angular_order, "chebyshev_angular_order", minimum=0)

        if self.radial_etas is None and self.radial_shifts is None:
            radial_etas, radial_shifts = _default_radial_parameters(cutoff)
        elif self.radial_etas is None:
            shifts = tuple(_require_nonneg_float(s, "radial_shifts") for s in self.radial_shifts)
            if not shifts:
                raise ValueError("radial_shifts must not be empty")
            dr = (
                float(np.mean(np.diff(sorted(shifts))))
                if len(shifts) > 1 and max(shifts) > min(shifts)
                else cutoff * 0.2
            )
            default_eta = 1.0 / (2.0 * max(dr, 0.25) ** 2)
            radial_etas = tuple(default_eta for _ in shifts)
            radial_shifts = shifts
        elif self.radial_shifts is None:
            etas = tuple(_require_positive_float(e, "radial_etas") for e in self.radial_etas)
            if not etas:
                raise ValueError("radial_etas must not be empty")
            radial_etas = etas
            radial_shifts = tuple(0.0 for _ in etas)
        else:
            etas = tuple(_require_positive_float(e, "radial_etas") for e in self.radial_etas)
            shifts = tuple(_require_nonneg_float(s, "radial_shifts") for s in self.radial_shifts)
            if not etas or not shifts:
                raise ValueError("radial_etas and radial_shifts must be nonempty")
            if len(etas) == len(shifts):
                radial_etas, radial_shifts = etas, shifts
            elif len(etas) == 1:
                radial_etas = etas * len(shifts)
                radial_shifts = shifts
            elif len(shifts) == 1:
                radial_etas = etas
                radial_shifts = shifts * len(etas)
            else:
                raise ValueError(
                    "radial_etas and radial_shifts must have equal length or length 1"
                )

        if self.angular_etas is None:
            angular_etas = _default_angular_etas(cutoff)
        else:
            angular_etas = tuple(
                _require_nonneg_float(e, "angular_etas") for e in self.angular_etas
            )
        angular_zetas = tuple(
            _require_positive_float(z, "angular_zetas") for z in self.angular_zetas
        )
        if any(z < 1.0 for z in angular_zetas):
            raise ValueError("angular_zetas entries must be >= 1.0")
        angular_lambdas = tuple(float(lam) for lam in self.angular_lambdas)
        if any(not math.isfinite(lam) or abs(lam) > 1.0 for lam in angular_lambdas):
            raise ValueError("angular_lambdas entries must be finite values in [-1.0, 1.0]")

        ref_map: dict[int, float] | None
        if self.atomic_reference_energies is None:
            ref_map = None
        else:
            ref_map = {}
            for raw_k, raw_v in self.atomic_reference_energies.items():
                z = _parse_atomic_number_scalar(raw_k)
                if isinstance(raw_v, (bool, np.bool_)) or not isinstance(
                    raw_v, (int, float, np.number)
                ):
                    raise ValueError(f"reference energy for Z={z} must be numeric")
                val = float(raw_v)
                if not math.isfinite(val):
                    raise ValueError(f"reference energy for Z={z} must be finite")
                ref_map[z] = val

        object.__setattr__(self, "species", unique_species)
        object.__setattr__(self, "cutoff", cutoff)
        object.__setattr__(self, "radial_etas", radial_etas)
        object.__setattr__(self, "radial_shifts", radial_shifts)
        object.__setattr__(self, "angular_etas", angular_etas)
        object.__setattr__(self, "angular_zetas", angular_zetas)
        object.__setattr__(self, "angular_lambdas", angular_lambdas)
        object.__setattr__(self, "chebyshev_radial_order", cheb_rad)
        object.__setattr__(self, "chebyshev_angular_order", cheb_ang)
        object.__setattr__(self, "hidden_dims", hidden_dims)
        object.__setattr__(self, "atomic_reference_energies", ref_map)

    @property
    def species_pairs(self) -> tuple[tuple[int, int], ...]:
        """Sorted unordered pairs ``(z_a, z_b)`` with ``z_a <= z_b``."""

        pairs: list[tuple[int, int]] = []
        for idx_a, z_a in enumerate(self.species):
            for z_b in self.species[idx_a:]:
                pairs.append((z_a, z_b))
        return tuple(pairs)

    @property
    def descriptor_channels(self) -> tuple[DescriptorChannel, ...]:
        """Contiguous metadata slices mapping every descriptor column."""

        channels: list[DescriptorChannel] = []
        offset = 0
        if self.basis == "gaussian":
            assert self.radial_etas is not None and self.radial_shifts is not None
            assert self.angular_etas is not None
            n_rad = len(self.radial_etas)
            for z_s in self.species:
                channels.append(
                    DescriptorChannel(
                        kind="radial",
                        basis="gaussian",
                        neighbor_species=(z_s,),
                        start=offset,
                        stop=offset + n_rad,
                        parameters={
                            "etas": self.radial_etas,
                            "shifts": self.radial_shifts,
                        },
                    )
                )
                offset += n_rad
            ang_triples = tuple(
                (eta, zeta, lam)
                for eta in self.angular_etas
                for zeta in self.angular_zetas
                for lam in self.angular_lambdas
            )
            n_ang = len(ang_triples)
            if n_ang > 0:
                for z_a, z_b in self.species_pairs:
                    channels.append(
                        DescriptorChannel(
                            kind="angular",
                            basis="gaussian",
                            neighbor_species=(z_a, z_b),
                            start=offset,
                            stop=offset + n_ang,
                            parameters={
                                "etas": self.angular_etas,
                                "zetas": self.angular_zetas,
                                "lambdas": self.angular_lambdas,
                                "triples": ang_triples,
                            },
                        )
                    )
                    offset += n_ang
        else:
            n_rad = self.chebyshev_radial_order
            for z_s in self.species:
                channels.append(
                    DescriptorChannel(
                        kind="radial",
                        basis="chebyshev",
                        neighbor_species=(z_s,),
                        start=offset,
                        stop=offset + n_rad,
                        parameters={"orders": tuple(range(n_rad))},
                    )
                )
                offset += n_rad
            n_ang = self.chebyshev_angular_order
            if n_ang > 0:
                for z_a, z_b in self.species_pairs:
                    channels.append(
                        DescriptorChannel(
                            kind="angular",
                            basis="chebyshev",
                            neighbor_species=(z_a, z_b),
                            start=offset,
                            stop=offset + n_ang,
                            parameters={"orders": tuple(range(n_ang))},
                        )
                    )
                    offset += n_ang
        return tuple(channels)

    @property
    def descriptor_dim(self) -> int:
        """Total descriptor width ``D`` per atom."""

        channels = self.descriptor_channels
        return 0 if not channels else channels[-1].stop

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration fields into a JSON-compatible dictionary."""

        return {
            "species": list(self.species),
            "cutoff": self.cutoff,
            "basis": self.basis,
            "radial_etas": None if self.radial_etas is None else list(self.radial_etas),
            "radial_shifts": None if self.radial_shifts is None else list(self.radial_shifts),
            "angular_etas": None if self.angular_etas is None else list(self.angular_etas),
            "angular_zetas": list(self.angular_zetas),
            "angular_lambdas": list(self.angular_lambdas),
            "chebyshev_radial_order": self.chebyshev_radial_order,
            "chebyshev_angular_order": self.chebyshev_angular_order,
            "hidden_dims": list(self.hidden_dims),
            "activation": self.activation,
            "cutoff_envelope": self.cutoff_envelope,
            "atomic_reference_energies": (
                None
                if self.atomic_reference_energies is None
                else {str(k): float(v) for k, v in sorted(self.atomic_reference_energies.items())}
            ),
            "exact_fp32_metal": self.exact_fp32_metal,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BehlerParrinelloConfig:
        """Reconstruct a configuration from a serialized dictionary."""

        raw_ref = data.get("atomic_reference_energies")
        ref_map = (
            None if raw_ref is None else {int(k): float(v) for k, v in dict(raw_ref).items()}
        )
        return cls(
            species=tuple(int(z) for z in data["species"]),
            cutoff=float(data["cutoff"]),
            basis=data["basis"],
            radial_etas=(
                None
                if data.get("radial_etas") is None
                else tuple(float(x) for x in data["radial_etas"])
            ),
            radial_shifts=(
                None
                if data.get("radial_shifts") is None
                else tuple(float(x) for x in data["radial_shifts"])
            ),
            angular_etas=(
                None
                if data.get("angular_etas") is None
                else tuple(float(x) for x in data["angular_etas"])
            ),
            angular_zetas=tuple(float(x) for x in data["angular_zetas"]),
            angular_lambdas=tuple(float(x) for x in data["angular_lambdas"]),
            chebyshev_radial_order=int(data["chebyshev_radial_order"]),
            chebyshev_angular_order=int(data["chebyshev_angular_order"]),
            hidden_dims=tuple(int(h) for h in data["hidden_dims"]),
            activation=data["activation"],
            cutoff_envelope=data["cutoff_envelope"],
            atomic_reference_energies=ref_map,
            exact_fp32_metal=bool(data["exact_fp32_metal"]),
        )


@dataclass(frozen=True)
class AtomicInspection:
    """Detailed per-atom energies, descriptors, and hidden activations.

    Attributes:
        total_energy: Scalar total energy ``sum(atomic_energies)``.
        atomic_energies: Per-atom total energies, shape ``(A,)``.
        atomic_interaction_energies: Per-atom learned interaction energies,
            shape ``(A,)``.
        atomic_reference_energies: Per-atom constant baseline energies,
            shape ``(A,)``.
        descriptors: Physical per-atom symmetry function matrix, shape ``(A, D)``.
        descriptor_channels: Metadata describing contiguous column slices of
            ``descriptors``.
        layer_outputs: Tuple of per-atom hidden activations ``(A, H_l)`` for
            each hidden layer in order.
    """

    total_energy: mx.array
    atomic_energies: mx.array
    atomic_interaction_energies: mx.array
    atomic_reference_energies: mx.array
    descriptors: mx.array
    descriptor_channels: tuple[DescriptorChannel, ...]
    layer_outputs: tuple[mx.array, ...]

    @property
    def descriptor_slices(self) -> tuple[DescriptorChannel, ...]:
        """Alias for ``descriptor_channels``."""

        return self.descriptor_channels


def _safe_power(base: mx.array, exponent: float) -> mx.array:
    """Compute ``base ** exponent`` without second-derivative NaNs at zero.

    Positive integer exponents use repeated multiplication so derivatives at
    collinear geometries (where ``1 + lam * cos_theta == 0``) remain exact
    polynomials without triggering ``0 ** (-1)`` in MLX power backward.
    """

    rounded = round(exponent)
    if rounded >= 1 and abs(exponent - rounded) < 1e-12:
        n = int(rounded)
        if n == 1:
            return base
        result: mx.array | None = None
        factor = base
        while n > 0:
            if n & 1:
                result = factor if result is None else result * factor
            n >>= 1
            if n > 0:
                factor = factor * factor
        assert result is not None
        return result
    positive = base > 1e-6
    safe_base = mx.where(positive, base, mx.array(1.0, dtype=base.dtype))
    return mx.where(positive, mx.power(safe_base, exponent), mx.array(0.0, dtype=base.dtype))


def _chebyshev_polynomials(x: mx.array, order: int) -> list[mx.array]:
    """Evaluate Chebyshev polynomials ``T_0(x)..T_{order-1}(x)`` via recurrence."""

    if order <= 0:
        return []
    polys = [mx.ones_like(x)]
    if order == 1:
        return polys
    polys.append(x)
    for _ in range(2, order):
        polys.append(2.0 * x * polys[-1] - polys[-2])
    return polys


def _cutoff_envelope(
    r: mx.array,
    valid: mx.array,
    cutoff: float,
    kind: Literal["cosine", "hard"],
) -> mx.array:
    zero = mx.array(0.0, dtype=r.dtype)
    if kind == "cosine":
        fc_raw = 0.5 * (mx.cos((math.pi / cutoff) * r) + 1.0)
        return mx.where(valid, fc_raw, zero)
    return mx.where(valid, mx.array(1.0, dtype=r.dtype), zero)


def _compute_angular_chunk(
    vec_chunk: mx.array,
    r_chunk: mx.array,
    r2_chunk: mx.array,
    fc_chunk: mx.array,
    valid_chunk: mx.array,
    sp_masks: list[mx.array],
    config: BehlerParrinelloConfig,
) -> list[mx.array]:
    """Compute angular descriptor blocks for a slice of center atoms."""

    n_atoms = vec_chunk.shape[2]
    dtype = vec_chunk.dtype
    zero = mx.array(0.0, dtype=dtype)
    one = mx.array(1.0, dtype=dtype)
    rc2 = config.cutoff * config.cutoff

    vec_ij = vec_chunk[:, :, :, None, :]
    vec_ik = vec_chunk[:, :, None, :, :]
    vec_jk = vec_ik - vec_ij
    r_ij = r_chunk[:, :, :, None]
    r_ik = r_chunk[:, :, None, :]
    r_ij2 = r2_chunk[:, :, :, None]
    r_ik2 = r2_chunk[:, :, None, :]
    r_jk2 = mx.sum(vec_jk * vec_jk, axis=-1)

    neq_jk = ~mx.eye(n_atoms, dtype=mx.bool_)[None, None, :, :]
    valid_pair = valid_chunk[:, :, :, None] & valid_chunk[:, :, None, :] & neq_jk
    valid_jk = valid_pair & (r_jk2 > 0.0) & (r_jk2 < rc2)
    safe_r_jk2 = mx.where(valid_jk, r_jk2, one)
    r_jk = mx.sqrt(safe_r_jk2)
    fc_jk = _cutoff_envelope(r_jk, valid_jk, config.cutoff, config.cutoff_envelope)
    fc_ijk = fc_chunk[:, :, :, None] * fc_chunk[:, :, None, :] * fc_jk

    dot_ijk = mx.sum(vec_ij * vec_ik, axis=-1)
    cos_theta = mx.where(valid_jk, dot_ijk / (r_ij * r_ik), zero)

    pair_weights: list[mx.array] = []
    for idx_a in range(len(config.species)):
        for idx_b in range(idx_a, len(config.species)):
            # For identical neighbor species, 0.5 avoids double counting (j, k) and (k, j).
            # For distinct species, (Z_j == Z_a) & (Z_k == Z_b) visits each pair once.
            weight = sp_masks[idx_a][:, None, :, None] * sp_masks[idx_b][:, None, None, :]
            if idx_a == idx_b:
                weight = 0.5 * weight
            pair_weights.append(weight)

    blocks: list[mx.array] = []
    if config.basis == "gaussian":
        assert config.angular_etas is not None
        r_sum2 = mx.where(valid_jk, r_ij2 + r_ik2 + r_jk2, zero)
        terms: list[mx.array] = []
        for eta in config.angular_etas:
            decay = mx.exp((-eta) * r_sum2) * fc_ijk
            for zeta in config.angular_zetas:
                prefactor = 2.0 ** (1.0 - zeta)
                for lam in config.angular_lambdas:
                    ang_term = _safe_power(1.0 + lam * cos_theta, zeta)
                    terms.append((prefactor * ang_term) * decay)
        if not terms:
            return []
        stacked = mx.stack(terms, axis=-1)
        for weight in pair_weights:
            blocks.append(mx.sum(stacked * weight[..., None], axis=(2, 3)))
    else:
        n_ang = config.chebyshev_angular_order
        if n_ang == 0:
            return []
        polys = _chebyshev_polynomials(cos_theta, n_ang)
        stacked = mx.stack([poly * fc_ijk for poly in polys], axis=-1)
        for weight in pair_weights:
            blocks.append(mx.sum(stacked * weight[..., None], axis=(2, 3)))
    return blocks


def _compute_descriptors_batch(
    vec: mx.array,
    adj: mx.array,
    atomic_numbers: mx.array,
    config: BehlerParrinelloConfig,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Compute per-atom descriptors, distances, cutoff values, and valid edge mask.

    Args:
        vec: Pairwise displacement tensor ``r_j - r_i`` of shape ``(B, A, A, 3)``.
        adj: Boolean candidate edge mask of shape ``(B, A, A)`` with ``False``
            on the diagonal.
        atomic_numbers: Atomic numbers of shape ``(B, A)`` in int32.
        config: Descriptor configuration.

    Returns:
        Tuple ``(descriptors, r, fc, valid)`` with shapes ``(B, A, D)``,
        ``(B, A, A)``, ``(B, A, A)``, and ``(B, A, A)``.
    """

    n_atoms = vec.shape[1]
    dtype = vec.dtype
    one = mx.array(1.0, dtype=dtype)
    rc2 = config.cutoff * config.cutoff

    r2 = mx.sum(vec * vec, axis=-1)
    valid = adj & (r2 > 0.0) & (r2 < rc2)
    safe_r2 = mx.where(valid, r2, one)
    r = mx.sqrt(safe_r2)
    fc = _cutoff_envelope(r, valid, config.cutoff, config.cutoff_envelope)

    sp_masks = [(atomic_numbers == z).astype(dtype) for z in config.species]

    descriptor_blocks: list[mx.array] = []
    if config.basis == "gaussian":
        assert config.radial_etas is not None and config.radial_shifts is not None
        etas = mx.array(config.radial_etas, dtype=dtype)[None, None, None, :]
        shifts = mx.array(config.radial_shifts, dtype=dtype)[None, None, None, :]
        diff = r[..., None] - shifts
        rad_basis = mx.exp((-etas) * (diff * diff)) * fc[..., None]
    else:
        scaled_r = (2.0 / config.cutoff) * r - 1.0
        polys = _chebyshev_polynomials(scaled_r, config.chebyshev_radial_order)
        rad_basis = mx.stack([poly * fc for poly in polys], axis=-1)

    for sp_mask in sp_masks:
        descriptor_blocks.append(mx.sum(rad_basis * sp_mask[:, None, :, None], axis=2))

    has_angular = (
        (
            config.basis == "gaussian"
            and config.angular_etas is not None
            and len(config.angular_etas) > 0
            and len(config.angular_zetas) > 0
            and len(config.angular_lambdas) > 0
        )
        or (config.basis == "chebyshev" and config.chebyshev_angular_order > 0)
    )
    if has_angular:
        if n_atoms <= _ANGULAR_CHUNK_THRESHOLD:
            descriptor_blocks.extend(
                _compute_angular_chunk(vec, r, r2, fc, valid, sp_masks, config)
            )
        else:
            n_pairs = len(config.species_pairs)
            accum: list[list[mx.array]] = [[] for _ in range(n_pairs)]
            for start in range(0, n_atoms, _ANGULAR_CHUNK_SIZE):
                stop = min(n_atoms, start + _ANGULAR_CHUNK_SIZE)
                chunk_blocks = _compute_angular_chunk(
                    vec[:, start:stop, :, :],
                    r[:, start:stop, :],
                    r2[:, start:stop, :],
                    fc[:, start:stop, :],
                    valid[:, start:stop, :],
                    sp_masks,
                    config,
                )
                for p_idx, block in enumerate(chunk_blocks):
                    accum[p_idx].append(block)
            for parts in accum:
                descriptor_blocks.append(mx.concatenate(parts, axis=1))

    descriptors = mx.concatenate(descriptor_blocks, axis=-1)
    return descriptors, r, fc, valid


def _graph_to_batch_geometry(graph: MLIPGraph) -> tuple[mx.array, mx.array, mx.array]:
    """Convert one ``MLIPGraph`` into batched ``(vec, adj, atomic_numbers)`` arrays."""

    n_atoms = graph.positions.shape[0]
    dtype = graph.positions.dtype
    vec = mx.zeros((n_atoms, n_atoms, 3), dtype=dtype)
    adj_int = mx.zeros((n_atoms, n_atoms), dtype=mx.int32)
    if graph.edge_index.shape[1] > 0:
        src = graph.edge_index[0]
        dst = graph.edge_index[1]
        masked_vec = mx.where(
            graph.edge_mask[:, None],
            graph.edge_vectors,
            mx.array(0.0, dtype=dtype),
        )
        vec = vec.at[src, dst].add(masked_vec)
        adj_int = adj_int.at[src, dst].add(graph.edge_mask.astype(mx.int32))
    eye_false = ~mx.eye(n_atoms, dtype=mx.bool_)
    adj = (adj_int > 0) & eye_false
    return vec[None, ...], adj[None, ...], graph.atomic_numbers[None, :]


def _positions_to_batch_geometry(
    positions: mx.array,
    cutoff: float,
    cells: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Build dense pairwise displacements and adjacency masks for batched frames."""

    n_atoms = positions.shape[1]
    vec = positions[:, None, :, :] - positions[:, :, None, :]
    if cells is not None:
        wrapped = []
        for idx in range(positions.shape[0]):
            cell = Cell(cells[idx])
            flat = vec[idx].reshape(-1, 3)
            wrapped.append(cell.minimum_image(flat).reshape(n_atoms, n_atoms, 3))
        vec = mx.stack(wrapped, axis=0)
    r2 = mx.sum(vec * vec, axis=-1)
    off_diag = ~mx.eye(n_atoms, dtype=mx.bool_)[None, :, :]
    adj = off_diag & (r2 < cutoff * cutoff)
    return vec, adj


def _apply_activation(x: mx.array, activation: Literal["silu", "tanh"]) -> mx.array:
    if activation == "silu":
        return nn.silu(x)
    return mx.tanh(x)


class _ExactLinear(nn.Module):
    """Linear layer with optional exact FP32 matrix products on Metal GPU."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        exact_fp32_metal: bool,
        rng: np.random.Generator,
        scale_factor: float = 1.0,
    ) -> None:
        super().__init__()
        std = math.sqrt(2.0 / (in_features + out_features)) * scale_factor
        weight_np = rng.normal(0.0, std, size=(out_features, in_features)).astype(np.float32)
        self.weight = mx.array(weight_np, dtype=mx.float32)
        self.bias = mx.zeros((out_features,), dtype=mx.float32)
        self._exact_fp32_metal = exact_fp32_metal

    def __call__(self, x: mx.array) -> mx.array:
        if self._exact_fp32_metal:
            return linear_fp32(x, self.weight) + self.bias
        return mx.matmul(x, self.weight.T) + self.bias


class _SpeciesMLP(nn.Module):
    """Multi-layer perceptron for one atomic species returning output and hidden states."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: tuple[int, ...],
        out_dim: int,
        *,
        activation: Literal["silu", "tanh"],
        exact_fp32_metal: bool,
        rng: np.random.Generator,
        output_scale: float = 0.2,
    ) -> None:
        super().__init__()
        layers: list[_ExactLinear] = []
        prev = in_dim
        for width in hidden_dims:
            layers.append(
                _ExactLinear(
                    prev,
                    width,
                    exact_fp32_metal=exact_fp32_metal,
                    rng=rng,
                )
            )
            prev = width
        layers.append(
            _ExactLinear(
                prev,
                out_dim,
                exact_fp32_metal=exact_fp32_metal,
                rng=rng,
                scale_factor=output_scale,
            )
        )
        self.layers = layers
        self._activation = activation

    def __call__(self, x: mx.array) -> tuple[mx.array, tuple[mx.array, ...]]:
        h = x
        hiddens: list[mx.array] = []
        for layer in self.layers[:-1]:
            h = _apply_activation(layer(h), self._activation)
            hiddens.append(h)
        out = self.layers[-1](h)
        return out, tuple(hiddens)


def _validate_species_in_config(atomic_numbers: np.ndarray, config: BehlerParrinelloConfig) -> None:
    present = {int(z) for z in np.unique(atomic_numbers)}
    unsupported = sorted(present - set(config.species))
    if unsupported:
        raise ValueError(
            f"atomic numbers {unsupported} are not supported by model species {config.species}"
        )


def _frame_reference_energies_f64(
    config: BehlerParrinelloConfig,
    z_matrix: np.ndarray,
) -> np.ndarray:
    if not config.atomic_reference_energies:
        return np.zeros(z_matrix.shape[0], dtype=np.float64)
    table = np.zeros(119, dtype=np.float64)
    for z, energy in config.atomic_reference_energies.items():
        table[z] = float(energy)
    return np.sum(table[z_matrix], axis=1, dtype=np.float64)


def _snapshot_state_dict(module: nn.Module) -> dict[str, np.ndarray]:
    """Capture a read-only float32 NumPy snapshot of all module parameters."""

    flat = mutils.tree_flatten(module.parameters())
    mx.eval([arr for _, arr in flat])
    snapshot: dict[str, np.ndarray] = {}
    for key, arr in flat:
        copy = np.array(arr, dtype=np.float32, copy=True)
        copy.setflags(write=False)
        snapshot[key] = copy
    return snapshot


def _restore_state_dict(
    module: nn.Module,
    state: Mapping[str, np.ndarray | mx.array],
) -> None:
    """Restore module parameters and re-freeze descriptor standardization buffers."""

    expected = dict(mutils.tree_flatten(module.parameters()))
    expected_keys = set(expected.keys())
    provided_keys = set(state.keys())
    if expected_keys != provided_keys:
        missing = sorted(expected_keys - provided_keys)
        extra = sorted(provided_keys - expected_keys)
        raise ValueError(f"state_dict key mismatch: missing={missing}, extra={extra}")
    updates: list[tuple[str, mx.array]] = []
    for key, target in expected.items():
        val = as_mx_array(state[key], dtype=target.dtype)
        if val.shape != target.shape:
            raise ValueError(
                f"state_dict shape mismatch for {key!r}: expected {target.shape}, got {val.shape}"
            )
        updates.append((key, val))
    module.update(mutils.tree_unflatten(updates))
    module.freeze(keys=["descriptor_mean", "descriptor_std", "output_scale"], recurse=False)
    mx.eval(module.parameters())


def _fit_descriptor_stats(
    config: BehlerParrinelloConfig,
    dataset: MLIPDataset,
    *,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute float32 per-column descriptor mean and std over a dataset."""

    batch_size_int = _require_int(batch_size, "batch_size", minimum=1)
    _validate_species_in_config(dataset.atomic_numbers, config)
    z_mat = dataset.atomic_numbers_matrix()
    dim = config.descriptor_dim
    sum_x = np.zeros(dim, dtype=np.float64)
    sum_x2 = np.zeros(dim, dtype=np.float64)
    count = 0
    for start in range(0, dataset.n_frames, batch_size_int):
        stop = min(dataset.n_frames, start + batch_size_int)
        pos = as_mx_array(dataset.positions[start:stop], dtype=mx.float32)
        z = as_mx_array(z_mat[start:stop], dtype=mx.int32)
        cells = (
            None
            if dataset.cells is None
            else as_mx_array(dataset.cells[start:stop], dtype=mx.float32)
        )
        vec, adj = _positions_to_batch_geometry(pos, config.cutoff, cells=cells)
        desc, _, _, _ = _compute_descriptors_batch(vec, adj, z, config)
        mx.eval(desc)
        desc_np = np.asarray(desc, dtype=np.float64).reshape(-1, dim)
        sum_x += np.sum(desc_np, axis=0)
        sum_x2 += np.sum(desc_np * desc_np, axis=0)
        count += desc_np.shape[0]

    mean = sum_x / max(1, count)
    var = np.maximum(sum_x2 / max(1, count) - mean * mean, 0.0)
    std = np.sqrt(var)
    std = np.where(std > 1e-6, std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


class BehlerParrinelloMLP(nn.Module):
    """Conservative Behler-Parrinello neural network potential in pure MLX.

    Computes species-resolved radial and angular symmetry functions (Gaussian
    ``G2``/``G4`` or Chebyshev polynomials) and evaluates one independent MLP
    per atomic species to produce additive per-atom energies.

    Args:
        config: Model architecture, descriptor basis, and reference baseline.
        seed: Random seed for deterministic parameter initialization.
    """

    def __init__(self, config: BehlerParrinelloConfig, *, seed: int = 0) -> None:
        """Initialize per-species MLPs and frozen descriptor standardization buffers.

        Args:
            config: Validated ``BehlerParrinelloConfig``.
            seed: Nonnegative integer seed for deterministic weight initialization.
        """

        super().__init__()
        if not isinstance(config, BehlerParrinelloConfig):
            raise TypeError("config must be a BehlerParrinelloConfig")
        seed_int = _require_int(seed, "seed", minimum=0)
        self._config = config
        self._descriptor_channels = config.descriptor_channels
        self._descriptor_dim = config.descriptor_dim
        self._descriptor_standardized = False

        rng = np.random.default_rng(seed_int)
        self.species_nets = {
            f"z{z}": _SpeciesMLP(
                in_dim=self._descriptor_dim,
                hidden_dims=config.hidden_dims,
                out_dim=1,
                activation=config.activation,
                exact_fp32_metal=config.exact_fp32_metal,
                rng=rng,
            )
            for z in config.species
        }
        self.descriptor_mean = mx.zeros((self._descriptor_dim,), dtype=mx.float32)
        self.descriptor_std = mx.ones((self._descriptor_dim,), dtype=mx.float32)
        self.output_scale = mx.array(1.0, dtype=mx.float32)
        self.freeze(keys=["descriptor_mean", "descriptor_std", "output_scale"], recurse=False)

        ref_table = np.zeros(119, dtype=np.float32)
        if config.atomic_reference_energies is not None:
            for z, val in config.atomic_reference_energies.items():
                ref_table[z] = np.float32(val)
        self._ref_table = mx.array(ref_table, dtype=mx.float32)

    @property
    def config(self) -> BehlerParrinelloConfig:
        """Model configuration."""

        return self._config

    @property
    def descriptor_channels(self) -> tuple[DescriptorChannel, ...]:
        """Contiguous metadata slices for the atomic descriptor vector."""

        return self._descriptor_channels

    @property
    def is_descriptor_standardized(self) -> bool:
        """Whether ``descriptor_mean`` and ``descriptor_std`` have been fitted."""

        return self._descriptor_standardized

    def _eval_species_mlps(
        self,
        descriptors: mx.array,
        atomic_numbers: mx.array,
    ) -> tuple[mx.array, tuple[mx.array, ...]]:
        norm_desc = (descriptors - self.descriptor_mean) / self.descriptor_std
        dtype = descriptors.dtype
        batch_size, n_atoms, _ = descriptors.shape
        atomic_int = mx.zeros((batch_size, n_atoms), dtype=dtype)
        layer_accum = [
            mx.zeros((batch_size, n_atoms, width), dtype=dtype)
            for width in self._config.hidden_dims
        ]
        for z in self._config.species:
            mask = (atomic_numbers == z).astype(dtype)
            out, hiddens = self.species_nets[f"z{z}"](norm_desc)
            atomic_int = atomic_int + out[..., 0] * mask
            mask_col = mask[..., None]
            for idx, hidden in enumerate(hiddens):
                layer_accum[idx] = layer_accum[idx] + hidden * mask_col
        return atomic_int * self.output_scale, tuple(layer_accum)

    def _forward_batch(
        self,
        vec: mx.array,
        adj: mx.array,
        atomic_numbers: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, tuple[mx.array, ...]]:
        descriptors, _, _, _ = _compute_descriptors_batch(vec, adj, atomic_numbers, self._config)
        atomic_int, layer_outputs = self._eval_species_mlps(descriptors, atomic_numbers)
        atomic_ref = self._ref_table[atomic_numbers]
        return atomic_int, atomic_ref, descriptors, layer_outputs

    def interaction_energies_batch(
        self,
        positions: mx.array,
        atomic_numbers: mx.array,
        *,
        cells: mx.array | None = None,
    ) -> mx.array:
        """Evaluate per-frame interaction energies excluding constant atomic baselines.

        Args:
            positions: Batched Cartesian positions of shape ``(B, A, 3)``.
            atomic_numbers: Atomic numbers of shape ``(B, A)`` or ``(A,)``.
            cells: Optional batched cell matrices of shape ``(B, 3, 3)``.

        Returns:
            Interaction energies of shape ``(B,)``.
        """

        pos = as_mx_array(positions)
        z = as_mx_array(atomic_numbers, dtype=mx.int32)
        if z.ndim == 1:
            z = mx.broadcast_to(z[None, :], (pos.shape[0], pos.shape[1]))
        vec, adj = _positions_to_batch_geometry(pos, self._config.cutoff, cells=cells)
        atomic_int, _, _, _ = self._forward_batch(vec, adj, z)
        return mx.sum(atomic_int, axis=1)

    def atomic_energies(self, graph: MLIPGraph) -> mx.array:
        """Compute per-atom total energies for one ``MLIPGraph``.

        Args:
            graph: Directed interaction graph produced by ``MLIPForceTerm``.

        Returns:
            Per-atom total energies of shape ``(A,)``.
        """

        vec, adj, z = _graph_to_batch_geometry(graph)
        atomic_int, atomic_ref, _, _ = self._forward_batch(vec, adj, z)
        return (atomic_int + atomic_ref)[0]

    def __call__(self, graph: MLIPGraph) -> mx.array:
        """Return the scalar total potential energy for one ``MLIPGraph``.

        Args:
            graph: Directed interaction graph produced by ``MLIPForceTerm``.

        Returns:
            Scalar total energy ``E_ref + E_interaction`` as a float MLX array.
        """

        return mx.sum(self.atomic_energies(graph))

    def inspect(
        self,
        graph_or_positions: MLIPGraph | mx.array | np.ndarray,
        atomic_numbers: Sequence[int] | np.ndarray | mx.array | None = None,
    ) -> AtomicInspection:
        """Inspect per-atom energies, descriptors, and hidden activations.

        Args:
            graph_or_positions: Either an ``MLIPGraph`` or Cartesian positions
                of shape ``(A, 3)`` for an isolated molecule.
            atomic_numbers: Atomic numbers of shape ``(A,)`` required when
                passing raw positions, and must be ``None`` when passing an
                ``MLIPGraph``.

        Returns:
            ``AtomicInspection`` containing total energy, per-atom energies,
            interaction and reference splits, raw symmetry function descriptors,
            channel metadata, and per-layer hidden activations.
        """

        if isinstance(graph_or_positions, MLIPGraph):
            if atomic_numbers is not None:
                raise ValueError("omit atomic_numbers when passing an MLIPGraph to inspect")
            graph = graph_or_positions
        else:
            if atomic_numbers is None:
                raise ValueError("atomic_numbers is required when passing positions to inspect")
            z_np = _parse_atomic_numbers(atomic_numbers)
            if z_np.ndim != 1:
                raise ValueError("atomic_numbers must be 1D when inspecting one geometry")
            term = MLIPForceTerm(self, z_np, cutoff=self._config.cutoff, periodic=False)
            graph = term.graph(as_mx_array(graph_or_positions), cell=None, pairs=None)

        _validate_species_in_config(np.asarray(graph.atomic_numbers), self._config)
        vec, adj, z = _graph_to_batch_geometry(graph)
        atomic_int, atomic_ref, descriptors, layer_outputs = self._forward_batch(vec, adj, z)
        atomic_int_1d = atomic_int[0]
        atomic_ref_1d = atomic_ref[0]
        atomic_total_1d = atomic_int_1d + atomic_ref_1d
        total_energy = mx.sum(atomic_total_1d)
        layers_2d = tuple(layer[0] for layer in layer_outputs)
        return AtomicInspection(
            total_energy=total_energy,
            atomic_energies=atomic_total_1d,
            atomic_interaction_energies=atomic_int_1d,
            atomic_reference_energies=atomic_ref_1d,
            descriptors=descriptors[0],
            descriptor_channels=self._descriptor_channels,
            layer_outputs=layers_2d,
        )

    def fit_descriptor_standardization(
        self,
        dataset: MLIPDataset,
        *,
        batch_size: int = 64,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit per-column descriptor mean and standard deviation on a dataset.

        Args:
            dataset: Dataset used to compute descriptor statistics.
            batch_size: Number of frames evaluated per batch.

        Returns:
            Tuple ``(mean, std)`` of float32 arrays of shape ``(D,)``.
        """

        mean_f32, std_f32 = _fit_descriptor_stats(self._config, dataset, batch_size=batch_size)
        z_mat = dataset.atomic_numbers_matrix()
        e_ref = _frame_reference_energies_f64(self._config, z_mat)
        e_std = float(np.std(dataset.energies - e_ref))
        f_rms = float(np.sqrt(np.mean(dataset.forces * dataset.forces)))
        out_scale = max(e_std / math.sqrt(dataset.n_atoms), 0.2 * f_rms, 1e-2)
        self.descriptor_mean = mx.array(mean_f32, dtype=mx.float32)
        self.descriptor_std = mx.array(std_f32, dtype=mx.float32)
        self.output_scale = mx.array(out_scale, dtype=mx.float32)
        self.freeze(keys=["descriptor_mean", "descriptor_std", "output_scale"], recurse=False)
        self._descriptor_standardized = True
        mx.eval(self.descriptor_mean, self.descriptor_std, self.output_scale)
        return mean_f32, std_f32

    def state_dict(self) -> dict[str, np.ndarray]:
        """Return a read-only NumPy float32 snapshot of all model parameters."""

        return _snapshot_state_dict(self)

    def load_state_dict(self, state: Mapping[str, np.ndarray | mx.array]) -> None:
        """Restore parameters and standardization buffers from a snapshot dictionary.

        Args:
            state: Mapping from flattened parameter key to NumPy or MLX array.
        """

        _restore_state_dict(self, state)

    def save_safetensors(self, path: str | Path) -> Path:
        """Save model weights, standardization buffers, and JSON config to safetensors.

        Args:
            path: Output file path for the ``.safetensors`` archive.

        Returns:
            Resolved output ``Path``.
        """

        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        flat = dict(mutils.tree_flatten(self.parameters()))
        mx.eval(list(flat.values()))
        metadata = {
            "format": _SAFETENSORS_FORMAT_TAG,
            "config_json": json.dumps(self._config.to_dict(), sort_keys=True),
            "descriptor_standardized": "true" if self._descriptor_standardized else "false",
        }
        mx.save_safetensors(str(dest), flat, metadata=metadata)
        return dest

    @classmethod
    def load_safetensors(cls, path: str | Path) -> BehlerParrinelloMLP:
        """Load a ``BehlerParrinelloMLP`` from a safetensors file without pickle.

        Args:
            path: Path to a file created by ``save_safetensors``.

        Returns:
            Reconstructed ``BehlerParrinelloMLP`` with restored weights and
            standardization buffers.
        """

        src = Path(path)
        loaded = mx.load(str(src), return_metadata=True)
        if not isinstance(loaded, tuple) or len(loaded) != 2:
            raise ValueError(f"expected safetensors archive with metadata at {src}")
        arrays, metadata = loaded
        if metadata.get("format") != _SAFETENSORS_FORMAT_TAG:
            raise ValueError(
                f"unexpected safetensors format {metadata.get('format')!r}, "
                f"expected {_SAFETENSORS_FORMAT_TAG!r}"
            )
        config = BehlerParrinelloConfig.from_dict(json.loads(metadata["config_json"]))
        model = cls(config)
        model.load_state_dict(arrays)
        model._descriptor_standardized = metadata.get("descriptor_standardized") == "true"
        return model


class DirectForceMLP(nn.Module):
    """Non-conservative multi-body equivariant direct-force model in pure MLX.

    Symmetrizes multi-body pair weights ``phi_ij(h_i, h_j, r_ij)`` from atomic
    environment embeddings ``h_i`` and sums ``phi_ij * r_hat_ij`` so total net
    force vanishes identically while retaining genuine non-zero curl.
    """

    uses_neighbor_list = False
    supports_virial = False
    supports_npt = False

    def __init__(
        self,
        config: BehlerParrinelloConfig,
        *,
        atomic_numbers: Sequence[int] | np.ndarray | mx.array | None = None,
        edge_hidden_dim: int = 16,
        name: str = "direct_force_mlp",
        seed: int = 0,
    ) -> None:
        """Initialize per-species encoders and the symmetrized multi-body edge MLP.

        Args:
            config: Descriptor and species configuration.
            atomic_numbers: Optional 1D atomic numbers for ``ForceTerm`` use.
            edge_hidden_dim: Hidden width for the scalar pair-weight MLP.
            name: Force-term label for MD diagnostics.
            seed: Nonnegative integer seed for deterministic initialization.
        """

        super().__init__()
        if not isinstance(config, BehlerParrinelloConfig):
            raise TypeError("config must be a BehlerParrinelloConfig")
        edge_hidden = _require_int(edge_hidden_dim, "edge_hidden_dim", minimum=1)
        rng = np.random.default_rng(_require_int(seed, "seed", minimum=0))
        self._config = config
        self.name = name
        self._embed_dim = config.hidden_dims[-1] if config.hidden_dims else 16
        self._descriptor_standardized = False
        self._atomic_numbers = (
            None
            if atomic_numbers is None
            else as_mx_array(_parse_atomic_numbers(atomic_numbers), dtype=mx.int32)
        )
        if self._atomic_numbers is not None and self._atomic_numbers.ndim != 1:
            raise ValueError("atomic_numbers must be 1D for DirectForceMLP")
        enc_hidden = config.hidden_dims[:-1] if len(config.hidden_dims) > 1 else ()
        self.species_nets = {
            f"z{z}": _SpeciesMLP(
                config.descriptor_dim,
                enc_hidden,
                self._embed_dim,
                activation=config.activation,
                exact_fp32_metal=config.exact_fp32_metal,
                rng=rng,
                output_scale=1.5,
            )
            for z in config.species
        }
        self.edge_net = _SpeciesMLP(
            2 * self._embed_dim + 1,
            (edge_hidden,),
            1,
            activation=config.activation,
            exact_fp32_metal=config.exact_fp32_metal,
            rng=rng,
            output_scale=5.0,
        )
        self.descriptor_mean = mx.zeros((config.descriptor_dim,), dtype=mx.float32)
        self.descriptor_std = mx.ones((config.descriptor_dim,), dtype=mx.float32)
        self.output_scale = mx.array(1.0, dtype=mx.float32)
        self.freeze(keys=["descriptor_mean", "descriptor_std", "output_scale"], recurse=False)

    @property
    def config(self) -> BehlerParrinelloConfig:
        """Model configuration."""

        return self._config

    @property
    def is_descriptor_standardized(self) -> bool:
        """Whether descriptor statistics have been fitted."""

        return self._descriptor_standardized

    def fit_descriptor_standardization(
        self,
        dataset: MLIPDataset,
        *,
        batch_size: int = 64,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit per-column descriptor mean and std on a dataset.

        Args:
            dataset: Dataset used to compute descriptor statistics.
            batch_size: Number of frames evaluated per batch.

        Returns:
            Tuple ``(mean, std)`` of float32 arrays of shape ``(D,)``.
        """

        mean_f32, std_f32 = _fit_descriptor_stats(self._config, dataset, batch_size=batch_size)
        f_rms = float(np.sqrt(np.mean(dataset.forces * dataset.forces)))
        out_scale = max(f_rms, 1e-2)
        self.descriptor_mean = mx.array(mean_f32, dtype=mx.float32)
        self.descriptor_std = mx.array(std_f32, dtype=mx.float32)
        self.output_scale = mx.array(out_scale, dtype=mx.float32)
        self.freeze(keys=["descriptor_mean", "descriptor_std", "output_scale"], recurse=False)
        self._descriptor_standardized = True
        mx.eval(self.descriptor_mean, self.descriptor_std, self.output_scale)
        return mean_f32, std_f32

    def predict_forces_batch(
        self,
        positions: mx.array,
        atomic_numbers: mx.array,
        *,
        cells: mx.array | None = None,
    ) -> mx.array:
        """Predict direct forces for a batch ``(B, A, 3)`` with zero net force.

        Args:
            positions: Coordinates of shape ``(B, A, 3)``.
            atomic_numbers: Atomic numbers of shape ``(B, A)`` or ``(A,)``.
            cells: Optional cell matrices of shape ``(B, 3, 3)``.

        Returns:
            Forces of shape ``(B, A, 3)``.
        """

        pos = as_mx_array(positions)
        z = as_mx_array(atomic_numbers, dtype=mx.int32)
        if z.ndim == 1:
            z = mx.broadcast_to(z[None, :], (pos.shape[0], pos.shape[1]))
        vec, adj = _positions_to_batch_geometry(pos, self._config.cutoff, cells=cells)
        desc, r, fc, valid = _compute_descriptors_batch(vec, adj, z, self._config)
        norm_desc = (desc - self.descriptor_mean) / self.descriptor_std
        dtype = pos.dtype
        h = mx.zeros((pos.shape[0], pos.shape[1], self._embed_dim), dtype=dtype)
        for sp in self._config.species:
            emb, _ = self.species_nets[f"z{sp}"](norm_desc)
            sp_mask = (z == sp).astype(dtype)[..., None]
            h = h + _apply_activation(emb, self._config.activation) * sp_mask
        shape = (pos.shape[0], pos.shape[1], pos.shape[1], self._embed_dim)
        h_i = mx.broadcast_to(h[:, :, None, :], shape)
        h_j = mx.broadcast_to(h[:, None, :, :], shape)
        r_scaled = (r / self._config.cutoff)[..., None]
        phi_fwd, _ = self.edge_net(mx.concatenate((h_i, h_j, r_scaled), axis=-1))
        phi_rev, _ = self.edge_net(mx.concatenate((h_j, h_i, r_scaled), axis=-1))
        phi_sym = 0.5 * (phi_fwd[..., 0] + phi_rev[..., 0]) * fc
        r_hat = mx.where(valid[..., None], vec / r[..., None], mx.array(0.0, dtype=dtype))
        return mx.sum(phi_sym[..., None] * r_hat, axis=2) * self.output_scale

    def predict_forces(
        self,
        positions: mx.array | np.ndarray,
        atomic_numbers: Sequence[int] | np.ndarray | mx.array | None = None,
        *,
        cell: Cell | None = None,
    ) -> mx.array:
        """Predict direct forces for one geometry of shape ``(A, 3)``.

        Args:
            positions: Coordinates of shape ``(A, 3)``.
            atomic_numbers: Optional atomic numbers if not set at construction.
            cell: Optional periodic cell.

        Returns:
            Forces of shape ``(A, 3)``.
        """

        z = self._atomic_numbers if atomic_numbers is None else as_mx_array(
            _parse_atomic_numbers(atomic_numbers), dtype=mx.int32
        )
        if z is None:
            raise ValueError("atomic_numbers must be supplied at construction or call time")
        pos = as_mx_array(positions)
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(f"positions must have shape (A, 3), got {pos.shape}")
        cells = None if cell is None else cell.matrix[None, :, :]
        return self.predict_forces_batch(pos[None, :, :], z[None, :], cells=cells)[0]

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Implement ``ForceTerm`` returning zero energy and direct forces.

        Args:
            positions: Coordinates of shape ``(N, 3)``.
            cell: Optional periodic cell.
            pairs: Unused neighbor-list argument retained for protocol parity.

        Returns:
            Tuple ``(zero_energy, forces)``.
        """

        del pairs
        forces = self.predict_forces(positions, cell=cell)
        return mx.array(0.0, dtype=forces.dtype), forces

    def state_dict(self) -> dict[str, np.ndarray]:
        """Return a read-only NumPy float32 snapshot of all model parameters."""

        return _snapshot_state_dict(self)

    def load_state_dict(self, state: Mapping[str, np.ndarray | mx.array]) -> None:
        """Restore parameters and standardization buffers from a snapshot dictionary.

        Args:
            state: Mapping from flattened parameter key to NumPy or MLX array.
        """

        _restore_state_dict(self, state)


@dataclass(frozen=True)
class MLIPEvaluationMetrics:
    """Dataset evaluation errors reporting both MAE and per-component RMSE.

    Attributes:
        energy_mae: Mean absolute error of per-frame total energies. ``NaN``
            for direct-force models without an energy head.
        energy_rmse: Root-mean-square error of per-frame total energies. ``NaN``
            for direct-force models without an energy head.
        force_mae: Mean absolute error across all ``(frame, atom, xyz)`` force
            components.
        force_rmse: Per-component root-mean-square error across all
            ``(frame, atom, xyz)`` force components.
        n_frames: Number of frames evaluated.
    """

    energy_mae: float
    energy_rmse: float
    force_mae: float
    force_rmse: float
    n_frames: int


@dataclass(frozen=True)
class MLIPTrainingConfig:
    """Hyperparameters for ``train_mlip``.

    Attributes:
        energy_weight: Weight multiplying per-frame energy MSE in the loss.
        force_weight: Weight multiplying per-component force MSE in the loss.
        learning_rate: Initial Adam learning rate.
        epochs: Number of full passes over ``train_data``.
        batch_size: Mini-batch size in frames.
        seed: Random seed controlling mini-batch shuffling.
        grad_clip_norm: Optional global gradient L2 norm ceiling.
        lr_schedule: Learning-rate schedule, ``"cosine"`` or ``"constant"``.
        min_learning_rate: Final learning rate floor for ``"cosine"`` decay.
        snapshot_steps: Optional explicit optimizer step indices to snapshot.
        n_snapshots: Optional count of automatically spaced weight snapshots
            covering step ``0`` through the final step.
        standardize_descriptors: Fit descriptor mean and std on ``train_data``
            when the model has not yet been standardized. Preserved untouched
            during warm-start continuation.
        restore_best: When ``True``, restore the lowest-loss epoch weights at
            the end of training. Defaults to ``False`` so the returned model
            matches the final weight snapshot.
    """

    energy_weight: float = 1.0
    force_weight: float = 100.0
    learning_rate: float = 1e-3
    epochs: int = 200
    batch_size: int = 32
    seed: int = 0
    grad_clip_norm: float | None = None
    lr_schedule: Literal["constant", "cosine"] = "cosine"
    min_learning_rate: float = 1e-5
    snapshot_steps: tuple[int, ...] | None = None
    n_snapshots: int | None = None
    standardize_descriptors: bool = True
    restore_best: bool = False

    def __post_init__(self) -> None:
        energy_weight = _require_nonneg_float(self.energy_weight, "energy_weight")
        force_weight = _require_nonneg_float(self.force_weight, "force_weight")
        if energy_weight == 0.0 and force_weight == 0.0:
            raise ValueError("at least one of energy_weight or force_weight must be positive")
        learning_rate = _require_positive_float(self.learning_rate, "learning_rate")
        min_lr = _require_nonneg_float(self.min_learning_rate, "min_learning_rate")
        epochs = _require_int(self.epochs, "epochs", minimum=1)
        batch_size = _require_int(self.batch_size, "batch_size", minimum=1)
        seed = _require_int(self.seed, "seed", minimum=0)
        grad_clip = (
            None
            if self.grad_clip_norm is None
            else _require_positive_float(self.grad_clip_norm, "grad_clip_norm")
        )
        if self.lr_schedule not in ("constant", "cosine"):
            raise ValueError(
                f"lr_schedule must be 'constant' or 'cosine', got {self.lr_schedule!r}"
            )
        if not isinstance(self.standardize_descriptors, bool):
            raise TypeError("standardize_descriptors must be a bool")
        if not isinstance(self.restore_best, bool):
            raise TypeError("restore_best must be a bool")
        if self.snapshot_steps is not None and self.n_snapshots is not None:
            raise ValueError("specify at most one of snapshot_steps and n_snapshots")
        snap_steps = (
            None
            if self.snapshot_steps is None
            else tuple(_require_int(s, "snapshot_steps", minimum=0) for s in self.snapshot_steps)
        )
        n_snaps = (
            None
            if self.n_snapshots is None
            else _require_int(self.n_snapshots, "n_snapshots", minimum=1)
        )
        object.__setattr__(self, "energy_weight", energy_weight)
        object.__setattr__(self, "force_weight", force_weight)
        object.__setattr__(self, "learning_rate", learning_rate)
        object.__setattr__(self, "min_learning_rate", min(min_lr, learning_rate))
        object.__setattr__(self, "epochs", epochs)
        object.__setattr__(self, "batch_size", batch_size)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "grad_clip_norm", grad_clip)
        object.__setattr__(self, "snapshot_steps", snap_steps)
        object.__setattr__(self, "n_snapshots", n_snaps)


@dataclass(frozen=True)
class MLIPTrainingResult:
    """Training history, final model, and captured weight snapshots.

    Attributes:
        model: Trained ``BehlerParrinelloMLP`` or ``DirectForceMLP``.
        train_loss: Per-epoch mean weighted training loss.
        val_loss: Per-epoch mean weighted validation loss (empty if no
            ``val_data`` was supplied).
        train_energy_mae: Per-epoch training energy MAE.
        train_energy_rmse: Per-epoch training energy RMSE.
        train_force_mae: Per-epoch training per-component force MAE.
        train_force_rmse: Per-epoch training per-component force RMSE.
        val_energy_mae: Per-epoch validation energy MAE.
        val_energy_rmse: Per-epoch validation energy RMSE.
        val_force_mae: Per-epoch validation per-component force MAE.
        val_force_rmse: Per-epoch validation per-component force RMSE.
        snapshot_steps: Optimizer step indices where snapshots were captured.
        weight_snapshots: Read-only NumPy float32 parameter dictionaries aligned
            with ``snapshot_steps``.
        best_epoch: Zero-indexed epoch with the lowest validation loss (or
            lowest training loss when ``val_data`` is ``None``).
        total_steps: Total number of optimizer updates performed.
    """

    model: BehlerParrinelloMLP | DirectForceMLP
    train_loss: tuple[float, ...]
    val_loss: tuple[float, ...]
    train_energy_mae: tuple[float, ...]
    train_energy_rmse: tuple[float, ...]
    train_force_mae: tuple[float, ...]
    train_force_rmse: tuple[float, ...]
    val_energy_mae: tuple[float, ...]
    val_energy_rmse: tuple[float, ...]
    val_force_mae: tuple[float, ...]
    val_force_rmse: tuple[float, ...]
    snapshot_steps: tuple[int, ...]
    weight_snapshots: tuple[dict[str, np.ndarray], ...]
    best_epoch: int
    total_steps: int


def _resolve_snapshot_steps(
    total_steps: int,
    snapshot_steps: tuple[int, ...] | None,
    n_snapshots: int | None,
) -> tuple[int, ...]:
    if snapshot_steps is not None:
        if any(step > total_steps for step in snapshot_steps):
            raise ValueError(f"snapshot_steps entries must not exceed total_steps={total_steps}")
        return tuple(sorted(set(snapshot_steps)))
    if n_snapshots is None:
        return ()
    if n_snapshots == 1:
        return (total_steps,)
    if n_snapshots >= total_steps + 1:
        return tuple(range(total_steps + 1))

    # Warped grid gives denser snapshots early in training and smooth spacing late.
    u = np.linspace(0.0, 1.0, n_snapshots, dtype=np.float64)
    warped = 0.35 * u + 0.65 * u * u
    raw = np.rint(warped * total_steps).astype(np.int64)
    raw[0] = 0
    raw[-1] = total_steps
    # Enforce strict monotonicity while keeping endpoints fixed at 0 and total_steps.
    for idx in range(1, n_snapshots - 1):
        if raw[idx] <= raw[idx - 1]:
            raw[idx] = raw[idx - 1] + 1
    for idx in range(n_snapshots - 2, 0, -1):
        if raw[idx] >= raw[idx + 1]:
            raw[idx] = raw[idx + 1] - 1
    return tuple(int(step) for step in raw.tolist())


def _batch_energy_forces_bp(
    model: BehlerParrinelloMLP,
    positions: mx.array,
    atomic_numbers: mx.array,
    cells: mx.array | None,
) -> tuple[mx.array, mx.array]:
    # Use mx.vjp rather than mx.value_and_grad with auxiliary outputs because
    # MLX detaches value_and_grad auxiliary tensors from an outer nn.value_and_grad.
    cotangent = mx.ones((positions.shape[0],), dtype=positions.dtype)
    outputs, vjps = mx.vjp(
        lambda pos: model.interaction_energies_batch(pos, atomic_numbers, cells=cells),
        [positions],
        [cotangent],
    )
    return outputs[0], -vjps[0]


def evaluate_mlip(
    model: BehlerParrinelloMLP | DirectForceMLP,
    dataset: MLIPDataset,
    *,
    batch_size: int = 64,
) -> MLIPEvaluationMetrics:
    """Evaluate energy and per-component force MAE and RMSE on a dataset.

    Args:
        model: Conservative ``BehlerParrinelloMLP`` or direct ``DirectForceMLP``.
        dataset: Reference dataset in float64 precision.
        batch_size: Number of frames evaluated per batch.

    Returns:
        ``MLIPEvaluationMetrics`` with exact float64 residual aggregation.
    """

    batch_size_int = _require_int(batch_size, "batch_size", minimum=1)
    _validate_species_in_config(dataset.atomic_numbers, model.config)
    z_mat = dataset.atomic_numbers_matrix()

    is_conservative = isinstance(model, BehlerParrinelloMLP)
    e_ref_f64 = (
        _frame_reference_energies_f64(model.config, z_mat)
        if is_conservative
        else np.zeros(dataset.n_frames, dtype=np.float64)
    )
    e_target_int_f64 = dataset.energies - e_ref_f64

    sum_abs_e = 0.0
    sum_sq_e = 0.0
    sum_abs_f = 0.0
    sum_sq_f = 0.0
    n_force_components = 0

    for start in range(0, dataset.n_frames, batch_size_int):
        stop = min(dataset.n_frames, start + batch_size_int)
        pos = as_mx_array(dataset.positions[start:stop], dtype=mx.float32)
        z = as_mx_array(z_mat[start:stop], dtype=mx.int32)
        cells = (
            None
            if dataset.cells is None
            else as_mx_array(dataset.cells[start:stop], dtype=mx.float32)
        )
        if is_conservative:
            assert isinstance(model, BehlerParrinelloMLP)
            pred_e_int, pred_f = _batch_energy_forces_bp(model, pos, z, cells)
            mx.eval(pred_e_int, pred_f)
            e_err = np.asarray(pred_e_int, dtype=np.float64) - e_target_int_f64[start:stop]
            sum_abs_e += float(np.sum(np.abs(e_err)))
            sum_sq_e += float(np.sum(e_err * e_err))
        else:
            assert isinstance(model, DirectForceMLP)
            pred_f = model.predict_forces_batch(pos, z, cells=cells)
            mx.eval(pred_f)

        f_err = np.asarray(pred_f, dtype=np.float64) - dataset.forces[start:stop]
        sum_abs_f += float(np.sum(np.abs(f_err)))
        sum_sq_f += float(np.sum(f_err * f_err))
        n_force_components += int(f_err.size)

    if is_conservative:
        energy_mae = sum_abs_e / dataset.n_frames
        energy_rmse = math.sqrt(sum_sq_e / dataset.n_frames)
    else:
        energy_mae = float("nan")
        energy_rmse = float("nan")
    force_mae = sum_abs_f / n_force_components
    force_rmse = math.sqrt(sum_sq_f / n_force_components)
    return MLIPEvaluationMetrics(
        energy_mae=energy_mae,
        energy_rmse=energy_rmse,
        force_mae=force_mae,
        force_rmse=force_rmse,
        n_frames=dataset.n_frames,
    )


def train_mlip(
    model: BehlerParrinelloMLP | DirectForceMLP,
    train_data: MLIPDataset,
    *,
    val_data: MLIPDataset | None = None,
    config: MLIPTrainingConfig | None = None,
    energy_weight: float | None = None,
    force_weight: float | None = None,
    learning_rate: float | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    seed: int | None = None,
    grad_clip_norm: float | None = None,
    lr_schedule: Literal["constant", "cosine"] | None = None,
    snapshot_steps: Sequence[int] | None = None,
    n_snapshots: int | None = None,
    standardize_descriptors: bool | None = None,
    restore_best: bool | None = None,
) -> MLIPTrainingResult:
    """Train or warm-start continue a pure-MLX interatomic potential.

    Passing a previously trained model continues optimizing its current weights
    and preserves its existing descriptor standardization statistics.

    Args:
        model: ``BehlerParrinelloMLP`` (energy and force training) or
            ``DirectForceMLP`` (direct force training).
        train_data: Training dataset.
        val_data: Optional held-out validation dataset (kept disjoint by group).
        config: Optional ``MLIPTrainingConfig`` providing defaults for all
            hyperparameters. Any explicit keyword arguments override ``config``.
        energy_weight: Override for per-frame energy MSE weight.
        force_weight: Override for per-component force MSE weight.
        learning_rate: Override for initial Adam learning rate.
        epochs: Override for number of training epochs.
        batch_size: Override for mini-batch size in frames.
        seed: Override for shuffling RNG seed.
        grad_clip_norm: Override for global gradient L2 norm clip.
        lr_schedule: Override for learning-rate schedule (``"constant"`` or
            ``"cosine"``).
        snapshot_steps: Override for explicit optimizer steps to snapshot.
        n_snapshots: Override for count of automatically spaced snapshots.
        standardize_descriptors: Override for fitting descriptor mean and std
            when not already standardized.
        restore_best: Override for restoring lowest-loss epoch weights at the
            end of training.

    Returns:
        ``MLIPTrainingResult`` with MAE and per-component RMSE histories,
        captured weight snapshots, and the trained model.
    """

    if not isinstance(model, (BehlerParrinelloMLP, DirectForceMLP)):
        raise TypeError("model must be a BehlerParrinelloMLP or DirectForceMLP")
    base = MLIPTrainingConfig() if config is None else config
    resolved_snap_steps = (
        base.snapshot_steps
        if snapshot_steps is None
        else tuple(int(s) for s in snapshot_steps)
    )
    resolved_n_snaps = base.n_snapshots if n_snapshots is None else n_snapshots
    if snapshot_steps is not None and n_snapshots is None:
        resolved_n_snaps = None
    elif n_snapshots is not None and snapshot_steps is None:
        resolved_snap_steps = None

    cfg = MLIPTrainingConfig(
        energy_weight=base.energy_weight if energy_weight is None else energy_weight,
        force_weight=base.force_weight if force_weight is None else force_weight,
        learning_rate=base.learning_rate if learning_rate is None else learning_rate,
        epochs=base.epochs if epochs is None else epochs,
        batch_size=base.batch_size if batch_size is None else batch_size,
        seed=base.seed if seed is None else seed,
        grad_clip_norm=base.grad_clip_norm if grad_clip_norm is None else grad_clip_norm,
        lr_schedule=base.lr_schedule if lr_schedule is None else lr_schedule,
        min_learning_rate=base.min_learning_rate,
        snapshot_steps=resolved_snap_steps,
        n_snapshots=resolved_n_snaps,
        standardize_descriptors=(
            base.standardize_descriptors
            if standardize_descriptors is None
            else standardize_descriptors
        ),
        restore_best=base.restore_best if restore_best is None else restore_best,
    )

    _validate_species_in_config(train_data.atomic_numbers, model.config)
    if val_data is not None:
        _validate_species_in_config(val_data.atomic_numbers, model.config)

    if cfg.standardize_descriptors and not model.is_descriptor_standardized:
        model.fit_descriptor_standardization(train_data, batch_size=cfg.batch_size)

    n_train = train_data.n_frames
    steps_per_epoch = math.ceil(n_train / cfg.batch_size)
    total_steps = cfg.epochs * steps_per_epoch
    target_snap_steps = _resolve_snapshot_steps(total_steps, cfg.snapshot_steps, cfg.n_snapshots)
    target_snap_set = set(target_snap_steps)

    lr_obj: Any
    if cfg.lr_schedule == "cosine" and total_steps > 1:
        lr_obj = optim.cosine_decay(cfg.learning_rate, total_steps, end=cfg.min_learning_rate)
    else:
        lr_obj = cfg.learning_rate
    optimizer = optim.Adam(learning_rate=lr_obj)

    is_conservative = isinstance(model, BehlerParrinelloMLP)
    z_train_mat = train_data.atomic_numbers_matrix()
    e_ref_train_f64 = (
        _frame_reference_energies_f64(model.config, z_train_mat)
        if is_conservative
        else np.zeros(n_train, dtype=np.float64)
    )
    e_target_int_f64 = train_data.energies - e_ref_train_f64

    if is_conservative:
        def loss_and_preds(
            net: BehlerParrinelloMLP,
            pos: mx.array,
            z: mx.array,
            cells: mx.array | None,
            target_e: mx.array,
            target_f: mx.array,
        ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
            pred_e, pred_f = _batch_energy_forces_bp(net, pos, z, cells)
            e_mse = mx.mean((pred_e - target_e) ** 2)
            f_mse = mx.mean((pred_f - target_f) ** 2)
            loss = cfg.energy_weight * e_mse + cfg.force_weight * f_mse
            return loss, (pred_e, pred_f)
    else:
        def loss_and_preds(
            net: DirectForceMLP,
            pos: mx.array,
            z: mx.array,
            cells: mx.array | None,
            target_e: mx.array,
            target_f: mx.array,
        ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
            del target_e
            pred_f = net.predict_forces_batch(pos, z, cells=cells)
            loss = mx.mean((pred_f - target_f) ** 2)
            return loss, (mx.zeros((pos.shape[0],), dtype=pos.dtype), pred_f)

    value_and_grad_fn = nn.value_and_grad(model, loss_and_preds)

    captured_steps: list[int] = []
    captured_snapshots: list[dict[str, np.ndarray]] = []
    if 0 in target_snap_set:
        captured_steps.append(0)
        captured_snapshots.append(model.state_dict())

    train_loss_hist: list[float] = []
    val_loss_hist: list[float] = []
    train_e_mae_hist: list[float] = []
    train_e_rmse_hist: list[float] = []
    train_f_mae_hist: list[float] = []
    train_f_rmse_hist: list[float] = []
    val_e_mae_hist: list[float] = []
    val_e_rmse_hist: list[float] = []
    val_f_mae_hist: list[float] = []
    val_f_rmse_hist: list[float] = []

    rng = np.random.default_rng(cfg.seed)
    best_epoch = 0
    best_metric = float("inf")
    best_state: dict[str, np.ndarray] | None = None
    step = 0

    with _bounded_metal_cache():
        for epoch in range(cfg.epochs):
            order = rng.permutation(n_train)
            epoch_loss_sum = 0.0
            sum_abs_e = 0.0
            sum_sq_e = 0.0
            sum_abs_f = 0.0
            sum_sq_f = 0.0
            n_force_components = 0

            for start in range(0, n_train, cfg.batch_size):
                batch_idx = order[start : min(n_train, start + cfg.batch_size)]
                batch_n = int(batch_idx.size)
                pos = as_mx_array(train_data.positions[batch_idx], dtype=mx.float32)
                z = as_mx_array(z_train_mat[batch_idx], dtype=mx.int32)
                cells = (
                    None
                    if train_data.cells is None
                    else as_mx_array(train_data.cells[batch_idx], dtype=mx.float32)
                )
                target_e = as_mx_array(e_target_int_f64[batch_idx], dtype=mx.float32)
                target_f = as_mx_array(train_data.forces[batch_idx], dtype=mx.float32)

                (loss, (pred_e, pred_f)), grads = value_and_grad_fn(
                    model, pos, z, cells, target_e, target_f
                )
                if cfg.grad_clip_norm is not None:
                    grads, _ = optim.clip_grad_norm(grads, cfg.grad_clip_norm)
                optimizer.update(model, grads)
                mx.eval(model.parameters(), optimizer.state, loss, pred_e, pred_f)

                step += 1
                if step in target_snap_set:
                    captured_steps.append(step)
                    captured_snapshots.append(model.state_dict())

                epoch_loss_sum += float(loss.item()) * batch_n
                if is_conservative:
                    e_err = np.asarray(pred_e, dtype=np.float64) - e_target_int_f64[batch_idx]
                    sum_abs_e += float(np.sum(np.abs(e_err)))
                    sum_sq_e += float(np.sum(e_err * e_err))
                f_err = np.asarray(pred_f, dtype=np.float64) - train_data.forces[batch_idx]
                sum_abs_f += float(np.sum(np.abs(f_err)))
                sum_sq_f += float(np.sum(f_err * f_err))
                n_force_components += int(f_err.size)

            train_loss = epoch_loss_sum / n_train
            train_loss_hist.append(train_loss)
            if is_conservative:
                train_e_mae_hist.append(sum_abs_e / n_train)
                train_e_rmse_hist.append(math.sqrt(sum_sq_e / n_train))
            else:
                train_e_mae_hist.append(float("nan"))
                train_e_rmse_hist.append(float("nan"))
            train_f_mae_hist.append(sum_abs_f / n_force_components)
            train_f_rmse_hist.append(math.sqrt(sum_sq_f / n_force_components))

            monitor_metric = train_loss
            if val_data is not None:
                val_metrics = evaluate_mlip(model, val_data, batch_size=cfg.batch_size)
                val_e_mae_hist.append(val_metrics.energy_mae)
                val_e_rmse_hist.append(val_metrics.energy_rmse)
                val_f_mae_hist.append(val_metrics.force_mae)
                val_f_rmse_hist.append(val_metrics.force_rmse)
                if is_conservative:
                    val_loss = (
                        cfg.energy_weight * (val_metrics.energy_rmse**2)
                        + cfg.force_weight * (val_metrics.force_rmse**2)
                    )
                else:
                    val_loss = val_metrics.force_rmse**2
                val_loss_hist.append(val_loss)
                monitor_metric = val_loss

            if monitor_metric < best_metric:
                best_metric = monitor_metric
                best_epoch = epoch
                if cfg.restore_best:
                    best_state = model.state_dict()

    if cfg.restore_best and best_state is not None:
        model.load_state_dict(best_state)

    return MLIPTrainingResult(
        model=model,
        train_loss=tuple(train_loss_hist),
        val_loss=tuple(val_loss_hist),
        train_energy_mae=tuple(train_e_mae_hist),
        train_energy_rmse=tuple(train_e_rmse_hist),
        train_force_mae=tuple(train_f_mae_hist),
        train_force_rmse=tuple(train_f_rmse_hist),
        val_energy_mae=tuple(val_e_mae_hist),
        val_energy_rmse=tuple(val_e_rmse_hist),
        val_force_mae=tuple(val_f_mae_hist),
        val_force_rmse=tuple(val_f_rmse_hist),
        snapshot_steps=tuple(captured_steps),
        weight_snapshots=tuple(captured_snapshots),
        best_epoch=best_epoch,
        total_steps=step,
    )


@dataclass(frozen=True)
class EnsemblePrediction:
    """Multi-model predictions and population spread statistics (``ddof=0``).

    Attributes:
        member_energies: Per-member total energies, shape ``(M,)`` for one
            geometry or ``(M, B)`` for a batch of ``B`` geometries.
        member_forces: Per-member forces, shape ``(M, N, 3)`` or
            ``(M, B, N, 3)``.
        member_atomic_energies: Per-member per-atom total energies, shape
            ``(M, N)`` or ``(M, B, N)``.
        energy_mean: Mean energy across members, scalar or shape ``(B,)``.
        energy_std: Population standard deviation of energies across members,
            scalar or shape ``(B,)``.
        force_mean: Mean force vector per atom, shape ``(N, 3)`` or
            ``(B, N, 3)``.
        force_std: Component-wise population standard deviation of forces
            across members, shape ``(N, 3)`` or ``(B, N, 3)``.
        atom_force_spread: Per-atom vector RMS force spread
            ``sqrt(mean_m ||F_m - F_mean||^2)``, shape ``(N,)`` or ``(B, N)``.
        max_atom_force_spread: Maximum ``atom_force_spread`` over atoms,
            scalar or shape ``(B,)``.
    """

    member_energies: mx.array
    member_forces: mx.array
    member_atomic_energies: mx.array
    energy_mean: mx.array
    energy_std: mx.array
    force_mean: mx.array
    force_std: mx.array
    atom_force_spread: mx.array
    max_atom_force_spread: mx.array


class MLIPEnsemble:
    """Committee of ``BehlerParrinelloMLP`` models for uncertainty estimation.

    Evaluates ``M >= 1`` independently trained models on single ``(N, 3)`` or
    batched ``(B, N, 3)`` geometries and computes mean predictions together
    with population energy and vector force spreads (``ddof=0``).
    """

    uses_neighbor_list = False
    supports_virial = False
    supports_npt = False

    def __init__(
        self,
        models: Sequence[BehlerParrinelloMLP],
        *,
        cutoff: float,
        atomic_numbers: Sequence[int] | np.ndarray | mx.array,
        name: str = "mlip_ensemble",
    ) -> None:
        """Validate ensemble members and shared system metadata.

        Args:
            models: Nonempty sequence of ``BehlerParrinelloMLP`` instances.
            cutoff: Shared interaction cutoff radius matching every member.
            atomic_numbers: Atomic numbers of shape ``(N,)`` supported by all
                members.
            name: Optional label when used as a mean-energy ``ForceTerm``.
        """

        members = tuple(models)
        if not members:
            raise ValueError("models must contain at least one BehlerParrinelloMLP")
        cutoff_val = _require_positive_float(cutoff, "cutoff")
        z_np = _parse_atomic_numbers(atomic_numbers)
        if z_np.ndim != 1:
            raise ValueError("atomic_numbers must be a 1D vector of length N")
        for idx, member in enumerate(members):
            if not isinstance(member, BehlerParrinelloMLP):
                raise TypeError(f"member {idx} must be a BehlerParrinelloMLP")
            if not math.isclose(member.config.cutoff, cutoff_val, rel_tol=0.0, abs_tol=1e-6):
                raise ValueError(
                    f"member {idx} cutoff {member.config.cutoff} does not match {cutoff_val}"
                )
            _validate_species_in_config(z_np, member.config)
        self._models = members
        self.cutoff = cutoff_val
        self.name = name
        self._atomic_numbers_np = z_np
        self._atomic_numbers = as_mx_array(z_np, dtype=mx.int32)

    def __len__(self) -> int:
        """Return the number of ensemble members."""

        return len(self._models)

    @property
    def models(self) -> tuple[BehlerParrinelloMLP, ...]:
        """Tuple of ensemble member models."""

        return self._models

    def predict(
        self,
        positions: mx.array | np.ndarray,
        *,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> EnsemblePrediction:
        """Evaluate every member on one geometry ``(N, 3)`` or batch ``(B, N, 3)``.

        Args:
            positions: Coordinates of shape ``(N, 3)`` or ``(B, N, 3)``.
            cell: Optional periodic ``Cell`` (applied to all frames in a batch).
            pairs: Optional compact periodic neighbor pairs for a single
                geometry ``(N, 3)`` with a periodic ``cell``.

        Returns:
            ``EnsemblePrediction`` with per-member outputs and spread statistics.
        """

        pos = as_mx_array(positions)
        n_atoms = self._atomic_numbers_np.size
        if pos.ndim == 2:
            if pos.shape != (n_atoms, 3):
                raise ValueError(f"positions must have shape ({n_atoms}, 3), got {pos.shape}")
            single = True
            pos_batch = pos[None, :, :]
        elif pos.ndim == 3:
            if pos.shape[0] < 1 or pos.shape[1:] != (n_atoms, 3):
                raise ValueError(
                    f"batched positions must have shape (B, {n_atoms}, 3), got {pos.shape}"
                )
            if pairs is not None:
                raise ValueError("pairs cannot be provided for batched ensemble evaluation")
            single = False
            pos_batch = pos
        else:
            raise ValueError(f"positions must have 2 or 3 dimensions, got {pos.shape}")

        member_e: list[mx.array] = []
        member_f: list[mx.array] = []
        member_ae: list[mx.array] = []

        if single and pairs is not None:
            for member in self._models:
                term = MLIPForceTerm(
                    member,
                    self._atomic_numbers_np,
                    cutoff=self.cutoff,
                    periodic=(cell is not None),
                )
                graph = term.graph(pos, cell=cell, pairs=pairs)
                e_val, f_val = term.energy_forces(pos, cell=cell, pairs=pairs)
                ae_val = member.atomic_energies(graph)
                member_e.append(e_val)
                member_f.append(f_val)
                member_ae.append(ae_val)
        else:
            batch_size = pos_batch.shape[0]
            cells_mx = (
                None
                if cell is None
                else mx.broadcast_to(cell.matrix[None, :, :], (batch_size, 3, 3))
            )
            z_batch = mx.broadcast_to(self._atomic_numbers[None, :], (batch_size, n_atoms))
            for member in self._models:
                def _sum_energy(
                    p: mx.array,
                    net: BehlerParrinelloMLP = member,
                ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
                    vec, adj = _positions_to_batch_geometry(p, self.cutoff, cells=cells_mx)
                    atomic_int, atomic_ref, _, _ = net._forward_batch(vec, adj, z_batch)
                    atomic_tot = atomic_int + atomic_ref
                    frame_e = mx.sum(atomic_tot, axis=1)
                    return mx.sum(frame_e), (frame_e, atomic_tot)

                (_, (frame_e, atomic_tot)), grad_p = mx.value_and_grad(_sum_energy)(pos_batch)
                forces_b = -grad_p
                if single:
                    member_e.append(frame_e[0])
                    member_f.append(forces_b[0])
                    member_ae.append(atomic_tot[0])
                else:
                    member_e.append(frame_e)
                    member_f.append(forces_b)
                    member_ae.append(atomic_tot)

        e_stack = mx.stack(member_e, axis=0)
        f_stack = mx.stack(member_f, axis=0)
        ae_stack = mx.stack(member_ae, axis=0)

        energy_mean = mx.mean(e_stack, axis=0)
        e_diff = e_stack - energy_mean[None, ...]
        energy_std = mx.sqrt(mx.maximum(mx.mean(e_diff * e_diff, axis=0), 0.0))

        force_mean = mx.mean(f_stack, axis=0)
        f_diff = f_stack - force_mean[None, ...]
        force_var = mx.mean(f_diff * f_diff, axis=0)
        force_std = mx.sqrt(mx.maximum(force_var, 0.0))
        atom_force_spread = mx.sqrt(mx.maximum(mx.sum(force_var, axis=-1), 0.0))
        max_atom_force_spread = mx.max(atom_force_spread, axis=-1)

        return EnsemblePrediction(
            member_energies=e_stack,
            member_forces=f_stack,
            member_atomic_energies=ae_stack,
            energy_mean=energy_mean,
            energy_std=energy_std,
            force_mean=force_mean,
            force_std=force_std,
            atom_force_spread=atom_force_spread,
            max_atom_force_spread=max_atom_force_spread,
        )

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return ensemble mean energy and forces for ``ForceTerm`` compatibility.

        Args:
            positions: Coordinates of shape ``(N, 3)``.
            cell: Optional periodic cell.
            pairs: Optional compact periodic neighbor pairs.

        Returns:
            Tuple ``(energy_mean, force_mean)``.
        """

        pred = self.predict(positions, cell=cell, pairs=pairs)
        return pred.energy_mean, pred.force_mean


__all__ = [
    "AtomicInspection",
    "BOHR_TO_ANGSTROM",
    "BehlerParrinelloConfig",
    "BehlerParrinelloMLP",
    "DescriptorChannel",
    "DirectForceMLP",
    "EV_TO_KJ_MOL",
    "EnsemblePrediction",
    "HARTREE_TO_KJ_MOL",
    "KCAL_TO_KJ_MOL",
    "MLIPDataset",
    "MLIPEnsemble",
    "MLIPEvaluationMetrics",
    "MLIPTrainingConfig",
    "MLIPTrainingResult",
    "evaluate_mlip",
    "fit_atomic_reference_energies",
    "train_mlip",
]
