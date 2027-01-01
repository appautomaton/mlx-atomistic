"""Pure-MLX trainable Behler-Parrinello potentials, grouped datasets, and ensembles.

Provides ``MLIPDataset`` with CODATA 2018 unit conversion and trajectory-grouped
splits, ``BehlerParrinelloMLP`` with species-resolved Gaussian ``G2``/``G4``
descriptors and exact FP32 Metal linear layers, ``train_mlip`` / ``evaluate_mlip``
reporting MAE and per-component RMSE with weight snapshots and warm-start
continuation, and ``MLIPEnsemble`` for multi-model uncertainty quantification.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils as mutils
import numpy as np

from mlx_atomistic import _admission, _bp_ensemble, _bp_local
from mlx_atomistic._metal_precision import linear_fp32
from mlx_atomistic.core import Cell, _bounded_metal_limit_bytes, _stricter_limit, as_mx_array
from mlx_atomistic.mlip import MLIPForceTerm, MLIPGraph

# CODATA 2018 physical unit conversion constants.
BOHR_TO_ANGSTROM: float = 0.529177210903
HARTREE_TO_KJ_MOL: float = 2625.4996394798254
EV_TO_KJ_MOL: float = 96.48533212331002
KCAL_TO_KJ_MOL: float = 4.184

_LENGTH_ALIASES = {"angstrom": "angstrom", "bohr": "bohr", "nm": "nm"}
_LENGTH_TO_ANGSTROM = {"angstrom": 1.0, "bohr": BOHR_TO_ANGSTROM, "nm": 10.0}
_ENERGY_ALIASES = {"kj/mol": "kJ/mol", "hartree": "hartree", "ev": "eV", "kcal/mol": "kcal/mol"}
_ENERGY_TO_KJ_MOL = {
    "kJ/mol": 1.0,
    "hartree": HARTREE_TO_KJ_MOL,
    "eV": EV_TO_KJ_MOL,
    "kcal/mol": KCAL_TO_KJ_MOL,
}

_SAFETENSORS_FORMAT_TAG = "mlx_atomistic.behler_parrinello.v1"
_MIN_DIST_SQ: float = 1e-12
_ANGULAR_CHUNK_THRESHOLD = 64
_ANGULAR_CHUNK_SIZE = 16
_BATCH_LAYOUT_ADMISSION = _admission.Workspace()
_FROZEN_BUFFER_KEYS = ["descriptor_mean", "descriptor_std", "output_scale"]


def _normalize_unit(unit: str, aliases: Mapping[str, str], name: str) -> str:
    if not isinstance(unit, str) or unit.strip().lower() not in aliases:
        raise ValueError(f"unsupported {name} {unit!r}, expected one of {sorted(aliases.values())}")
    return aliases[unit.strip().lower()]


def _parse_atomic_numbers(values: Sequence[int] | np.ndarray | mx.array) -> np.ndarray:
    arr = np.asarray(values)
    if (
        arr.ndim not in (1, 2)
        or arr.size == 0
        or arr.dtype == np.bool_
        or not np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError("atomic_numbers must be a nonempty 1D or 2D integer array in [1, 118]")
    out = np.array(arr, dtype=np.int32, copy=True)
    if np.any((out < 1) | (out > 118)):
        raise ValueError("atomic_numbers must lie in [1, 118]")
    return out


def _require_f64(value: object, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
        raise ValueError(f"{name} must be a real numeric array")
    arr = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    if shape is not None and arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    return arr


def _require_float(
    value: object, name: str, *, positive: bool = False, nonneg: bool = False
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or (positive and out <= 0.0) or (nonneg and out < 0.0):
        raise ValueError(f"invalid {name}: {value!r}")
    return out


def _require_int(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    out = int(value)
    if out < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {out}")
    return out


def _set_frozen(obj: object, **values: Any) -> None:
    for key, val in values.items():
        object.__setattr__(obj, key, val)


@contextmanager
def _bounded_metal_cache(working_bytes: int = 0) -> Iterator[None]:
    """Bound the MLX Metal buffer cache during GPU loops and restore it in finally.

    A cache smaller than ``working_bytes``, the memory of one step, would free and allocate the
    same buffers in every step.
    """
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        yield
        return
    limit = _bounded_metal_limit_bytes(
        cap_bytes=max(1_000_000_000, working_bytes), fraction=0.10, floor_bytes=128_000_000
    )
    with _stricter_limit(mx.set_cache_limit, limit):
        yield


@dataclass(frozen=True)
class MLIPDataset:
    """Trajectory-grouped atomistic dataset stored in float64 precision."""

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
        length_unit = _normalize_unit(self.length_unit, _LENGTH_ALIASES, "length_unit")
        energy_unit = _normalize_unit(self.energy_unit, _ENERGY_ALIASES, "energy_unit")

        positions = _require_f64(self.positions, "positions")
        if positions.ndim != 3 or min(positions.shape[:2]) < 1 or positions.shape[2] != 3:
            raise ValueError("positions must have shape (n_frames, n_atoms, 3) with >= 1 frame")
        n_frames, n_atoms, _ = positions.shape

        atomic_numbers = _parse_atomic_numbers(self.atomic_numbers)
        expected_z = (n_atoms,) if atomic_numbers.ndim == 1 else (n_frames, n_atoms)
        if atomic_numbers.shape != expected_z:
            raise ValueError(f"atomic_numbers shape {atomic_numbers.shape} != {expected_z}")

        energies = _require_f64(self.energies, "energies", (n_frames,))
        forces = _require_f64(self.forces, "forces", (n_frames, n_atoms, 3))

        raw_groups = np.asarray(self.group_ids, dtype=object)
        if raw_groups.ndim != 1 or raw_groups.shape != (n_frames,):
            raise ValueError(f"group_ids must have shape ({n_frames},)")
        group_list = raw_groups.tolist()
        if any(not isinstance(item, str) or not item.strip() for item in group_list):
            raise ValueError("group_ids entries must be non-blank strings")
        group_ids = np.array(group_list, dtype=str)

        step_indices: np.ndarray | None = None
        if self.step_indices is not None:
            raw_steps = np.asarray(self.step_indices)
            if (
                raw_steps.shape != (n_frames,)
                or raw_steps.dtype == np.bool_
                or not np.issubdtype(raw_steps.dtype, np.integer)
            ):
                raise ValueError(f"step_indices must be an int array of shape ({n_frames},)")
            step_indices = np.array(raw_steps, dtype=np.int64, copy=True)

        cells: np.ndarray | None = None
        if self.cells is not None:
            cells = _require_f64(self.cells, "cells", (n_frames, 3, 3))
            dets = np.linalg.det(cells)
            if np.any(~np.isfinite(dets)) or np.any(dets <= 0.0):
                raise ValueError("cells must be non-singular right-handed matrices (det > 0)")

        for arr in (atomic_numbers, positions, energies, forces, group_ids, step_indices, cells):
            if arr is not None:
                arr.setflags(write=False)

        _set_frozen(
            self,
            atomic_numbers=atomic_numbers,
            positions=positions,
            energies=energies,
            forces=forces,
            group_ids=group_ids,
            step_indices=step_indices,
            cells=cells,
            length_unit=length_unit,
            energy_unit=energy_unit,
        )

    def __len__(self) -> int:
        """Return frame count."""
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
        """Return atomic numbers broadcast to ``(n_frames, n_atoms)``."""
        if self.atomic_numbers.ndim == 2:
            return self.atomic_numbers
        return np.broadcast_to(self.atomic_numbers[None, :], (self.n_frames, self.n_atoms))

    def convert_units(
        self, *, length_unit: str = "angstrom", energy_unit: str = "kJ/mol"
    ) -> MLIPDataset:
        """Convert coordinates, cells, energies, and forces using CODATA 2018 factors."""
        dst_len = _normalize_unit(length_unit, _LENGTH_ALIASES, "length_unit")
        dst_ene = _normalize_unit(energy_unit, _ENERGY_ALIASES, "energy_unit")
        len_scale = _LENGTH_TO_ANGSTROM[self.length_unit] / _LENGTH_TO_ANGSTROM[dst_len]
        ene_scale = _ENERGY_TO_KJ_MOL[self.energy_unit] / _ENERGY_TO_KJ_MOL[dst_ene]
        return replace(
            self,
            positions=self.positions * len_scale,
            energies=self.energies * ene_scale,
            forces=self.forces * (ene_scale / len_scale),
            cells=None if self.cells is None else self.cells * len_scale,
            length_unit=dst_len,
            energy_unit=dst_ene,
        )

    @classmethod
    def from_arrays(
        cls,
        atomic_numbers: Sequence[int] | np.ndarray,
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
        """Build a dataset from arrays, defaulting omitted ``group_ids`` to ``"run_0"``."""
        pos_arr = _require_f64(positions, "positions")
        if pos_arr.ndim != 3 or pos_arr.shape[0] < 1:
            raise ValueError("positions must have shape (n_frames, n_atoms, 3)")
        if group_ids is None:
            group_ids = np.full(pos_arr.shape[0], "run_0")
            if step_indices is None:
                step_indices = np.arange(pos_arr.shape[0], dtype=np.int64)
        return cls(
            atomic_numbers=np.asarray(atomic_numbers),
            positions=pos_arr,
            energies=np.asarray(energies),
            forces=np.asarray(forces),
            group_ids=np.asarray(group_ids, dtype=object),
            step_indices=None if step_indices is None else np.asarray(step_indices),
            cells=None if cells is None else np.asarray(cells),
            length_unit=length_unit,
            energy_unit=energy_unit,
        )

    def _subset(self, indices: np.ndarray) -> MLIPDataset:
        idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim != 1 or idx.size == 0:
            raise ValueError("dataset subset must select at least one frame")
        return replace(
            self,
            atomic_numbers=(
                self.atomic_numbers[idx] if self.atomic_numbers.ndim == 2 else self.atomic_numbers
            ),
            positions=self.positions[idx],
            energies=self.energies[idx],
            forces=self.forces[idx],
            group_ids=self.group_ids[idx],
            step_indices=None if self.step_indices is None else self.step_indices[idx],
            cells=None if self.cells is None else self.cells[idx],
        )

    def split_by_group(
        self, train_groups: Sequence[str], val_groups: Sequence[str]
    ) -> tuple[MLIPDataset, MLIPDataset]:
        """Split the dataset into strictly disjoint trajectory groups."""
        train_set, val_set = {str(g) for g in train_groups}, {str(g) for g in val_groups}
        if not train_set or not val_set:
            raise ValueError("train_groups and val_groups must both be nonempty")
        if overlap := sorted(train_set & val_set):
            raise ValueError(f"train_groups and val_groups must be disjoint, overlap: {overlap}")
        if missing := sorted((train_set | val_set) - set(self.unique_groups)):
            raise ValueError(f"unknown group(s) not present in dataset: {missing}")
        return (
            self._subset(np.flatnonzero(np.isin(self.group_ids, list(train_set)))),
            self._subset(np.flatnonzero(np.isin(self.group_ids, list(val_set)))),
        )

    def leave_one_group_out(
        self, groups: Sequence[str] | None = None
    ) -> list[tuple[str, MLIPDataset, MLIPDataset]]:
        """Generate leave-one-trajectory-out cross-validation folds."""
        selected = list(self.unique_groups) if groups is None else [str(g) for g in groups]
        if len(set(selected)) != len(selected):
            raise ValueError("groups must not contain duplicates")
        if missing := sorted(set(selected) - set(self.unique_groups)):
            raise ValueError(f"unknown group(s) not present in dataset: {missing}")
        if len(selected) < 2:
            raise ValueError("leave_one_group_out requires at least 2 groups")
        return [
            (held, *self.split_by_group([g for g in selected if g != held], [held]))
            for held in selected
        ]

    def filter_by_step(self, min_step: int) -> MLIPDataset:
        """Keep frames with ``step_indices >= min_step``."""
        min_step_int = _require_int(min_step, "min_step", minimum=0)
        if self.step_indices is None:
            raise ValueError("step_indices must be present to call filter_by_step")
        keep = np.flatnonzero(self.step_indices >= min_step_int)
        if keep.size == 0:
            raise ValueError(f"no frames remain with step_indices >= {min_step_int}")
        return self._subset(keep)


def fit_atomic_reference_energies(dataset: MLIPDataset) -> dict[int, float]:
    """Fit rank-aware per-species baseline energies in float64.

    Assigns uniform ``mean(E / N_atoms)`` per species for rank-1 stoichiometry
    matrices and solves float64 minimum-norm ``lstsq`` when rank > 1.
    """
    species, z_mat = dataset.species, dataset.atomic_numbers_matrix()
    stoich = np.stack([np.sum(z_mat == z, axis=1, dtype=np.float64) for z in species], axis=1)
    values = _solve_reference_energies(stoich, np.asarray(dataset.energies, dtype=np.float64))
    return {int(z): float(value) for z, value in zip(species, values, strict=True)}


def _solve_reference_energies(stoich: np.ndarray, energies: np.ndarray) -> np.ndarray:
    """Return one energy for each column of the frame-by-species atom counts."""
    if int(np.linalg.matrix_rank(stoich)) <= 1:
        return np.full(stoich.shape[1], np.mean(energies / np.sum(stoich, axis=1)))
    return np.linalg.lstsq(stoich, energies, rcond=None)[0]


@dataclass(frozen=True)
class DescriptorChannel:
    """Metadata describing one contiguous slice of an atomic descriptor vector."""

    kind: Literal["radial", "angular"]
    neighbor_species: tuple[int, ...]
    start: int
    stop: int
    parameters: dict[str, Any] = field(default_factory=dict)

    @property
    def slice(self) -> slice:
        """Return ``slice(start, stop)``."""
        return slice(self.start, self.stop)

    @property
    def size(self) -> int:
        """Number of columns in this slice."""
        return self.stop - self.start


def _resolve_radial_params(
    cutoff: float,
    radial_etas: tuple[float, ...] | None,
    radial_shifts: tuple[float, ...] | None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if radial_etas is None and radial_shifts is None:
        r_min, r_max = min(0.65, 0.2 * cutoff), max(cutoff - 0.5, 0.85 * cutoff)
        if r_max <= r_min:
            r_min, r_max = 0.2 * cutoff, 0.85 * cutoff
        shifts_arr = np.linspace(r_min, r_max, 10, dtype=np.float64)
        dr = float(shifts_arr[1] - shifts_arr[0])
        return tuple(1.0 / (2.0 * dr * dr) for _ in range(10)), tuple(float(r) for r in shifts_arr)
    if radial_etas is None:
        assert radial_shifts is not None
        shifts = tuple(_require_float(s, "radial_shifts", nonneg=True) for s in radial_shifts)
        if not shifts:
            raise ValueError("radial_shifts must not be empty")
        dr = (
            float(np.mean(np.diff(sorted(shifts))))
            if len(shifts) > 1 and max(shifts) > min(shifts)
            else cutoff * 0.2
        )
        return tuple(1.0 / (2.0 * max(dr, 0.25) ** 2) for _ in shifts), shifts
    if radial_shifts is None:
        etas = tuple(_require_float(e, "radial_etas", positive=True) for e in radial_etas)
        if not etas:
            raise ValueError("radial_etas must not be empty")
        return etas, tuple(0.0 for _ in etas)
    etas = tuple(_require_float(e, "radial_etas", positive=True) for e in radial_etas)
    shifts = tuple(_require_float(s, "radial_shifts", nonneg=True) for s in radial_shifts)
    if not etas or not shifts:
        raise ValueError("radial_etas and radial_shifts must be nonempty")
    if len(etas) == len(shifts):
        return etas, shifts
    if len(etas) == 1:
        return etas * len(shifts), shifts
    if len(shifts) == 1:
        return etas, shifts * len(etas)
    raise ValueError("radial_etas and radial_shifts must have equal length or length 1")


def _require_seq(data: Mapping[str, Any], key: str) -> tuple[Any, ...]:
    val = data[key]
    if not isinstance(val, (list, tuple)):
        raise ValueError(f"{key} must be a list or tuple")
    return tuple(val)


@dataclass(frozen=True)
class BehlerParrinelloConfig:
    """Configuration for ``BehlerParrinelloMLP``.

    Positive integer ``angular_zetas`` use exact polynomial multiplication so
    derivatives remain smooth at collinear angles. Non-integer exponents
    smoothly mask ``1 + lam * cos_theta <= 1e-6`` to zero.
    """

    species: tuple[int, ...]
    cutoff: float = 6.0
    radial_etas: tuple[float, ...] | None = None
    radial_shifts: tuple[float, ...] | None = None
    angular_etas: tuple[float, ...] | None = None
    angular_zetas: tuple[float, ...] = (1.0, 4.0)
    angular_lambdas: tuple[float, ...] = (-1.0, 1.0)
    hidden_dims: tuple[int, ...] = (32, 32)
    activation: Literal["silu", "tanh"] = "silu"
    cutoff_envelope: Literal["cosine", "hard"] = "cosine"
    atomic_reference_energies: Mapping[int, float] | None = None
    exact_fp32_metal: bool = True

    def __post_init__(self) -> None:
        parsed_species = _parse_atomic_numbers(list(self.species))
        if parsed_species.ndim != 1:
            raise ValueError("species must be a 1D sequence of atomic numbers")
        unique_species = tuple(sorted({int(z) for z in parsed_species.tolist()}))
        cutoff = _require_float(self.cutoff, "cutoff", positive=True)
        if self.activation not in ("silu", "tanh"):
            raise ValueError(f"activation must be 'silu' or 'tanh', got {self.activation!r}")
        if self.cutoff_envelope not in ("cosine", "hard"):
            raise ValueError(
                f"cutoff_envelope must be 'cosine' or 'hard', got {self.cutoff_envelope!r}"
            )
        if not isinstance(self.exact_fp32_metal, bool):
            raise TypeError("exact_fp32_metal must be a bool")
        hidden_dims = tuple(_require_int(h, "hidden_dims", minimum=1) for h in self.hidden_dims)
        radial_etas, radial_shifts = _resolve_radial_params(
            cutoff, self.radial_etas, self.radial_shifts
        )
        scale = (6.0 / cutoff) ** 2
        angular_etas = (
            (0.01 * scale, 0.08 * scale)
            if self.angular_etas is None
            else tuple(_require_float(e, "angular_etas", nonneg=True) for e in self.angular_etas)
        )
        angular_zetas = tuple(
            _require_float(z, "angular_zetas", positive=True) for z in self.angular_zetas
        )
        if any(z < 1.0 for z in angular_zetas):
            raise ValueError("angular_zetas entries must be >= 1.0")
        angular_lambdas = tuple(
            _require_float(lam, "angular_lambdas") for lam in self.angular_lambdas
        )
        if any(abs(lam) > 1.0 for lam in angular_lambdas):
            raise ValueError("angular_lambdas entries must lie in [-1.0, 1.0]")

        ref_map: dict[int, float] | None = None
        if self.atomic_reference_energies is not None:
            ref_map = {}
            for raw_k, raw_v in self.atomic_reference_energies.items():
                z = _require_int(raw_k, "atomic_reference_energies key", minimum=1)
                if z > 118:
                    raise ValueError(f"atomic number must lie in [1, 118], got {z}")
                ref_map[z] = _require_float(raw_v, f"reference energy for Z={z}")

        _set_frozen(
            self,
            species=unique_species,
            cutoff=cutoff,
            radial_etas=radial_etas,
            radial_shifts=radial_shifts,
            angular_etas=angular_etas,
            angular_zetas=angular_zetas,
            angular_lambdas=angular_lambdas,
            hidden_dims=hidden_dims,
            atomic_reference_energies=ref_map,
        )

    @property
    def species_pairs(self) -> tuple[tuple[int, int], ...]:
        """Sorted unordered species pairs ``(z_a, z_b)`` with ``z_a <= z_b``."""
        return tuple(
            (z_a, z_b)
            for idx_a, z_a in enumerate(self.species)
            for z_b in self.species[idx_a:]
        )

    @property
    def descriptor_channels(self) -> tuple[DescriptorChannel, ...]:
        """Contiguous metadata slices mapping every descriptor column."""
        assert self.radial_etas is not None and self.radial_shifts is not None
        assert self.angular_etas is not None
        channels: list[DescriptorChannel] = []
        offset, n_rad = 0, len(self.radial_etas)
        rad_params = {"etas": self.radial_etas, "shifts": self.radial_shifts}
        for z_s in self.species:
            channels.append(DescriptorChannel("radial", (z_s,), offset, offset + n_rad, rad_params))
            offset += n_rad
        triples = tuple(
            (eta, zeta, lam)
            for eta in self.angular_etas
            for zeta in self.angular_zetas
            for lam in self.angular_lambdas
        )
        if triples:
            n_ang = len(triples)
            ang_params = {
                "etas": self.angular_etas,
                "zetas": self.angular_zetas,
                "lambdas": self.angular_lambdas,
                "triples": triples,
            }
            for pair in self.species_pairs:
                ch = DescriptorChannel("angular", pair, offset, offset + n_ang, ang_params)
                channels.append(ch)
                offset += n_ang
        return tuple(channels)

    @property
    def descriptor_dim(self) -> int:
        """Total descriptor width ``D`` per atom."""
        channels = self.descriptor_channels
        return 0 if not channels else channels[-1].stop

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration fields into a JSON-compatible dictionary."""
        assert self.radial_etas is not None and self.radial_shifts is not None
        assert self.angular_etas is not None
        ref_out = (
            None
            if self.atomic_reference_energies is None
            else {str(k): float(v) for k, v in sorted(self.atomic_reference_energies.items())}
        )
        return {
            "species": list(self.species),
            "cutoff": self.cutoff,
            "radial_etas": list(self.radial_etas),
            "radial_shifts": list(self.radial_shifts),
            "angular_etas": list(self.angular_etas),
            "angular_zetas": list(self.angular_zetas),
            "angular_lambdas": list(self.angular_lambdas),
            "hidden_dims": list(self.hidden_dims),
            "activation": self.activation,
            "cutoff_envelope": self.cutoff_envelope,
            "atomic_reference_energies": ref_out,
            "exact_fp32_metal": self.exact_fp32_metal,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BehlerParrinelloConfig:
        """Reconstruct a configuration without loose bool or int coercion."""
        if not isinstance(data, Mapping):
            raise ValueError("config payload must be a mapping")
        try:
            exact_flag = data["exact_fp32_metal"]
            if not isinstance(exact_flag, bool):
                raise ValueError(f"exact_fp32_metal must be a bool, got {exact_flag!r}")
            raw_ref = data.get("atomic_reference_energies")
            ref_map: dict[int, float] | None = None
            if raw_ref is not None:
                if not isinstance(raw_ref, Mapping):
                    raise ValueError("atomic_reference_energies must be a mapping or None")
                ref_map = {}
                for raw_k, raw_v in raw_ref.items():
                    if isinstance(raw_k, str):
                        if not raw_k.isdigit():
                            raise ValueError(f"invalid atomic reference key {raw_k!r}")
                        z_key = int(raw_k)
                    else:
                        z_key = _require_int(raw_k, "atomic_reference_energies key", minimum=1)
                    ref_map[z_key] = _require_float(raw_v, f"reference energy for Z={z_key}")
            return cls(
                species=_require_seq(data, "species"),
                cutoff=data["cutoff"],
                radial_etas=_require_seq(data, "radial_etas"),
                radial_shifts=_require_seq(data, "radial_shifts"),
                angular_etas=_require_seq(data, "angular_etas"),
                angular_zetas=_require_seq(data, "angular_zetas"),
                angular_lambdas=_require_seq(data, "angular_lambdas"),
                hidden_dims=_require_seq(data, "hidden_dims"),
                activation=data["activation"],
                cutoff_envelope=data["cutoff_envelope"],
                atomic_reference_energies=ref_map,
                exact_fp32_metal=exact_flag,
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(f"invalid BehlerParrinelloConfig dictionary: {exc}") from exc


@dataclass(frozen=True)
class AtomicInspection:
    """Per-atom energies, descriptors, and hidden activations from ``inspect``."""

    total_energy: float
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
    rounded = round(exponent)
    if rounded >= 1 and abs(exponent - rounded) < 1e-12:
        n, factor, result = int(rounded), base, None
        if n == 1:
            return base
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


def _cutoff_envelope(
    r: mx.array, valid: mx.array, cutoff: float, kind: Literal["cosine", "hard"]
) -> mx.array:
    zero = mx.array(0.0, dtype=r.dtype)
    if kind == "cosine":
        return mx.where(valid, 0.5 * (mx.cos((math.pi / cutoff) * r) + 1.0), zero)
    return mx.where(valid, mx.array(1.0, dtype=r.dtype), zero)


def _compute_angular_chunk(
    vec_c: mx.array,
    r_c: mx.array,
    r2_c: mx.array,
    fc_c: mx.array,
    valid_c: mx.array,
    sp_masks: list[mx.array],
    config: BehlerParrinelloConfig,
) -> list[mx.array]:
    assert config.angular_etas is not None
    width, dtype = vec_c.shape[2], vec_c.dtype
    zero, one, rc2 = mx.array(0.0, dtype=dtype), mx.array(1.0, dtype=dtype), config.cutoff**2
    vec_ij, vec_ik = vec_c[:, :, :, None, :], vec_c[:, :, None, :, :]
    r_jk2 = mx.sum((vec_ik - vec_ij) ** 2, axis=-1)
    neq_jk = ~mx.eye(width, dtype=mx.bool_)[None, None, :, :]
    valid_jk = (
        valid_c[:, :, :, None]
        & valid_c[:, :, None, :]
        & neq_jk
        & (r_jk2 > _MIN_DIST_SQ)
        & (r_jk2 < rc2)
    )
    r_jk = mx.sqrt(mx.where(valid_jk, r_jk2, one))
    fc_ijk = (
        fc_c[:, :, :, None]
        * fc_c[:, :, None, :]
        * _cutoff_envelope(r_jk, valid_jk, config.cutoff, config.cutoff_envelope)
    )
    denom = mx.where(valid_jk, r_c[:, :, :, None] * r_c[:, :, None, :], one)
    cos_theta = mx.where(valid_jk, mx.sum(vec_ij * vec_ik, axis=-1) / denom, zero)
    r_sum2 = mx.where(valid_jk, r2_c[:, :, :, None] + r2_c[:, :, None, :] + r_jk2, zero)

    terms = [
        ((2.0 ** (1.0 - zeta)) * _safe_power(1.0 + lam * cos_theta, zeta))
        * (mx.exp((-eta) * r_sum2) * fc_ijk)
        for eta in config.angular_etas
        for zeta in config.angular_zetas
        for lam in config.angular_lambdas
    ]
    if not terms:
        return []
    stacked = mx.stack(terms, axis=-1)
    blocks: list[mx.array] = []
    for idx_a in range(len(config.species)):
        for idx_b in range(idx_a, len(config.species)):
            w = sp_masks[idx_a][..., :, None] * sp_masks[idx_b][..., None, :]
            if idx_a == idx_b:
                w = 0.5 * w
            blocks.append(mx.sum(stacked * w[..., None], axis=(2, 3)))
    return blocks


def _compute_descriptors_batch(
    vec: mx.array, adj: mx.array, atomic_numbers: mx.array, config: BehlerParrinelloConfig
) -> mx.array:
    """Evaluate G2 and G4 for dense or center-specific neighbor columns."""
    assert config.radial_etas is not None and config.radial_shifts is not None
    assert config.angular_etas is not None
    n_atoms, dtype = vec.shape[1], vec.dtype
    one, rc2 = mx.array(1.0, dtype=dtype), config.cutoff * config.cutoff

    r2 = mx.sum(vec * vec, axis=-1)
    valid = adj & (r2 > _MIN_DIST_SQ) & (r2 < rc2)
    r = mx.sqrt(mx.where(valid, r2, one))
    fc = _cutoff_envelope(r, valid, config.cutoff, config.cutoff_envelope)
    # Dense geometry shares one neighbor order across all centers. Packed
    # geometry has its own species vector for each row.
    neighbors = atomic_numbers[:, None, :] if atomic_numbers.ndim == 2 else atomic_numbers
    sp_masks = [(neighbors == z).astype(dtype) for z in config.species]

    etas = mx.array(config.radial_etas, dtype=dtype)[None, None, None, :]
    shifts = mx.array(config.radial_shifts, dtype=dtype)[None, None, None, :]
    rad_basis = mx.exp((-etas) * ((r[..., None] - shifts) ** 2)) * fc[..., None]
    blocks = [mx.sum(rad_basis * sp_mask[..., None], axis=2) for sp_mask in sp_masks]

    if config.angular_etas and config.angular_zetas and config.angular_lambdas:
        if vec.shape[2] < 2:
            angular_dim = config.descriptor_dim - len(config.species) * len(config.radial_etas)
            blocks.append(mx.zeros((*vec.shape[:2], angular_dim), dtype=dtype))
        elif n_atoms <= _ANGULAR_CHUNK_THRESHOLD:
            blocks.extend(_compute_angular_chunk(vec, r, r2, fc, valid, sp_masks, config))
        else:
            accum: list[list[mx.array]] = [[] for _ in config.species_pairs]
            for s in range(0, n_atoms, _ANGULAR_CHUNK_SIZE):
                e = min(n_atoms, s + _ANGULAR_CHUNK_SIZE)
                masks = sp_masks if atomic_numbers.ndim == 2 else [m[:, s:e] for m in sp_masks]
                chunk = _compute_angular_chunk(
                    vec[:, s:e], r[:, s:e], r2[:, s:e], fc[:, s:e], valid[:, s:e], masks, config
                )
                for p_idx, block in enumerate(chunk):
                    accum[p_idx].append(block)
            blocks.extend(mx.concatenate(parts, axis=1) for parts in accum)
    return mx.concatenate(blocks, axis=-1)


def _local_graph_descriptors(
    graph: MLIPGraph, layout: _bp_local.EdgeRows, config: BehlerParrinelloConfig
) -> mx.array:
    """Gather current directed vectors, including their original periodic images."""
    blocks = [mx.zeros((1, config.descriptor_dim), dtype=graph.positions.dtype)]
    for rows in layout.groups:
        edges = mx.maximum(rows, 0)
        adj = (rows >= 0) & graph.edge_mask[edges]
        vec = mx.where(adj[..., None], graph.edge_vectors[edges], 0.0)
        z = graph.atomic_numbers[graph.edge_index[1][edges]]
        blocks.append(_compute_descriptors_batch(vec[None], adj[None], z[None], config)[0])
    return mx.concatenate(blocks, axis=0)[layout.restore][None]


def _graph_to_batch_geometry(graph: MLIPGraph) -> tuple[mx.array, mx.array, mx.array]:
    n_atoms, dtype = graph.positions.shape[0], graph.positions.dtype
    vec = mx.zeros((n_atoms, n_atoms, 3), dtype=dtype)
    adj_int = mx.zeros((n_atoms, n_atoms), dtype=mx.int32)
    if graph.edge_index.shape[1] > 0:
        src, dst = graph.edge_index[0], graph.edge_index[1]
        masked = mx.where(graph.edge_mask[:, None], graph.edge_vectors, mx.array(0.0, dtype=dtype))
        vec = vec.at[src, dst].add(masked)
        adj_int = adj_int.at[src, dst].add(graph.edge_mask.astype(mx.int32))
    adj = (adj_int > 0) & (~mx.eye(n_atoms, dtype=mx.bool_))
    return vec[None, ...], adj[None, ...], graph.atomic_numbers[None, :]


def _positions_to_batch_geometry(
    positions: mx.array, cutoff: float, cells: mx.array | Cell | None = None
) -> tuple[mx.array, mx.array]:
    batch_size, n_atoms, _ = positions.shape
    if cells is None:
        vec = positions[:, None, :, :] - positions[:, :, None, :]
    else:
        if not isinstance(cells, Cell) and cells.shape != (batch_size, 3, 3):
            raise ValueError(f"cells must have shape ({batch_size}, 3, 3), got {cells.shape}")
        if n_atoms <= 1:
            vec = mx.zeros((batch_size, n_atoms, n_atoms, 3), dtype=positions.dtype)
        else:
            # Wrap upper-triangular pairs (i < j) so boundary ties stay antisymmetric.
            src_np, dst_np = np.triu_indices(n_atoms, k=1)
            src = as_mx_array(src_np.astype(np.int32), dtype=mx.int32)
            dst = as_mx_array(dst_np.astype(np.int32), dtype=mx.int32)
            frames: list[mx.array] = []
            for idx in range(batch_size):
                cell = cells if isinstance(cells, Cell) else Cell(cells[idx])
                wrapped = cell.minimum_image(positions[idx, dst] - positions[idx, src])
                mat = mx.zeros((n_atoms, n_atoms, 3), dtype=positions.dtype)
                frames.append(mat.at[src, dst].add(wrapped).at[dst, src].add(-wrapped))
            vec = mx.stack(frames, axis=0)
    r2 = mx.sum(vec * vec, axis=-1)
    adj = (~mx.eye(n_atoms, dtype=mx.bool_)[None, :, :]) & (r2 < cutoff * cutoff)
    return vec, adj


@dataclass(frozen=True)
class _BatchRows:
    """Neighbors for one fixed dataset minibatch, prepared before autodiff."""

    neighbors: mx.array
    cells: tuple[Cell, ...] | None


def _uses_batch_rows(config: BehlerParrinelloConfig, atoms: int) -> bool:
    return atoms > _ANGULAR_CHUNK_THRESHOLD and bool(
        config.angular_etas and config.angular_zetas and config.angular_lambdas
    )


def _prepare_batch_rows(
    positions: mx.array, cells: mx.array | None, config: BehlerParrinelloConfig
) -> _BatchRows | None:
    """Screen a fixed dataset batch once, before taking any derivatives."""
    batch, atoms = positions.shape[:2]
    if not _uses_batch_rows(config, atoms):
        return None
    # Include integer sort staging and, for triclinic cells, the 27 image candidates.
    _BATCH_LAYOUT_ADMISSION.check(4 * batch * atoms**2 * (20 if cells is None else 180))
    _, adj = _positions_to_batch_geometry(positions, config.cutoff, cells)
    width = int(mx.max(mx.sum(adj, axis=-1)).item())
    if width == atoms - 1:
        return None
    columns = mx.where(adj, mx.arange(atoms, dtype=mx.int32), atoms)
    neighbors = mx.sort(columns, axis=-1)[..., : max(width, 1)]
    neighbors = mx.where(neighbors < atoms, neighbors, -1)
    mx.eval(neighbors)
    boxes = None if cells is None else tuple(Cell(cells[i]) for i in range(batch))
    return _BatchRows(neighbors, boxes)


def _local_batch_descriptors(
    positions: mx.array, z: mx.array, rows: _BatchRows, config: BehlerParrinelloConfig
) -> mx.array:
    """Reconstruct differentiable displacements using fixed minibatch membership."""
    batch, atoms = positions.shape[:2]
    frames = mx.arange(batch, dtype=mx.int32)[:, None, None]
    valid = rows.neighbors >= 0
    dst = mx.maximum(rows.neighbors, 0)
    vec = positions[frames, dst] - positions[:, :, None, :]
    if rows.cells is not None:
        # As in the dense oracle, choose the image in increasing atom order.
        sign = mx.where(dst > mx.arange(atoms)[None, :, None], 1.0, -1.0)[..., None]
        forward = sign * vec
        vec = sign * mx.stack([cell.minimum_image(forward[i]) for i, cell in enumerate(rows.cells)])
    vec = mx.where(valid[..., None], vec, 0.0)
    return _compute_descriptors_batch(vec, valid, z[frames, dst], config)


class _ExactLinear(nn.Module):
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
        w = rng.normal(0.0, std, size=(out_features, in_features)).astype(np.float32)
        self.weight = mx.array(w, dtype=mx.float32)
        self.bias = mx.zeros((out_features,), dtype=mx.float32)
        self._exact_fp32_metal = exact_fp32_metal

    def __call__(self, x: mx.array) -> mx.array:
        mm = linear_fp32(x, self.weight) if self._exact_fp32_metal else mx.matmul(x, self.weight.T)
        return mm + self.bias


class _SpeciesMLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dims: tuple[int, ...],
        *,
        activation: Literal["silu", "tanh"],
        exact_fp32_metal: bool,
        rng: np.random.Generator,
    ) -> None:
        super().__init__()
        layers, prev = [], in_dim
        for width in hidden_dims:
            layers.append(_ExactLinear(prev, width, exact_fp32_metal=exact_fp32_metal, rng=rng))
            prev = width
        layers.append(
            _ExactLinear(prev, 1, exact_fp32_metal=exact_fp32_metal, rng=rng, scale_factor=0.2)
        )
        self.layers, self._activation = layers, activation

    def __call__(self, x: mx.array) -> tuple[mx.array, tuple[mx.array, ...]]:
        h, hiddens = x, []
        for layer in self.layers[:-1]:
            h = nn.silu(layer(h)) if self._activation == "silu" else mx.tanh(layer(h))
            hiddens.append(h)
        return self.layers[-1](h), tuple(hiddens)


def _validate_species_in_config(atomic_numbers: np.ndarray, config: BehlerParrinelloConfig) -> None:
    if unsupported := sorted({int(z) for z in np.unique(atomic_numbers)} - set(config.species)):
        raise ValueError(
            f"atomic numbers {unsupported} are not supported by model species {config.species}"
        )


def _batch_slice(
    dataset: MLIPDataset, z_mat: np.ndarray, idx: slice | np.ndarray
) -> tuple[mx.array, mx.array, mx.array | None]:
    pos = as_mx_array(dataset.positions[idx], dtype=mx.float32)
    z = as_mx_array(z_mat[idx], dtype=mx.int32)
    cells = None if dataset.cells is None else as_mx_array(dataset.cells[idx], dtype=mx.float32)
    return pos, z, cells


def _descriptor_workspace_values(
    config: BehlerParrinelloConfig, atoms: int, width: int | None = None
) -> int:
    neighbors = atoms if width is None else width
    pair_values = atoms * neighbors * (16 + 4 * len(config.radial_etas))
    angular_terms = (
        len(config.angular_etas) * len(config.angular_zetas) * len(config.angular_lambdas)
    )
    if angular_terms and neighbors > 1:
        # Concatenation and force derivatives can keep every lazy chunk live.
        # Budget all centers, including when a full-degree row selects dense geometry.
        per_angle = 32 + 10 * angular_terms + len(config.species_pairs)
        pair_values += atoms * neighbors**2 * per_angle
    return pair_values + 4 * atoms * config.descriptor_dim


def _fit_descriptor_stats(
    config: BehlerParrinelloConfig, dataset: MLIPDataset, *, batch_size: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    batch_size_int = _require_int(batch_size, "batch_size", minimum=1)
    _validate_species_in_config(dataset.atomic_numbers, config)
    dim = config.descriptor_dim
    peak_batch = min(dataset.n_frames, batch_size_int)
    use_rows = _uses_batch_rows(config, dataset.n_atoms)
    descriptor_bytes = (
        0 if use_rows else 4 * peak_batch * _descriptor_workspace_values(config, dataset.n_atoms)
    )
    # Host FP64 batch copy, centered-square staging, and retained mean/m2 accumulators.
    stats_staging_bytes = 24 * peak_batch * dataset.n_atoms * dim + 40 * dim
    _admission.admit(additional_bytes=descriptor_bytes + stats_staging_bytes)
    z_mat = dataset.atomic_numbers_matrix()
    count, mean, m2 = 0, np.zeros(dim, dtype=np.float64), np.zeros(dim, dtype=np.float64)
    with _bounded_metal_cache(), _admission.workspace_scope():
        for start in range(0, dataset.n_frames, batch_size_int):
            stop = min(dataset.n_frames, start + batch_size_int)
            pos, z, cells = _batch_slice(dataset, z_mat, slice(start, stop))
            rows = _prepare_batch_rows(pos, cells, config)
            if use_rows:
                width = None if rows is None else rows.neighbors.shape[-1]
                values = _descriptor_workspace_values(config, dataset.n_atoms, width)
                _BATCH_LAYOUT_ADMISSION.check(stats_staging_bytes + 4 * peak_batch * values)
            if rows is None:
                vec, adj = _positions_to_batch_geometry(pos, config.cutoff, cells=cells)
                desc = _compute_descriptors_batch(vec, adj, z, config)
            else:
                desc = _local_batch_descriptors(pos, z, rows, config)
            mx.eval(desc)
            batch_np = np.asarray(desc, dtype=np.float64).reshape(-1, dim)
            n_b = batch_np.shape[0]
            if n_b == 0:
                continue
            mean_b = np.mean(batch_np, axis=0)
            m2_b = np.sum((batch_np - mean_b) ** 2, axis=0)
            if count == 0:
                mean, m2, count = mean_b, m2_b, n_b
            else:
                delta, new_count = mean_b - mean, count + n_b
                mean = mean + delta * (n_b / new_count)
                m2 = m2 + m2_b + (delta * delta) * (count * n_b / new_count)
                count = new_count
    std = np.sqrt(np.maximum(m2 / max(1, count), 0.0))
    return mean.astype(np.float32), np.where(std > 1e-6, std, 1.0).astype(np.float32)


class BehlerParrinelloMLP(nn.Module):
    """Conservative Behler-Parrinello neural network potential in pure MLX."""

    def __init__(self, config: BehlerParrinelloConfig, *, seed: int = 0) -> None:
        """Initialize per-species MLPs and frozen standardization buffers."""
        super().__init__()
        if not isinstance(config, BehlerParrinelloConfig):
            raise TypeError("config must be a BehlerParrinelloConfig")
        rng = np.random.default_rng(_require_int(seed, "seed", minimum=0))
        self._config = config
        self._descriptor_channels = config.descriptor_channels
        self._descriptor_dim = config.descriptor_dim
        self._descriptor_standardized = False
        self._validated_z_array: mx.array | None = None
        self._prepared_edges: tuple[mx.array, int, _bp_local.EdgeRows | None] | None = None
        self._packing_admission = _admission.Workspace()

        self._inference_admission = _admission.Workspace()
        widths = (self._descriptor_dim, *config.hidden_dims, 1)
        parameter_count = len(config.species) * sum(
            (fan_in + 1) * fan_out
            for fan_in, fan_out in zip(widths[:-1], widths[1:], strict=True)
        )
        # MLX parameters and buffers, plus FP64 random initialization and FP32 cast
        # staging. Using the full parameter count for staging is conservative.
        _admission.admit(additional_bytes=16 * parameter_count + 8 * self._descriptor_dim)

        # Prefix keys with "z" so mlx.utils.tree_unflatten preserves dict structure.
        self.species_nets = {
            f"z{z}": _SpeciesMLP(
                self._descriptor_dim,
                config.hidden_dims,
                activation=config.activation,
                exact_fp32_metal=config.exact_fp32_metal,
                rng=rng,
            )
            for z in config.species
        }
        self.descriptor_mean = mx.zeros((self._descriptor_dim,), dtype=mx.float32)
        self.descriptor_std = mx.ones((self._descriptor_dim,), dtype=mx.float32)
        self.output_scale = mx.array(1.0, dtype=mx.float32)
        self.freeze(keys=_FROZEN_BUFFER_KEYS, recurse=False)

        ref_f64 = np.zeros(119, dtype=np.float64)
        if config.atomic_reference_energies is not None:
            for z, val in config.atomic_reference_energies.items():
                ref_f64[z] = float(val)
        self._ref_table_f64 = ref_f64
        self._ref_table = mx.array(ref_f64.astype(np.float32), dtype=mx.float32)

    @property
    def config(self) -> BehlerParrinelloConfig:
        """Model configuration."""
        return self._config

    @property
    def descriptor_channels(self) -> tuple[DescriptorChannel, ...]:
        """Contiguous metadata slices for the descriptor vector."""
        return self._descriptor_channels

    @property
    def is_descriptor_standardized(self) -> bool:
        """Whether descriptor statistics and output scale have been fitted."""
        return self._descriptor_standardized

    def _frame_ref_energies_f64(self, z_matrix: np.ndarray) -> np.ndarray:
        return np.sum(self._ref_table_f64[z_matrix], axis=1, dtype=np.float64)

    def _validate_species_cached(self, z: mx.array) -> None:
        if z is not self._validated_z_array:
            _validate_species_in_config(np.asarray(z), self._config)
            self._validated_z_array = z

    def _prepare_graph_edges(self, edge_index: mx.array, z: mx.array) -> None:
        """Bind rows to one immutable candidate generation before autodiff."""
        self._validate_species_cached(z)
        cached = self._prepared_edges
        if cached is None or cached[0] is not edge_index or cached[1] != z.size:
            rows = _bp_local.pack_edges(edge_index, z.size, self._packing_admission)
            # Retain the edge array so a later allocation cannot reuse its identity.
            self._prepared_edges = edge_index, z.size, rows

    def _forward_graph(
        self, graph: MLIPGraph
    ) -> tuple[mx.array, mx.array, mx.array, tuple[mx.array, ...]]:
        self._validate_species_cached(graph.atomic_numbers)
        atoms = graph.positions.shape[0]
        cached = self._prepared_edges
        layout = (
            cached[2]
            if cached is not None and cached[0] is graph.edge_index and cached[1] == atoms
            else None
        )
        return self._forward_graph_with_rows(graph, layout)

    def _forward_graph_with_rows(
        self, graph: MLIPGraph, layout: _bp_local.EdgeRows | None
    ) -> tuple[mx.array, mx.array, mx.array, tuple[mx.array, ...]]:
        atoms = graph.positions.shape[0]
        config = self._config
        if layout is None:
            values = _descriptor_workspace_values(config, atoms)
        else:
            values = 4 * atoms * self._descriptor_dim + sum(
                _descriptor_workspace_values(config, *rows.shape) for rows in layout.groups
            )
        values += 3 * atoms * sum(config.hidden_dims)
        self._inference_admission.check(graph.positions.itemsize * values)
        if layout is None:
            vec, adj, z = _graph_to_batch_geometry(graph)
            descriptors = _compute_descriptors_batch(vec, adj, z, config)
        else:
            descriptors = _local_graph_descriptors(graph, layout, config)
        return self._readout(descriptors, graph.atomic_numbers[None])

    def _forward_batch(
        self,
        positions: mx.array,
        atomic_numbers: mx.array,
        cells: mx.array | Cell | None,
        rows: _BatchRows | None,
        *,
        cutoff: float | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, tuple[mx.array, ...]]:
        config = self._config
        batch, atoms = positions.shape[:2]
        width = None if rows is None else rows.neighbors.shape[-1]
        values = _descriptor_workspace_values(config, atoms, width)
        values += 3 * atoms * sum(config.hidden_dims)
        self._inference_admission.check(positions.itemsize * batch * values)
        if rows is None:
            radius = config.cutoff if cutoff is None else cutoff
            vec, adj = _positions_to_batch_geometry(positions, radius, cells)
            descriptors = _compute_descriptors_batch(vec, adj, atomic_numbers, config)
        else:
            descriptors = _local_batch_descriptors(positions, atomic_numbers, rows, config)
        return self._readout(descriptors, atomic_numbers)

    def _readout(
        self, descriptors: mx.array, atomic_numbers: mx.array
    ) -> tuple[mx.array, mx.array, mx.array, tuple[mx.array, ...]]:
        norm_desc = (descriptors - self.descriptor_mean) / self.descriptor_std
        batch_size, n_atoms, _ = descriptors.shape
        dtype = descriptors.dtype
        atomic_int = mx.zeros((batch_size, n_atoms), dtype=dtype)
        layer_accum = [
            mx.zeros((batch_size, n_atoms, w), dtype=dtype) for w in self._config.hidden_dims
        ]
        for z in self._config.species:
            mask = (atomic_numbers == z).astype(dtype)
            out, hiddens = self.species_nets[f"z{z}"](norm_desc)
            atomic_int = atomic_int + out[..., 0] * mask
            mask_col = mask[..., None]
            for idx, hidden in enumerate(hiddens):
                layer_accum[idx] = layer_accum[idx] + hidden * mask_col
        atomic_ref = mx.stop_gradient(self._ref_table[atomic_numbers])
        return atomic_int * self.output_scale, atomic_ref, descriptors, tuple(layer_accum)

    def _interaction_energies_batch_unchecked(
        self,
        positions: mx.array,
        atomic_numbers: mx.array,
        *,
        cells: mx.array | None = None,
        rows: _BatchRows | None = None,
    ) -> mx.array:
        pos = as_mx_array(positions)
        z = as_mx_array(atomic_numbers, dtype=mx.int32)
        if z.ndim == 1:
            z = mx.broadcast_to(z[None, :], (pos.shape[0], pos.shape[1]))
        atomic_int, _, _, _ = self._forward_batch(pos, z, cells, rows)
        return mx.sum(atomic_int, axis=1)

    def interaction_energies_batch(
        self, positions: mx.array, atomic_numbers: mx.array, *, cells: mx.array | None = None
    ) -> mx.array:
        """Evaluate per-frame interaction energies excluding constant baselines."""
        _validate_species_in_config(_parse_atomic_numbers(atomic_numbers), self._config)
        return self._interaction_energies_batch_unchecked(positions, atomic_numbers, cells=cells)

    def _sum_total_energy_f64(self, atomic_int_1d: mx.array, z_graph_np: np.ndarray) -> float:
        mx.eval(atomic_int_1d)
        return float(
            np.sum(np.asarray(atomic_int_1d, dtype=np.float64))
            + np.sum(self._ref_table_f64[z_graph_np], dtype=np.float64)
        )

    def atomic_energies(self, graph: MLIPGraph) -> mx.array:
        """Compute per-atom total energies for one ``MLIPGraph``.

        MLX array outputs remain ``float32``. Large atomic reference energies
        can therefore lose small interaction-energy precision when added per
        atom, while forces from ``mx.value_and_grad`` remain unaffected because
        the reference baseline is wrapped in ``mx.stop_gradient``. Use
        ``total_energy_f64`` or ``inspect`` when a ``float64`` total energy is
        required.
        """
        atomic_int, atomic_ref, _, _ = self._forward_graph(graph)
        return (atomic_int + atomic_ref)[0]

    def total_energy_f64(self, graph: MLIPGraph) -> float:
        """Return scalar total energy in ``float64`` for one ``MLIPGraph``.

        Interaction energies are reduced in ``float64`` and added to the
        ``float64`` sum of ``atomic_reference_energies`` outside the
        ``float32`` graph so large constant baselines do not swamp small
        interaction-energy differences.
        """
        z_graph_np = np.asarray(graph.atomic_numbers, dtype=np.int32)
        atomic_int, _, _, _ = self._forward_graph(graph)
        return self._sum_total_energy_f64(atomic_int[0], z_graph_np)

    def __call__(self, graph: MLIPGraph) -> mx.array:
        """Return scalar total energy for one ``MLIPGraph`` with cached species checks.

        MLX array outputs remain ``float32`` for compatibility with Metal
        execution and ``MLIPForceTerm``. Large atomic reference energies can
        still lose precision in ``float32`` when summed with small interaction
        energies, while forces from ``mx.value_and_grad`` remain unaffected
        because the reference baseline uses ``mx.stop_gradient``. Use
        ``total_energy_f64`` or ``inspect`` when a ``float64`` total energy is
        required.
        """
        atomic_int, atomic_ref, _, _ = self._forward_graph(graph)
        return mx.sum(atomic_int[0]) + mx.sum(atomic_ref[0])

    def inspect(
        self,
        graph_or_positions: MLIPGraph | mx.array | np.ndarray,
        atomic_numbers: Sequence[int] | np.ndarray | mx.array | None = None,
    ) -> AtomicInspection:
        """Inspect per-atom energies, raw descriptors, channels, and hidden activations."""
        if isinstance(graph_or_positions, MLIPGraph):
            if atomic_numbers is not None:
                raise ValueError("omit atomic_numbers when passing an MLIPGraph to inspect")
            z_np = np.asarray(graph_or_positions.atomic_numbers, dtype=np.int32)
            prediction = self._forward_graph(graph_or_positions)
        else:
            if atomic_numbers is None:
                raise ValueError("atomic_numbers is required when passing positions to inspect")
            z_np = _parse_atomic_numbers(atomic_numbers)
            if z_np.ndim != 1:
                raise ValueError("atomic_numbers must be 1D when inspecting one geometry")
            _validate_species_in_config(z_np, self._config)
            positions = as_mx_array(graph_or_positions)
            if positions.shape != (z_np.size, 3):
                raise ValueError("positions must have shape (len(atomic_numbers), 3)")
            rows = _prepare_batch_rows(positions[None], None, self._config)
            z = as_mx_array(z_np, dtype=mx.int32)
            prediction = self._forward_batch(positions[None], z[None], None, rows)

        atomic_int, atomic_ref, descriptors, layer_outputs = prediction
        atomic_int_1d, atomic_ref_1d = atomic_int[0], atomic_ref[0]
        total_f64 = self._sum_total_energy_f64(atomic_int_1d, z_np)
        return AtomicInspection(
            total_energy=total_f64,
            atomic_energies=atomic_int_1d + atomic_ref_1d,
            atomic_interaction_energies=atomic_int_1d,
            atomic_reference_energies=atomic_ref_1d,
            descriptors=descriptors[0],
            descriptor_channels=self._descriptor_channels,
            layer_outputs=tuple(layer[0] for layer in layer_outputs),
        )

    def fit_descriptor_standardization(
        self, dataset: MLIPDataset, *, batch_size: int = 64
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit descriptor mean, descriptor std, and unit-adaptive output scale."""
        mean_f32, std_f32 = _fit_descriptor_stats(self._config, dataset, batch_size=batch_size)
        e_ref = self._frame_ref_energies_f64(dataset.atomic_numbers_matrix())
        e_std = float(np.std(dataset.energies - e_ref))
        f_rms = float(np.sqrt(np.mean(dataset.forces * dataset.forces)))
        out_scale = max(e_std / math.sqrt(dataset.n_atoms), 0.2 * f_rms, 1e-2)
        self.descriptor_mean = mx.array(mean_f32, dtype=mx.float32)
        self.descriptor_std = mx.array(std_f32, dtype=mx.float32)
        self.output_scale = mx.array(out_scale, dtype=mx.float32)
        self.freeze(keys=_FROZEN_BUFFER_KEYS, recurse=False)
        self._descriptor_standardized = True
        mx.eval(self.descriptor_mean, self.descriptor_std, self.output_scale)
        return mean_f32, std_f32

    def state_dict(self) -> dict[str, np.ndarray]:
        """Return a read-only float32 NumPy snapshot of all model parameters."""
        flat = mutils.tree_flatten(self.parameters())
        mx.eval([arr for _, arr in flat])
        out: dict[str, np.ndarray] = {}
        for key, arr in flat:
            copy = np.array(arr, dtype=np.float32, copy=True)
            copy.setflags(write=False)
            out[key] = copy
        return out

    def load_state_dict(
        self,
        state: Mapping[str, np.ndarray | mx.array],
        *,
        standardized: bool | None = None,
    ) -> None:
        """Restore parameters and frozen standardization buffers from a snapshot."""
        if standardized is not None and not isinstance(standardized, bool):
            raise TypeError("standardized must be a bool or None")
        expected = dict(mutils.tree_flatten(self.parameters()))
        if set(expected) != set(state):
            missing, extra = sorted(set(expected) - set(state)), sorted(set(state) - set(expected))
            raise ValueError(f"state_dict key mismatch: missing={missing}, extra={extra}")
        # The previous parameters stay live until all replacements are validated.
        # The largest tensor can have an FP64 temporary and an FP32 staging copy.
        sizes = [target.size for target in expected.values()]
        _admission.admit(additional_bytes=4 * sum(sizes) + 12 * max(sizes, default=0))
        updates: list[tuple[str, mx.array]] = []
        for key, target in expected.items():
            val_np = _require_f64(state[key], f"state_dict[{key!r}]", tuple(target.shape))
            if key == "descriptor_std" and np.any(val_np <= 0.0):
                raise ValueError("descriptor_std entries must be strictly positive")
            if key == "output_scale" and float(val_np.item()) <= 0.0:
                raise ValueError("output_scale must be strictly positive")
            updates.append((key, as_mx_array(val_np.astype(np.float32), dtype=target.dtype)))
        self.update(mutils.tree_unflatten(updates))
        self.freeze(keys=_FROZEN_BUFFER_KEYS, recurse=False)
        mx.eval(self.parameters())
        if standardized is not None:
            self._descriptor_standardized = standardized
        else:
            self._descriptor_standardized = bool(
                np.any(np.asarray(self.descriptor_mean, dtype=np.float32) != 0.0)
                or np.any(np.asarray(self.descriptor_std, dtype=np.float32) != 1.0)
                or float(self.output_scale.item()) != 1.0
            )

    def save_safetensors(self, path: str | Path) -> Path:
        """Save weights, standardization buffers, and JSON config to ``.safetensors``."""
        dest = Path(path)
        if dest.suffix != ".safetensors":
            raise ValueError(f"safetensors path must end with '.safetensors', got {dest!s}")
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
        """Load a ``BehlerParrinelloMLP`` from a ``.safetensors`` file without pickle."""
        src = Path(path)
        if src.suffix != ".safetensors":
            raise ValueError(f"safetensors path must end with '.safetensors', got {src!s}")
        if not src.is_file():
            raise FileNotFoundError(f"safetensors file not found: {src}")
        _admission.admit(additional_bytes=src.stat().st_size)
        try:
            loaded = mx.load(str(src), format="safetensors", return_metadata=True)
        except (RuntimeError, ValueError, OSError) as exc:
            raise ValueError(f"corrupt or unreadable safetensors file {src}: {exc}") from exc
        if not isinstance(loaded, tuple) or len(loaded) != 2:
            raise ValueError(f"expected safetensors archive with metadata at {src}")
        arrays, metadata = loaded
        if metadata.get("format") != _SAFETENSORS_FORMAT_TAG:
            raise ValueError(
                f"unexpected safetensors format {metadata.get('format')!r}, "
                f"expected {_SAFETENSORS_FORMAT_TAG!r}"
            )
        std_flag = metadata.get("descriptor_standardized")
        if std_flag not in ("true", "false"):
            raise ValueError(
                f"descriptor_standardized metadata must be 'true' or 'false', got {std_flag!r}"
            )
        try:
            config = BehlerParrinelloConfig.from_dict(json.loads(metadata["config_json"]))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid safetensors config metadata: {exc}") from exc
        model = cls(config)
        model.load_state_dict(arrays, standardized=(std_flag == "true"))
        return model


@dataclass(frozen=True)
class MLIPEvaluationMetrics:
    """Dataset evaluation errors reporting both MAE and per-component RMSE."""

    energy_mae: float
    energy_rmse: float
    force_mae: float
    force_rmse: float
    n_frames: int


@dataclass(frozen=True)
class MLIPTrainingConfig:
    """Hyperparameters for ``train_mlip``."""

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
        ew = _require_float(self.energy_weight, "energy_weight", nonneg=True)
        fw = _require_float(self.force_weight, "force_weight", nonneg=True)
        if ew == 0.0 and fw == 0.0:
            raise ValueError("at least one of energy_weight or force_weight must be positive")
        lr = _require_float(self.learning_rate, "learning_rate", positive=True)
        min_lr = _require_float(self.min_learning_rate, "min_learning_rate", nonneg=True)
        grad_clip = (
            None
            if self.grad_clip_norm is None
            else _require_float(self.grad_clip_norm, "grad_clip_norm", positive=True)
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
        _set_frozen(
            self,
            energy_weight=ew,
            force_weight=fw,
            learning_rate=lr,
            min_learning_rate=min(min_lr, lr),
            epochs=_require_int(self.epochs, "epochs", minimum=1),
            batch_size=_require_int(self.batch_size, "batch_size", minimum=1),
            seed=_require_int(self.seed, "seed", minimum=0),
            grad_clip_norm=grad_clip,
            snapshot_steps=snap_steps,
            n_snapshots=n_snaps,
        )


@dataclass(frozen=True)
class MLIPTrainingResult:
    """Training history (MAE and per-component RMSE), trained model, and snapshots."""

    model: BehlerParrinelloMLP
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
    total_steps: int, snapshot_steps: tuple[int, ...] | None, n_snapshots: int | None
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
    u = np.linspace(0.0, 1.0, n_snapshots, dtype=np.float64)
    raw = np.rint((0.35 * u + 0.65 * u * u) * total_steps).astype(np.int64)
    raw[0], raw[-1] = 0, total_steps
    for idx in range(1, n_snapshots - 1):
        raw[idx] = max(raw[idx], raw[idx - 1] + 1)
    for idx in range(n_snapshots - 2, 0, -1):
        raw[idx] = min(raw[idx], raw[idx + 1] - 1)
    return tuple(int(step) for step in raw.tolist())


def _batch_energy_forces_bp(
    model: BehlerParrinelloMLP,
    positions: mx.array,
    atomic_numbers: mx.array,
    cells: mx.array | None,
    rows: _BatchRows | None = None,
) -> tuple[mx.array, mx.array]:
    # Use mx.vjp instead of mx.value_and_grad with aux outputs because MLX
    # detaches value_and_grad auxiliary tensors from an outer nn.value_and_grad.
    cotangent = mx.ones((positions.shape[0],), dtype=positions.dtype)
    outputs, vjps = mx.vjp(
        lambda pos: model._interaction_energies_batch_unchecked(
            pos, atomic_numbers, cells=cells, rows=rows
        ),
        [positions],
        [cotangent],
    )
    return outputs[0], -vjps[0]


def _residual_sums(
    pred_e: mx.array, target_e_f64: np.ndarray, pred_f: mx.array, target_f_f64: np.ndarray
) -> tuple[float, float, float, float, int]:
    e_err = np.asarray(pred_e, dtype=np.float64) - target_e_f64
    f_err = np.asarray(pred_f, dtype=np.float64) - target_f_f64
    return (
        float(np.sum(np.abs(e_err))),
        float(np.sum(e_err * e_err)),
        float(np.sum(np.abs(f_err))),
        float(np.sum(f_err * f_err)),
        int(f_err.size),
    )


def _evaluate_mlip_batches(
    model: BehlerParrinelloMLP, dataset: MLIPDataset, batch_size_int: int
) -> MLIPEvaluationMetrics:
    z_mat = dataset.atomic_numbers_matrix()
    e_target_int_f64 = dataset.energies - model._frame_ref_energies_f64(z_mat)

    ae = se = af = sf = 0.0
    n_f = 0
    for start in range(0, dataset.n_frames, batch_size_int):
        stop = min(dataset.n_frames, start + batch_size_int)
        pos, z, cells = _batch_slice(dataset, z_mat, slice(start, stop))
        rows = _prepare_batch_rows(pos, cells, model.config)
        pe, pf = _batch_energy_forces_bp(model, pos, z, cells, rows)
        mx.eval(pe, pf)
        dae, dse, daf, dsf, dnf = _residual_sums(
            pe, e_target_int_f64[start:stop], pf, dataset.forces[start:stop]
        )
        ae, se, af, sf, n_f = ae + dae, se + dse, af + daf, sf + dsf, n_f + dnf

    return MLIPEvaluationMetrics(
        ae / dataset.n_frames,
        math.sqrt(se / dataset.n_frames),
        af / n_f,
        math.sqrt(sf / n_f),
        dataset.n_frames,
    )


def evaluate_mlip(
    model: BehlerParrinelloMLP, dataset: MLIPDataset, *, batch_size: int = 64
) -> MLIPEvaluationMetrics:
    """Evaluate energy and per-component force MAE and RMSE in float64."""
    if not isinstance(model, BehlerParrinelloMLP):
        raise TypeError("model must be a BehlerParrinelloMLP")
    batch_size_int = _require_int(batch_size, "batch_size", minimum=1)
    _validate_species_in_config(dataset.atomic_numbers, model.config)
    with _bounded_metal_cache(), _admission.workspace_scope():
        return _evaluate_mlip_batches(model, dataset, batch_size_int)


def train_mlip(
    model: BehlerParrinelloMLP,
    train_data: MLIPDataset,
    *,
    val_data: MLIPDataset | None = None,
    config: MLIPTrainingConfig | None = None,
    energy_weight: float | None = None,
    force_weight: float | None = None,
    learning_rate: float | None = None,
    min_learning_rate: float | None = None,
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
    """Train or warm-start continue a ``BehlerParrinelloMLP`` on energy and forces."""
    if not isinstance(model, BehlerParrinelloMLP):
        raise TypeError("model must be a BehlerParrinelloMLP")
    raw_overrides = {
        "energy_weight": energy_weight,
        "force_weight": force_weight,
        "learning_rate": learning_rate,
        "min_learning_rate": min_learning_rate,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "grad_clip_norm": grad_clip_norm,
        "lr_schedule": lr_schedule,
        "standardize_descriptors": standardize_descriptors,
        "restore_best": restore_best,
    }
    overrides: dict[str, Any] = {k: v for k, v in raw_overrides.items() if v is not None}
    if snapshot_steps is not None:
        overrides["snapshot_steps"] = tuple(snapshot_steps)
        if n_snapshots is None:
            overrides["n_snapshots"] = None
    if n_snapshots is not None:
        overrides["n_snapshots"] = n_snapshots
        if snapshot_steps is None:
            overrides["snapshot_steps"] = None
    cfg = replace(MLIPTrainingConfig() if config is None else config, **overrides)

    _validate_species_in_config(train_data.atomic_numbers, model.config)
    if val_data is not None:
        if (
            val_data.length_unit != train_data.length_unit
            or val_data.energy_unit != train_data.energy_unit
        ):
            raise ValueError(
                f"val_data units ({val_data.length_unit}, {val_data.energy_unit}) must match "
                f"train_data units ({train_data.length_unit}, {train_data.energy_unit})"
            )
        _validate_species_in_config(val_data.atomic_numbers, model.config)

    if cfg.standardize_descriptors and not model.is_descriptor_standardized:
        model.fit_descriptor_standardization(train_data, batch_size=cfg.batch_size)

    n_train = train_data.n_frames
    total_steps = cfg.epochs * math.ceil(n_train / cfg.batch_size)
    target_snap_set = set(_resolve_snapshot_steps(total_steps, cfg.snapshot_steps, cfg.n_snapshots))

    lr_obj: Any = (
        optim.cosine_decay(cfg.learning_rate, total_steps, end=cfg.min_learning_rate)
        if cfg.lr_schedule == "cosine" and total_steps > 1
        else cfg.learning_rate
    )
    optimizer = optim.Adam(learning_rate=lr_obj)
    z_train_mat = train_data.atomic_numbers_matrix()
    e_target_int_f64 = train_data.energies - model._frame_ref_energies_f64(z_train_mat)

    def loss_and_preds(
        net: BehlerParrinelloMLP,
        pos: mx.array,
        z: mx.array,
        cells: mx.array | None,
        target_e: mx.array,
        target_f: mx.array,
        rows: _BatchRows | None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        pe, pf = _batch_energy_forces_bp(net, pos, z, cells, rows)
        loss = cfg.energy_weight * mx.mean((pe - target_e) ** 2) + cfg.force_weight * mx.mean(
            (pf - target_f) ** 2
        )
        return loss, (pe, pf)

    value_and_grad_fn = nn.value_and_grad(model, loss_and_preds)
    snap_steps_out: list[int] = [0] if 0 in target_snap_set else []
    snap_states: list[dict[str, np.ndarray]] = [model.state_dict()] if 0 in target_snap_set else []
    hist: dict[str, list[float]] = {
        k: [] for k in ("tl", "vl", "tem", "ter", "tfm", "tfr", "vem", "ver", "vfm", "vfr")
    }
    rng = np.random.default_rng(cfg.seed)
    best_epoch, best_metric, step = 0, float("inf"), 0
    best_state: dict[str, np.ndarray] | None = None

    with _bounded_metal_cache(), _admission.workspace_scope():
        for epoch in range(cfg.epochs):
            order = rng.permutation(n_train)
            loss_sum = ae = se = af = sf = 0.0
            n_f = 0
            for start in range(0, n_train, cfg.batch_size):
                idx = order[start : min(n_train, start + cfg.batch_size)]
                pos, z, cells = _batch_slice(train_data, z_train_mat, idx)
                te = as_mx_array(e_target_int_f64[idx], dtype=mx.float32)
                tf = as_mx_array(train_data.forces[idx], dtype=mx.float32)

                rows = _prepare_batch_rows(pos, cells, model.config)
                (loss, (pe, pf)), grads = value_and_grad_fn(model, pos, z, cells, te, tf, rows)
                if cfg.grad_clip_norm is not None:
                    grads, _ = optim.clip_grad_norm(grads, cfg.grad_clip_norm)
                optimizer.update(model, grads)
                mx.eval(model.parameters(), optimizer.state, loss, pe, pf)

                step += 1
                if step in target_snap_set:
                    snap_steps_out.append(step)
                    snap_states.append(model.state_dict())

                loss_sum += float(loss.item()) * int(idx.size)
                dae, dse, daf, dsf, dnf = _residual_sums(
                    pe, e_target_int_f64[idx], pf, train_data.forces[idx]
                )
                ae, se, af, sf, n_f = ae + dae, se + dse, af + daf, sf + dsf, n_f + dnf

            tr_loss = loss_sum / n_train
            for key, val in (
                ("tl", tr_loss),
                ("tem", ae / n_train),
                ("ter", math.sqrt(se / n_train)),
                ("tfm", af / n_f),
                ("tfr", math.sqrt(sf / n_f)),
            ):
                hist[key].append(val)

            monitor = tr_loss
            if val_data is not None:
                vm = _evaluate_mlip_batches(model, val_data, cfg.batch_size)
                vl = cfg.energy_weight * (vm.energy_rmse**2) + cfg.force_weight * (vm.force_rmse**2)
                for key, val in (
                    ("vl", vl),
                    ("vem", vm.energy_mae),
                    ("ver", vm.energy_rmse),
                    ("vfm", vm.force_mae),
                    ("vfr", vm.force_rmse),
                ):
                    hist[key].append(val)
                monitor = vl
            if monitor < best_metric:
                best_metric, best_epoch = monitor, epoch
                if cfg.restore_best:
                    best_state = model.state_dict()

    if cfg.restore_best and best_state is not None:
        model.load_state_dict(best_state, standardized=model.is_descriptor_standardized)

    return MLIPTrainingResult(
        model=model,
        train_loss=tuple(hist["tl"]),
        val_loss=tuple(hist["vl"]),
        train_energy_mae=tuple(hist["tem"]),
        train_energy_rmse=tuple(hist["ter"]),
        train_force_mae=tuple(hist["tfm"]),
        train_force_rmse=tuple(hist["tfr"]),
        val_energy_mae=tuple(hist["vem"]),
        val_energy_rmse=tuple(hist["ver"]),
        val_force_mae=tuple(hist["vfm"]),
        val_force_rmse=tuple(hist["vfr"]),
        snapshot_steps=tuple(snap_steps_out),
        weight_snapshots=tuple(snap_states),
        best_epoch=best_epoch,
        total_steps=step,
    )


@dataclass(frozen=True)
class EnsemblePrediction:
    """Multi-model predictions and population spread statistics (``ddof=0``)."""

    member_energies: np.ndarray
    member_forces: mx.array
    member_atomic_energies: mx.array
    energy_mean: np.ndarray
    energy_std: mx.array
    force_mean: mx.array
    force_std: mx.array
    atom_force_spread: mx.array
    max_atom_force_spread: mx.array


class MLIPEnsemble:
    """Committee of ``BehlerParrinelloMLP`` models for uncertainty estimation.

    MD reduces interaction energies in MLX. Only ``predict`` materializes the
    member energies on the host and computes spreads.
    """

    # Dense evaluation is allowed. Supplied candidates must be current and complete.
    uses_neighbor_list: bool | None = None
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
        """Validate ensemble members and shared system metadata."""
        members = tuple(models)
        if not members:
            raise ValueError("models must contain at least one BehlerParrinelloMLP")
        cutoff_val = _require_float(cutoff, "cutoff", positive=True)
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
        self._models, self.cutoff, self.name = members, cutoff_val, name
        self._atomic_numbers_np = z_np
        self._atomic_numbers = as_mx_array(z_np, dtype=mx.int32)
        self._member_ref_f64 = np.array(
            [float(np.sum(m._ref_table_f64[z_np], dtype=np.float64)) for m in members],
            dtype=np.float64,
        )
        with mx.stream(mx.cpu):
            self._cpu_references = mx.array(self._member_ref_f64, dtype=mx.float64)
        self._shared_reference = _bp_ensemble.SharedReference.prepare(self._member_ref_f64)
        self._graph_term: MLIPForceTerm | None = None

    def __len__(self) -> int:
        """Return ensemble member count."""
        return len(self._models)

    @property
    def required_neighbor_cutoff(self) -> float:
        """Return the physical radius any supplied MD neighbor list must cover."""
        return self.cutoff

    @property
    def energy_mean_route(self) -> Literal["cpu_fp64", "metal_compensated", "cpu_fp64_fallback"]:
        """Return the MD energy reduction selected for the current MLX device."""
        if mx.default_device() == mx.cpu:
            return "cpu_fp64"
        return "metal_compensated" if self._shared_reference is not None else "cpu_fp64_fallback"

    @property
    def supports_compile(self) -> bool:
        """Allow CPU tracing and keep Metal compensation or cross-stream fallback eager."""
        return self.energy_mean_route == "cpu_fp64"

    @property
    def models(self) -> tuple[BehlerParrinelloMLP, ...]:
        """Tuple of ensemble member models."""
        return self._models

    def _member_outputs(
        self,
        positions: mx.array | np.ndarray,
        *,
        cell: Cell | None = None,
        pairs: object | None = None,
        include_atomic_energies: bool = False,
        forces_only: bool = False,
    ) -> tuple[mx.array | None, mx.array, mx.array | None]:
        """Return interaction energies, forces and optional atomic totals on MLX."""
        pos = as_mx_array(positions)
        n_atoms = self._atomic_numbers_np.size
        if pos.ndim == 2:
            if pos.shape != (n_atoms, 3):
                raise ValueError(f"positions must have shape ({n_atoms}, 3), got {pos.shape}")
            single, pos_batch = True, pos[None, :, :]
        elif pos.ndim == 3:
            if pos.shape[0] < 1 or pos.shape[1:] != (n_atoms, 3):
                raise ValueError(f"batched positions must have shape (B, {n_atoms}, 3)")
            if pairs is not None:
                raise ValueError("pairs cannot be provided for batched ensemble evaluation")
            single, pos_batch = False, pos
        else:
            raise ValueError(f"positions must have 2 or 3 dimensions, got {pos.shape}")

        batch_size = pos_batch.shape[0]
        graph_term = None
        layout = None
        if pairs is not None:
            periodic = cell is not None
            if self._graph_term is None or self._graph_term.periodic != periodic:
                self._graph_term = MLIPForceTerm(
                    self._models[0], self._atomic_numbers_np, cutoff=self.cutoff, periodic=periodic
                )
            graph_term = self._graph_term
            graph_term._prepared_edge_index(pairs)
            prepared = self._models[0]._prepared_edges
            assert prepared is not None
            layout = prepared[2]
        z_batch = mx.broadcast_to(self._atomic_numbers[None, :], (batch_size, n_atoms))

        member_e_int: list[mx.array] = []
        member_f: list[mx.array] = []
        member_ae: list[mx.array] = []
        for member in self._models:
            def _eval_member(
                p: mx.array, net: BehlerParrinelloMLP = member
            ) -> tuple[mx.array, tuple[mx.array, mx.array | None]]:
                if graph_term is not None:
                    graph = graph_term.graph(p[0], cell=cell, pairs=pairs)
                    atomic_int, atomic_ref, _, _ = net._forward_graph_with_rows(graph, layout)
                else:
                    atomic_int, atomic_ref, _, _ = net._forward_batch(
                        p, z_batch, cell, None, cutoff=self.cutoff
                    )
                frame_e_int = mx.sum(atomic_int, axis=1)
                totals = atomic_int + atomic_ref if include_atomic_energies else None
                return mx.sum(frame_e_int), (frame_e_int, totals)

            (_, (frame_e_int, atomic_tot)), grad_p = mx.value_and_grad(_eval_member)(pos_batch)
            forces_b = -grad_p
            if not forces_only:
                member_e_int.append(frame_e_int[0] if single else frame_e_int)
            member_f.append(forces_b[0] if single else forces_b)
            if atomic_tot is not None:
                member_ae.append(atomic_tot[0] if single else atomic_tot)

        ae_stack = mx.stack(member_ae, axis=0) if member_ae else None
        e_stack = mx.stack(member_e_int, axis=0) if member_e_int else None
        return e_stack, mx.stack(member_f, axis=0), ae_stack

    def _energy_components(self, e_int_stack: mx.array) -> tuple[np.ndarray, np.ndarray]:
        """Keep interactions and references separate until both are in float64."""
        mx.eval(e_int_stack)
        refs = self._member_ref_f64 if e_int_stack.ndim == 1 else self._member_ref_f64[:, None]
        return np.asarray(e_int_stack, dtype=np.float64), refs

    def predict(
        self,
        positions: mx.array | np.ndarray,
        *,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> EnsemblePrediction:
        """Evaluate every member on one geometry ``(N, 3)`` or batch ``(B, N, 3)``."""
        e_int_stack, f_stack, ae_stack = self._member_outputs(
            positions, cell=cell, pairs=pairs, include_atomic_energies=True
        )
        assert e_int_stack is not None and ae_stack is not None
        e_int_f64, ref_f64 = self._energy_components(e_int_stack)
        ref_delta_f64 = ref_f64 - np.mean(ref_f64, axis=0, keepdims=True)
        member_energies_f64 = e_int_f64 + ref_f64
        energy_mean_f64 = np.asarray(np.mean(member_energies_f64, axis=0), dtype=np.float64)
        e_std_f64 = np.std(e_int_f64 + ref_delta_f64, axis=0, ddof=0)
        energy_std = as_mx_array(e_std_f64, dtype=mx.float32)

        force_mean = mx.mean(f_stack, axis=0)
        force_var = mx.mean((f_stack - force_mean[None, ...]) ** 2, axis=0)
        atom_force_spread = mx.sqrt(mx.maximum(mx.sum(force_var, axis=-1), 0.0))

        return EnsemblePrediction(
            member_energies=member_energies_f64,
            member_forces=f_stack,
            member_atomic_energies=ae_stack,
            energy_mean=energy_mean_f64,
            energy_std=energy_std,
            force_mean=force_mean,
            force_std=mx.sqrt(mx.maximum(force_var, 0.0)),
            atom_force_spread=atom_force_spread,
            max_atom_force_spread=mx.max(atom_force_spread, axis=-1),
        )

    def energy_forces(
        self, positions: mx.array, cell: Cell | None = None, pairs: object | None = None
    ) -> tuple[mx.array, mx.array]:
        """Return ensemble mean energy and forces for ``ForceTerm`` compatibility."""
        e_int_stack, f_stack, _ = self._member_outputs(positions, cell=cell, pairs=pairs)
        assert e_int_stack is not None
        if self.energy_mean_route == "metal_compensated":
            assert self._shared_reference is not None
            mean_energy = self._shared_reference.mean(e_int_stack)
        else:
            mean_energy = _bp_ensemble.cpu_mean(e_int_stack, self._cpu_references)
        return mean_energy, mx.mean(f_stack, axis=0)

    def _runtime_forces(
        self, positions: mx.array, *, cell: Cell | None = None, pairs: object | None = None
    ) -> mx.array:
        """Return mean forces without reading member energies back to the host."""
        _, f_stack, _ = self._member_outputs(positions, cell=cell, pairs=pairs, forces_only=True)
        return mx.mean(f_stack, axis=0)


__all__ = [
    "AtomicInspection",
    "BOHR_TO_ANGSTROM",
    "BehlerParrinelloConfig",
    "BehlerParrinelloMLP",
    "DescriptorChannel",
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
