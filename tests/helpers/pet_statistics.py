"""Data reader, statistics, and CPU FP64 observable checks of gates P8 and P9."""

from __future__ import annotations

import contextlib
import io
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mlx.core as mx
import numpy as np
from scipy.stats import t as student

from mlx_atomistic.pet import EV_TO_KJ_MOL_CODATA, PETForceTerm
from mlx_atomistic.pet_weights import PETWeights
from tests.helpers.pet_numpy_oracle import ELEMENTS

PROPERTIES = "species:S:1:pos:R:3:forces:R:3"
_HEADER_PAIR_RE = re.compile(r'(\S+?)=(?:"([^"]*)"|(\S+))')
_STRESS_SYMMETRY_TOL = 1e-12


def fit_drift(time, energy, blocks):
    """Fit a line to an energy series.

    Successive energies are correlated, so the usual error of the slope is too small. This
    error comes from the scatter of block averages around their own line. It is reliable while
    the correlation time is much shorter than one block. For slower noise, such as a random
    walk, the bound is too small.

    Returns:
        The slope, the upper 95% bound of its size, and the root mean square of the energy
        around the line.
    """
    time, energy = np.asarray(time, dtype=np.float64), np.asarray(energy, dtype=np.float64)
    if len(time) < 2 * blocks:
        raise ValueError(f"{len(time)} samples cannot fill {blocks} blocks")
    line = np.polynomial.Polynomial.fit(time, energy, 1)
    slope = line.deriv()(0.0)
    residual = energy - line(time)
    centers = np.array([part.mean() for part in np.array_split(time, blocks)])
    means = np.array([part.mean() for part in np.array_split(residual, blocks)])
    scatter = means - np.polynomial.Polynomial.fit(centers, means, 1)(centers)
    spread = np.sum((centers - centers.mean()) ** 2)
    error = np.sqrt(np.sum(scatter**2) / (blocks - 2) / spread)
    bound = abs(slope) + student.ppf(0.975, blocks - 2) * error
    return float(slope), float(bound), float(np.sqrt(np.mean(residual**2)))


def mean_with_interval(total, count, resamples, seed):
    """Return ``sum(total) / sum(count)`` and its 95% bootstrap interval over structures."""
    total, count = np.asarray(total, dtype=np.float64), np.asarray(count, dtype=np.float64)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(total), (resamples, len(total)))
    means = total[picks].sum(axis=1) / count[picks].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(total.sum() / count.sum()), float(low), float(high)


@dataclass(frozen=True)
class LabeledStructure:
    """One structure with its DFT values in eV and Angstrom."""

    subset: str
    numbers: np.ndarray
    positions: np.ndarray
    cell: np.ndarray | None
    pbc: tuple[bool, ...]
    atomization_energy: float
    forces: np.ndarray
    frame_id: int | str | None = None
    stress: np.ndarray | None = None
    atomization_energy_sp: float | None = None


@dataclass(frozen=True)
class StructureObservableErrors:
    """Native CPU float64 errors of one PET evaluation against MAD DFT labels."""

    subset: str
    frame_id: int | str | None
    natoms: int
    energy_mae_mev_per_atom: float
    force_mae_mev_per_angstrom: float
    stress_mae_mev_per_angstrom3: float | None


def read_labeled(
    path: Path | io.TextIOBase, places, expected_count: int
) -> list[LabeledStructure]:
    """Read the structures at the given places of an extended XYZ file or stream, in that order."""
    wanted, texts, count = set(map(int, places)), {}, 0
    with contextlib.ExitStack() as stack:
        file = (
            path
            if isinstance(path, io.TextIOBase)
            else stack.enter_context(open(path, encoding="utf-8"))
        )
        while line := file.readline():
            header = file.readline()
            rows = [file.readline() for _ in range(int(line))]
            if count in wanted:
                texts[count] = (header, rows)
            count += 1
    if count != expected_count:
        raise ValueError(f"expected {expected_count} structures, found {count}")
    return [_parse(*texts[int(place)]) for place in places]


def compare_pet_sample_cpu_fp64(
    weights: PETWeights,
    sample: Sequence[LabeledStructure],
    *,
    num_neighbors: int | None = None,
    energy_reference: Literal["default", "nsp"] = "default",
    solver: str = "upstream",
) -> list[StructureObservableErrors]:
    """Compare against the MAD label with the same isolated-atom reference as the model."""

    use_sp = energy_reference == "default" and weights.nsp_composition_energies is not None
    if use_sp and any(item.atomization_energy_sp is None for item in sample):
        raise ValueError("missing atomization_energy_sp label, use energy_reference='nsp'")
    previous_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        results: list[StructureObservableErrors] = []
        for item in sample:
            label = item.atomization_energy_sp if use_sp else item.atomization_energy
            count = len(item.numbers)
            term = PETForceTerm(
                weights,
                item.numbers,
                pbc=item.pbc,
                solver=solver,
                dtype=mx.float64,
                num_neighbors=num_neighbors,
                energy_reference=energy_reference,
            )
            energy_kj, forces_kj, virial_kj = term.energy_forces_virial(item.positions, item.cell)
            mx.eval(energy_kj, forces_kj, virial_kj)
            if mx.default_device() != mx.cpu or {
                energy_kj.dtype,
                forces_kj.dtype,
                virial_kj.dtype,
            } != {mx.float64}:
                raise RuntimeError("expected native MLX CPU float64 execution")
            total_ev = float(energy_kj) / EV_TO_KJ_MOL_CODATA + float(term._composition.sum())
            energy_err = 1e3 * abs(total_ev - label) / count
            forces_ev = np.asarray(forces_kj, dtype=np.float64) / EV_TO_KJ_MOL_CODATA
            if item.forces.shape != forces_ev.shape:
                raise ValueError("labeled forces shape does not match predicted forces")
            force_err = 1e3 * float(np.mean(np.abs(forces_ev - item.forces)))
            stress_err: float | None = None
            if item.stress is not None:
                if item.stress.shape != (3, 3):
                    raise ValueError("labeled stress must have shape (3, 3)")
                if item.cell is None or item.pbc != (True, True, True):
                    raise ValueError("stress comparison requires a 3D periodic cell")
                volume = abs(float(np.linalg.det(item.cell)))
                if not np.isfinite(volume) or volume <= 0.0:
                    raise ValueError("cell must have a positive finite volume")
                virial_np = np.asarray(virial_kj, dtype=np.float64)
                stress_pred = -0.5 * (virial_np + virial_np.T) / (EV_TO_KJ_MOL_CODATA * volume)
                stress_err = 1e3 * float(np.mean(np.abs(stress_pred - item.stress)))
            metrics = [energy_err, force_err, *(() if stress_err is None else (stress_err,))]
            if not np.isfinite(metrics).all():
                raise ValueError("non-finite observable error in CPU float64 PET comparison")
            results.append(
                StructureObservableErrors(
                    subset=item.subset,
                    frame_id=item.frame_id,
                    natoms=count,
                    energy_mae_mev_per_atom=energy_err,
                    force_mae_mev_per_angstrom=force_err,
                    stress_mae_mev_per_angstrom3=stress_err,
                )
            )
        return results
    finally:
        mx.set_default_device(previous_device)


def _parse(header: str, rows: list[str]) -> LabeledStructure:
    items = {name: quoted or plain for name, quoted, plain in _HEADER_PAIR_RE.findall(header)}
    if items["Properties"] != PROPERTIES:
        raise ValueError(f"unexpected columns {items['Properties']}")
    fields = [row.split() for row in rows]
    values = np.array([row[1:] for row in fields], dtype=np.float64)
    if values.shape != (len(rows), 6):
        raise ValueError("every atom needs a position and a force")
    pbc = tuple(flag == "T" for flag in items["pbc"].split())
    cell = None
    if "Lattice" in items:
        cell = np.array(items["Lattice"].split(), dtype=np.float64).reshape(3, 3)
    elif any(pbc):
        raise ValueError("a periodic structure needs a cell")
    frame_id = items.get("frame_id")
    if frame_id is not None:
        # MAD uses integers. MADBench-2 preserves source IDs, including leading zeros.
        source = "mvt" if items["subset"] == "matpes" else items["subset"]
        if not re.fullmatch(rf"{re.escape(source)}-r[0-9]+", frame_id):
            frame_id = int(frame_id)
    stress = None
    if "stress" in items:
        if pbc != (True, True, True) or cell is None:
            raise ValueError("stress requires a 3D periodic cell")
        raw_stress = np.array(items["stress"].split(), dtype=np.float64)
        if raw_stress.shape != (9,) or not np.isfinite(raw_stress).all():
            raise ValueError("stress must contain 9 finite values")
        parsed_stress = raw_stress.reshape(3, 3)
        if float(np.max(np.abs(parsed_stress - parsed_stress.T))) > _STRESS_SYMMETRY_TOL:
            raise ValueError("stress tensor must be symmetric")
        stress = 0.5 * (parsed_stress + parsed_stress.T)
        stress.setflags(write=False)
    return LabeledStructure(
        subset=items["subset"],
        numbers=np.array([ELEMENTS.index(row[0]) + 1 for row in fields]),
        positions=values[:, :3],
        cell=cell,
        pbc=pbc,
        atomization_energy=float(items["atomization_energy"]),
        atomization_energy_sp=(
            float(items["atomization_energy_sp"]) if "atomization_energy_sp" in items else None
        ),
        forces=values[:, 3:],
        frame_id=frame_id,
        stress=stress,
    )
