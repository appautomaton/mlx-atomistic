"""Data reader and statistics of gates P8 and P9. Everything here is NumPy in FP64."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from tests.helpers.pet_numpy_oracle import ELEMENTS

PROPERTIES = "species:S:1:pos:R:3:forces:R:3"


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


def read_labeled(path: Path, places, expected_count: int) -> list[LabeledStructure]:
    """Read the structures at the given places of an extended XYZ file, in that order."""
    wanted, texts, count = set(map(int, places)), {}, 0
    with open(path, encoding="utf-8") as file:
        while line := file.readline():
            header = file.readline()
            rows = [file.readline() for _ in range(int(line))]
            if count in wanted:
                texts[count] = (header, rows)
            count += 1
    if count != expected_count:
        raise ValueError(f"expected {expected_count} structures, found {count}")
    return [_parse(*texts[int(place)]) for place in places]


def _parse(header: str, rows: list[str]) -> LabeledStructure:
    pairs = re.findall(r'(\S+?)=(?:"([^"]*)"|(\S+))', header)
    items = {name: quoted or plain for name, quoted, plain in pairs}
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
    return LabeledStructure(
        subset=items["subset"],
        numbers=np.array([ELEMENTS.index(row[0]) + 1 for row in fields]),
        positions=values[:, :3],
        cell=cell,
        pbc=pbc,
        atomization_energy=float(items["atomization_energy"]),
        forces=values[:, 3:],
    )
