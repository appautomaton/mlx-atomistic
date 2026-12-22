"""Read the Wiggle150 benchmark and compute its published statistics.

Brew et al., J. Chem. Theory Comput. 2025, 21, 3922, doi 10.1021/acs.jctc.5c00015.
The coordinate file is ``ct5c00015_si_003.xyz`` from the supporting information
(figshare 28775609, CC BY-NC 4.0). It is not part of this repository.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WIGGLE150_SHA256 = "ba870108f0644a885431db040a2cd7712c7ae524a3bc3405a33f117f4e615cd4"
EV_TO_KCAL_MOL = 23.060547830619026
_ATOMIC_NUMBERS = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "S": 16, "Cl": 17}


@dataclass(frozen=True)
class Conformer:
    """One structure. ``energy`` is DLPNO-CCSD(T)/CBS in kcal/mol."""

    name: str
    atomic_numbers: np.ndarray
    positions: np.ndarray
    energy: float


def read_wiggle150(path: Path) -> list[Conformer]:
    """Return the 153 structures in file order after checking the file digest."""

    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != WIGGLE150_SHA256:
        raise ValueError(f"Unexpected Wiggle150 file, SHA-256 {digest}")
    lines = data.decode().splitlines()
    conformers = []
    while lines and lines[0].strip():
        count = int(lines[0])
        name, energy = lines[1].split()
        rows = [line.split() for line in lines[2 : count + 2]]
        conformers.append(
            Conformer(
                name=name,
                atomic_numbers=np.array([_ATOMIC_NUMBERS[row[0]] for row in rows]),
                positions=np.array([row[1:4] for row in rows], dtype=np.float64),
                energy=float(energy),
            )
        )
        lines = lines[count + 2 :]
    return conformers


def wiggle150_errors(
    conformers: list[Conformer], energy: Callable[[Conformer], float]
) -> np.ndarray:
    """Return the 150 errors in relative energy, in kcal/mol.

    ``energy`` returns kcal/mol. Structure ``00`` of each molecule is its minimum and the
    zero of both energy scales.
    """

    zero: dict[str, float] = {}
    errors = []
    for conformer in conformers:
        molecule, index = conformer.name.split("_")
        difference = energy(conformer) - conformer.energy
        if int(index) == 0:
            zero[molecule] = difference
        else:
            errors.append(difference - zero[molecule])
    return np.array(errors)


def mae_rmse(errors: np.ndarray) -> tuple[float, float]:
    """Return the mean absolute error and the root mean square error."""

    return float(np.mean(np.abs(errors))), float(np.sqrt(np.mean(errors**2)))
