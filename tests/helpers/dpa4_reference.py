"""Frozen DPA-4.5 results of the official implementation, and the limits for a comparison.

The limits were written down before the first MLX evaluation. FP32 limits are about five times
the largest difference between the official FP32 and FP64 results. FP64 limits test that both
implementations use the same equations.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_atomistic.dpa4 import DPA4ForceTerm
from mlx_atomistic.dpa4_weights import DPA4Weights
from mlx_atomistic.tensornet2 import EV_TO_KJ_MOL_CODATA

FOLDER = Path(__file__).resolve().parents[1] / "fixtures" / "dpa4"
EV = EV_TO_KJ_MOL_CODATA
# Energy in eV/atom, force in eV/Angstrom, virial in eV.
LIMITS = {
    mx.float32: {"energy": 1e-5, "force": 5e-5, "virial": 1e-4},
    mx.float64: {"energy": 1e-9, "force": 1e-9, "virial": 1e-8},
}
ROTATION_LIMITS = {mx.float32: 1e-5, mx.float64: 1e-8}
FINITE_DIFFERENCE_STEP = 1e-4
FINITE_DIFFERENCE_FORCE_LIMIT = 1e-5


def read_reference(name: str) -> dict:
    """Read ``plus`` or ``synthetic``."""
    return json.loads((FOLDER / f"{name}.json").read_text(encoding="utf-8"))


def results(term: DPA4ForceTerm, positions, cell=None) -> dict[str, np.ndarray]:
    """Evaluate a term and return FP64 values in eV and Angstrom."""
    positions = np.asarray(positions, dtype=np.float64)
    if term.model.dtype == mx.float32:
        positions = mx.array(positions, dtype=mx.float32)
    cell = None if cell is None else np.asarray(cell, dtype=np.float64)
    _, forces, virial = term.energy_forces_virial(positions, cell)
    return {
        "atoms": term.per_atom_energies(positions, cell) / EV,
        "force": np.array(forces).astype(np.float64) / EV,
        "virial": np.array(virial).astype(np.float64) / EV,
    }


def differences(weights: DPA4Weights, case: dict, dtype: mx.Dtype) -> dict[str, float]:
    """Return the largest differences from the official FP64 results of one case."""
    term = DPA4ForceTerm(
        weights,
        case["numbers"],
        task=case["task"],
        charge=case["charge"],
        spin_multiplicity=case["spin_multiplicity"],
        dtype=dtype,
    )
    found = results(term, case["positions"], case["cell"])
    atoms = np.array(case["atom_energies"])
    return {
        "energy": abs(found["atoms"].sum() - case["energy"]) / len(atoms),
        "atom": np.abs(found["atoms"] - atoms).max(),
        "force": np.abs(found["force"] - np.array(case["forces"])).max(),
        "virial": np.abs(found["virial"] - np.array(case["virial"])).max(),
    }


def check_limits(found: dict[str, float], dtype: mx.Dtype) -> None:
    """Fail when one difference is above its limit or not a number."""
    for name, limit in LIMITS[dtype].items():
        assert found[name] <= limit, f"{name} differs by {found[name]:.2e}, limit {limit:.0e}"


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Return a proper rotation matrix."""
    matrix, triangle = np.linalg.qr(rng.normal(size=(3, 3)))
    matrix = matrix * np.sign(np.diag(triangle))
    return matrix * np.sign(np.linalg.det(matrix))
