"""Shared alanine dipeptide setup and MLX evaluation for the ML/MM gates."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.artifacts import build_mlx_system_from_artifact, load_prepared_mlx_artifact
from mlx_atomistic.mlip_weights import load_mlip_safetensors_package
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.prep.io import save_prepared_system
from mlx_atomistic.prep.runner import configure_prepared_pme
from mlx_atomistic.prep.topology_import import import_amber_prmtop
from mlx_atomistic.tensornet2 import TensorNet2Config, TensorNet2Weights

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "amber"
PRMTOP = FIXTURES / "alanine-dipeptide-explicit.prmtop"
INPCRD = FIXTURES / "alanine-dipeptide-explicit.inpcrd"
SOLUTE = np.arange(22)
ATOMIC_NUMBERS = {"H": 1, "C": 6, "N": 7, "O": 8}
ACEFF2_DIR = Path(__file__).resolve().parents[2] / "results" / "models" / "aceff_2_0" / "mlx-fp32"
REAL_CUTOFF = 12.0
ALPHA = 0.28
MESH = (48, 48, 48)
ORDER = 5
DISPLACEMENT = 0.03
# Box axes along which the shifted solute crosses the periodic boundary.
PLACEMENTS = {
    "face-x": (0,),
    "face-y": (1,),
    "face-z": (2,),
    "edge-xy": (0, 1),
    "corner": (0, 1, 2),
}
# Removing the solute's internal terms must leave these Coulomb parts untouched.
COULOMB_BULK_PARTS = (
    "coulomb_real",
    "coulomb_reciprocal",
    "coulomb_self",
    "coulomb_background",
)


def load_full_system():
    """Import the explicit-water fixture with the locked plan settings."""

    prepared = configure_prepared_pme(
        import_amber_prmtop(prmtop_path=PRMTOP, coords_path=INPCRD),
        cutoff=REAL_CUTOFF,
        alpha=ALPHA,
        grid_shape=MESH,
        interpolation_order=ORDER,
    )
    protocol = dict(prepared.metadata.protocol_metadata)
    protocol["nonbonded"] = {**protocol["nonbonded"], "dispersion_correction": True}
    return replace(prepared, metadata=replace(prepared.metadata, protocol_metadata=protocol))


def displaced_positions(prepared) -> np.ndarray:
    """Return the locked random displacement of the fixture coordinates."""

    noise = np.random.default_rng(20261222).normal(scale=DISPLACEMENT, size=(2269, 3))
    return np.asarray(prepared.positions, dtype=np.float64) + noise


def placed_positions(positions, box, axes) -> np.ndarray:
    """Shift the system by whole mesh cells to split the solute, then wrap every atom."""

    target = np.where(np.isin(np.arange(3), axes), 0.0, 0.5) * box
    spacing = box / np.asarray(MESH)
    cells = np.round((target - positions[SOLUTE].mean(axis=0)) / spacing)
    wrapped = np.mod(positions + cells * spacing, box)
    split = np.ptp(wrapped[SOLUTE], axis=0) > 0.5 * box
    np.testing.assert_array_equal(np.flatnonzero(split), axes)
    return wrapped


def artifact_from_disk(prepared, directory):
    """Save the prepared system and load it back as a production artifact."""

    save_prepared_system(prepared, directory)
    return load_prepared_mlx_artifact(directory, require_production=True)


def build_from_disk(prepared, directory):
    """Build runtime terms through the saved production artifact, as MD does."""

    return build_mlx_system_from_artifact(artifact_from_disk(prepared, directory))


def solute_atomic_numbers(prepared) -> np.ndarray:
    """Return the solute's atomic numbers in model order."""

    symbols = np.asarray(prepared.symbols)[SOLUTE]
    return np.array([ATOMIC_NUMBERS[str(symbol)] for symbol in symbols])


def load_aceff2():
    """Return the AceFF-2.0 config, MLX weights and the FP64 oracle inputs."""

    directory = Path(os.environ.get("MLX_ATOMISTIC_ACEFF2_DIR", ACEFF2_DIR))
    if not directory.exists():
        pytest.skip(f"Converted AceFF-2.0 weights not found at {directory}")
    package = load_mlip_safetensors_package(directory)
    config = TensorNet2Config.from_mapping(package.config)
    weights = TensorNet2Weights.from_state_dict(package.weights, config)
    state = {name: np.asarray(value, dtype=np.float64) for name, value in package.weights.items()}
    return config, weights, package.config, state


def neighbor_list(built, coordinates, backend=None):
    """Build a neighbor list with the plan's cutoff on the current device."""

    system, terms, _ = built
    settings = {} if backend is None else {"backend": backend}
    if backend == "mlx_interaction32":
        (term,) = [term for term in terms if term.name == "nonbonded"]
        settings["interaction32_exclusion_pairs"] = term._aligned_lj_exclusion_pairs
        settings["interaction32_one_four_pairs"] = term._aligned_lj_one_four_pairs
    manager = NeighborListManager(system.cell, cutoff=REAL_CUTOFF, skin=1.5, **settings)
    return manager.update(coordinates)


def evaluate_mlx(built, positions, backend=None):
    """Return component energies, forces in kJ/mol/nm and the bulk Coulomb parts.

    Energies are in kJ/mol. ``backend`` selects a neighbor-list route and
    evaluates the nonbonded term on that route's own pair representation.
    """

    system, terms, _ = built
    coordinates = mx.array(np.asarray(positions, dtype=np.float32))
    neighbors = neighbor_list(built, coordinates, backend)
    pairs = neighbors.pairs if backend is None else neighbors.force_candidates(prefer_tiles=True)
    energies = dict.fromkeys(("bond", "angle", "torsion", "lj", "coulomb"), 0.0)
    forces = np.zeros((coordinates.shape[0], 3))
    bulk_coulomb = dict.fromkeys(COULOMB_BULK_PARTS, 0.0)
    names = {"dihedral": "torsion", "improper": "torsion"}
    for term in terms:
        if term.name == "nonbonded":
            # The tile routes report energies only through the call that MD uses.
            evaluate = (
                term.energy_forces_with_components
                if backend is None
                else term._runtime_energy_forces_with_components
            )
            _, term_forces, parts = evaluate(coordinates, system.cell, pairs)
            energies["lj"] += parts["lj"].item()
            energies["coulomb"] += parts["coulomb"].item()
            for name in bulk_coulomb:
                bulk_coulomb[name] += parts[name].item()
        else:
            energy, term_forces = term.energy_forces(coordinates, system.cell)
            energies[names.get(term.name, term.name)] += energy.item()
        forces += np.asarray(term_forces, dtype=np.float64)
    return energies, forces * 10.0, bulk_coulomb


def solute_coulomb_rows(built, positions):
    """Return the Coulomb energy of the solute's own rows and all other rows.

    The runtime adds exclusion and exception rows to the PME energy. This uses
    its own row function on the pairs inside the solute, so the FP32 rounding of
    the much larger water total does not enter. The remaining rows come back as
    arrays, so that a caller can require them to be identical.
    """

    system, terms, _ = built
    (term,) = [term for term in terms if term.name == "nonbonded"]
    coordinates = mx.array(np.asarray(positions, dtype=np.float32))
    energy = 0.0
    other_rows = []
    for pairs, products in (
        (term._ewald_correction_pairs(), term._ewald_correction_charge_products),
        (term.exception_pairs, term.exception_charge_products),
        (term._ewald_one_four_pairs(), term._ewald_one_four_charge_products),
    ):
        inside = np.isin(np.asarray(pairs), SOLUTE).all(axis=1)
        if inside.any():
            rows = mx.array(np.flatnonzero(inside))
            part, _ = term._bare_coulomb_components(
                coordinates, system.cell, pairs[rows], products[rows]
            )
            energy += part.item()
        other_rows.append((np.asarray(pairs)[~inside], np.asarray(products)[~inside]))
    return energy, other_rows
