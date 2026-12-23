"""PME real-space energies must not drift when many FP32 pair energies are added.

The neighbor routes use the whole box with about 800,000 pairs. The dense route builds
every pair of atoms, which needs 17 GB for the whole box. It therefore uses the first
900 atoms, where a plain FP32 sum already misses the energy by 0.9 kJ/mol.
"""

import mlx.core as mx
import numpy as np
import pytest
from scipy.special import erfc

from mlx_atomistic.core import Cell
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.pme import (
    PMEConfig,
    pme_coulomb_direct_space_energy_forces,
    pme_coulomb_strain_components,
)
from mlx_atomistic.prep.topology_import import import_amber_prmtop
from mlx_atomistic.units import COULOMB_CONSTANT_KJ_MOL_ANGSTROM
from tests.helpers.mlmm_alanine import ALPHA, INPCRD, MESH, ORDER, PRMTOP, REAL_CUTOFF

CONFIG = PMEConfig(mesh_shape=MESH, alpha=ALPHA, real_cutoff=REAL_CUTOFF, assignment_order=ORDER)


DENSE_ATOMS = 900


def _reference(atom_count=None):
    """Return the first atoms of the water box with their FP64 energy and forces."""

    prepared = import_amber_prmtop(prmtop_path=PRMTOP, coords_path=INPCRD)
    positions = np.asarray(prepared.positions, dtype=np.float32)[:atom_count]
    charges = np.asarray(prepared.charges, dtype=np.float32)[:atom_count]
    # A subset of the box carries a net charge, which PME rejects.
    charges = charges - charges.mean(dtype=np.float64).astype(np.float32)
    lengths = np.asarray(prepared.cell_lengths, dtype=np.float32)
    exact, q, box = (array.astype(np.float64) for array in (positions, charges, lengths))
    left, right = np.triu_indices(q.size, k=1)
    delta = exact[left] - exact[right]
    delta -= box * np.round(delta / box)
    distance = np.linalg.norm(delta, axis=1)
    keep = distance < REAL_CUTOFF
    left, right, delta, distance = left[keep], right[keep], delta[keep], distance[keep]
    scale = COULOMB_CONSTANT_KJ_MOL_ANGSTROM * q[left] * q[right]
    screened = erfc(ALPHA * distance)
    energy = float(np.sum(scale * screened / distance))
    gaussian = 2.0 * ALPHA / np.sqrt(np.pi) * np.exp(-((ALPHA * distance) ** 2))
    pair_forces = (scale * (screened / distance + gaussian) / distance**2)[:, None] * delta
    forces = np.zeros_like(exact)
    np.add.at(forces, left, pair_forces)
    np.add.at(forces, right, -pair_forces)
    return mx.array(positions), mx.array(charges), Cell.orthorhombic(lengths), energy, forces


def _candidates(route, positions, cell):
    if route == "dense":
        return None
    backend = "mlx_cell_blocks" if route == "blocks" else "mlx_cell_pairs"
    manager = NeighborListManager(cell, cutoff=REAL_CUTOFF, skin=1.5, backend=backend)
    neighbors = manager.update(positions)
    return neighbors.blocks if route == "blocks" else neighbors.pairs


@pytest.fixture(scope="module")
def water_box():
    """Return the 2,269-atom water box with its FP64 real-space energy and forces."""

    return _reference()


@pytest.mark.parametrize("route", ["dense", "pairs", "blocks"])
def test_energy_and_forces_match_fp64_for_many_pairs(request, route):
    reference = (
        _reference(DENSE_ATOMS) if route == "dense" else request.getfixturevalue("water_box")
    )
    positions, charges, cell, expected_energy, expected_forces = reference
    energy, forces = pme_coulomb_direct_space_energy_forces(
        positions,
        charges,
        cell,
        coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        config=CONFIG,
        pairs=_candidates(route, positions, cell),
    )
    # FP32 values near this energy are 0.03 kJ/mol apart.
    assert float(energy) == pytest.approx(expected_energy, abs=0.25)
    np.testing.assert_allclose(np.asarray(forces), expected_forces, atol=1.0e-2)


@pytest.mark.parametrize("route", ["pairs", "blocks"])
def test_strain_energy_uses_the_same_accurate_sum(water_box, route):
    positions, charges, cell, expected_energy, _ = water_box
    components = pme_coulomb_strain_components(
        positions,
        charges,
        cell,
        coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        config=CONFIG,
        direct_space_pairs=_candidates(route, positions, cell),
    )
    assert float(components["coulomb_real"]) == pytest.approx(expected_energy, abs=0.25)
