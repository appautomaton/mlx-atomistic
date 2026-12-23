"""PME real-space energies must not drift when many FP32 pair energies are added.

The neighbor routes use the whole box with about 800,000 pairs. The dense route builds
every pair of atoms, which needs 17 GB for the whole box. It therefore uses the solute
and the first 208 waters, where a plain FP32 sum already misses the energy by 0.4 kJ/mol.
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
DENSE_ATOMS = 22 + 3 * 208


def _reference(positions, charges, lengths):
    """Return the inputs with their FP64 real-space energy and forces."""

    # A subset of the box carries a net charge, which PME rejects.
    charges = charges - charges.mean(dtype=np.float64).astype(np.float32)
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
def water_arrays():
    """Return the positions, charges and box of the 2,269-atom water box."""

    prepared = import_amber_prmtop(prmtop_path=PRMTOP, coords_path=INPCRD)
    values = (prepared.positions, prepared.charges, prepared.cell_lengths)
    return tuple(np.asarray(value, dtype=np.float32) for value in values)


@pytest.fixture(scope="module")
def water_box(water_arrays):
    return _reference(*water_arrays)


@pytest.fixture(scope="module")
def dense_box(water_arrays):
    positions, charges, lengths = water_arrays
    return _reference(positions[:DENSE_ATOMS], charges[:DENSE_ATOMS], lengths)


@pytest.mark.parametrize("route", ["dense", "pairs", "blocks"])
def test_energy_and_forces_match_fp64_for_many_pairs(request, route):
    fixture = "dense_box" if route == "dense" else "water_box"
    positions, charges, cell, expected_energy, expected_forces = request.getfixturevalue(fixture)
    energy, forces = pme_coulomb_direct_space_energy_forces(
        positions,
        charges,
        cell,
        coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        config=CONFIG,
        pairs=_candidates(route, positions, cell),
    )
    # FP32 values are 0.03 kJ/mol apart near the energy of the whole box and 0.016 near the
    # energy of the dense case.
    limit = 0.12 if route == "dense" else 0.25
    assert float(energy) == pytest.approx(expected_energy, abs=limit)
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
