import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import NonbondedPotential
from mlx_atomistic.nonbonded import diagonal_strain_virial
from mlx_atomistic.pme import PMEConfig
from mlx_atomistic.topology import Topology


def _potential(*, with_pairs=True, dispersion=True, plasma=True):
    charges = [0.4, -0.35, 0.25, -0.3, 0.5 if plasma else 0.0]
    topology = Topology.from_sequences(
        n_atoms=5,
        exclusions=[(0, 4)] if with_pairs else [],
        one_four_pairs=[(1, 4)] if with_pairs else [],
    )
    return NonbondedPotential(
        sigma=[1.1] * 5,
        epsilon=[0.2] * 5,
        charges=charges,
        coulomb_constant=2.5,
        cutoff=3.0,
        lj_shift=False,
        electrostatics="pme",
        pme_config=PMEConfig(
            real_cutoff=3.0,
            alpha=0.4,
            background_policy="uniform_neutralizing_plasma" if plasma else "reject_non_neutral",
        ),
        topology=topology,
        coulomb_one_four_scale=0.6,
        exception_pairs=[(0, 1), (0, 2), (1, 3)] if with_pairs else [],
        exception_charge_products=[-0.04, 0.03, 0.05] if with_pairs else [],
        exception_sigma=[0.7, 1.2, 1.3] if with_pairs else [],
        exception_epsilon=[0.15, 0.2, 0.1] if with_pairs else [],
        use_dispersion_correction=dispersion,
    )


def _background(term, cell):
    if term.pme_config.background_policy != "uniform_neutralizing_plasma":
        return mx.array(0.0)
    return (
        -term.coulomb_constant
        * np.pi
        * mx.sum(term.charges) ** 2
        / (2.0 * term.pme_config.alpha**2 * cell.volume)
    )


@pytest.mark.parametrize(
    "ids",
    [
        [0, 0, 1, 1, 2],  # Intermolecular exceptions cross the box.
        [0, 0, 0, 0, 0],  # Only the image shift and volume change.
        [0, 1, 2, 3, 4],  # Atomic strain.
    ],
)
def test_sparse_pme_virial_matches_cell_autodiff(ids):
    term = _potential()
    cell = Cell([8.0, 9.0, 10.0])
    positions = np.array(
        [
            [0.5, 2.0, 1.5],
            [1.25, 2.0, 1.4],
            [7.25, 2.2, 2.1],
            [7.4, 2.9, 2.0],
            [4.2, 5.0, 0.7],
        ],
        dtype=np.float32,
    )
    labels = np.asarray(ids)
    centers = np.stack([positions[labels == i].mean(axis=0) for i in ids])
    diagonal = term._sparse_pme_virial_diagonal(
        mx.array(positions),
        cell,
        mx.array(centers),
        dispersion_energy=term._dispersion_correction_energy(cell),
        background_energy=_background(term, cell),
    )

    def energy(pos, box):
        lj, _ = term._exception_lj_components(pos, box)
        coulomb, _, _ = term._periodic_coulomb_corrections(pos, box)
        return lj + coulomb + term._dispersion_correction_energy(box) + _background(term, box)

    oracle = diagonal_strain_virial(
        mx.array(positions), cell, energy, masses=None, molecule_ids=labels
    )
    np.testing.assert_allclose(diagonal, mx.diag(oracle), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(("dispersion", "plasma"), [(True, False), (False, True)])
def test_sparse_pme_volume_terms_without_pairs(dispersion, plasma):
    term = _potential(with_pairs=False, dispersion=dispersion, plasma=plasma)
    cell = Cell([8.0, 9.0, 10.0])
    positions = mx.zeros((5, 3))
    diagonal = term._sparse_pme_virial_diagonal(
        positions,
        cell,
        positions,
        dispersion_energy=term._dispersion_correction_energy(cell),
        background_energy=_background(term, cell),
    )
    oracle = diagonal_strain_virial(
        positions,
        cell,
        lambda pos, box: term._dispersion_correction_energy(box) + _background(term, box),
        masses=None,
        molecule_ids=None,
    )
    assert np.all(np.asarray(diagonal) < 0.0)
    np.testing.assert_allclose(diagonal, mx.diag(oracle), rtol=1e-6, atol=1e-9)


def test_rigid_intramolecular_sparse_pairs_do_no_strain_work():
    term = _potential(dispersion=False, plasma=False)
    positions = mx.array(
        [[0.2, 1.0, 1.0], [1.3, 1.1, 0.8], [0.8, 2.1, 1.5], [2.5, 1.6, 1.2], [3.0, 2.0, 1.0]]
    )
    cell = Cell.cubic(8.0)
    centers = mx.broadcast_to(mx.mean(positions, axis=0), positions.shape)
    diagonal = term._sparse_pme_virial_diagonal(
        positions,
        cell,
        centers,
        dispersion_energy=term._dispersion_correction_energy(cell),
        background_energy=_background(term, cell),
    )
    np.testing.assert_array_equal(diagonal, np.zeros(3))
