"""Checks of the PET oracle with random weights, and of the reference fixture.

These run without a download. Gate P2 compares the oracle with upstream values.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from tests.helpers import pet_gate_limits as limits
from tests.helpers.pet_numpy_oracle import PETOracle, find_edges, read_structures
from tests.helpers.pet_synthetic import synthetic_weights

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "pet_jax"
CELL = np.array([[4.6, 0.0, 0.0], [1.1, 4.3, 0.0], [-0.7, 0.8, 5.1]])
NUMBERS = np.array([8, 1, 14, 6])
POSITIONS = np.array([[0.1, 0.1, 0.0], [0.6, 0.4, 0.2], [0.3, 0.8, 0.6], [0.9, 0.7, 0.8]]) @ CELL
PERIODIC = (True, True, True)


def energy(oracle, numbers=NUMBERS, positions=POSITIONS, cell=CELL, pbc=PERIODIC):
    edges = oracle.edges(positions, cell, pbc)
    return oracle.atom_energies(numbers, edges, edges.vector).real


@pytest.fixture(scope="module")
def polished():
    return PETOracle(synthetic_weights(), "polished")


def test_atoms_reject_some_candidates_and_have_different_cutoffs(polished):
    edges = polished.edges(POSITIONS, CELL, PERIODIC)
    distance = np.linalg.norm(edges.vector, axis=1)
    radius = polished.atom_cutoffs(distance, edges.source, len(NUMBERS)).real
    assert np.ptp(radius) > 0.05
    kept = distance <= 0.5 * (radius[edges.source] + radius[edges.target])
    assert 0.1 < kept.mean() < 0.9
    # Each cutoff solves its equation, checked here with a separate formula.
    config = polished.config
    s = np.clip(
        (distance - radius[edges.source]) / config.cutoff_width_adaptive + 1.0, 1e-6, 1 - 1e-6
    )
    counts = np.bincount(edges.source, 0.5 * (1.0 + np.tanh(1.0 / np.tan(np.pi * s))))
    target = config.num_neighbors_adaptive
    total = counts + target * (radius / config.cutoff) ** 3
    np.testing.assert_allclose(total, target, rtol=0, atol=1e-11)


def test_polished_derivatives_match_finite_differences(polished):
    edges = polished.edges(POSITIONS, CELL, PERIODIC)
    forces = polished.forces(NUMBERS, edges)
    strain = polished.strain_derivative(NUMBERS, edges)
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, rtol=0, atol=1e-12)
    step = 2e-4

    def difference(change):
        values = [
            energy(polished, positions=x, cell=h).sum()
            for x, h in (change(step), change(-step), change(2 * step), change(-2 * step))
        ]
        return (8 * (values[0] - values[1]) - (values[2] - values[3])) / (12 * step)

    for atom, axis in ((0, 0), (1, 1), (2, 2), (3, 0)):
        shift = np.zeros_like(POSITIONS)
        shift[atom, axis] = 1.0
        found = -difference(lambda t, shift=shift: (POSITIONS + t * shift, CELL))
        assert found == pytest.approx(forces[atom, axis], abs=1e-7)
    for row, column in ((0, 0), (0, 2), (2, 1)):
        change = np.zeros((3, 3))
        change[row, column] = 1.0
        found = difference(
            lambda t, change=change: (
                POSITIONS @ (np.eye(3) + t * change),
                CELL @ (np.eye(3) + t * change),
            )
        )
        assert found == pytest.approx(strain[row, column], abs=1e-6)


def test_modes_differ_more_in_the_forces_than_in_the_energy(polished):
    upstream = PETOracle(synthetic_weights(), "upstream")
    # The last Newton step of ``upstream`` leaves an error in the cutoff that is quadratic in
    # the bisection error. The error in the slope is linear, so the forces differ more.
    np.testing.assert_allclose(energy(upstream), energy(polished), rtol=0, atol=1e-7)
    edges = polished.edges(POSITIONS, CELL, PERIODIC)
    gap = np.abs(upstream.forces(NUMBERS, edges) - polished.forces(NUMBERS, edges)).max()
    assert 1e-9 < gap < 1e-2


def test_energy_does_not_depend_on_the_description(polished):
    base = energy(polished)
    moved = POSITIONS + np.array([3.3, -1.2, 0.7])
    np.testing.assert_allclose(energy(polished, positions=moved), base, rtol=0, atol=1e-11)
    wrapped = POSITIONS + np.array([[1, 0, 0], [0, -2, 1], [0, 0, 0], [-1, 1, 3]]) @ CELL
    np.testing.assert_allclose(energy(polished, positions=wrapped), base, rtol=0, atol=1e-11)
    order = np.array([2, 0, 3, 1])
    permuted = energy(polished, numbers=NUMBERS[order], positions=POSITIONS[order])
    np.testing.assert_allclose(permuted, base[order], rtol=0, atol=1e-11)
    skewed = np.array([[1, 1, 0], [0, 1, 0], [0, -1, 1]]) @ CELL
    np.testing.assert_allclose(energy(polished, cell=skewed), base, rtol=0, atol=1e-11)
    double = np.vstack([POSITIONS, POSITIONS + CELL[0]])
    supercell = energy(
        polished, np.tile(NUMBERS, 2), double, CELL * np.array([[2.0], [1.0], [1.0]])
    )
    np.testing.assert_allclose(supercell, np.tile(base, 2), rtol=0, atol=1e-11)


def test_isolated_atoms_and_separate_fragments(polished):
    alone = energy(polished, NUMBERS[:1], POSITIONS[:1], np.eye(3), (False,) * 3)
    far = np.vstack([POSITIONS[:1], POSITIONS[:1] + 50.0, POSITIONS[1:3] - 60.0])
    pair = energy(polished, NUMBERS[1:3], POSITIONS[1:3], np.eye(3), (False,) * 3)
    mixed = energy(polished, NUMBERS[[0, 0, 1, 2]], far, np.eye(3), (False,) * 3)
    np.testing.assert_allclose(mixed, [alone[0], alone[0], *pair], rtol=0, atol=1e-11)


def test_energy_is_continuous_when_an_edge_leaves(polished):
    numbers = np.array([6, 8, 1])

    def total(distance):
        x = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, distance, 0.0]])
        return energy(polished, numbers, x, np.eye(3), (False,) * 3).sum()

    grid = np.linspace(4.0, 6.2, 441)
    values = np.array([total(distance) for distance in grid])
    assert np.abs(np.diff(values, 2)).max() < 0.05 * np.ptp(values)
    assert total(6.0 - 1e-7) == pytest.approx(total(6.0 + 1e-7), abs=1e-9)


def test_unsupported_element_is_rejected(polished):
    with pytest.raises(ValueError, match="unsupported element"):
        energy(polished, numbers=np.array([8, 1, 14, 7]))


def test_reference_fixture_is_the_pinned_upstream_data():
    digests = {
        "test_mini.xyz": "36686c1098b907c1bbef3129fda1e385ad2bdcde943c9949f49820d0d0ec2732",
        "test_mini_pet-mad-xs-v1.6.npz": (
            "29296b794c0b1c7cf5feba14625f307c647c8bdb662c365b48499a01aae9f7b4"
        ),
        "LICENSE": "39036da02e0d1e1079c99f56af56a4d06e82c73c92210525627fc446e2b5030d",
    }
    for name, digest in digests.items():
        assert hashlib.sha256((FIXTURE / name).read_bytes()).hexdigest() == digest, name
    structures = read_structures(FIXTURE / "test_mini.xyz")
    with np.load(FIXTURE / "test_mini_pet-mad-xs-v1.6.npz", allow_pickle=False) as reference:
        assert [len(s.numbers) for s in structures] == reference["natoms"].tolist()
        assert reference["energy"].dtype == reference["forces"].dtype == np.float64
        assert reference["forces"].shape == (limits.P2_FORCE_VECTORS, 3)
    assert len(structures) == limits.P2_STRUCTURES
    assert sum(all(s.pbc) for s in structures) == limits.P2_STRESS_TENSORS
    # A cell row can be zero only along an open axis.
    for structure in structures:
        edges = find_edges(structure.positions, structure.cell, structure.pbc, 3.0)
        np.testing.assert_array_equal(edges.reverse[edges.reverse], np.arange(len(edges.source)))
