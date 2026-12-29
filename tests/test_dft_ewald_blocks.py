"""Small CPU FP64 checks for the real-space ionic Ewald traversal."""

from itertools import combinations, product
from math import pi, sqrt
from weakref import ref

import numpy as np
import pytest
from scipy.special import erfc

from mlx_atomistic.dft import periodic_electrostatics as ew

CELL = np.array([[5.1, 0, 0], [0.9, 4.8, 0], [-0.3, 0.4, 5.4]])
POSITIONS = np.array(
    [
        [0.13, 0.20, 0.11],
        [0.37, 0.65, 0.01],
        [0.91, 0.72, 0.72],
        [0.72, 0.15, 0.33],
        [0.59, 0.47, 0.88],
        [0.18, 0.06, 0.74],
    ]
) @ CELL
CHARGES = np.array([1.0, -0.8, 0.7, -1.1, 1.2, 0.35])
OPTIONS = {"eta": 0.55, "tolerance": 1.0e-13}
OBSERVABLES = (ew.periodic_ewald_energy, ew.periodic_ewald_forces, ew.periodic_ewald_stress)


def _direct_energy(charges, positions, cell):
    """Independent two-sided lattice sum with neither wrapping nor half-space folding."""

    # Six shells along each lattice axis suffice for this small skew fixture
    # and its strains. The real and reciprocal tails are below 1e-13 Ha.
    eta = OPTIONS["eta"]
    volume = np.linalg.det(cell)
    indices = np.array(list(product(range(-6, 7), repeat=3)))
    nonzero = indices[np.any(indices != 0, axis=1)]
    translations = indices @ cell
    self_distances = np.linalg.norm(nonzero @ cell, axis=1)
    energy = charges @ charges * (
        0.5 * np.sum(erfc(eta * self_distances) / self_distances) - eta / sqrt(pi)
    )
    for i, j in combinations(range(len(charges)), 2):
        distances = np.linalg.norm(positions[i] - positions[j] + translations, axis=1)
        energy += charges[i] * charges[j] * np.sum(erfc(eta * distances) / distances)

    reciprocal = 2 * pi * nonzero @ np.linalg.inv(cell).T
    g2 = np.sum(reciprocal**2, axis=1)
    phases = positions @ reciprocal.T
    structure = (charges @ np.cos(phases)) ** 2 + (charges @ np.sin(phases)) ** 2
    energy += 2 * pi / volume * np.sum(np.exp(-g2 / (4 * eta**2)) * structure / g2)
    return energy - pi * charges.sum() ** 2 / (2 * eta**2 * volume)


@pytest.mark.parametrize("observable", OBSERVABLES)
def test_real_ewald_bounds_pairs_and_both_translation_signs(monkeypatch, observable):
    budget = 8
    expected = observable(CHARGES, POSITIONS, CELL, **OPTIONS)
    original_pairs = ew._minimum_image_pair_displacements
    nonzero = np.nonzero
    pairs = []
    products = []
    previous = []
    shift_count = None

    def observe_pairs(parameters, row, column, count):
        nonlocal shift_count
        assert 0 < count <= budget
        assert all(array() is None for array in previous)
        shift_count = len(parameters.lattice.half_real_translations)
        block = original_pairs(parameters, row, column, count)
        previous[:] = [ref(array) for array in block]
        left, right, vectors, norm2 = block
        assert left.shape == right.shape == norm2.shape == (count,)
        assert vectors.shape == (count, 3)
        pairs.extend(zip(left, right, strict=True))
        return block

    def observe_mask(mask):
        # Observe the actual pair-by-translation masks, including empty hits.
        if mask.ndim == 2:
            assert 0 < mask.size <= budget
            products.append(mask.size)
        return nonzero(mask)

    def forbidden(*args, **kwargs):
        pytest.fail("the Ewald traversal must not materialize the full upper triangle")

    monkeypatch.setattr(ew, "_REAL_PAIR_CHUNK_BUDGET", budget)
    monkeypatch.setattr(ew, "_minimum_image_pair_displacements", observe_pairs)
    monkeypatch.setattr(np, "triu_indices", forbidden)
    monkeypatch.setattr(np, "nonzero", observe_mask)
    observed = observable(CHARGES, POSITIONS, CELL, **OPTIONS)
    assert pairs == list(combinations(range(len(CHARGES)), 2))
    assert shift_count > budget
    assert sum(products) == 2 * len(pairs) * shift_count
    assert min(products) < max(products) == budget
    np.testing.assert_allclose(observed, expected, atol=2e-14, rtol=2e-14)


def test_ewald_refuses_oversize_pair_block_before_allocating(monkeypatch):
    parameters = ew._validated_ewald_parameters(CHARGES, POSITIONS, CELL, **OPTIONS)
    monkeypatch.setattr(ew, "_REAL_PAIR_CHUNK_BUDGET", 8)
    monkeypatch.setattr(np, "empty", lambda *args, **kwargs: pytest.fail("allocated indices"))
    with pytest.raises(ValueError, match="pair block size"):
        ew._minimum_image_pair_displacements(parameters, 0, 1, 9)


def test_tiled_ewald_matches_direct_energy_and_independent_derivatives(monkeypatch):
    monkeypatch.setattr(ew, "_REAL_PAIR_CHUNK_BUDGET", 8)
    energy, forces, stress = (fn(CHARGES, POSITIONS, CELL, **OPTIONS) for fn in OBSERVABLES)
    assert energy == pytest.approx(_direct_energy(CHARGES, POSITIONS, CELL), abs=2e-12, rel=0)
    np.testing.assert_allclose(forces.sum(axis=0), 0, atol=2e-14)
    step = 1e-5
    expected_forces = np.empty_like(forces)
    for i, axis in np.ndindex(forces.shape):
        shift = np.zeros_like(POSITIONS)
        shift[i, axis] = step
        expected_forces[i, axis] = (
            _direct_energy(CHARGES, POSITIONS - shift, CELL)
            - _direct_energy(CHARGES, POSITIONS + shift, CELL)
        ) / (2 * step)
    np.testing.assert_allclose(forces, expected_forces, atol=1e-9, rtol=1e-8)

    # Compression-positive stress is -dE/d(strain) / V at fixed fractional coordinates.
    expected_stress = np.empty_like(stress)
    for i, j in np.ndindex(stress.shape):
        strain = np.zeros((3, 3))
        strain[i, j] = step
        minus, plus = np.eye(3) - strain, np.eye(3) + strain
        expected_stress[i, j] = (
            _direct_energy(CHARGES, POSITIONS @ minus, CELL @ minus)
            - _direct_energy(CHARGES, POSITIONS @ plus, CELL @ plus)
        ) / (2 * step * np.linalg.det(CELL))
    np.testing.assert_allclose(stress, expected_stress, atol=1e-10, rtol=1e-8)


def test_one_ion_and_zero_translation_blocks(monkeypatch):
    monkeypatch.setattr(ew, "_REAL_PAIR_CHUNK_BUDGET", 1)
    q, x = CHARGES[:1], POSITIONS[:1]
    assert ew.periodic_ewald_energy(q, x, CELL, **OPTIONS) == pytest.approx(
        _direct_energy(q, x, CELL), abs=2e-12, rel=0
    )
    np.testing.assert_allclose(ew.periodic_ewald_forces(q, x, CELL, **OPTIONS), 0, atol=1e-14)
    pressure = np.trace(ew.periodic_ewald_stress(q, x, CELL, **OPTIONS)) / 3
    h = 1e-5
    expected = (
        _direct_energy(q, x * (1 - h), CELL * (1 - h))
        - _direct_energy(q, x * (1 + h), CELL * (1 + h))
    ) / (6 * h * np.linalg.det(CELL))
    assert pressure == pytest.approx(expected, abs=1e-10, rel=0)

    # No nonzero translations. The central pairs still require blocking.
    parameters = ew._validated_ewald_parameters(CHARGES, POSITIONS, CELL, eta=1.5, tolerance=1e-3)
    assert not parameters.lattice.half_real_translations.size
    tiled = [fn(CHARGES, POSITIONS, CELL, eta=1.5, tolerance=1e-3) for fn in OBSERVABLES]
    monkeypatch.setattr(ew, "_REAL_PAIR_CHUNK_BUDGET", 100)
    for fn, observed in zip(OBSERVABLES, tiled, strict=True):
        np.testing.assert_allclose(
            observed, fn(CHARGES, POSITIONS, CELL, eta=1.5, tolerance=1e-3), atol=1e-14
        )


@pytest.mark.parametrize("observable", OBSERVABLES)
def test_ewald_reports_global_indices_for_coincidence_in_last_pair(monkeypatch, observable):
    monkeypatch.setattr(ew, "_REAL_PAIR_CHUNK_BUDGET", 8)
    positions = POSITIONS.copy()
    positions[-1] = positions[-2] + CELL[0] - 2 * CELL[1]
    with pytest.raises(ValueError, match="ions 4 and 5"):
        observable(CHARGES, positions, CELL, **OPTIONS)
