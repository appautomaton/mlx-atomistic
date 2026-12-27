"""The same crystal gives the same shortest images, whichever cell vectors describe it."""

from __future__ import annotations

import tracemalloc
from itertools import product

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic._nearest_image as nearest_image
from mlx_atomistic.analysis import (
    compute_angles,
    compute_dihedrals,
    compute_distances,
    compute_hbonds,
    compute_local_electric_field,
    unwrap_molecules,
    wrap_molecules_to_box,
)
from mlx_atomistic.core import Cell
from mlx_atomistic.neb import NEBConfig, interpolate_neb_path, run_neb

CUBIC = np.diag([8.0, 8.0, 8.0])
OBLIQUE = np.array([[8.0, 0.0, 0.0], [2.0, 8.0, 0.0], [-2.0, 4.0, 8.0]])
# Flat cells whose own tilts hide the nearest image.
FLAT = np.array([[8.0, 0.0, 0.0], [24.0, 8.0, 0.0], [0.0, 0.0, 3.0]])
STEEP = np.array([[6.0, 0.0, 0.0], [-5.0, 3.0, 0.0], [3.0, 14.0, 2.0]])
HEXAGONAL = np.array([[5.0, 0.0, 0.0], [-2.5, 2.5 * 3**0.5, 0.0], [0.0, 0.0, 9.0]])
# Rows that add whole vectors of the same cell, with both signs of the tilt.
SHEARS = {
    "plus": np.array([[1, 0, 0], [4, 1, 0], [0, 0, 1]]),
    "minus": np.array([[1, 0, 0], [-4, 1, 0], [0, 0, 1]]),
    "several": np.array([[1, 0, 0], [3, 1, 0], [-5, 2, 1]]),
}
SHEARED_CUBES = [pytest.param(SHEARS[name] @ CUBIC, id=name) for name in SHEARS]


def _images_within_reach(displacement: np.ndarray, matrix: np.ndarray, reach: float) -> np.ndarray:
    """List every periodic image no longer than ``reach``, from the declared vectors alone."""

    inverse = np.linalg.inv(matrix)
    # The fractional coordinate i of a vector is at most its length over the cell height i.
    fraction = displacement @ inverse
    extent = reach * np.linalg.norm(inverse, axis=0)
    ranges = [
        np.arange(np.ceil(-extent[i] - fraction[i]), np.floor(extent[i] - fraction[i]) + 1)
        for i in range(3)
    ]
    images = displacement + np.array(list(product(*ranges))).reshape(-1, 3) @ matrix
    return images[np.linalg.norm(images, axis=1) <= reach]


@pytest.mark.parametrize("shear", [np.eye(3), *SHEARS.values()], ids=["declared", *SHEARS])
@pytest.mark.parametrize(
    "cell",
    [CUBIC, OBLIQUE, HEXAGONAL, FLAT, STEEP],
    ids=["cubic", "oblique", "hexagonal", "flat", "steep"],
)
def test_shortest_image_matches_a_search_of_every_image_within_reach(cell, shear):
    matrix = shear @ cell
    rng = np.random.default_rng(7)
    displacements = rng.uniform(-2.5, 2.5, (60, 3)) @ matrix
    images = nearest_image.shortest_images(displacements, *nearest_image.prepare_cell(matrix))
    for displacement, image in zip(displacements, images, strict=True):
        # A shorter image than the one returned would be among these.
        choices = _images_within_reach(displacement, matrix, np.linalg.norm(image) + 1e-9)
        shortest = choices[np.argmin(np.linalg.norm(choices, axis=1))]
        np.testing.assert_allclose(image, shortest, rtol=0.0, atol=1e-11)


def test_ordinary_cells_keep_their_vectors_and_the_choice_between_equal_images():
    dodecahedron = np.array([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [3.0, 3.0, 3.0 * 2**0.5]])
    # The second vector of this slab is not the shortest choice, but 27 cells are enough.
    slab = np.array([[3.0, 0.0, 0.0], [2.0, 2.6, 0.0], [1.0, 1.0, 60.0]])
    face_centered = 3.0 * np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
    for matrix in (CUBIC, OBLIQUE, HEXAGONAL, dodecahedron, slab, face_centered):
        assert nearest_image.compact_index(matrix) is None
        basis, inverse = nearest_image.prepare_cell(matrix)
        np.testing.assert_array_equal(basis, matrix)
        np.testing.assert_array_equal(inverse, np.linalg.inv(matrix))

    # The rounded image wins a tie, and rounding goes to the even cell.
    halves = np.array([[4.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [12.0, 0.0, 0.0]])
    basis, inverse = nearest_image.prepare_cell(CUBIC)
    np.testing.assert_array_equal(
        nearest_image.shortest_images(halves, basis, inverse),
        halves - np.round(halves / 8.0) * 8.0,
    )


@pytest.mark.parametrize("matrix", [pytest.param(CUBIC, id="cubic"), *SHEARED_CUBES])
def test_both_sides_of_a_face_choose_the_near_copy(matrix):
    points = np.array([[0.0, 0.0, 0.0], [0.5, 4.0 - 1e-9, 1.0], [0.5, 4.0 + 1e-9, 1.0]])
    images = nearest_image.shortest_images(points[1:], *nearest_image.prepare_cell(matrix))
    np.testing.assert_allclose(
        images, [[0.5, 4.0 - 1e-9, 1.0], [0.5, -4.0 + 1e-9, 1.0]], rtol=0.0, atol=1e-13
    )
    distances = compute_distances(points, [[0, 1], [0, 2]], cell=matrix)
    np.testing.assert_allclose(distances, np.linalg.norm(images, axis=1), rtol=0.0, atol=1e-13)


def test_cells_beyond_float64_are_refused():
    far = np.array([[8.0, 0.0, 0.0], [8.0e6, 8.0, 0.0], [0.0, 0.0, 8.0]])
    assert compute_distances(
        np.array([[0.0, 0.0, 0.0], [0.25, 3.25, 0.0]]), [[0, 1]], cell=far
    ) == pytest.approx(np.hypot(0.25, 3.25), abs=1e-7)
    far[1, 0] = 8.0e11
    with pytest.raises(ValueError, match="too skewed"):
        nearest_image.prepare_cell(far)


def test_cell_work_happens_once_and_the_table_of_images_stays_small(monkeypatch):
    calls = []
    original = nearest_image.compact_index
    monkeypatch.setattr(
        nearest_image, "compact_index", lambda matrix: calls.append(1) or original(matrix)
    )
    points = np.random.default_rng(3).uniform(0.0, 8.0, (50, 30, 3))
    pairs = [[0, i] for i in range(1, 30)]
    reference = compute_distances(points, pairs, cell=CUBIC)
    assert not calls
    sheared = SHEARS["plus"] @ CUBIC
    np.testing.assert_allclose(
        compute_distances(points, pairs, cell=sheared), reference, rtol=0.0, atol=1e-12
    )
    assert len(calls) == 1
    # A cell that changes between frames is prepared for each change, and boxes are not.
    cells = np.stack([CUBIC, sheared, sheared, 1.25 * sheared, CUBIC])
    boxes = np.stack([CUBIC, CUBIC, CUBIC, 1.25 * CUBIC, CUBIC])
    calls.clear()
    np.testing.assert_allclose(
        compute_distances(points[:5], pairs, cell=cells),
        compute_distances(points[:5], pairs, cell=boxes),
        rtol=0.0,
        atol=1e-12,
    )
    assert len(calls) == 2

    displacements = np.random.default_rng(4).uniform(-20.0, 20.0, (60_000, 3))
    basis, inverse = nearest_image.prepare_cell(sheared)
    tracemalloc.start()
    nearest_image.shortest_images(displacements, basis, inverse)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    # All 27 candidates at once would take 39 MB.
    assert peak < displacements.nbytes + 8e6


@pytest.mark.parametrize("matrix", SHEARED_CUBES)
@pytest.mark.parametrize("is_translated", [False, True], ids=["inside", "translated"])
def test_geometry_does_not_depend_on_the_cell_vectors(matrix, is_translated):
    points = np.array([[0.0, 0.0, 0.0], [0.25, 3.25, 0.0], [0.25, 3.25, 1.0], [1.25, 3.25, 1.0]])
    if is_translated:
        points = points + np.array([[0, 0, 0], [2, -1, 3], [0, 4, 0], [-3, 1, 1]]) @ matrix
    trajectory = np.stack([points, points + 0.5])
    for cell in (CUBIC, matrix, Cell.triclinic(matrix)):
        np.testing.assert_allclose(
            compute_distances(trajectory, [[0, 1]], cell=cell), 3.2596012026, rtol=0.0, atol=1e-9
        )
        np.testing.assert_allclose(
            compute_angles(trajectory, [[0, 1, 3]], cell=cell),
            np.arccos(-0.25 / (np.hypot(0.25, 3.25) * 2**0.5)),
            rtol=0.0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            compute_dihedrals(trajectory, [[0, 1, 2, 3]], cell=cell),
            np.pi / 2 + np.arctan(0.25 / 3.25),
            rtol=0.0,
            atol=1e-12,
        )


@pytest.mark.parametrize("matrix", SHEARED_CUBES)
def test_molecules_contacts_and_fields_do_not_depend_on_the_cell_vectors(matrix):
    whole = np.array([[0.2, 0.2, 0.3], [0.3, 3.7, 0.3], [0.4, 7.2, 0.3]])
    scattered = whole + np.array([[0, 0, 0], [1, -2, 0], [0, 3, 1]]) @ matrix
    bonds = [[0, 1], [1, 2]]
    np.testing.assert_allclose(
        unwrap_molecules(scattered, bonds, cell=matrix), whole, rtol=0.0, atol=1e-12
    )
    # Wrapping still goes into the box spanned by the declared vectors.
    wrapped = wrap_molecules_to_box(scattered, bonds, cell=matrix)
    center = np.mean(wrapped, axis=0) @ np.linalg.inv(matrix)
    assert np.all((center >= 0.0) & (center < 1.0))
    np.testing.assert_allclose(np.diff(wrapped, axis=0), np.diff(whole, axis=0), atol=1e-12)

    # Donor, hydrogen and acceptor in a line across the shared face.
    contact = np.array([[0.1, 1.0, 0.0], [0.1, 0.0, 0.0], [0.1, 5.5, 0.0], [0.1, 4.6, 0.0]])
    contact = contact + np.array([[1, 0, 0], [0, 2, 0], [-1, 1, 0], [0, 0, 0]]) @ matrix
    cutoffs = {"distance_cutoff": 3.52, "angle_cutoff_deg": 150.0}
    for cell in (CUBIC, matrix):
        result = compute_hbonds(contact, [[0, 1]], [2, 3], cell=cell, **cutoffs)
        np.testing.assert_array_equal(result.contacts, [[True, False]])

    charges = np.array([0.4, -0.7, 0.3])
    probe = np.array([[0.1, 7.5, 1.0]])
    np.testing.assert_allclose(
        compute_local_electric_field(scattered, charges, probe, cell=matrix).field_mv_cm,
        compute_local_electric_field(whole, charges, probe, cell=CUBIC).field_mv_cm,
        rtol=1e-11,
    )


class _Wave:
    """A force field with the period of the cubic lattice."""

    def energy_forces(self, positions, cell=None, pairs=None):
        phase = positions * (2.0 * np.pi / 8.0)
        return -mx.sum(mx.cos(phase)), -(2.0 * np.pi / 8.0) * mx.sin(phase)


@pytest.mark.parametrize("matrix", SHEARED_CUBES)
def test_float64_path_does_not_depend_on_the_cell_vectors(matrix):
    start = np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]])
    end = np.array([[0.25, 3.25, 0.0], [2.0, 2.5, 2.0]])
    moved_end = end + np.array([[2, -3, 1], [0, 1, 0]]) @ matrix
    reference = start + np.linspace(0.0, 1.0, 5)[:, None, None] * (end - start)
    for target, method in product((end, moved_end), ("linear", "idpp")):
        path, box_path = (
            np.asarray(
                interpolate_neb_path(
                    mx.array(start, dtype=mx.float64),
                    mx.array(target, dtype=mx.float64),
                    5,
                    cell=Cell.triclinic(mx.array(cell, dtype=mx.float64)),
                    method=method,
                )
            )
            for cell in (matrix, CUBIC)
        )
        np.testing.assert_allclose(path, box_path, rtol=0.0, atol=1e-10)
        if method == "linear":
            np.testing.assert_allclose(path, reference, rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(path[2, 0], [0.125, 1.625, 0.0], rtol=0.0, atol=1e-12)

    # Images wrapped into the declared cell keep the same springs and forces.
    band = np.array(reference)
    band[2] += np.array([[1, -2, 0], [0, 0, 3]]) @ matrix
    results = [
        run_neb(
            mx.array(band, dtype=mx.float64),
            _Wave(),
            cell=Cell.triclinic(mx.array(cell, dtype=mx.float64)),
            config=NEBConfig(climb=False, max_steps=3, force_tolerance=1e-12),
        )
        for cell in (matrix, CUBIC)
    ]
    # The result is wrapped into the declared cell, so it may differ by whole box edges.
    edges = (np.asarray(results[0].images) - np.asarray(results[1].images)) / 8.0
    np.testing.assert_allclose(edges, np.round(edges), rtol=0.0, atol=1e-11)
    assert results[0].max_neb_force == pytest.approx(results[1].max_neb_force, abs=1e-10)
