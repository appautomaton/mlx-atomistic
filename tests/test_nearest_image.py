"""The same crystal gives the same shortest images, whichever cell vectors describe it."""

from __future__ import annotations

import tracemalloc
from itertools import product

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic._nearest_image as nearest_image
import mlx_atomistic.core as core_module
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
from mlx_atomistic.forcefields import HarmonicBondPotential
from mlx_atomistic.lj import LennardJonesPotential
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


@pytest.mark.parametrize("dtype", [mx.float32, mx.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("matrix", SHEARED_CUBES)
def test_path_does_not_depend_on_the_cell_vectors(matrix, dtype):
    tolerance = 1e-10 if dtype == mx.float64 else 3e-5
    start = np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]])
    end = np.array([[0.25, 3.25, 0.0], [2.0, 2.5, 2.0]])
    moved_end = end + np.array([[2, -3, 1], [0, 1, 0]]) @ matrix
    reference = start + np.linspace(0.0, 1.0, 5)[:, None, None] * (end - start)
    for target, method in product((end, moved_end), ("linear", "idpp")):
        path, box_path = (
            np.asarray(
                interpolate_neb_path(
                    mx.array(start, dtype=dtype),
                    mx.array(target, dtype=dtype),
                    5,
                    cell=Cell.triclinic(cell),
                    method=method,
                )
            )
            for cell in (matrix, CUBIC)
        )
        np.testing.assert_allclose(path, box_path, rtol=0.0, atol=tolerance)
        if method == "linear":
            np.testing.assert_allclose(path, reference, rtol=0.0, atol=tolerance)
            np.testing.assert_allclose(path[2, 0], [0.125, 1.625, 0.0], rtol=0.0, atol=tolerance)

    # Images wrapped into the declared cell keep the same springs and forces.
    band = np.array(reference)
    band[2] += np.array([[1, -2, 0], [0, 0, 3]]) @ matrix
    results = [
        run_neb(
            mx.array(band, dtype=dtype),
            _Wave(),
            cell=Cell.triclinic(cell),
            config=NEBConfig(climb=False, max_steps=3, force_tolerance=1e-12),
        )
        for cell in (matrix, CUBIC)
    ]
    # The result is wrapped into the declared cell, so it may differ by whole box edges.
    edges = (np.asarray(results[0].images) - np.asarray(results[1].images)) / 8.0
    np.testing.assert_allclose(edges, np.round(edges), rtol=0.0, atol=tolerance)
    assert results[0].max_neb_force == pytest.approx(results[1].max_neb_force, abs=tolerance)


@pytest.mark.parametrize(
    "cell",
    [CUBIC, OBLIQUE, HEXAGONAL, FLAT, STEEP],
    ids=["cubic", "oblique", "hexagonal", "flat", "steep"],
)
@pytest.mark.parametrize("shear", SHEARS.values(), ids=SHEARS)
def test_mlx_cell_finds_the_shortest_image_and_keeps_its_declared_vectors(cell, shear):
    matrix = shear @ cell
    mlx_cell = Cell.triclinic(matrix)
    displacements = np.random.default_rng(11).uniform(-1.5, 1.5, (4, 50, 3)) @ matrix
    images = mlx_cell.minimum_image(displacements)
    assert images.dtype == mx.float32
    expected = nearest_image.shortest_images(displacements, *nearest_image.prepare_cell(matrix))
    np.testing.assert_allclose(
        np.linalg.norm(images, axis=-1), np.linalg.norm(expected, axis=-1), rtol=0.0, atol=2e-4
    )
    cells_apart = (np.asarray(images, dtype=np.float64) - displacements) @ np.linalg.inv(matrix)
    np.testing.assert_allclose(cells_apart, np.round(cells_apart), rtol=0.0, atol=1e-3)

    declared = matrix.astype(np.float32)
    np.testing.assert_array_equal(np.asarray(mlx_cell.matrix), declared)
    assert float(mlx_cell.volume) == pytest.approx(np.linalg.det(cell), rel=1e-4)
    fractional = np.array([[0.2, 0.7, 0.4]])
    np.testing.assert_allclose(
        mlx_cell.wrap((fractional + [3, -2, 1]) @ matrix), fractional @ matrix, rtol=0.0, atol=2e-4
    )
    np.testing.assert_allclose(
        mlx_cell.fractional_coordinates(fractional @ matrix), fractional, rtol=0.0, atol=2e-5
    )


@pytest.mark.parametrize("matrix", SHEARED_CUBES)
def test_derivatives_follow_the_declared_cell_vectors(matrix):
    direction = mx.array([0.3, -0.8, 0.5])
    displacement = np.array([[16.25, -4.75, 0.0], [5.0, -1.0, 9.5]])

    def projection(vector, cell_matrix):
        return mx.sum(Cell.triclinic(cell_matrix).minimum_image(vector) @ direction)

    images = displacement - np.round(displacement / 8.0) * 8.0
    declared_cells = np.round((images - displacement) @ np.linalg.inv(matrix))
    assert np.max(np.abs(declared_cells[0])) >= 2
    by_position, by_cell = mx.grad(projection, argnums=(0, 1))(
        mx.array(displacement, dtype=mx.float32), mx.array(matrix, dtype=mx.float32)
    )
    np.testing.assert_allclose(by_position, np.tile(direction, (2, 1)), rtol=0.0, atol=1e-6)
    # Moving vector i moves each image by the number of cells it lies along that vector.
    np.testing.assert_allclose(
        by_cell, np.outer(declared_cells.sum(axis=0), direction), rtol=0.0, atol=2e-5
    )


def _pair_energies(positions, matrix):
    """Return bond and Lennard-Jones energies, forces and the response to a uniform strain."""

    terms = (
        HarmonicBondPotential([[0, 1], [1, 2]], k=[3.0, 5.0], length=[3.0, 2.0]),
        LennardJonesPotential(epsilon=0.5, sigma=2.5, cutoff=3.9),
    )
    start, vectors = mx.array(positions, dtype=mx.float32), mx.array(matrix, dtype=mx.float32)
    results = []
    for term in terms:

        def strained(strain, term=term):
            deformation = mx.eye(3) + strain
            # The matrix product of MLX has less than float32 precision on some Metal devices.
            moved, box = (core_module._matmul_3x3(rows, deformation) for rows in (start, vectors))
            return term.energy_forces(moved, Cell.triclinic(box))[0]

        energy, forces = term.energy_forces(start, Cell.triclinic(vectors))
        results.append((energy, forces, mx.grad(strained)(mx.zeros((3, 3)))))
    return results


@pytest.mark.parametrize("matrix", SHEARED_CUBES)
def test_forces_and_strain_response_do_not_depend_on_the_cell_vectors(matrix):
    positions = np.array([[0.1, 0.2, 0.3], [0.4, 3.6, 0.5], [0.8, 6.9, 0.2], [4.0, 1.0, 4.4]])
    for result, reference in zip(
        _pair_energies(positions, matrix), _pair_energies(positions, CUBIC), strict=True
    ):
        for value, expected in zip(result, reference, strict=True):
            np.testing.assert_allclose(value, expected, rtol=2e-5, atol=2e-5)


def test_mlx_images_need_no_host_work_after_the_cell_is_built(monkeypatch):
    calls = []
    original = core_module.compact_index
    monkeypatch.setattr(
        core_module, "compact_index", lambda matrix: calls.append(1) or original(matrix)
    )
    for box in ([8.0, 8.0, 8.0], CUBIC):
        Cell(box)
    assert not calls
    cell = Cell.triclinic(SHEARS["plus"] @ CUBIC)
    displacements = mx.zeros((2, 3))
    # Tracing fails if a function reads values on the host. Its result needs no evaluation here.
    assert mx.compile(cell.minimum_image)(displacements).shape == (2, 3)
    assert len(calls) == 1
    # Cells whose own vectors are good enough do no extra MLX work.
    oblique = Cell.triclinic(OBLIQUE)
    assert oblique._image_matrix is oblique.matrix
    assert oblique._image_inverse is oblique._inv_matrix


@pytest.mark.parametrize("tilt", [8.0e4, 8.0e11], ids=["float32", "float64"])
def test_mlx_cell_refuses_only_the_image_search_for_extreme_vectors(tilt):
    cell = Cell.triclinic([[8.0, 0.0, 0.0], [tilt, 8.0, 0.0], [0.0, 0.0, 8.0]])
    assert float(cell.volume) == pytest.approx(512.0)
    with pytest.raises(ValueError, match="too skewed"):
        cell.minimum_image([[0.25, 3.25, 0.0]])
    # A long slab is no reason to refuse a tilt between its short vectors.
    slab = Cell.triclinic([[3.0, 0.0, 0.0], [12.0, 3.0, 0.0], [0.0, 0.0, 9000.0]])
    np.testing.assert_allclose(slab.minimum_image([[0.1, 1.3, 2.0]]), [[0.1, 1.3, 2.0]], atol=1e-6)


@pytest.mark.gpu
def test_metal_images_forces_and_paths_match_the_cubic_box(monkeypatch):
    from tests.helpers.metal import metal_device

    matrix = SHEARS["several"] @ CUBIC
    positions = np.array([[0.1, 0.2, 0.3], [0.4, 3.6, 0.5], [0.8, 6.9, 0.2], [4.0, 1.0, 4.4]])
    displacements = np.random.default_rng(13).uniform(-20.0, 20.0, (2, 40, 3))
    expected = nearest_image.shortest_images(displacements, *nearest_image.prepare_cell(CUBIC))
    reference = _pair_energies(positions, CUBIC)
    with metal_device(monkeypatch):
        assert mx.default_device() == mx.gpu
        images = Cell.triclinic(matrix).minimum_image(displacements)
        results = _pair_energies(positions, matrix)
        path = interpolate_neb_path([[0.0] * 3], [[0.25, 3.25, 0.0]], 5, cell=Cell(matrix))
        mx.eval(images, path, results)
    np.testing.assert_allclose(images, expected, rtol=0.0, atol=2e-5)
    np.testing.assert_allclose(path[2], [[0.125, 1.625, 0.0]], rtol=0.0, atol=1e-6)
    for result, case in zip(results, reference, strict=True):
        for value, wanted in zip(result, case, strict=True):
            np.testing.assert_allclose(value, wanted, rtol=2e-5, atol=2e-5)
