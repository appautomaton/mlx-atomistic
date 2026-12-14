import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.artifacts import PreparedMLXArtifact
from mlx_atomistic.core import Cell


def test_triclinic_cell_wraps_via_fractional_coordinates():
    matrix = np.array(
        [
            [4.0, 0.0, 0.0],
            [1.0, 3.0, 0.0],
            [0.5, 0.25, 2.0],
        ],
        dtype=np.float32,
    )
    cell = Cell.triclinic(matrix)
    fractional = np.array([[1.2, -0.25, 0.5]], dtype=np.float32)
    positions = fractional @ matrix

    wrapped = cell.wrap(positions)

    np.testing.assert_allclose(
        np.asarray(wrapped),
        np.array([[0.2, 0.75, 0.5]], dtype=np.float32) @ matrix,
        atol=1e-6,
    )


def test_triclinic_cell_minimum_image_uses_nearest_fractional_image():
    matrix = np.array(
        [
            [4.0, 0.0, 0.0],
            [1.0, 3.0, 0.0],
            [0.5, 0.25, 2.0],
        ],
        dtype=np.float32,
    )
    cell = Cell.triclinic(matrix)
    displacement = np.array([[0.6, -0.55, 0.49]], dtype=np.float32) @ matrix

    minimum = cell.minimum_image(displacement)

    np.testing.assert_allclose(
        np.asarray(minimum),
        np.array([[-0.4, 0.45, 0.49]], dtype=np.float32) @ matrix,
        atol=1e-6,
    )


def test_triclinic_cell_round_trips_fractional_and_cartesian_coordinates():
    matrix = np.array(
        [
            [4.0, 0.0, 0.0],
            [1.0, 3.0, 0.0],
            [0.5, 0.25, 2.0],
        ],
        dtype=np.float32,
    )
    cell = Cell.triclinic(matrix)
    fractional = np.array([[0.2, 0.75, 0.5]], dtype=np.float32)

    cartesian = cell.cartesian_coordinates(fractional)

    np.testing.assert_allclose(
        np.asarray(cell.fractional_coordinates(cartesian)),
        fractional,
        atol=1e-6,
    )
    np.testing.assert_allclose(np.asarray(cell.volume), 24.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(cell.lengths), np.linalg.norm(matrix, axis=1))


def test_cell_rejects_invalid_shapes_and_singular_matrices():
    with pytest.raises(ValueError, match=r"shape \(3,\) or \(3, 3\)"):
        Cell([1.0, 2.0])
    with pytest.raises(ValueError, match="positive"):
        Cell.orthorhombic([1.0, 0.0, 2.0])
    with pytest.raises(ValueError, match="positive non-singular"):
        Cell.triclinic(
            [
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )


def test_prepared_artifact_cell_preserves_triclinic_matrix(tmp_path):
    matrix = np.array(
        [
            [4.0, 0.0, 0.0],
            [1.0, 3.0, 0.0],
            [0.5, 0.25, 2.0],
        ],
        dtype=np.float32,
    )
    artifact = PreparedMLXArtifact(
        base_dir=tmp_path,
        metadata={},
        arrays={
            "positions": np.zeros((2, 3), dtype=np.float32),
            "cell_matrix": matrix,
        },
        unit_system=None,
    )

    assert artifact.cell is not None
    np.testing.assert_allclose(np.asarray(artifact.cell.matrix), matrix)


def test_triclinic_cell_negative_diagonal_is_not_classified_orthorhombic():
    matrix = np.diag([-5.0, -5.0, 5.0]).astype(np.float32)
    cell = Cell.triclinic(matrix)

    assert not cell.is_orthorhombic
    assert float(np.asarray(cell.volume)) == pytest.approx(125.0, abs=1.0e-5)
    displacement = np.asarray([[3.0, -4.0, 2.0]], dtype=np.float32)
    minimum = cell.minimum_image(displacement)
    np.testing.assert_allclose(np.asarray(minimum), [[-2.0, 1.0, 2.0]], atol=1.0e-5)


def test_triclinic_cell_avoids_runtime_mlx_linalg_inv(monkeypatch):
    matrix = np.array(
        [
            [10.0, 0.0, 0.0],
            [5.0, 5.0 * np.sqrt(3.0), 0.0],
            [0.0, 0.0, 10.0],
        ],
        dtype=np.float32,
    )
    cell = Cell.triclinic(matrix)

    def fail_inv(*args, **kwargs):
        raise AssertionError("Cell must not invoke mx.linalg.inv at runtime")

    monkeypatch.setattr(mx.linalg, "inv", fail_inv)
    positions = mx.array([[12.0, 6.0, -2.0]], dtype=mx.float32)

    fractional = cell.fractional_coordinates(positions)
    wrapped = cell.wrap(positions)
    minimum = cell.minimum_image(positions)

    assert np.isfinite(np.asarray(fractional)).all()
    assert np.isfinite(np.asarray(wrapped)).all()
    assert np.isfinite(np.asarray(minimum)).all()


def test_triclinic_cell_minimum_image_finds_shortest_vector_and_autodiffs():
    matrix = np.array(
        [
            [10.0, 0.0, 0.0],
            [5.0, 5.0 * np.sqrt(3.0), 0.0],
            [0.0, 0.0, 10.0],
        ],
        dtype=np.float32,
    )
    cell = Cell.triclinic(matrix)
    displacement = mx.array([7.4, 4.2, 0.0], dtype=mx.float32)

    minimum = cell.minimum_image(displacement)
    expected = np.asarray([-2.6, 4.2, 0.0], dtype=np.float32)
    np.testing.assert_allclose(np.asarray(minimum), expected, atol=1.0e-5)

    # Verify arbitrary leading dimensions including empty arrays and mx.grad.
    batched = mx.broadcast_to(displacement, (2, 3, 3))
    np.testing.assert_allclose(
        np.asarray(cell.minimum_image(batched)),
        np.broadcast_to(expected, (2, 3, 3)),
        atol=1.0e-5,
    )
    empty = mx.zeros((0, 3), dtype=mx.float32)
    assert cell.minimum_image(empty).shape == (0, 3)

    grad = mx.grad(lambda d: mx.sum(cell.minimum_image(d) ** 2))(displacement)
    np.testing.assert_allclose(np.asarray(grad), 2.0 * expected, atol=1.0e-5)
    empty_grad = mx.grad(lambda d: mx.sum(cell.minimum_image(d) ** 2))(empty)
    assert empty_grad.shape == (0, 3)
