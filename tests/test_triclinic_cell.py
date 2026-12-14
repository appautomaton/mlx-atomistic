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


def _central_fd_matrix(fn, matrix_np: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    grad = np.zeros_like(matrix_np, dtype=np.float64)
    for row in range(3):
        for col in range(3):
            step = np.zeros((3, 3), dtype=np.float64)
            step[row, col] = eps
            plus = float(np.asarray(fn(mx.array((matrix_np + step).astype(np.float32)))))
            minus = float(np.asarray(fn(mx.array((matrix_np - step).astype(np.float32)))))
            grad[row, col] = (plus - minus) / (2.0 * eps)
    return grad


def test_triclinic_cell_minimum_image_grad_wrt_matrix_matches_finite_difference(monkeypatch):
    def fail_inv(*args, **kwargs):
        raise AssertionError("Cell autodiff must not invoke mx.linalg.inv")

    monkeypatch.setattr(mx.linalg, "inv", fail_inv)

    # Strongly skewed triclinic cell where [7.4, 4.2, 0.0] needs a non-zero
    # neighbor-shell shift (best_index != 0) after fractional rounding.
    matrix_np = np.array(
        [
            [10.0, 0.0, 0.0],
            [5.0, 5.0 * np.sqrt(3.0), 0.0],
            [1.5, 2.2, 9.5],
        ],
        dtype=np.float64,
    )
    displacements = mx.array(
        [
            [7.4, 4.2, 0.0],
            [11.2, -5.8, 6.1],
            [-6.3, 8.9, -7.4],
        ],
        dtype=mx.float32,
    )

    def objective(cell_matrix: mx.array) -> mx.array:
        minimum = Cell(cell_matrix).minimum_image(displacements)
        return mx.sum(minimum * minimum)

    analytic = np.asarray(
        mx.grad(objective)(mx.array(matrix_np.astype(np.float32))),
        dtype=np.float64,
    )
    # Exact float64 minimum-image reference for finite differences so float32
    # cancellation in (f(x+h) - f(x-h)) / (2h) does not mask gradient accuracy.
    displacements_np = np.asarray(displacements, dtype=np.float64)
    offsets_np = np.asarray(
        [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
        dtype=np.float64,
    )

    def min_image_sq_np(mat: np.ndarray) -> float:
        frac = displacements_np @ np.linalg.inv(mat)
        base = displacements_np - np.round(frac) @ mat
        candidates = base[:, None, :] + (offsets_np @ mat)[None, :, :]
        dist_sq = np.sum(candidates * candidates, axis=-1)
        return float(np.sum(np.min(dist_sq, axis=-1)))

    numeric = np.zeros((3, 3), dtype=np.float64)
    eps = 1e-6
    for row in range(3):
        for col in range(3):
            step = np.zeros((3, 3), dtype=np.float64)
            step[row, col] = eps
            numeric[row, col] = (
                min_image_sq_np(matrix_np + step) - min_image_sq_np(matrix_np - step)
            ) / (2.0 * eps)

    assert np.linalg.norm(analytic) > 1.0
    np.testing.assert_allclose(analytic, numeric, atol=1e-4, rtol=1e-4)

    # Single displacement that specifically triggers best_index != 0.
    single_disp = mx.array([7.4, 4.2, 0.0], dtype=mx.float32)

    def single_objective(cell_matrix: mx.array) -> mx.array:
        minimum = Cell(cell_matrix).minimum_image(single_disp)
        return mx.sum(minimum * minimum)

    single_analytic = np.asarray(
        mx.grad(single_objective)(mx.array(matrix_np.astype(np.float32))),
        dtype=np.float64,
    )
    single_numeric = _central_fd_matrix(single_objective, matrix_np, eps=2e-3)
    assert np.linalg.norm(single_analytic) > 1.0
    np.testing.assert_allclose(single_analytic, single_numeric, atol=1e-4, rtol=1e-4)


def test_triclinic_cell_fractional_and_wrap_grad_wrt_matrix_match_finite_difference():
    matrix_np = np.array(
        [
            [6.2, 0.4, -0.2],
            [1.8, 5.4, 0.3],
            [0.7, -0.9, 5.8],
        ],
        dtype=np.float64,
    )
    positions = mx.array(
        [
            [7.5, -2.1, 6.4],
            [-1.3, 8.2, -0.9],
        ],
        dtype=mx.float32,
    )

    def frac_objective(cell_matrix: mx.array) -> mx.array:
        frac = Cell(cell_matrix).fractional_coordinates(positions)
        return mx.sum(frac * frac)

    def wrap_objective(cell_matrix: mx.array) -> mx.array:
        wrapped = Cell(cell_matrix).wrap(positions)
        return mx.sum(wrapped * wrapped)

    frac_analytic = np.asarray(
        mx.grad(frac_objective)(mx.array(matrix_np.astype(np.float32))),
        dtype=np.float64,
    )
    positions_np = np.asarray(positions, dtype=np.float64)

    def frac_objective_np(mat: np.ndarray) -> float:
        frac = positions_np @ np.linalg.inv(mat)
        return float(np.sum(frac * frac))

    frac_numeric = np.zeros((3, 3), dtype=np.float64)
    eps = 1e-6
    for row in range(3):
        for col in range(3):
            step = np.zeros((3, 3), dtype=np.float64)
            step[row, col] = eps
            frac_numeric[row, col] = (
                frac_objective_np(matrix_np + step) - frac_objective_np(matrix_np - step)
            ) / (2.0 * eps)
    np.testing.assert_allclose(frac_analytic, frac_numeric, atol=1e-5, rtol=1e-5)

    wrap_analytic = np.asarray(
        mx.grad(wrap_objective)(mx.array(matrix_np.astype(np.float32))),
        dtype=np.float64,
    )
    wrap_numeric = _central_fd_matrix(wrap_objective, matrix_np, eps=2e-3)
    np.testing.assert_allclose(wrap_analytic, wrap_numeric, atol=1e-3, rtol=1e-4)


def test_orthorhombic_matrix_preserves_off_diagonal_shear_gradients():
    matrix_np = np.diag([8.0, 9.0, 10.0]).astype(np.float64)
    displacements = mx.array(
        [
            [5.2, 3.1, -6.4],
            [-4.8, 5.7, 2.3],
        ],
        dtype=mx.float32,
    )

    def min_image_objective(cell_matrix: mx.array) -> mx.array:
        minimum = Cell(cell_matrix).minimum_image(displacements)
        return mx.sum(minimum * minimum)

    def frac_objective(cell_matrix: mx.array) -> mx.array:
        frac = Cell(cell_matrix).fractional_coordinates(displacements)
        return mx.sum(frac * frac)

    min_analytic = np.asarray(
        mx.grad(min_image_objective)(mx.array(matrix_np.astype(np.float32))),
        dtype=np.float64,
    )
    min_numeric = _central_fd_matrix(min_image_objective, matrix_np, eps=2e-3)
    assert np.abs(min_analytic[0, 1]) > 1.0
    np.testing.assert_allclose(min_analytic, min_numeric, atol=1e-3, rtol=1e-4)

    frac_analytic = np.asarray(
        mx.grad(frac_objective)(mx.array(matrix_np.astype(np.float32))),
        dtype=np.float64,
    )
    frac_numeric = _central_fd_matrix(frac_objective, matrix_np, eps=2e-3)
    assert np.abs(frac_analytic[0, 1]) > 1e-2
    np.testing.assert_allclose(frac_analytic, frac_numeric, atol=1e-4, rtol=1e-4)
