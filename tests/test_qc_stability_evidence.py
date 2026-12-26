"""Small CPU float64 Davidson evidence tests for ``_solve_stability_channel``."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.linalg

from mlx_atomistic.qc.stability import (
    StabilityChannel,
    StabilityReferenceKind,
    _solve_stability_channel,
)

_Case = tuple[str, StabilityReferenceKind, StabilityChannel, int, bool, str, bool | None]


def _case_matrix(kind: str) -> np.ndarray:
    """Build small symmetric float64 matrices exercising iterative Davidson (dim > 64)."""
    if kind == "hidden_decoupled_neg":
        # Exact positive e_0 (+1.0, residual 0) with hidden negative 2x2 block (63, 64).
        mat = np.diag(np.linspace(1.0, 2.0, 65, dtype=np.float64))
        mat[63, 64] = mat[64, 63] = -2.5
    elif kind == "coupled_chain_neg":
        # Positive Ritz near +0.42 after 5 iterations, true minimum near -0.53.
        mat = np.diag(np.linspace(0.5, 4.0, 72, dtype=np.float64))
        chain = [0, *range(16, 71)]
        for left, right in zip(chain[:-1], chain[1:], strict=True):
            mat[left, right] = mat[right, left] = 0.25
        mat[70, 71] = mat[71, 70] = -4.5
    elif kind == "unconv_neg_dir":
        # Positive diagonals, mixed negative mode near -0.35, large residual at iter 1.
        mat = np.diag(np.r_[0.2, 0.3, np.linspace(0.8, 5.0, 70, dtype=np.float64)])
        mat[0, 1] = mat[1, 0] = -0.6
        mat[0, 60] = mat[60, 0] = 0.9
    else:
        mat = np.diag(np.linspace(0.6, 5.0, 72, dtype=np.float64))
        mat[0, 60] = mat[60, 0] = 0.8
    return mat


_CASES: tuple[_Case, ...] = (
    ("hidden_decoupled_neg", "rhf", "rhf_internal_singlet", 1, False, "inconclusive", None),
    ("coupled_chain_neg", "rhf", "rhf_to_uhf_triplet", 5, False, "inconclusive", None),
    ("unconv_neg_dir", "uhf", "uhf_internal", 1, False, "unstable", False),
    ("hidden_decoupled_neg", "rohf", "rohf_internal", 100, True, "unstable", False),
    ("coupled_spd", "rohf", "rohf_internal", 50, True, "stable", True),
)


@pytest.mark.parametrize(
    ("kind", "ref_kind", "channel", "max_iter", "exp_conv", "exp_status", "exp_stable"),
    _CASES,
    ids=[
        "unconv_pos_zero_res_missed_root", "unconv_pos_multi_iter_chain",
        "unconv_neg_rayleigh_confirmed", "conv_neg_hidden_root_found", "conv_pos_spd",
    ],
)
def test_stability_channel_davidson_outcomes(
    kind: str, ref_kind: StabilityReferenceKind, channel: StabilityChannel,
    max_iter: int, exp_conv: bool, exp_status: str, exp_stable: bool | None,
) -> None:
    """Verify real Davidson CPU float64 evidence semantics across executed channels."""
    tol, stability_tol = 1e-8, 1e-5
    mat = _case_matrix(kind)
    true_min = float(scipy.linalg.eigvalsh(mat)[0])
    res = _solve_stability_channel(
        lambda v: mat @ v, np.diag(mat).copy(),
        reference_kind=ref_kind, stability_channel=channel,
        n_roots=2, tol=tol, stability_tol=stability_tol, max_iter=max_iter,
    )
    assert res.reference_kind == ref_kind and res.stability_channel == channel
    assert res.converged is exp_conv
    if not exp_conv and exp_status == "inconclusive":
        assert true_min < -0.5 and res.min_eigenvalue > 0.4
        if kind == "hidden_decoupled_neg":
            assert res.max_residual <= tol
        else:
            assert res.max_residual > tol
    assert res.is_stable is exp_stable and res.status == exp_status
    if exp_status == "unstable":
        vec = res.unstable_rotation_vector
        assert vec is not None and vec.shape == (mat.shape[0],) and not vec.flags.writeable
        assert math.isclose(float(np.linalg.norm(vec)), 1.0, abs_tol=1e-12)
        rq = float(np.dot(vec, mat @ vec))
        assert rq < -stability_tol and math.isclose(rq, res.min_eigenvalue, abs_tol=1e-12)
        if not exp_conv:
            assert res.max_residual > tol
    else:
        assert res.unstable_rotation_vector is None
    if exp_conv:
        assert res.max_residual <= tol and math.isclose(res.min_eigenvalue, true_min, abs_tol=1e-10)


def test_stability_channel_empty_rotation_space() -> None:
    """An empty rotation space is vacuously stable without calling matvec."""
    def _forbid(_vec: np.ndarray) -> np.ndarray:
        raise AssertionError("matvec must not run for an empty rotation space")

    res = _solve_stability_channel(
        _forbid, np.empty((0,), dtype=np.float64),
        reference_kind="rhf", stability_channel="rhf_to_uhf_triplet",
        n_roots=2, tol=1e-8, stability_tol=1e-5, max_iter=20,
    )
    assert res.reference_kind == "rhf" and res.stability_channel == "rhf_to_uhf_triplet"
    assert res.converged is True and res.is_stable is True and res.status == "stable"
    assert res.lowest_eigenvalues.size == 0 and res.unstable_rotation_vector is None
    assert math.isinf(res.min_eigenvalue) and res.min_eigenvalue > 0.0
    assert res.iterations == 0 and res.max_residual == 0.0


def _one_root(matrix, budget):
    return _solve_stability_channel(
        matrix.__matmul__, matrix.diagonal(), reference_kind="uhf",
        stability_channel="uhf_internal", n_roots=1, tol=1e-8,
        stability_tol=1e-5, max_iter=budget,
    )


def test_final_complement_probe_preserves_an_unresolved_negative_direction():
    matrix = np.diag(np.linspace(0.5, 3.0, 66))
    matrix[0, 20] = matrix[20, 0] = 1e-3
    matrix[64, 65] = matrix[65, 64] = -30.0
    result = _one_root(matrix, 2)
    assert not result.converged and result.status == "unstable"
    direction = result.unstable_rotation_vector
    assert direction is not None
    assert result.min_eigenvalue < -0.1
    assert result.min_eigenvalue == pytest.approx(direction @ matrix @ direction, abs=1e-12)


@pytest.mark.parametrize("dimension, skew", [(64, 2.0), (70, 2.0), (64, 10.0)])
def test_asymmetric_hessian_does_not_certify_a_verdict(dimension, skew):
    matrix = np.diag(np.linspace(0.5, 5.0, dimension))
    matrix[40, 41] = skew
    result = _one_root(matrix, 100)
    assert not result.converged and result.status == "inconclusive"
    assert result.unstable_rotation_vector is None


def test_diagonal_confirmation_requires_its_second_probe():
    matrix = np.diag(np.linspace(-5e-6, 2.0, 66))
    assert _one_root(matrix, 1).status == "inconclusive"
    confirmed = _one_root(matrix, 2)
    assert confirmed.status == "stable" and confirmed.min_eigenvalue < 0.0
