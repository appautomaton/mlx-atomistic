"""Tests for the pure NumPy/SciPy FP64 MBAR solver, 2D PMF, and autocorrelation."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import logsumexp

import mlx_atomistic.enhanced_sampling._mbar_helpers as mbar_helpers
from mlx_atomistic.enhanced_sampling import (
    circular_statistical_inefficiency,
    pmf_2d_from_mbar,
    solve_mbar,
)
from mlx_atomistic.enhanced_sampling.mbar import (
    _mbar_objective_grad_hessian,
    _weights_from_free_energies,
    _woodbury_mbar_covariance,
)


def _solve_wham_periodic(
    samples_1d: np.ndarray,
    u_kn: np.ndarray,
    n_k: np.ndarray,
    n_bins: int,
    *,
    tol: float = 1e-12,
    max_iter: int = 2000,
) -> tuple[np.ndarray, np.ndarray]:
    """Test-only periodic 1D WHAM solver for cross-checking MBAR in the fine-bin limit."""

    k_states = u_kn.shape[0]
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    wrapped = (samples_1d + np.pi) % (2.0 * np.pi) - np.pi
    bin_idx = np.floor((wrapped + np.pi) / (2.0 * np.pi / n_bins)).astype(int) % n_bins
    hist_total = np.bincount(bin_idx, minlength=n_bins).astype(np.float64)

    # Evaluate bias on bin centers by matching the exact cosine form stored in u_kn
    # via per-bin sample averages (valid in the fine-bin limit).
    u_km = np.zeros((k_states, n_bins), dtype=np.float64)
    for b in range(n_bins):
        mask = bin_idx == b
        if np.any(mask):
            u_km[:, b] = np.mean(u_kn[:, mask], axis=1)

    log_n = np.log(n_k.astype(np.float64))
    f = np.zeros(k_states, dtype=np.float64)
    occupied = hist_total > 0
    for _ in range(max_iter):
        log_denom = logsumexp(log_n[:, None] + f[:, None] - u_km, axis=0)
        log_p = np.full(n_bins, -np.inf)
        log_p[occupied] = np.log(hist_total[occupied]) - log_denom[occupied]
        f_new = -logsumexp(log_p[None, occupied] - u_km[:, occupied], axis=1)
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f)) < tol:
            f = f_new
            break
        f = f_new
    log_denom = logsumexp(log_n[:, None] + f[:, None] - u_km, axis=0)
    pmf = np.full(n_bins, np.nan)
    pmf[occupied] = -(np.log(hist_total[occupied]) - log_denom[occupied])
    pmf[occupied] -= np.nanmin(pmf)
    return centers, pmf


def test_mbar_exact_discrete_1d_double_well_and_2d_torus_quadrature():
    # 1D periodic double-well quadrature recovery using deterministic stratified quantiles.
    centers_1d = np.linspace(-np.pi, np.pi, 6, endpoint=False)
    k_bias = 1.5
    n_k_quad = np.array([10000] * len(centers_1d), dtype=np.int64)
    samples_1d = []
    fine_grid = np.linspace(-np.pi, np.pi, 4096, endpoint=False)
    u0_fine = 2.0 * np.cos(2.0 * fine_grid) + 0.5 * np.sin(fine_grid)
    for idx, c in enumerate(centers_1d):
        uk = u0_fine + k_bias * (1.0 - np.cos(fine_grid - c))
        pk = np.exp(-uk - logsumexp(-uk))
        cdf = np.cumsum(pk)
        quantiles = (np.arange(n_k_quad[idx]) + 0.5) / n_k_quad[idx]
        chosen = np.searchsorted(cdf, quantiles)
        chosen = np.clip(chosen, 0, len(fine_grid) - 1)
        samples_1d.append(fine_grid[chosen])
    xs = np.concatenate(samples_1d)
    u_kn_q = k_bias * (1.0 - np.cos(xs[None, :] - centers_1d[:, None]))
    res_1d = solve_mbar(u_kn_q, n_k_quad, tol=1e-13)
    assert res_1d.converged
    assert res_1d.max_gradient < 1e-12
    # Exact quadrature value of Z_k = int exp(-u0(theta) - bias_k(theta)) dtheta.
    z_exact_1d = np.array(
        [
            float(logsumexp(-(u0_fine + k_bias * (1.0 - np.cos(fine_grid - c)))))
            for c in centers_1d
        ]
    )
    f_quad_1d = -(z_exact_1d - z_exact_1d[0])
    np.testing.assert_allclose(res_1d.free_energies, f_quad_1d, atol=1e-4)

    # Exact algebraic fixed-point check (< 1e-12 residual).
    u_exact_test = np.array(
        [
            [0.0, 1.0, 2.0, 3.0],
            [0.5, 0.2, 1.5, 2.5],
            [1.0, 0.8, 0.1, 1.2],
        ],
        dtype=np.float64,
    )
    res_exact = solve_mbar(u_exact_test, np.array([2, 1, 1], dtype=np.int64), tol=1e-13)
    assert res_exact.converged
    _, w_nk = _weights_from_free_energies(
        res_exact.free_energies, u_exact_test, np.array([2, 1, 1], dtype=np.int64)
    )
    np.testing.assert_allclose(np.sum(w_nk, axis=0), np.ones(3), atol=1e-12)
    np.testing.assert_allclose(np.exp(logsumexp(res_exact.log_weights)), 1.0, atol=1e-14)

    # 2D periodic cosine torus analytical free-energy check:
    # For u0(phi, psi) = 0 and u_k = k*(1 - cos(phi - c_phi)) + k*(1 - cos(psi - c_psi)),
    # all shifted windows share the exact same partition function so f_k == 0.
    grid_1d = np.linspace(-np.pi, np.pi, 32, endpoint=False)
    phi_g, psi_g = np.meshgrid(grid_1d, grid_1d, indexing="ij")
    pts_2d = np.column_stack([phi_g.ravel(), psi_g.ravel()])
    centers_2d = np.array(
        [
            [-np.pi / 2, -np.pi / 2],
            [-np.pi / 2, np.pi / 2],
            [np.pi / 2, -np.pi / 2],
            [np.pi / 2, np.pi / 2],
        ]
    )
    u_kn_2d = np.zeros((4, 4 * pts_2d.shape[0]), dtype=np.float64)
    all_pts = []
    for _k_idx, (c_phi, c_psi) in enumerate(centers_2d):
        # Rotate the same grid by (c_phi, c_psi) so every window has identical symmetry.
        shifted = (pts_2d + np.array([c_phi, c_psi]) + np.pi) % (2.0 * np.pi) - np.pi
        all_pts.append(shifted)
    all_pts_arr = np.vstack(all_pts)
    for k_idx, (c_phi, c_psi) in enumerate(centers_2d):
        u_kn_2d[k_idx] = (
            1.0
            - np.cos(all_pts_arr[:, 0] - c_phi)
            + 1.0
            - np.cos(all_pts_arr[:, 1] - c_psi)
        )
    n_k_2d = np.full(4, pts_2d.shape[0], dtype=np.int64)
    res_2d = solve_mbar(u_kn_2d, n_k_2d, tol=1e-13)
    assert res_2d.converged
    np.testing.assert_allclose(res_2d.free_energies, np.zeros(4), atol=1e-11)


def test_mbar_objective_gradient_and_hessian_match_finite_difference():
    rng = np.random.default_rng(11)
    n_k = np.array([20, 15, 25, 10], dtype=np.int64)
    u_kn = rng.normal(scale=0.8, size=(4, int(n_k.sum())))
    f_free = rng.normal(scale=0.5, size=(3,))

    obj, grad, hess = _mbar_objective_grad_hessian(f_free, u_kn, n_k)
    assert np.isfinite(obj)
    eps = 1e-6
    fd_grad = np.zeros_like(grad)
    fd_hess = np.zeros_like(hess)
    for i in range(3):
        shift = np.zeros(3)
        shift[i] = eps
        op, gp, _ = _mbar_objective_grad_hessian(f_free + shift, u_kn, n_k)
        om, gm, _ = _mbar_objective_grad_hessian(f_free - shift, u_kn, n_k)
        fd_grad[i] = (op - om) / (2.0 * eps)
        fd_hess[:, i] = (gp - gm) / (2.0 * eps)
    np.testing.assert_allclose(grad, fd_grad, atol=1e-8)
    np.testing.assert_allclose(hess, fd_hess, atol=1e-8)


def _count_mbar_evaluations(monkeypatch) -> dict[str, int]:
    """Count objective evaluations, Hessian builds and Newton solves."""

    calls = {"gradient": 0, "hessian": 0, "newton": 0}

    def counted(name, original):
        def call(*args, **kwargs):
            calls[name] += 1
            return original(*args, **kwargs)

        return call

    for name, attribute in (
        ("gradient", "_mbar_objective_and_gradient"),
        ("hessian", "_mbar_objective_grad_hessian"),
        ("newton", "_newton_solve"),
    ):
        original = getattr(mbar_helpers, attribute)
        monkeypatch.setattr(mbar_helpers, attribute, counted(name, original))
    return calls


def _shifted_wells(rng, n_states: int, spread: float) -> tuple[np.ndarray, np.ndarray]:
    counts = rng.integers(20, 60, size=n_states)
    centers = spread * np.arange(n_states)
    x = np.concatenate([rng.normal(c, 1.0, size=n) for c, n in zip(centers, counts, strict=True)])
    return 0.5 * (x[None, :] - centers[:, None]) ** 2, counts


@pytest.mark.parametrize("with_reference", [False, True])
def test_mbar_gradient_only_evaluation_has_the_same_bits(with_reference):
    rng = np.random.default_rng(12)
    u_kn, n_k = _shifted_wells(rng, 6, 0.8)
    u_kn = u_kn + 1e6 * rng.normal(size=u_kn.shape[1])
    options = {"col_ref": np.min(u_kn, axis=0)} if with_reference else {}
    f_free = rng.normal(size=5)
    work = np.empty_like(u_kn)
    obj, grad, hess = _mbar_objective_grad_hessian(f_free, u_kn, n_k, work=work, **options)
    for buffer in (None, np.empty_like(u_kn)):
        only = mbar_helpers._mbar_objective_and_gradient(f_free, u_kn, n_k, work=buffer, **options)
        assert only[0] == obj
        np.testing.assert_array_equal(only[1], grad)
    # The work array keeps the normalized weights that the Hessian is built from.
    full = (np.diag(work.sum(axis=1)) - work @ work.T) * (1.0 / u_kn.shape[1])
    np.testing.assert_array_equal(hess, full[1:, 1:])


@pytest.mark.parametrize(
    "stages",
    [
        {"max_sc_iter": 40, "max_lbfgs_iter": 0},
        {"max_sc_iter": 0, "max_lbfgs_iter": 200},
        {"max_sc_iter": 5, "max_lbfgs_iter": 200},
        {"max_sc_iter": 0, "max_lbfgs_iter": 0},
    ],
    ids=["warmup", "lbfgs", "both", "none"],
)
def test_mbar_builds_no_hessian_when_newton_is_off(monkeypatch, stages):
    u_kn, n_k = _shifted_wells(np.random.default_rng(3), 7, 1.1)
    calls = _count_mbar_evaluations(monkeypatch)
    result = solve_mbar(u_kn, n_k, tol=1e-9, max_newton_iter=0, **stages)
    assert calls["hessian"] == calls["newton"] == 0 and calls["gradient"] >= 1
    # Covariance and overlap reporting do not depend on the solver Hessian.
    assert result.covariance.shape == result.overlap_matrix.shape == (7, 7)
    assert result.overlap_connected


def test_mbar_builds_one_hessian_per_newton_step(monkeypatch):
    u_kn, n_k = _shifted_wells(np.random.default_rng(3), 7, 1.1)
    calls = _count_mbar_evaluations(monkeypatch)
    # Far from the solution the line search also evaluates trial points.
    newton = solve_mbar(u_kn, n_k, tol=1e-12, max_sc_iter=0, max_lbfgs_iter=0)
    assert newton.converged and calls["hessian"] == calls["newton"] == newton.n_iterations > 1
    # The first gradient, one inside each Hessian and at least one trial for each step.
    assert calls["gradient"] >= 1 + 2 * newton.n_iterations

    for key in calls:
        calls[key] = 0
    default = solve_mbar(u_kn, n_k)
    assert default.converged and calls["hessian"] == calls["newton"] <= 3
    np.testing.assert_allclose(default.free_energies, newton.free_energies, rtol=0, atol=1e-10)
    np.testing.assert_allclose(default.covariance, newton.covariance, rtol=0, atol=1e-10)


def test_mbar_gauge_shift_invariance_and_window_permutation_equivariance():
    rng = np.random.default_rng(17)
    n_k = np.array([30, 40, 25, 35], dtype=np.int64)
    u_kn = rng.normal(scale=0.7, size=(4, int(n_k.sum())))
    res_base = solve_mbar(u_kn, n_k, tol=1e-13)

    shifts = np.array([1.2, -3.4, 2.7, 0.5], dtype=np.float64)
    res_shift = solve_mbar(u_kn + shifts[:, None], n_k, tol=1e-13)
    np.testing.assert_allclose(
        res_shift.free_energies,
        res_base.free_energies + (shifts - shifts[0]),
        atol=1e-11,
    )
    np.testing.assert_allclose(res_shift.log_weights, res_base.log_weights, atol=1e-11)
    np.testing.assert_allclose(res_shift.covariance, res_base.covariance, atol=1e-11)
    np.testing.assert_allclose(res_shift.overlap_matrix, res_base.overlap_matrix, atol=1e-11)

    perm = np.array([2, 0, 3, 1])
    res_perm = solve_mbar(u_kn[perm], n_k[perm], tol=1e-13)
    expected_f = res_base.free_energies[perm] - res_base.free_energies[perm[0]]
    np.testing.assert_allclose(res_perm.free_energies, expected_f, atol=1e-11)
    np.testing.assert_allclose(res_perm.log_weights, res_base.log_weights, atol=1e-11)
    np.testing.assert_allclose(
        res_perm.overlap_eigenvalues, res_base.overlap_eigenvalues, atol=1e-11
    )


def test_woodbury_covariance_matches_dense_svd_on_small_sample():
    rng = np.random.default_rng(123)
    n_k = np.array([30, 40, 35, 45, 50], dtype=np.int64)
    n_total = int(n_k.sum())
    centers = np.linspace(-2.0, 2.0, 5)
    xs = np.concatenate(
        [rng.normal(loc=c, scale=0.8, size=n) for c, n in zip(centers, n_k, strict=True)]
    )
    ys = rng.uniform(-np.pi, np.pi, size=n_total)
    u_kn = 0.5 * 2.0 * (xs[None, :] - centers[:, None]) ** 2
    res = solve_mbar(u_kn, n_k, tol=1e-13)
    _, w_s = _weights_from_free_energies(res.free_energies, u_kn, n_k)

    theta_woodbury = _woodbury_mbar_covariance(w_s, w_s, n_k)
    a_dense = np.eye(n_total) - w_s @ np.diag(n_k.astype(np.float64)) @ w_s.T
    theta_dense = w_s.T @ np.linalg.pinv(a_dense, rcond=1e-12) @ w_s
    np.testing.assert_allclose(theta_woodbury, theta_dense, atol=1e-11)

    j_proj = np.eye(5)
    j_proj[:, 0] -= 1.0
    np.testing.assert_allclose(res.covariance, j_proj @ theta_dense @ j_proj.T, atol=1e-11)

    # Also check 2D PMF Woodbury SE against dense pinv for occupied bins.
    cv_2d = np.column_stack([(xs + np.pi) % (2.0 * np.pi) - np.pi, ys])
    pmf = pmf_2d_from_mbar(cv_2d, res, u_kn, n_k, bins=(4, 2), kbt=2.5)
    phi_idx = np.floor((cv_2d[:, 0] + np.pi) / (2.0 * np.pi / 4)).astype(int) % 4
    psi_idx = np.floor((cv_2d[:, 1] + np.pi) / (2.0 * np.pi / 2)).astype(int) % 2
    r0, r1 = pmf.ref_bin
    ref_mask = (phi_idx == r0) & (psi_idx == r1)
    w_ref = np.where(ref_mask, np.exp(res.log_weights), 0.0)
    w_ref /= w_ref.sum()
    a_pinv = np.linalg.pinv(a_dense, rcond=1e-12)
    for i in range(4):
        for j in range(2):
            if pmf.counts[i, j] == 0:
                assert np.isnan(pmf.free_energy[i, j])
                assert np.isnan(pmf.uncertainty[i, j])
                assert pmf.neff[i, j] == 0.0
                continue
            mask = (phi_idx == i) & (psi_idx == j)
            w_m = np.where(mask, np.exp(res.log_weights), 0.0)
            w_m /= w_m.sum()
            diff = w_m - w_ref
            expected_se = 2.5 * np.sqrt(max(float(diff @ a_pinv @ diff), 0.0))
            assert pmf.uncertainty[i, j] == pytest.approx(expected_se, abs=1e-11)


def test_mbar_monte_carlo_calibration_and_statistical_inefficiencies():
    rng = np.random.default_rng(7)
    centers = np.array([-1.0, 0.0, 1.0])
    ks = np.array([2.0, 2.0, 2.0])
    n_k = np.array([150, 150, 150], dtype=np.int64)
    # Exact analytical free energy difference for shifted identical Gaussians is 0.
    n_rep = 200
    f_est = np.empty((n_rep, 3))
    se_est = np.empty((n_rep, 3))
    for r in range(n_rep):
        xs = np.concatenate(
            [
                rng.normal(loc=c, scale=1.0 / np.sqrt(k), size=n)
                for c, k, n in zip(centers, ks, n_k, strict=True)
            ]
        )
        u_kn = 0.5 * ks[:, None] * (xs[None, :] - centers[:, None]) ** 2
        res = solve_mbar(u_kn, n_k, tol=1e-12)
        f_est[r] = res.free_energies
        se_est[r] = np.sqrt(np.maximum(np.diag(res.covariance), 0.0))
    emp_std = np.std(f_est[:, 1:], axis=0)
    mean_se = np.mean(se_est[:, 1:], axis=0)
    np.testing.assert_allclose(mean_se, emp_std, rtol=0.2)
    coverage = np.mean(np.abs(f_est[:, 1:]) <= 1.96 * se_est[:, 1:], axis=0)
    assert np.all((coverage >= 0.88) & (coverage <= 0.99))

    # Statistical inefficiency scaling on PMF 2D uncertainties.
    xs = np.concatenate(
        [
            rng.normal(loc=c, scale=1.0 / np.sqrt(k), size=n)
            for c, k, n in zip(centers, ks, n_k, strict=True)
        ]
    )
    cv_2d = np.column_stack([xs, rng.uniform(-1.0, 1.0, size=xs.shape[0])])
    u_kn = 0.5 * ks[:, None] * (xs[None, :] - centers[:, None]) ** 2
    res = solve_mbar(u_kn, n_k, tol=1e-12)
    pmf_none = pmf_2d_from_mbar(cv_2d, res, u_kn, n_k, bins=4, kbt=1.0)
    pmf_ones = pmf_2d_from_mbar(
        cv_2d, res, u_kn, n_k, bins=4, kbt=1.0, statistical_inefficiencies=np.ones(3)
    )
    pmf_four = pmf_2d_from_mbar(
        cv_2d, res, u_kn, n_k, bins=4, kbt=1.0, statistical_inefficiencies=4.0
    )
    pmf_het = pmf_2d_from_mbar(
        cv_2d,
        res,
        u_kn,
        n_k,
        bins=4,
        kbt=1.0,
        statistical_inefficiencies=np.array([1.0, 4.0, 9.0]),
    )
    occ = pmf_none.counts > 0
    np.testing.assert_allclose(pmf_ones.uncertainty[occ], pmf_none.uncertainty[occ], atol=1e-12)
    np.testing.assert_allclose(
        pmf_four.uncertainty[occ], 2.0 * pmf_none.uncertainty[occ], atol=1e-12
    )
    assert np.all(pmf_het.uncertainty[occ] >= pmf_none.uncertainty[occ] - 1e-12)
    assert np.any(pmf_het.uncertainty[occ] > pmf_none.uncertainty[occ])


def test_disconnected_windows_and_boundary_straddling_pmf():
    rng = np.random.default_rng(29)
    n_k = np.array([100, 100], dtype=np.int64)
    xs = np.concatenate([rng.normal(-10.0, 0.2, size=100), rng.normal(10.0, 0.2, size=100)])
    u_kn = 0.5 * 25.0 * (xs[None, :] - np.array([[-10.0], [10.0]])) ** 2
    res = solve_mbar(u_kn, n_k, tol=1e-12)
    assert res.overlap_eigenvalues[0] == pytest.approx(1.0, abs=1e-6)
    assert res.overlap_eigenvalues[1] > 1.0 - 1e-6

    # Straddling +-pi matches shifted coordinates identically.
    theta_straddle = rng.normal(np.pi, 0.35, size=200)
    theta_wrapped = (theta_straddle + np.pi) % (2.0 * np.pi) - np.pi
    psi = rng.uniform(-np.pi, np.pi, size=200)
    u_straddle = np.vstack(
        [
            2.0 * (1.0 - np.cos(theta_wrapped - np.pi)),
            2.0 * (1.0 - np.cos(theta_wrapped - (np.pi - 0.3))),
        ]
    )
    res_s = solve_mbar(u_straddle, n_k, tol=1e-12)
    pmf_a = pmf_2d_from_mbar(
        np.column_stack([theta_wrapped, psi]),
        res_s,
        u_straddle,
        n_k,
        bins=8,
        kbt=1.0,
    )
    pmf_b = pmf_2d_from_mbar(
        np.column_stack([theta_wrapped - np.pi, psi]),
        res_s,
        u_straddle,
        n_k,
        bins=8,
        ranges=((-2.0 * np.pi, 0.0), (-np.pi, np.pi)),
        kbt=1.0,
    )
    np.testing.assert_allclose(pmf_a.free_energy, pmf_b.free_energy, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(pmf_a.uncertainty, pmf_b.uncertainty, atol=1e-12, equal_nan=True)


def test_circular_statistical_inefficiency_recovers_ar1_and_handles_wraps():
    rng = np.random.default_rng(42)
    n = 8000
    phi = 0.7
    expected_g = (1.0 + phi) / (1.0 - phi)
    x = np.zeros(n)
    noise = rng.normal(scale=0.35, size=n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + noise[t]
    # Center directly on +pi so trajectories wrap repeatedly across +-pi.
    wrapped = (x + np.pi + np.pi) % (2.0 * np.pi) - np.pi
    g_est = circular_statistical_inefficiency(wrapped)
    assert g_est == pytest.approx(expected_g, rel=0.3)

    iid = rng.uniform(-np.pi, np.pi, size=4000)
    assert circular_statistical_inefficiency(iid) < 1.5
    assert circular_statistical_inefficiency(np.full(50, 0.5)) == 1.0

    g_with_bias = circular_statistical_inefficiency(iid, bias_energies=x[: iid.shape[0]])
    assert g_with_bias == pytest.approx(expected_g, rel=0.35)


def test_mbar_agrees_with_wham_in_fine_bin_limit():
    rng = np.random.default_rng(99)
    centers = np.linspace(-np.pi, np.pi, 6, endpoint=False)
    k_bias = 6.0
    n_per = 800
    n_k = np.full(len(centers), n_per, dtype=np.int64)
    samples = []
    for c in centers:
        raw = rng.normal(loc=c, scale=1.0 / np.sqrt(k_bias), size=n_per)
        samples.append((raw + np.pi) % (2.0 * np.pi) - np.pi)
    xs = np.concatenate(samples)
    u_kn = k_bias * (1.0 - np.cos(xs[None, :] - centers[:, None]))

    res = solve_mbar(u_kn, n_k, tol=1e-12)
    n_bins = 24
    pmf2d = pmf_2d_from_mbar(
        np.column_stack([xs, np.zeros_like(xs)]),
        res,
        u_kn,
        n_k,
        bins=(n_bins, 1),
        kbt=1.0,
    )
    _, wham_pmf = _solve_wham_periodic(xs, u_kn, n_k, n_bins)
    mbar_pmf = pmf2d.free_energy[:, 0]
    occ = np.isfinite(mbar_pmf) & np.isfinite(wham_pmf)
    np.testing.assert_allclose(mbar_pmf[occ], wham_pmf[occ], atol=0.05)


def test_periodic_bin_axis_handles_nextafter_pi_boundary():
    from mlx_atomistic.enhanced_sampling.mbar import _bin_axis

    n_bins = 12
    values = np.array([-np.pi, np.nextafter(np.pi, 0.0), np.pi], dtype=np.float64)
    _, idx = _bin_axis(values, -np.pi, np.pi, n_bins)
    assert int(idx[0]) == 0
    assert int(idx[1]) == n_bins - 1
    assert int(idx[2]) == 0


def test_singleton_windows_heterogeneous_g_k_and_extreme_u_kn_and_overlap_rows():
    # Singleton windows n_k = [1, 1, 1] with heterogeneous g_k fall back to max(g_k).
    u_single = np.array(
        [
            [0.0, 0.5, 1.0],
            [0.4, 0.0, 0.6],
            [1.1, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    n_single = np.array([1, 1, 1], dtype=np.int64)
    res_single = solve_mbar(u_single, n_single, tol=1e-12)
    np.testing.assert_allclose(np.sum(res_single.overlap_matrix, axis=1), np.ones(3), atol=1e-12)

    cv_single = np.array([[-2.0, 0.0], [0.0, 0.0], [2.0, 0.0]], dtype=np.float64)
    pmf_base = pmf_2d_from_mbar(cv_single, res_single, u_single, n_single, bins=(3, 1), kbt=1.0)
    pmf_het = pmf_2d_from_mbar(
        cv_single,
        res_single,
        u_single,
        n_single,
        bins=(3, 1),
        kbt=1.0,
        statistical_inefficiencies=np.array([1.0, 4.0, 9.0]),
    )
    non_ref = (pmf_base.counts > 0) & (pmf_base.uncertainty > 0.0)
    assert np.any(non_ref)
    np.testing.assert_allclose(
        pmf_het.uncertainty[non_ref], 3.0 * pmf_base.uncertainty[non_ref], atol=1e-12
    )

    # Mismatched free_energies shape must fail cleanly.
    bad_mbar = type(res_single)(
        free_energies=np.zeros(2, dtype=np.float64),
        covariance=res_single.covariance,
        log_weights=res_single.log_weights,
        overlap_matrix=res_single.overlap_matrix,
        overlap_eigenvalues=res_single.overlap_eigenvalues,
        max_gradient=res_single.max_gradient,
        converged=res_single.converged,
        n_iterations=res_single.n_iterations,
    )
    with pytest.raises(ValueError, match="free_energies"):
        pmf_2d_from_mbar(cv_single, bad_mbar, u_single, n_single, bins=(3, 1), kbt=1.0)

    # Extreme disconnected u_kn ~ 1e3 must keep Woodbury covariance finite and non-negative.
    rng = np.random.default_rng(55)
    centers = np.array([-30.0, 0.0, 30.0])
    n_k = np.array([20, 20, 20], dtype=np.int64)
    xs = np.concatenate([rng.normal(c, 0.1, size=20) for c in centers])
    u_extreme = 0.5 * (xs[None, :] - centers[:, None]) ** 2
    res_ext = solve_mbar(u_extreme, n_k, tol=1e-12)
    diag = np.diag(res_ext.covariance)
    assert np.all(np.isfinite(res_ext.covariance))
    assert np.all(diag >= 0.0)
    assert np.max(diag) < 10.0
    np.testing.assert_allclose(np.sum(res_ext.overlap_matrix, axis=1), np.ones(3), atol=1e-12)
