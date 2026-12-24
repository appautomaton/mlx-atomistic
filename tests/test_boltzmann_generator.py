"""Tests for pure-MLX RealNVP Boltzmann generator, training, and FP64 reweighting."""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import logsumexp

from mlx_atomistic.boltzmann_generator import (
    BoltzmannReweightResult,
    BoltzmannTrainingResult,
    RealNVPFlow,
    reweight_boltzmann_samples,
    train_boltzmann_generator,
)


def _jvp_full_jacobian(flow: RealNVPFlow, x0: mx.array) -> np.ndarray:
    """Compute the full ``(dim, dim)`` Jacobian of ``forward_and_log_det`` via ``mx.jvp``."""
    dim = flow.dim
    eye = mx.eye(dim, dtype=mx.float32)

    def _fwd_only(u: mx.array) -> mx.array:
        return flow.forward_and_log_det(u)[0]

    cols = [mx.jvp(_fwd_only, [x0], [eye[i]])[1][0] for i in range(dim)]
    jac = mx.stack(cols, axis=1)
    mx.eval(jac)
    return np.asarray(jac, dtype=np.float64)


def _central_fd_full_jacobian(
    flow: RealNVPFlow,
    x0_np: np.ndarray,
    *,
    step: float = 2.0**-6,
) -> np.ndarray:
    """Compute a 4th-order central-FD ``(dim, dim)`` Jacobian with torus wrapping."""
    dim = flow.dim
    pmask = flow.periodic_mask
    jac = np.zeros((dim, dim), dtype=np.float64)

    def _eval_at(coord_idx: int, delta: float) -> np.ndarray:
        shifted = x0_np.copy()
        shifted[coord_idx] = np.float32(float(x0_np[coord_idx]) + delta)
        z_out, _ = flow.forward_and_log_det(mx.array(shifted, dtype=mx.float32))
        mx.eval(z_out)
        return np.asarray(z_out, dtype=np.float64)

    for col_idx in range(dim):
        d1 = _eval_at(col_idx, step) - _eval_at(col_idx, -step)
        d2 = _eval_at(col_idx, 2.0 * step) - _eval_at(col_idx, -2.0 * step)
        for row_idx, is_periodic in enumerate(pmask):
            if is_periodic:
                d1[row_idx] = math.atan2(math.sin(d1[row_idx]), math.cos(d1[row_idx]))
                d2[row_idx] = math.atan2(math.sin(d2[row_idx]), math.cos(d2[row_idx]))
        jac[:, col_idx] = (8.0 * d1 - d2) / (12.0 * step)
    return jac


def test_realnvp_validation() -> None:
    for bad_dim in (0, 1, -2, True, 2.5):
        with pytest.raises(ValueError, match="dim"):
            RealNVPFlow(dim=bad_dim)  # type: ignore[arg-type]

    for bad_layers in (0, -1, False, 1.5):
        with pytest.raises(ValueError, match="n_layers"):
            RealNVPFlow(dim=2, n_layers=bad_layers)  # type: ignore[arg-type]

    for bad_hidden in (0, -4, True, 8.5):
        with pytest.raises(ValueError, match="hidden_dim"):
            RealNVPFlow(dim=2, hidden_dim=bad_hidden)  # type: ignore[arg-type]

    for bad_clip in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="scale_clip"):
            RealNVPFlow(dim=2, scale_clip=bad_clip)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="seed"):
        RealNVPFlow(dim=2, seed=True)  # type: ignore[arg-type]

    for bad_mask in (
        (True,),
        (True, False, True),
        (1, 0),
        ("T", "F"),
        "TF",
        np.array([1, 0], dtype=np.int32),
    ):
        with pytest.raises(ValueError, match="periodic_mask"):
            RealNVPFlow(dim=2, periodic_mask=bad_mask)  # type: ignore[arg-type]

    flow = RealNVPFlow(dim=2, n_layers=2, hidden_dim=8)
    with pytest.raises(ValueError, match="last dimension"):
        flow.forward_and_log_det(mx.zeros((3, 3), dtype=mx.float32))
    with pytest.raises(ValueError, match="shape"):
        flow.forward_and_log_det(mx.zeros((2, 2, 2), dtype=mx.float32))
    with pytest.raises(ValueError, match="n_samples"):
        flow.sample_with_log_prob(0)
    with pytest.raises(ValueError, match="n_samples"):
        flow.sample_with_log_prob(True)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("dim", "periodic_mask"),
    [
        (2, None),
        (12, None),
        (2, (True, True)),
        (4, (True, False, True, False)),
    ],
)
def test_realnvp_bijectivity_and_exact_log_det_parity(
    dim: int,
    periodic_mask: tuple[bool, ...] | None,
) -> None:
    flow = RealNVPFlow(
        dim=dim,
        n_layers=4,
        hidden_dim=32,
        periodic_mask=periodic_mask,
        scale_clip=2.0,
        seed=7,
    )
    rng = np.random.default_rng(11)
    x_np = rng.uniform(-1.2, 1.2, size=(6, dim)).astype(np.float32)
    x_mx = mx.array(x_np, dtype=mx.float32)

    z_mx, log_det_mx = flow.forward_and_log_det(x_mx)
    x_rec_mx, log_det_inv_mx = flow.inverse_and_log_det(z_mx)
    mx.eval(z_mx, log_det_mx, x_rec_mx, log_det_inv_mx)

    diff = np.asarray(x_rec_mx, dtype=np.float64) - x_np.astype(np.float64)
    for coord_idx, is_periodic in enumerate(flow.periodic_mask):
        if is_periodic:
            diff[:, coord_idx] = np.arctan2(
                np.sin(diff[:, coord_idx]), np.cos(diff[:, coord_idx])
            )
    assert float(np.max(np.abs(diff))) <= 1e-5

    ld_np = np.asarray(log_det_mx, dtype=np.float64)
    ld_inv_np = np.asarray(log_det_inv_mx, dtype=np.float64)
    assert float(np.max(np.abs(ld_np + ld_inv_np))) <= 1e-5
    if not all(flow.periodic_mask):
        assert float(np.max(np.abs(ld_np))) > 1e-3
    else:
        assert float(np.max(np.abs(ld_np))) == 0.0

    # Check exact forward-mode AD Jacobian (mx.jvp) and 4th-order central-FD Jacobian.
    x0_mx = x_mx[0]
    x0_np = x_np[0]
    jac_jvp = _jvp_full_jacobian(flow, x0_mx)
    _, jvp_logabsdet = np.linalg.slogdet(jac_jvp)
    assert abs(float(ld_np[0]) - float(jvp_logabsdet)) <= 1e-5

    jac_fd = _central_fd_full_jacobian(flow, x0_np)
    _, fd_logabsdet = np.linalg.slogdet(jac_fd)
    assert abs(float(ld_np[0]) - float(fd_logabsdet)) <= 1e-5

    # Verify 2*pi wrap invariance for every periodic dimension.
    if any(flow.periodic_mask):
        base_lp = np.asarray(flow.log_prob(x_mx), dtype=np.float64)
        for coord_idx, is_periodic in enumerate(flow.periodic_mask):
            if not is_periodic:
                continue
            shifted_np = x_np.copy()
            shifted_np[:, coord_idx] += np.float32(2.0 * math.pi)
            shifted_lp = np.asarray(
                flow.log_prob(mx.array(shifted_np, dtype=mx.float32)),
                dtype=np.float64,
            )
            assert float(np.max(np.abs(shifted_lp - base_lp))) <= 1e-5


@pytest.mark.parametrize(
    ("dim", "periodic_mask"),
    [
        (2, None),
        (2, (True, True)),
        (4, (True, False, True, False)),
    ],
)
def test_sample_with_log_prob_determinism_and_consistency(
    dim: int,
    periodic_mask: tuple[bool, ...] | None,
) -> None:
    flow = RealNVPFlow(
        dim=dim,
        n_layers=4,
        hidden_dim=24,
        periodic_mask=periodic_mask,
        seed=15,
    )
    x_a, log_q_a = flow.sample_with_log_prob(32, seed=42)
    x_b, log_q_b = flow.sample_with_log_prob(32, seed=42)
    x_c, _ = flow.sample_with_log_prob(32, seed=43)
    lp_eval = flow.log_prob(x_a)
    mx.eval(x_a, log_q_a, x_b, log_q_b, x_c, lp_eval)

    assert np.array_equal(np.asarray(x_a), np.asarray(x_b))
    assert np.array_equal(np.asarray(log_q_a), np.asarray(log_q_b))
    assert float(np.max(np.abs(np.asarray(x_a) - np.asarray(x_c)))) > 1e-2
    assert float(np.max(np.abs(np.asarray(log_q_a) - np.asarray(lp_eval)))) <= 1e-5


def test_training_modes_forward_kl_reverse_kl_and_mixed() -> None:
    rng = np.random.default_rng(101)
    target_mean = np.array([1.2, -0.8], dtype=np.float32)
    target_std = np.array([0.4, 0.5], dtype=np.float32)
    data = (rng.standard_normal((512, 2)) * target_std + target_mean).astype(np.float32)

    mean_mx = mx.array(target_mean, dtype=mx.float32)
    inv_var_mx = mx.array(1.0 / (target_std * target_std), dtype=mx.float32)

    def quadratic_energy(x: mx.array) -> mx.array:
        diff = x - mean_mx
        return 0.5 * mx.sum(diff * diff * inv_var_mx, axis=-1)

    # 1. Forward-KL (MLE) only.
    flow_mle = RealNVPFlow(dim=2, n_layers=4, hidden_dim=24, seed=1)
    res_mle = train_boltzmann_generator(
        flow_mle,
        data_samples=data,
        mle_weight=1.0,
        kl_weight=0.0,
        lr=5e-3,
        epochs=25,
        batch_size=128,
        seed=3,
    )
    assert isinstance(res_mle, BoltzmannTrainingResult)
    assert res_mle.epochs == 25
    assert res_mle.loss_history.shape == (25,)
    assert not res_mle.loss_history.flags.writeable
    assert np.all(np.isfinite(res_mle.loss_history))
    assert np.all(res_mle.kl_loss_history == 0.0)
    assert res_mle.final_loss < float(res_mle.loss_history[0])

    # 2. Reverse-KL only.
    flow_kl = RealNVPFlow(dim=2, n_layers=4, hidden_dim=24, seed=2)
    res_kl = train_boltzmann_generator(
        flow_kl,
        energy_fn=quadratic_energy,
        kbt=1.0,
        mle_weight=0.0,
        kl_weight=1.0,
        lr=5e-3,
        epochs=40,
        batch_size=128,
        n_kl_samples=128,
        seed=4,
    )
    assert np.all(np.isfinite(res_kl.loss_history))
    assert np.all(res_kl.mle_loss_history == 0.0)
    assert res_kl.final_loss < float(res_kl.loss_history[0])

    # 3. Mixed forward-KL + reverse-KL training.
    flow_mix = RealNVPFlow(dim=2, n_layers=4, hidden_dim=24, seed=3)
    res_mix = train_boltzmann_generator(
        flow_mix,
        data_samples=data,
        energy_fn=quadratic_energy,
        kbt=1.0,
        mle_weight=1.0,
        kl_weight=0.5,
        lr=5e-3,
        epochs=25,
        batch_size=128,
        seed=5,
    )
    assert np.all(np.isfinite(res_mix.loss_history))
    assert np.all(np.isfinite(res_mix.mle_loss_history))
    assert np.all(np.isfinite(res_mix.kl_loss_history))
    assert res_mix.final_loss < float(res_mix.loss_history[0])


def test_training_and_reweighting_input_validation() -> None:
    flow = RealNVPFlow(dim=2, n_layers=2, hidden_dim=8)
    data = np.zeros((16, 2), dtype=np.float32)

    with pytest.raises(ValueError, match="RealNVPFlow"):
        train_boltzmann_generator("not-a-flow", data_samples=data)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="At least one"):
        train_boltzmann_generator(flow, mle_weight=0.0, kl_weight=0.0)
    with pytest.raises(ValueError, match="data_samples is required"):
        train_boltzmann_generator(flow, mle_weight=1.0, kl_weight=0.0)
    with pytest.raises(ValueError, match="energy_fn must be callable"):
        train_boltzmann_generator(flow, mle_weight=0.0, kl_weight=1.0)
    with pytest.raises(ValueError, match="finite"):
        bad_data = data.copy()
        bad_data[0, 0] = np.nan
        train_boltzmann_generator(flow, data_samples=bad_data)
    with pytest.raises(ValueError, match="shape"):
        train_boltzmann_generator(flow, data_samples=np.zeros((16, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="kbt"):
        train_boltzmann_generator(flow, data_samples=data, kbt=0.0)
    with pytest.raises(ValueError, match="epochs"):
        train_boltzmann_generator(flow, data_samples=data, epochs=0)

    good_x = np.linspace(-1.0, 1.0, 20)
    good_lq = np.zeros(20)
    good_u = np.zeros(20)
    with pytest.raises(ValueError, match="1D or 2D"):
        reweight_boltzmann_samples(np.zeros((20, 3)), good_lq, good_u)
    with pytest.raises(ValueError, match="real numeric"):
        reweight_boltzmann_samples(np.ones(20, dtype=bool), good_lq, good_u)
    with pytest.raises(ValueError, match="finite"):
        bad_u = good_u.copy()
        bad_u[3] = np.inf
        reweight_boltzmann_samples(good_x, good_lq, bad_u)
    with pytest.raises(ValueError, match="shape"):
        reweight_boltzmann_samples(good_x, np.zeros(10), good_u)
    with pytest.raises(ValueError, match="kbt"):
        reweight_boltzmann_samples(good_x, good_lq, good_u, kbt=-1.0)
    with pytest.raises(ValueError, match="n_bootstrap"):
        reweight_boltzmann_samples(good_x, good_lq, good_u, n_bootstrap=1)
    with pytest.raises(ValueError, match="low < high"):
        reweight_boltzmann_samples(good_x, good_lq, good_u, ranges=(1.0, -1.0))
    with pytest.raises(ValueError, match="No samples fell inside"):
        reweight_boltzmann_samples(good_x, good_lq, good_u, ranges=(10.0, 20.0))
    with pytest.raises(ValueError, match="booleans"):
        reweight_boltzmann_samples([True, 0.5], [0.0, 0.0], [0.0, 0.0])
    bad_bins: Any = (10, 10)
    with pytest.raises(ValueError, match="bins"):
        reweight_boltzmann_samples(good_x, good_lq, good_u, bins=bad_bins)


def test_2d_asymmetric_double_well_boltzmann_reweighting_matches_quadrature() -> None:
    alpha = 0.45
    kbt = 1.0

    def u_x_np(x: np.ndarray | float) -> np.ndarray | float:
        return 2.0 * (x * x - 1.0) ** 2 - alpha * x

    def u_2d_np(xy: np.ndarray) -> np.ndarray:
        x = xy[:, 0]
        y = xy[:, 1]
        return np.asarray(u_x_np(x), dtype=np.float64) + 0.5 * (y - 0.3 * x) ** 2

    z_left, _ = quad(lambda x: math.exp(-float(u_x_np(x)) / kbt), -6.0, 0.0)
    z_right, _ = quad(lambda x: math.exp(-float(u_x_np(x)) / kbt), 0.0, 6.0)
    true_delta_f = -kbt * math.log(z_left / z_right)

    # Build intentionally biased 75:25 training data so unweighted Delta F is off by > 1.5 kBT.
    x_grid = np.linspace(-3.0, 3.0, 20001)
    pdf_grid = np.exp(-np.asarray(u_x_np(x_grid), dtype=np.float64) / kbt)
    left_mask = x_grid < 0.0
    right_mask = x_grid >= 0.0
    cdf_left = np.cumsum(pdf_grid[left_mask])
    cdf_left /= cdf_left[-1]
    cdf_right = np.cumsum(pdf_grid[right_mask])
    cdf_right /= cdf_right[-1]

    rng = np.random.default_rng(42)
    n_train = 2048
    n_left = int(round(0.75 * n_train))
    n_right = n_train - n_left
    x_left = np.interp(rng.random(n_left), cdf_left, x_grid[left_mask])
    x_right = np.interp(rng.random(n_right), cdf_right, x_grid[right_mask])
    x_train = np.concatenate([x_left, x_right])
    y_train = 0.3 * x_train + rng.standard_normal(n_train)
    biased_data = np.column_stack([x_train, y_train]).astype(np.float32)

    flow = RealNVPFlow(dim=2, n_layers=6, hidden_dim=32, seed=1)
    train_res = train_boltzmann_generator(
        flow,
        data_samples=biased_data,
        mle_weight=1.0,
        kl_weight=0.0,
        lr=5e-3,
        epochs=50,
        batch_size=256,
        seed=2,
    )
    assert train_res.final_loss < float(train_res.loss_history[0])

    samples_mx, log_q_mx = flow.sample_with_log_prob(40000, seed=99)
    mx.eval(samples_mx, log_q_mx)
    samples_np = np.asarray(samples_mx, dtype=np.float64)
    log_q_np = np.asarray(log_q_mx, dtype=np.float64)
    energies_np = u_2d_np(samples_np)

    ranges = ((-2.2, 2.2), (-2.5, 2.5))
    rew = reweight_boltzmann_samples(
        samples_np,
        log_q_np,
        energies_np,
        kbt=kbt,
        bins=24,
        ranges=ranges,
        n_bootstrap=200,
        seed=7,
    )
    assert isinstance(rew, BoltzmannReweightResult)
    assert rew.reweighted_free_energy.shape == (24, 24)
    assert rew.unweighted_free_energy.shape == (24, 24)
    assert rew.counts.shape == (24, 24)
    assert len(rew.edges) == 2 and len(rew.centers) == 2
    assert not rew.log_weights.flags.writeable
    assert not rew.weights.flags.writeable
    assert not rew.reweighted_free_energy.flags.writeable
    assert not rew.reweighted_uncertainty.flags.writeable
    assert not rew.counts.flags.writeable

    # Verify weight normalization and Kish ESS identities.
    assert abs(float(logsumexp(rew.log_weights))) <= 1e-12
    assert abs(float(np.sum(rew.weights)) - 1.0) <= 1e-12
    expected_ess = 1.0 / float(np.sum(rew.weights * rew.weights))
    assert abs(rew.ess - expected_ess) <= 1e-9
    assert abs(rew.ess_fraction - expected_ess / samples_np.shape[0]) <= 1e-12
    assert rew.ess_fraction > 0.25

    # Verify empty bins are strictly NaN and occupied non-reference bins have positive finite SE.
    empty_mask = rew.counts == 0
    occupied_mask = rew.counts > 0
    assert int(np.sum(empty_mask)) > 0
    assert np.all(np.isnan(rew.reweighted_free_energy[empty_mask]))
    assert np.all(np.isnan(rew.unweighted_free_energy[empty_mask]))
    assert np.all(np.isnan(rew.reweighted_uncertainty[empty_mask]))
    assert np.all(np.isnan(rew.unweighted_uncertainty[empty_mask]))

    assert float(np.nanmin(rew.reweighted_free_energy)) == 0.0
    assert float(np.nanmin(rew.unweighted_free_energy)) == 0.0
    ref_mask = rew.reweighted_free_energy == 0.0
    assert np.all(rew.reweighted_uncertainty[ref_mask] == 0.0)
    non_ref_occ = occupied_mask & (~ref_mask) & (rew.counts >= 5)
    assert np.all(np.isfinite(rew.reweighted_uncertainty[non_ref_occ]))
    assert np.all(rew.reweighted_uncertainty[non_ref_occ] > 0.0)

    # Verify biased unweighted Delta F fails (> 1.5 kBT error) while reweighted matches (<= 0.1).
    is_left = samples_np[:, 0] < 0.0
    unw_p_left = float(np.mean(is_left))
    unw_delta_f = -kbt * math.log(unw_p_left / (1.0 - unw_p_left))
    rew_p_left = float(np.sum(rew.weights[is_left]))
    rew_delta_f = -kbt * math.log(rew_p_left / (1.0 - rew_p_left))
    assert abs(unw_delta_f - true_delta_f) > 1.5
    assert abs(rew_delta_f - true_delta_f) <= 0.1

    # Compare 2D reweighted PMF against exact 2D Gauss-Legendre bin quadrature.
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(6)
    ex, ey = rew.edges
    exact_log_p = np.empty((24, 24), dtype=np.float64)
    for i in range(24):
        ax, bx = float(ex[i]), float(ex[i + 1])
        qx = 0.5 * (bx - ax) * gl_nodes + 0.5 * (bx + ax)
        wx = 0.5 * (bx - ax) * gl_weights
        for j in range(24):
            ay, by = float(ey[j]), float(ey[j + 1])
            qy = 0.5 * (by - ay) * gl_nodes + 0.5 * (by + ay)
            wy = 0.5 * (by - ay) * gl_weights
            xx, yy = np.meshgrid(qx, qy, indexing="ij")
            ww = np.outer(wx, wy)
            u_grid = 2.0 * (xx * xx - 1.0) ** 2 - alpha * xx + 0.5 * (yy - 0.3 * xx) ** 2
            exact_log_p[i, j] = math.log(float(np.sum(ww * np.exp(-u_grid / kbt))))
    exact_pmf = -kbt * exact_log_p
    exact_pmf -= float(np.min(exact_pmf))

    well_mask = (exact_pmf <= 1.5) & (rew.counts >= 50)
    assert int(np.sum(well_mask)) >= 40
    rew_offset = float(np.mean(rew.reweighted_free_energy[well_mask] - exact_pmf[well_mask]))
    rew_diff = rew.reweighted_free_energy[well_mask] - rew_offset - exact_pmf[well_mask]
    rew_rmse = float(np.sqrt(np.mean(rew_diff * rew_diff)))
    unw_offset = float(np.mean(rew.unweighted_free_energy[well_mask] - exact_pmf[well_mask]))
    unw_diff = rew.unweighted_free_energy[well_mask] - unw_offset - exact_pmf[well_mask]
    unw_rmse = float(np.sqrt(np.mean(unw_diff * unw_diff)))
    assert rew_rmse <= 0.1
    assert unw_rmse > 0.7


def test_1d_bimodal_reweight_boltzmann_samples() -> None:
    kbt = 1.0
    alpha = 0.5

    def u_1d(x: np.ndarray) -> np.ndarray:
        return 1.8 * (x * x - 1.0) ** 2 - alpha * x

    # Sample from a broad Gaussian proposal N(0, 1.1^2) with exact known log_q.
    rng = np.random.default_rng(123)
    sigma_q = 1.1
    n_samples = 30000
    x = rng.normal(0.0, sigma_q, size=(n_samples,))
    log_q = -0.5 * ((x / sigma_q) ** 2 + math.log(2.0 * math.pi * sigma_q * sigma_q))
    energies = u_1d(x)

    res_1d = reweight_boltzmann_samples(
        x,
        log_q,
        energies,
        kbt=kbt,
        bins=30,
        ranges=(-2.4, 2.4),
        n_bootstrap=150,
        seed=11,
    )
    res_col = reweight_boltzmann_samples(
        x[:, None],
        log_q,
        energies,
        kbt=kbt,
        bins=30,
        ranges=(-2.4, 2.4),
        n_bootstrap=150,
        seed=11,
    )
    assert len(res_1d.edges) == 1
    assert res_1d.reweighted_free_energy.shape == (30,)
    assert np.allclose(
        res_1d.reweighted_free_energy,
        res_col.reweighted_free_energy,
        equal_nan=True,
    )
    assert res_1d.ess_fraction > 0.25

    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(8)
    edges = res_1d.edges[0]
    exact_log_p = np.empty(30, dtype=np.float64)
    for idx in range(30):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        qx = 0.5 * (hi - lo) * gl_nodes + 0.5 * (hi + lo)
        wx = 0.5 * (hi - lo) * gl_weights
        exact_log_p[idx] = math.log(float(np.sum(wx * np.exp(-u_1d(qx) / kbt))))
    exact_pmf = -kbt * exact_log_p
    exact_pmf -= float(np.min(exact_pmf))

    well_mask = (exact_pmf <= 2.0) & (res_1d.counts >= 30)
    assert int(np.sum(well_mask)) >= 12
    offset = float(np.mean(res_1d.reweighted_free_energy[well_mask] - exact_pmf[well_mask]))
    diff_1d = res_1d.reweighted_free_energy[well_mask] - offset - exact_pmf[well_mask]
    rmse = float(np.sqrt(np.mean(diff_1d * diff_1d)))
    assert rmse <= 0.08
    non_ref = well_mask & (res_1d.reweighted_free_energy > 0.0)
    assert np.all(np.isfinite(res_1d.reweighted_uncertainty[non_ref]))
    assert np.all(res_1d.reweighted_uncertainty[non_ref] > 0.0)


def test_boltzmann_p2_hardening_scale_clip_wrap_boundary_grads_and_high_energy() -> None:
    import warnings

    from mlx_atomistic.boltzmann_generator import _clip_and_validate_grads, _wrap_pi

    # 1. scale_clip upper bound <= 20.0.
    with pytest.raises(ValueError, match="scale_clip"):
        RealNVPFlow(dim=2, scale_clip=20.1)
    flow_max_clip = RealNVPFlow(dim=2, n_layers=2, hidden_dim=8, scale_clip=20.0)
    assert flow_max_clip.scale_clip == 20.0

    # 2. _wrap_pi stays strictly in [-pi, pi) in float64 with unit derivative everywhere,
    #    so boundary torus points are never dropped by reweight_boltzmann_samples.
    pi_f32 = float(np.float32(math.pi))
    boundary_angles = mx.array(
        [-pi_f32, -math.pi, 0.0, math.pi, pi_f32, 3.0 * math.pi],
        dtype=mx.float32,
    )
    wrapped = _wrap_pi(boundary_angles)
    mx.eval(wrapped)
    wrapped_f64 = np.asarray(wrapped, dtype=np.float64)
    assert np.all(wrapped_f64 >= -math.pi)
    assert np.all(wrapped_f64 < math.pi)
    grad_fn = mx.grad(lambda u: mx.sum(_wrap_pi(u)))
    grad_vals = grad_fn(boundary_angles)
    mx.eval(grad_vals)
    np.testing.assert_allclose(np.asarray(grad_vals, dtype=np.float64), 1.0, atol=1e-6)

    rew_boundary = reweight_boltzmann_samples(
        wrapped_f64,
        np.zeros_like(wrapped_f64),
        np.zeros_like(wrapped_f64),
        bins=8,
        ranges=np.array([-math.pi, math.pi]),
        n_bootstrap=20,
        seed=0,
    )
    assert int(np.sum(rew_boundary.counts)) == wrapped_f64.size

    # 3. Large finite gradients (>1e19, up to 3e38) and float32 subnormals (1e-40)
    #    both validate and clip cleanly with zero NaN or overflow.
    huge_grads = {"w": mx.array([3.0e25, 4.0e25], dtype=mx.float32)}
    clipped, ok = _clip_and_validate_grads(huge_grads, max_norm=10.0)
    assert ok is True
    mx.eval(clipped["w"])
    clipped_norm = float(np.linalg.norm(np.asarray(clipped["w"], dtype=np.float64)))
    assert clipped_norm == pytest.approx(10.0, rel=1e-5)

    extreme_grads = {"w": mx.array([3.0e38, 0.0], dtype=mx.float32)}
    clipped_ext, ok_ext = _clip_and_validate_grads(extreme_grads, max_norm=10.0)
    assert ok_ext is True
    mx.eval(clipped_ext["w"])
    assert float(np.linalg.norm(np.asarray(clipped_ext["w"], dtype=np.float64))) == pytest.approx(
        10.0, rel=1e-5
    )

    subnormal_grads = {"w": mx.array([1.0e-40, 0.0], dtype=mx.float32)}
    clipped_sub, ok_sub = _clip_and_validate_grads(subnormal_grads, max_norm=10.0)
    assert ok_sub is True
    mx.eval(clipped_sub["w"])
    assert np.all(np.isfinite(np.asarray(clipped_sub["w"], dtype=np.float64)))

    # 4. Reject boolean energies from energy_fn in reverse-KL training.
    flow_kl = RealNVPFlow(dim=2, n_layers=2, hidden_dim=8)
    with pytest.raises(ValueError, match="booleans"):
        train_boltzmann_generator(
            flow_kl,
            energy_fn=lambda x: mx.ones((x.shape[0],), dtype=mx.bool_),
            mle_weight=0.0,
            kl_weight=1.0,
            epochs=1,
            batch_size=8,
        )

    # 5. Underflowing -inf log_weights from extreme high-energy samples produce no
    #    RuntimeWarning or NaN corruption on finite bins, and accept ndarray 2D ranges.
    samples_2d = np.array(
        [
            [-0.5, -0.5],
            [-0.4, -0.4],
            [0.5, 0.5],
            [0.6, 0.6],
            [0.55, 0.55],
        ],
        dtype=np.float64,
    )
    log_q = np.zeros(5, dtype=np.float64)
    energies = np.array([1.0e308, 1.0e308, 0.0, 0.2, 0.1], dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = reweight_boltzmann_samples(
            samples_2d,
            log_q,
            energies,
            kbt=1.0e-10,
            bins=2,
            ranges=np.array([[-1.0, 1.0], [-1.0, 1.0]]),
            n_bootstrap=20,
            seed=3,
        )
    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime_warnings
    assert np.isfinite(res.reweighted_free_energy[1, 1])
    assert res.reweighted_free_energy[1, 1] == 0.0
    assert np.isnan(res.reweighted_free_energy[0, 0])
    assert res.counts[0, 0] == 2


@pytest.mark.gpu
def test_realnvp_metal_gpu_batch_size_one_and_single_point_grad() -> None:
    """Guard against Metal gemv_t_outmask backward crash when batch size is 1."""
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")

    with mx.stream(mx.gpu):
        flow = RealNVPFlow(
            dim=2,
            n_layers=8,
            hidden_dim=16,
            periodic_mask=(True, False),
            seed=19,
        )
        rng = np.random.default_rng(19)
        data = np.column_stack(
            [
                rng.uniform(-math.pi, math.pi, size=129),
                rng.normal(0.0, 1.0, size=129),
            ]
        ).astype(np.float32)

        # Forward-KL with N=129 and batch_size=128 exercises remainder batch size 1.
        res_mle = train_boltzmann_generator(
            flow,
            data_samples=data,
            mle_weight=1.0,
            kl_weight=0.0,
            lr=1e-3,
            epochs=2,
            batch_size=128,
            seed=3,
        )
        assert np.all(np.isfinite(res_mle.loss_history))

        # Reverse-KL with batch_size=1 exercises inverse backward at M=1.
        res_kl = train_boltzmann_generator(
            flow,
            energy_fn=lambda xy: 0.5 * (1.0 - mx.cos(xy[:, 0])) + 0.5 * (xy[:, 1] ** 2),
            mle_weight=0.0,
            kl_weight=1.0,
            lr=1e-3,
            epochs=2,
            batch_size=1,
            n_kl_samples=1,
            seed=5,
        )
        assert np.all(np.isfinite(res_kl.loss_history))

        # Direct mx.grad(log_prob) on a single 1D point.
        point = mx.array([0.4, -0.3], dtype=mx.float32)
        grad_x = mx.grad(lambda u: flow.log_prob(u))(point)
        mx.eval(grad_x)
        assert grad_x.shape == (2,)
        assert np.all(np.isfinite(np.asarray(grad_x, dtype=np.float64)))
