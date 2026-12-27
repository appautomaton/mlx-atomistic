"""CPU unit tests for enhanced-sampling analysis, Kabsch alignment, and convergence."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from scipy.special import logsumexp

from mlx_atomistic._md_state import NVTResult, SimulationState
from mlx_atomistic.core import Cell
from mlx_atomistic.enhanced_sampling import (
    ENHANCED_SAMPLING_BUNDLE_SCHEMA,
    BinExpectation2DResult,
    DihedralCV,
    MetadynamicsResult,
    MicrostateSampleResult,
    PMF2DResult,
    TimeSlicedConvergenceResult,
    TransitionCountResult,
    WellTemperedMetadynamicsBias,
    basin_free_energy_difference,
    bin_expectation_2d_from_mbar,
    count_basin_transitions,
    metadynamics_time_sliced_convergence,
    pmf_2d_from_mbar,
    sample_bin_microstates,
    solve_mbar,
    tiwary_parrinello_reweight,
    verify_enhanced_sampling_bundle,
    wrap_periodic_angle,
    write_enhanced_sampling_bundle,
)
from mlx_atomistic.enhanced_sampling.mbar import _weights_from_free_energies
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K


def _two_basin_potential(phi: np.ndarray, psi: np.ndarray, kbt: float) -> np.ndarray:
    """Smooth 2D periodic potential: narrow/deep basin A vs wide/shallow basin B."""

    beta = 1.0 / kbt
    u_a = 0.0 + 14.0 * ((1.0 - np.cos(phi + 0.5 * np.pi)) + (1.0 - np.cos(psi + 0.5 * np.pi)))
    u_b = 3.5 + 1.5 * ((1.0 - np.cos(phi - 0.5 * np.pi)) + (1.0 - np.cos(psi - 0.5 * np.pi)))
    return -kbt * np.logaddexp(-beta * u_a, -beta * u_b)


def _dummy_nvt_result() -> NVTResult:
    pos = mx.zeros((5, 3), dtype=mx.float32)
    vel = mx.zeros((5, 3), dtype=mx.float32)
    masses = mx.ones((5,), dtype=mx.float32)
    state = SimulationState(
        positions=pos,
        velocities=vel,
        masses=masses,
        forces=mx.zeros((5, 3), dtype=mx.float32),
        step=0,
        time=0.0,
    )
    empty_f = mx.zeros((0,), dtype=mx.float32)
    empty_i = mx.zeros((0,), dtype=mx.int32)
    return NVTResult(
        sampled_positions=mx.zeros((0, 5, 3), dtype=mx.float32),
        sampled_velocities=mx.zeros((0, 5, 3), dtype=mx.float32),
        sampled_steps=empty_i,
        sampled_time=empty_f,
        diagnostic_steps=empty_i,
        diagnostic_time=empty_f,
        potential_energy=empty_f,
        kinetic_energy=empty_f,
        total_energy=empty_f,
        potential_energy_by_term={},
        temperature=empty_f,
        virial_tensor=mx.zeros((0, 3, 3), dtype=mx.float32),
        pressure_tensor=mx.zeros((0, 3, 3), dtype=mx.float32),
        pressure=empty_f,
        pair_count=empty_i,
        rebuild_count=empty_i,
        constraint_max_error=empty_f,
        final_state=state,
        target_temperature=300.0,
    )


def _make_synthetic_metad(
    snapshots: np.ndarray,
    snapshot_steps: np.ndarray,
    cv_trajectory: np.ndarray,
    cv_steps: np.ndarray,
    *,
    bias_factor: float = 6.0,
    temperature: float = 300.0,
) -> MetadynamicsResult:
    dim = snapshots.ndim - 1
    atoms = [0, 1, 2, 3] if dim == 1 else [[0, 1, 2, 3], [1, 2, 3, 4]]
    widths = tuple(int(w) for w in snapshots.shape[1:])
    cv = DihedralCV(atoms)
    bias = WellTemperedMetadynamicsBias(
        cv,
        height=1.0,
        sigmas=0.35,
        bias_factor=bias_factor,
        temperature=temperature,
        grid_widths=widths,
    )
    scale = -bias_factor / (bias_factor - 1.0) if np.isfinite(bias_factor) else -1.0
    final_fe = scale * snapshots[-1]
    final_fe = final_fe - float(np.min(final_fe))
    return MetadynamicsResult(
        result=_dummy_nvt_result(),
        bias=bias,
        cv_steps=np.asarray(cv_steps, dtype=np.int64),
        cv_time=np.asarray(cv_steps, dtype=np.float64) * 0.002,
        cv_trajectory=np.asarray(cv_trajectory, dtype=np.float64),
        hill_steps=np.empty((0,), dtype=np.int64),
        hill_time=np.empty((0,), dtype=np.float64),
        hill_centers=np.empty((0, dim), dtype=np.float64),
        hill_heights=np.empty((0,), dtype=np.float64),
        hill_sigmas=np.empty((0, dim), dtype=np.float64),
        bias_snapshot_steps=np.asarray(snapshot_steps, dtype=np.int64),
        bias_snapshot_time=np.asarray(snapshot_steps, dtype=np.float64) * 0.002,
        bias_snapshots=np.asarray(snapshots, dtype=np.float64),
        grid_edges=bias.grid_edges,
        grid_centers=bias.grid_centers,
        final_bias_grid=snapshots[-1].copy(),
        estimated_free_energy=final_fe,
    )


def _assert_readonly(array: np.ndarray) -> None:
    assert array.flags.writeable is False
    if array.size > 0:
        with pytest.raises(ValueError, match="read-only"):
            array.flat[0] = 0


def test_two_basin_quadrature_exactness_and_entropy_decomposition():
    """Verify <U>, -TS, and basin Delta F against 2D quadrature to <= 1e-10."""

    kbt = 2.5
    beta = 1.0 / kbt
    n_grid = 24
    n_bins = 6
    # Use bin-interior midpoint nodes so every quadrature point falls cleanly inside one bin.
    axis = np.linspace(-np.pi, np.pi, n_grid, endpoint=False) + (np.pi / n_grid)
    phi_g, psi_g = np.meshgrid(axis, axis, indexing="ij")
    cv_pts = np.column_stack([phi_g.ravel(), psi_g.ravel()])
    u_pts = _two_basin_potential(cv_pts[:, 0], cv_pts[:, 1], kbt)

    # Importance potential u_0 = -beta * U produces exact Boltzmann quadrature weights in MBAR.
    u_kn = (-beta * u_pts)[None, :]
    n_k = np.array([cv_pts.shape[0]], dtype=np.int64)
    mbar = solve_mbar(u_kn, n_k, tol=1e-14)
    pmf = pmf_2d_from_mbar(cv_pts, mbar, u_kn, n_k, bins=n_bins, kbt=kbt)

    exp_res = bin_expectation_2d_from_mbar(
        u_pts,
        cv_pts,
        mbar,
        u_kn,
        n_k,
        bins=n_bins,
        pmf=pmf,
    )
    assert isinstance(exp_res, BinExpectation2DResult)
    assert exp_res.minus_ts is not None
    assert exp_res.minus_ts_uncertainty is not None
    for arr in (
        exp_res.edges_x,
        exp_res.edges_y,
        exp_res.centers_x,
        exp_res.centers_y,
        exp_res.mean,
        exp_res.uncertainty,
        exp_res.counts,
        exp_res.neff,
        exp_res.minus_ts,
        exp_res.minus_ts_uncertainty,
    ):
        _assert_readonly(arr)

    # Compute exact quadrature per-bin <U>, F, and -TS directly from Boltzmann factors.
    log_boltz = -beta * u_pts
    log_boltz -= float(logsumexp(log_boltz))
    phi_idx = np.floor((cv_pts[:, 0] + np.pi) / (2.0 * np.pi / n_bins)).astype(int)
    psi_idx = np.floor((cv_pts[:, 1] + np.pi) / (2.0 * np.pi / n_bins)).astype(int)

    quad_mean = np.empty((n_bins, n_bins), dtype=np.float64)
    quad_fe = np.empty((n_bins, n_bins), dtype=np.float64)
    for i in range(n_bins):
        for j in range(n_bins):
            mask = (phi_idx == i) & (psi_idx == j)
            lw = log_boltz[mask]
            lz = float(logsumexp(lw))
            w = np.exp(lw - lz)
            quad_mean[i, j] = float(np.dot(w, u_pts[mask]))
            quad_fe[i, j] = -kbt * lz
    r0, r1 = pmf.ref_bin
    quad_fe -= quad_fe[r0, r1]
    quad_minus_ts = quad_fe - (quad_mean - quad_mean[r0, r1])

    np.testing.assert_allclose(exp_res.mean, quad_mean, atol=1e-10)
    np.testing.assert_allclose(exp_res.minus_ts, quad_minus_ts, atol=1e-10)
    assert exp_res.minus_ts[r0, r1] == 0.0
    assert exp_res.minus_ts_uncertainty[r0, r1] == 0.0

    # Additive shift invariance of minus_ts and its uncertainty under U -> U + C.
    shift_const = 1234.567
    exp_shifted = bin_expectation_2d_from_mbar(
        u_pts + shift_const,
        cv_pts,
        mbar,
        u_kn,
        n_k,
        bins=n_bins,
        pmf=pmf,
    )
    np.testing.assert_allclose(exp_shifted.mean, exp_res.mean + shift_const, atol=1e-10)
    np.testing.assert_allclose(exp_shifted.uncertainty, exp_res.uncertainty, atol=1e-10)
    np.testing.assert_allclose(exp_shifted.minus_ts, exp_res.minus_ts, atol=1e-10)
    np.testing.assert_allclose(
        exp_shifted.minus_ts_uncertainty,
        exp_res.minus_ts_uncertainty,
        atol=1e-10,
    )

    # Basin A (narrow/deep, lower-left quadrant) vs basin B (wide/shallow, upper-right quadrant).
    mask_a = (cv_pts[:, 0] < 0.0) & (cv_pts[:, 1] < 0.0)
    mask_b = (cv_pts[:, 0] >= 0.0) & (cv_pts[:, 1] >= 0.0)
    delta_f, se_df = basin_free_energy_difference(
        mbar,
        u_kn,
        n_k,
        mask_a=mask_a,
        mask_b=mask_b,
        kbt=kbt,
    )
    quad_df = -kbt * (float(logsumexp(log_boltz[mask_b])) - float(logsumexp(log_boltz[mask_a])))
    assert delta_f == pytest.approx(quad_df, abs=1e-10)
    assert se_df >= 0.0

    # Verify wide basin B is entropically favored (-T * Delta S < 0) despite higher <U>.
    w_a = np.exp(log_boltz[mask_a] - float(logsumexp(log_boltz[mask_a])))
    w_b = np.exp(log_boltz[mask_b] - float(logsumexp(log_boltz[mask_b])))
    delta_u = float(np.dot(w_b, u_pts[mask_b])) - float(np.dot(w_a, u_pts[mask_a]))
    minus_t_delta_s = delta_f - delta_u
    assert delta_u > 0.5
    assert minus_t_delta_s < -0.5

    # Identical masks give exact zero difference and zero uncertainty.
    zero_df, zero_se = basin_free_energy_difference(
        mbar,
        u_kn,
        n_k,
        mask_a=mask_a,
        mask_b=mask_a,
        kbt=kbt,
    )
    assert zero_df == 0.0
    assert zero_se == 0.0


def test_woodbury_uncertainties_match_dense_pinv_and_g_k_scaling():
    """Verify sparse Woodbury SE for <A>, -TS, and Delta F matches dense pinv(A)."""

    rng = np.random.default_rng(101)
    kbt = 2.5
    centers = np.array([[-1.5, -1.0], [-0.3, 0.2], [0.8, -0.5], [1.6, 1.1]])
    n_k = np.array([25, 30, 28, 22], dtype=np.int64)
    n_total = int(n_k.sum())
    pts_list = []
    for c, count in zip(centers, n_k, strict=True):
        raw = rng.normal(loc=c, scale=0.65, size=(count, 2))
        pts_list.append(np.asarray(wrap_periodic_angle(raw), dtype=np.float64))
    cv_2d = np.vstack(pts_list)

    u_kn = np.empty((centers.shape[0], n_total), dtype=np.float64)
    for k_idx, (c_x, c_y) in enumerate(centers):
        u_kn[k_idx] = 2.0 * ((1.0 - np.cos(cv_2d[:, 0] - c_x)) + (1.0 - np.cos(cv_2d[:, 1] - c_y)))

    # Observable with genuine intra-bin variance (energy + orthogonal harmonic noise).
    obs = _two_basin_potential(cv_2d[:, 0], cv_2d[:, 1], kbt) + rng.normal(scale=1.5, size=n_total)

    mbar = solve_mbar(u_kn, n_k, tol=1e-13)
    pmf = pmf_2d_from_mbar(cv_2d, mbar, u_kn, n_k, bins=(3, 2), kbt=kbt)
    res = bin_expectation_2d_from_mbar(obs, cv_2d, mbar, u_kn, n_k, bins=(3, 2), pmf=pmf)

    # Dense Shirts-Chodera pinv(I - W_S N_S W_S^T) reference.
    _, w_s = _weights_from_free_energies(mbar.free_energies, u_kn, n_k)
    a_dense = np.eye(n_total) - w_s @ np.diag(n_k.astype(np.float64)) @ w_s.T
    a_pinv = np.linalg.pinv(a_dense, rcond=1e-12)

    idx_x = np.floor((cv_2d[:, 0] + np.pi) / (2.0 * np.pi / 3)).astype(int) % 3
    idx_y = np.floor((cv_2d[:, 1] + np.pi) / (2.0 * np.pi / 2)).astype(int) % 2
    r0, r1 = pmf.ref_bin
    ref_mask = (idx_x == r0) & (idx_y == r1)
    w_ref = np.where(ref_mask, np.exp(mbar.log_weights), 0.0)
    w_ref /= w_ref.sum()
    v_ref_ts = w_ref * (kbt + (obs - res.mean[r0, r1]))

    assert res.minus_ts_uncertainty is not None
    for i in range(3):
        for j in range(2):
            if res.counts[i, j] == 0:
                assert np.isnan(res.mean[i, j])
                assert np.isnan(res.uncertainty[i, j])
                continue
            mask = (idx_x == i) & (idx_y == j)
            w_m = np.where(mask, np.exp(mbar.log_weights), 0.0)
            w_m /= w_m.sum()
            v_mean = w_m * (obs - res.mean[i, j])
            se_mean_dense = np.sqrt(max(float(v_mean @ a_pinv @ v_mean), 0.0))
            assert res.uncertainty[i, j] == pytest.approx(se_mean_dense, abs=1e-11)

            if (i, j) == (r0, r1):
                assert res.minus_ts_uncertainty[i, j] == 0.0
            else:
                v_ts = -w_m * (kbt + (obs - res.mean[i, j])) + v_ref_ts
                se_ts_dense = np.sqrt(max(float(v_ts @ a_pinv @ v_ts), 0.0))
                assert res.minus_ts_uncertainty[i, j] == pytest.approx(se_ts_dense, abs=1e-11)

    # Check basin_free_energy_difference against dense pinv (including overlapping masks).
    mask_a = cv_2d[:, 0] < 0.3
    mask_b = cv_2d[:, 0] > -0.3
    _, se_df = basin_free_energy_difference(mbar, u_kn, n_k, mask_a=mask_a, mask_b=mask_b, kbt=kbt)
    w_a = np.where(mask_a, np.exp(mbar.log_weights), 0.0)
    w_a /= w_a.sum()
    w_b = np.where(mask_b, np.exp(mbar.log_weights), 0.0)
    w_b /= w_b.sum()
    diff = w_b - w_a
    se_df_dense = kbt * np.sqrt(max(float(diff @ a_pinv @ diff), 0.0))
    assert se_df == pytest.approx(se_df_dense, abs=1e-11)

    # Check uniform and heterogeneous g_k scaling.
    res_g4 = bin_expectation_2d_from_mbar(
        obs, cv_2d, mbar, u_kn, n_k, bins=(3, 2), statistical_inefficiencies=4.0, pmf=pmf
    )
    res_ghet = bin_expectation_2d_from_mbar(
        obs,
        cv_2d,
        mbar,
        u_kn,
        n_k,
        bins=(3, 2),
        statistical_inefficiencies=np.array([1.0, 2.0, 4.0, 9.0]),
        pmf=pmf,
    )
    occ = res.counts > 0
    np.testing.assert_allclose(res_g4.uncertainty[occ], 2.0 * res.uncertainty[occ], atol=1e-12)
    assert res_g4.minus_ts_uncertainty is not None
    assert res_ghet.minus_ts_uncertainty is not None
    np.testing.assert_allclose(
        res_g4.minus_ts_uncertainty[occ],
        2.0 * res.minus_ts_uncertainty[occ],
        atol=1e-12,
    )
    assert np.all(res_ghet.uncertainty[occ] >= res.uncertainty[occ] - 1e-12)
    assert np.any(res_ghet.uncertainty[occ] > res.uncertainty[occ])

    _, se_df_g4 = basin_free_energy_difference(
        mbar, u_kn, n_k, mask_a=mask_a, mask_b=mask_b, kbt=kbt, statistical_inefficiencies=4.0
    )
    _, se_df_ghet = basin_free_energy_difference(
        mbar,
        u_kn,
        n_k,
        mask_a=mask_a,
        mask_b=mask_b,
        kbt=kbt,
        statistical_inefficiencies=np.array([1.0, 2.0, 4.0, 9.0]),
    )
    assert se_df_g4 == pytest.approx(2.0 * se_df, abs=1e-12)
    assert se_df_ghet > se_df


def test_woodbury_se_monte_carlo_calibration():
    """Verify calibrated Woodbury SE for <U>, -TS, and Delta F across 100 replicates."""

    rng = np.random.default_rng(2026)
    kbt = 2.0
    # 1D x with 2D (x, y) binning: 3 overlapping Gaussian windows in x and uniform y.
    # Base potential U_0(x, y) = 0 with an orthogonal harmonic mode z of stiffness k(x)
    # gives exact closed-form <U>(bin), Delta F(A->B), and Delta(-TS) per bin.
    centers_x = np.array([-1.0, 0.0, 1.0])
    k_win = 2.0
    n_k = np.array([120, 120, 120], dtype=np.int64)
    n_total = int(n_k.sum())
    n_rep = 100

    # In bin 0 (x < 0): U(x, z) = 1.0 + 0.5 * k_a * z^2 (mean U = 1.0 + 0.5 * kbt).
    # In bin 1 (x >= 0): U(x, z) = 3.0 + 0.5 * k_b * z^2 (mean U = 3.0 + 0.5 * kbt).
    # Since P(x) is symmetric around 0 under U_0 = 0, exact true Delta F_{A->B} == 0.0,
    # exact true <U>_1 == 3.0 + 0.5 * kbt, exact true minus_ts[1] == -(3.0 - 1.0) == -2.0.
    true_mean_b = 3.0 + 0.5 * kbt
    true_delta_f = 0.0
    true_minus_ts_b = -2.0

    est_mean = np.empty(n_rep, dtype=np.float64)
    se_mean = np.empty(n_rep, dtype=np.float64)
    est_mts = np.empty(n_rep, dtype=np.float64)
    se_mts = np.empty(n_rep, dtype=np.float64)
    est_df = np.empty(n_rep, dtype=np.float64)
    se_df = np.empty(n_rep, dtype=np.float64)

    for rep in range(n_rep):
        xs = np.concatenate(
            [
                rng.normal(loc=c, scale=1.0 / np.sqrt(k_win), size=n)
                for c, n in zip(centers_x, n_k, strict=True)
            ]
        )
        # Keep samples strictly inside [-pi, pi) to avoid periodic wrapping of Gaussian tails.
        xs = np.clip(xs, -np.pi + 1e-4, np.pi - 1e-4)
        ys = rng.uniform(-np.pi, np.pi, size=n_total)
        cv_2d = np.column_stack([xs, ys])
        u_kn = 0.5 * k_win * (xs[None, :] - centers_x[:, None]) ** 2

        in_b = xs >= 0.0
        # Orthogonal harmonic energy 0.5 * k * z^2 ~ (kbt / 2) * chi^2_1.
        z_std = rng.normal(size=n_total)
        obs = np.where(in_b, 3.0, 1.0) + 0.5 * kbt * (z_std * z_std)

        mbar = solve_mbar(u_kn, n_k, tol=1e-12)
        pmf = pmf_2d_from_mbar(cv_2d, mbar, u_kn, n_k, bins=(2, 1), kbt=kbt)
        # Force ref_bin=(0, 0) so bin (1, 0) is always relative to bin (0, 0).
        pmf_fixed = PMF2DResult(
            phi_edges=pmf.phi_edges,
            psi_edges=pmf.psi_edges,
            phi_centers=pmf.phi_centers,
            psi_centers=pmf.psi_centers,
            free_energy=pmf.free_energy - pmf.free_energy[0, 0],
            uncertainty=pmf.uncertainty,
            counts=pmf.counts,
            neff=pmf.neff,
            ref_bin=(0, 0),
            kbt=kbt,
            window_histograms=pmf.window_histograms,
        )
        exp_res = bin_expectation_2d_from_mbar(
            obs,
            cv_2d,
            mbar,
            u_kn,
            n_k,
            bins=(2, 1),
            pmf=pmf_fixed,
        )
        assert exp_res.minus_ts is not None
        assert exp_res.minus_ts_uncertainty is not None

        est_mean[rep] = exp_res.mean[1, 0]
        se_mean[rep] = exp_res.uncertainty[1, 0]
        est_mts[rep] = exp_res.minus_ts[1, 0]
        se_mts[rep] = exp_res.minus_ts_uncertainty[1, 0]
        est_df[rep], se_df[rep] = basin_free_energy_difference(
            mbar, u_kn, n_k, mask_a=~in_b, mask_b=in_b, kbt=kbt
        )

    for est, se, truth in (
        (est_mean, se_mean, true_mean_b),
        (est_mts, se_mts, true_minus_ts_b),
        (est_df, se_df, true_delta_f),
    ):
        emp_std = float(np.std(est, ddof=1))
        mean_se = float(np.mean(se))
        assert mean_se == pytest.approx(emp_std, rel=0.28)
        coverage = float(np.mean(np.abs(est - truth) <= 1.96 * se))
        assert 0.85 <= coverage <= 0.99


def test_sample_bin_microstates_kabsch_invariance_and_reflection_guard():
    """Verify exact SO(3) rigid invariance, det=+1 chirality preservation, and weights."""

    rng = np.random.default_rng(77)
    # Asymmetric chiral 8-atom reference structure.
    base_coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [0.4, 1.4, 0.0],
            [0.2, 0.3, 1.3],
            [-1.1, 0.6, -0.5],
            [2.1, -0.8, 0.7],
            [0.9, 2.0, -0.9],
            [-0.5, -1.2, 1.4],
        ],
        dtype=np.float64,
    )

    def _random_so3() -> np.ndarray:
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0.0:
            q[:, 0] *= -1.0
        return q

    # 1. Exact rigid copies under random rotations and translations give zero RMS spread.
    n_frames = 24
    cv_samples = np.column_stack(
        [
            np.concatenate([np.full(12, -1.0), np.full(12, 2.0)]),
            np.concatenate([np.full(12, 1.0), np.full(12, -2.0)]),
        ]
    )
    log_weights = rng.normal(loc=-2.0, scale=0.8, size=n_frames)
    rigid_positions = np.empty((n_frames, base_coords.shape[0], 3), dtype=np.float64)
    for i in range(n_frames):
        rot = _random_so3()
        shift = rng.normal(scale=10.0, size=(1, 3))
        rigid_positions[i] = base_coords @ rot.T + shift

    res_rigid = sample_bin_microstates(
        cv_samples,
        log_weights,
        rigid_positions,
        bin_bounds=((-1.5, -0.5), (0.5, 1.5)),
        max_frames=8,
        seed=42,
    )
    assert isinstance(res_rigid, MicrostateSampleResult)
    assert res_rigid.aligned_positions.shape == (8, base_coords.shape[0], 3)
    assert res_rigid.frame_indices.shape == (8,)
    assert np.all(res_rigid.frame_indices < 12)
    assert np.unique(res_rigid.frame_indices).size == 8
    assert float(np.sum(res_rigid.weights)) == pytest.approx(1.0, abs=1e-13)
    assert res_rigid.rms_spread_angstrom == pytest.approx(0.0, abs=1e-12)
    for arr in (res_rigid.aligned_positions, res_rigid.frame_indices, res_rigid.weights):
        _assert_readonly(arr)
    for k in range(1, 8):
        np.testing.assert_allclose(
            res_rigid.aligned_positions[k],
            res_rigid.aligned_positions[0],
            atol=1e-11,
        )

    # 2. Perturbed ensemble RMS spread is strictly invariant under random per-frame SO(3) + shift.
    perturbed = base_coords[None, :, :] + rng.normal(scale=0.18, size=(10, base_coords.shape[0], 3))
    transformed = np.empty_like(perturbed)
    for i in range(10):
        transformed[i] = perturbed[i] @ _random_so3().T + rng.normal(scale=5.0, size=(1, 3))
    cv_small = np.zeros((10, 2), dtype=np.float64)
    lw_small = np.linspace(-1.0, 0.0, 10)
    res_orig = sample_bin_microstates(
        cv_small,
        lw_small,
        perturbed,
        bin_bounds=((-0.5, 0.5), (-0.5, 0.5)),
        max_frames=10,
        align_indices=[0, 1, 2, 3, 4],
        seed=0,
    )
    res_trans = sample_bin_microstates(
        cv_small,
        lw_small,
        transformed,
        bin_bounds=((-0.5, 0.5), (-0.5, 0.5)),
        max_frames=10,
        align_indices=[0, 1, 2, 3, 4],
        seed=0,
    )
    assert res_trans.rms_spread_angstrom == pytest.approx(res_orig.rms_spread_angstrom, abs=1e-11)
    assert res_orig.rms_spread_angstrom > 0.05

    # 3. Reflection guard: Kabsch must preserve det(R) = +1 and never reflect chiral enantiomers.
    tetra = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.6, 0.0, 0.0],
            [0.3, 1.5, 0.0],
            [0.2, 0.4, 1.4],
        ],
        dtype=np.float64,
    )
    reflected = tetra.copy()
    reflected[:, 2] *= -1.0
    chiral_pair = np.stack([tetra, reflected], axis=0)
    res_chiral = sample_bin_microstates(
        np.zeros((2, 2), dtype=np.float64),
        np.array([0.0, -0.1]),
        chiral_pair,
        bin_bounds=((-1.0, 1.0), (-1.0, 1.0)),
        max_frames=4,
    )

    def _signed_volume(pts: np.ndarray) -> float:
        return float(np.linalg.det(pts[1:] - pts[0]))

    v0 = _signed_volume(res_chiral.aligned_positions[0])
    v1 = _signed_volume(res_chiral.aligned_positions[1])
    assert v0 * v1 < 0.0
    assert abs(v0) == pytest.approx(abs(_signed_volume(tetra)), abs=1e-12)
    assert abs(v1) == pytest.approx(abs(_signed_volume(tetra)), abs=1e-12)
    assert res_chiral.rms_spread_angstrom > 0.25

    # 4. Empty bin raises cleanly.
    with pytest.raises(ValueError, match="no frames fell inside bin_bounds"):
        sample_bin_microstates(
            cv_samples,
            log_weights,
            rigid_positions,
            bin_bounds=((2.5, 3.0), (2.5, 3.0)),
        )


def test_sample_bin_microstates_skewed_weights_no_double_weighting_bias():
    """Verify subsampling to max_frames preserves exact full-bin Boltzmann RMS spread."""

    rng = np.random.default_rng(314)
    n_in_bin = 1000
    base = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [0.3, 1.4, 0.0],
            [0.2, 0.3, 1.3],
            [-1.0, 0.7, -0.4],
        ],
        dtype=np.float64,
    )

    # Skewed mixture: 20 high-weight tight frames (~50% total mass) plus 980 lower-weight
    # broader frames (~50% total mass). Double-weighting p_i^2 would suppress the broad
    # tail by ~49x and collapse rms_spread_angstrom by > 3x.
    n_tight = 20
    n_broad = n_in_bin - n_tight
    pos_tight = base[None, :, :] + rng.normal(scale=0.05, size=(n_tight, base.shape[0], 3))
    pos_broad = base[None, :, :] + rng.normal(scale=0.75, size=(n_broad, base.shape[0], 3))
    positions = np.concatenate([pos_tight, pos_broad], axis=0)

    # Random rigid rotations and translations on every frame.
    for idx in range(n_in_bin):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0.0:
            q[:, 0] *= -1.0
        positions[idx] = positions[idx] @ q.T + rng.normal(scale=4.0, size=(1, 3))

    log_weights = np.concatenate(
        [
            np.full(n_tight, -np.log(2.0 * n_tight), dtype=np.float64),
            np.full(n_broad, -np.log(2.0 * n_broad), dtype=np.float64),
        ]
    )
    cv_samples = np.zeros((n_in_bin, 2), dtype=np.float64)
    bounds = ((-1.0, 1.0), (-1.0, 1.0))

    res_full = sample_bin_microstates(
        cv_samples,
        log_weights,
        positions,
        bin_bounds=bounds,
        max_frames=n_in_bin,
        seed=0,
    )
    res_sub = sample_bin_microstates(
        cv_samples,
        log_weights,
        positions,
        bin_bounds=bounds,
        max_frames=32,
        seed=17,
    )

    assert res_sub.aligned_positions.shape == (32, base.shape[0], 3)
    assert float(np.sum(res_sub.weights)) == pytest.approx(1.0, abs=1e-13)
    assert res_full.rms_spread_angstrom > 0.4
    assert res_sub.rms_spread_angstrom == pytest.approx(res_full.rms_spread_angstrom, abs=1e-10)

    # Every selected frame aligns to the exact same full-bin Boltzmann Procrustes mean.
    full_lookup = {int(f_idx): pos_idx for pos_idx, f_idx in enumerate(res_full.frame_indices)}
    for sub_pos_idx, f_idx in enumerate(res_sub.frame_indices.tolist()):
        np.testing.assert_allclose(
            res_sub.aligned_positions[sub_pos_idx],
            res_full.aligned_positions[full_lookup[f_idx]],
            atol=1e-11,
        )


def test_count_basin_transitions_hysteresis_and_exact_counts():
    """Verify hysteresis ignores boundary chatter and counts committed crossings."""

    basin_a = lambda x: x <= -1.0  # noqa: E731
    basin_b = lambda x: x >= 1.0  # noqa: E731

    # 50 rapid boundary recrossings leaving A into (-1, 1) and returning to A -> 0 transitions.
    chatter = np.tile(np.array([-1.5, -0.2, 0.8, 0.1]), 50)
    res_chatter = count_basin_transitions(chatter, basin_a, basin_b)
    assert isinstance(res_chatter, TransitionCountResult)
    assert res_chatter.n_transitions == 0
    assert res_chatter.first_crossing_index is None
    assert res_chatter.round_trips == 0
    assert res_chatter.transition_indices.shape == (0,)
    _assert_readonly(res_chatter.transition_indices)

    # Single committed crossing starting from intermediate transition zone.
    single = np.array([0.0, 0.4, -1.2, -0.3, 0.7, -1.1, 0.2, 1.3, 0.5, 1.4])
    res_one = count_basin_transitions(single, basin_a, basin_b)
    assert res_one.n_transitions == 1
    assert res_one.first_crossing_index == 7
    assert res_one.transition_indices.tolist() == [7]
    assert res_one.round_trips == 0

    # Exact 10 committed transitions (5 round trips) with intermediate chatter inserted.
    segments = [np.array([-1.5, 0.0, -1.3])]
    expected_indices: list[int] = []
    cursor = 3
    for step in range(10):
        target = 1.5 if step % 2 == 0 else -1.5
        # Insert 2 transition-zone points, then destination core, then extra stay in core.
        segments.append(np.array([0.2, -0.1, target, target]))
        expected_indices.append(cursor + 2)
        cursor += 4
    traj_ten = np.concatenate(segments)
    res_ten = count_basin_transitions(traj_ten, basin_a, basin_b)
    assert res_ten.n_transitions == 10
    assert res_ten.transition_indices.tolist() == expected_indices
    assert res_ten.first_crossing_index == expected_indices[0]
    assert res_ten.round_trips == 5

    # Empty trajectory returns zero transitions cleanly.
    res_empty = count_basin_transitions(
        np.empty((0, 2), dtype=np.float64),
        lambda x: x[:, 0] < 0,
        lambda x: x[:, 0] > 0,
    )
    assert res_empty.n_transitions == 0
    assert res_empty.first_crossing_index is None
    assert res_empty.round_trips == 0


def test_tiwary_parrinello_reweight_shift_invariance_and_analytical_recovery():
    """Verify exact c(t) shift invariance and unbiased reweighting on synthetic snapshots."""

    kbt = BOLTZMANN_CONSTANT_KJ_MOL_K * 300.0
    beta = 1.0 / kbt
    gamma = 5.0
    g_width = 32
    grid = np.linspace(-np.pi, np.pi, g_width, endpoint=False)
    true_f = 3.0 * np.cos(2.0 * grid) + 0.8 * np.sin(grid)
    v_conv = -(1.0 - 1.0 / gamma) * true_f

    # 3 snapshots with different constant offsets a_k.
    offsets = np.array([0.0, 4.5, 11.2], dtype=np.float64)
    snapshots = np.stack(
        [0.0 * v_conv + offsets[0], 0.5 * v_conv + offsets[1], v_conv + offsets[2]],
        axis=0,
    )
    snap_steps = np.array([0, 100, 200], dtype=np.int64)
    cv_steps = np.arange(0, 201, 20, dtype=np.int64)
    cv_traj = np.linspace(-2.5, 2.5, cv_steps.shape[0])[:, None]

    metad = _make_synthetic_metad(snapshots, snap_steps, cv_traj, cv_steps, bias_factor=gamma)
    c_t, log_w = tiwary_parrinello_reweight(metad, kbt=kbt, bias_factor=gamma)
    _assert_readonly(c_t)
    _assert_readonly(log_w)
    assert c_t.shape == (3,)
    assert log_w.shape == (cv_steps.shape[0],)
    assert float(logsumexp(log_w)) == pytest.approx(0.0, abs=1e-13)

    # Snapshot 0 is flat V = 0 -> c(0) == 0.0.
    assert c_t[0] == pytest.approx(0.0, abs=1e-13)
    # Snapshot 2 is converged V = -(1 - 1/gamma) F + offset -> exact analytic c(t).
    expected_c2 = kbt * (
        float(logsumexp(-beta * true_f)) - float(logsumexp(-beta * (true_f + snapshots[2])))
    )
    assert c_t[2] == pytest.approx(expected_c2, abs=1e-12)

    # Shift invariance: V_k(s) -> V_k(s) + C_k shifts c(t_k) by +C_k and preserves log_weights.
    extra_shifts = np.array([17.3, -42.5, 130.9], dtype=np.float64)
    shifted_snaps = snapshots + extra_shifts[:, None]
    metad_shifted = _make_synthetic_metad(
        shifted_snaps, snap_steps, cv_traj, cv_steps, bias_factor=gamma
    )
    c_t_shifted, log_w_shifted = tiwary_parrinello_reweight(
        metad_shifted, kbt=kbt, bias_factor=gamma
    )
    np.testing.assert_allclose(c_t_shifted, c_t + extra_shifts, atol=1e-11)
    np.testing.assert_allclose(log_w_shifted, log_w, atol=1e-11)

    # Verify exact Boltzmann reweighting of biased grid samples at converged snapshots.
    p_biased_1 = np.exp(-beta * (true_f + v_conv + 2.0))
    p_biased_1 /= p_biased_1.sum()
    p_biased_2 = np.exp(-beta * (true_f + v_conv + 9.0))
    p_biased_2 /= p_biased_2.sum()
    snaps_eq = np.stack([v_conv + 2.0, v_conv + 9.0], axis=0)
    steps_eq = np.array([0, 100], dtype=np.int64)
    # Place every grid point at step 0 and again at step 100 with analytic biased weights.
    pts_both = np.concatenate([grid, grid])[:, None]
    cv_steps_both = np.concatenate(
        [np.zeros(g_width, dtype=np.int64), np.full(g_width, 100, dtype=np.int64)]
    )
    metad_eq = _make_synthetic_metad(snaps_eq, steps_eq, pts_both, cv_steps_both, bias_factor=gamma)
    _, lw_eq = tiwary_parrinello_reweight(metad_eq, kbt=kbt, bias_factor=gamma)
    # Multiplying biased density by exp(lw_eq) recovers exact unbiased density p_0(s).
    combined_density = np.concatenate([0.5 * p_biased_1, 0.5 * p_biased_2]) * np.exp(lw_eq)
    combined_density /= combined_density.sum()
    recovered_p0 = combined_density[:g_width] + combined_density[g_width:]
    exact_p0 = np.exp(-beta * true_f)
    exact_p0 /= exact_p0.sum()
    np.testing.assert_allclose(recovered_p0, exact_p0, atol=1e-12)


def test_metadynamics_time_sliced_convergence_rmse_drop_and_transitions():
    """Verify time-sliced RMSE drops to 0 and tracks basin Delta F and transitions."""

    kbt = BOLTZMANN_CONSTANT_KJ_MOL_K * 300.0
    beta = 1.0 / kbt
    gamma = 6.0
    g_width = 24
    axis = np.linspace(-np.pi, np.pi, g_width, endpoint=False)
    phi_g, psi_g = np.meshgrid(axis, axis, indexing="ij")
    true_f = _two_basin_potential(phi_g, psi_g, kbt)
    true_f -= float(np.min(true_f))
    v_target = -(1.0 - 1.0 / gamma) * true_f

    # Reference PMF on a 12x12 grid evaluated from the exact analytic potential.
    n_bins = 12
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    c_phi, c_psi = np.meshgrid(centers, centers, indexing="ij")
    ref_fe = _two_basin_potential(c_phi, c_psi, kbt)
    ref_fe -= float(np.min(ref_fe))
    r_flat = int(np.argmin(ref_fe))
    ref_pmf = PMF2DResult(
        phi_edges=edges,
        psi_edges=edges,
        phi_centers=centers,
        psi_centers=centers,
        free_energy=ref_fe,
        uncertainty=np.zeros_like(ref_fe),
        counts=np.ones((n_bins, n_bins), dtype=np.int64),
        neff=np.ones((n_bins, n_bins), dtype=np.float64),
        ref_bin=(r_flat // n_bins, r_flat % n_bins),
        kbt=kbt,
        window_histograms=None,
    )

    # Snapshots converge linearly from 0 -> 100% of v_target.
    fractions = np.array([0.0, 0.35, 0.75, 1.0], dtype=np.float64)
    snapshots = np.stack([frac * v_target for frac in fractions], axis=0)
    snap_steps = np.array([0, 100, 200, 300], dtype=np.int64)

    # CV trajectory makes 1 crossing before step 100, 2 more before step 200, 2 more before 300.
    cv_steps = np.array([0, 50, 90, 120, 180, 220, 280], dtype=np.int64)
    cv_traj = np.array(
        [
            [-1.5, -1.5],  # A
            [0.0, 0.0],    # transition
            [1.5, 1.5],    # B (crossing 1 at step 90)
            [-1.5, -1.5],  # A (crossing 2 at step 120)
            [1.5, 1.5],    # B (crossing 3 at step 180)
            [-1.5, -1.5],  # A (crossing 4 at step 220)
            [1.5, 1.5],    # B (crossing 5 at step 280)
        ],
        dtype=np.float64,
    )
    metad = _make_synthetic_metad(snapshots, snap_steps, cv_traj, cv_steps, bias_factor=gamma)

    basin_a = lambda xy: (xy[:, 0] < -0.5) & (xy[:, 1] < -0.5)  # noqa: E731
    basin_b = lambda xy: (xy[:, 0] > 0.5) & (xy[:, 1] > 0.5)  # noqa: E731

    conv = metadynamics_time_sliced_convergence(
        metad,
        ref_pmf,
        basin_a_fn=basin_a,
        basin_b_fn=basin_b,
        max_free_energy=25.0,
    )
    assert isinstance(conv, TimeSlicedConvergenceResult)
    assert conv.delta_f is not None
    assert conv.n_transitions is not None
    for arr in (conv.snapshot_steps, conv.rmse, conv.pearson_r, conv.delta_f, conv.n_transitions):
        _assert_readonly(arr)

    assert conv.snapshot_steps.tolist() == [0, 100, 200, 300]
    assert np.isnan(conv.pearson_r[0])
    assert conv.rmse[0] > 1.0
    assert np.all(np.diff(conv.rmse) < 0.0)
    assert conv.rmse[-1] < 1e-3
    assert conv.pearson_r[-1] > 0.99999
    assert conv.n_transitions.tolist() == [0, 1, 3, 5]

    # Exact basin Delta F on the metadynamics grid at the final converged snapshot.
    grid_pts = np.column_stack([phi_g.ravel(), psi_g.ravel()])
    mask_a_grid = basin_a(grid_pts)
    mask_b_grid = basin_b(grid_pts)
    expected_df = -kbt * (
        float(logsumexp(-beta * true_f.ravel()[mask_b_grid]))
        - float(logsumexp(-beta * true_f.ravel()[mask_a_grid]))
    )
    assert conv.delta_f[-1] == pytest.approx(expected_df, abs=1e-12)

    # Without basin functions, delta_f and n_transitions are None.
    conv_no_basins = metadynamics_time_sliced_convergence(metad, ref_pmf)
    assert conv_no_basins.delta_f is None
    assert conv_no_basins.n_transitions is None
    np.testing.assert_allclose(conv_no_basins.rmse, conv.rmse, atol=1e-13)

    # 2D Tiwary-Parrinello shift invariance across time-interpolated frames.
    c2d, lw2d = tiwary_parrinello_reweight(metad, kbt=kbt, bias_factor=gamma)
    shifts_2d = np.array([5.0, -12.0, 24.5, 88.0], dtype=np.float64)
    metad_2d_shifted = _make_synthetic_metad(
        snapshots + shifts_2d[:, None, None],
        snap_steps,
        cv_traj,
        cv_steps,
        bias_factor=gamma,
    )
    c2d_s, lw2d_s = tiwary_parrinello_reweight(metad_2d_shifted, kbt=kbt, bias_factor=gamma)
    np.testing.assert_allclose(c2d_s, c2d + shifts_2d, atol=1e-11)
    np.testing.assert_allclose(lw2d_s, lw2d, atol=1e-11)

    # Empty reference PMF returns NaN RMSE and Pearson r cleanly without warnings.
    empty_pmf = PMF2DResult(
        phi_edges=edges,
        psi_edges=edges,
        phi_centers=centers,
        psi_centers=centers,
        free_energy=np.full((n_bins, n_bins), np.nan),
        uncertainty=np.full((n_bins, n_bins), np.nan),
        counts=np.zeros((n_bins, n_bins), dtype=np.int64),
        neff=np.zeros((n_bins, n_bins), dtype=np.float64),
        ref_bin=(0, 0),
        kbt=kbt,
        window_histograms=None,
    )
    conv_empty = metadynamics_time_sliced_convergence(metad, empty_pmf)
    assert np.all(np.isnan(conv_empty.rmse))
    assert np.all(np.isnan(conv_empty.pearson_r))


def test_analysis_strict_input_validation():
    """Reject booleans, NaNs, Infs, invalid bias_factor, and mismatched shapes."""

    n_k = np.array([6, 6], dtype=np.int64)
    u_kn = np.vstack([np.linspace(0.0, 1.0, 12), np.linspace(1.0, 0.0, 12)])
    cv_2d = np.column_stack([np.linspace(-2.0, 2.0, 12), np.linspace(-1.0, 1.0, 12)])
    obs = np.linspace(0.0, 5.0, 12)
    mbar = solve_mbar(u_kn, n_k, tol=1e-12)
    pmf = pmf_2d_from_mbar(cv_2d, mbar, u_kn, n_k, bins=4, kbt=2.5)

    # Booleans rejected across numeric inputs and options.
    with pytest.raises(ValueError, match="real numeric"):
        bin_expectation_2d_from_mbar(np.ones(12, dtype=bool), cv_2d, mbar, u_kn, n_k)
    with pytest.raises(ValueError, match="real numeric"):
        bin_expectation_2d_from_mbar(obs, cv_2d, mbar, np.ones((2, 12), dtype=bool), n_k)
    with pytest.raises(ValueError, match="bins"):
        bin_expectation_2d_from_mbar(obs, cv_2d, mbar, u_kn, n_k, bins=True)
    with pytest.raises(ValueError, match="real numeric"):
        bin_expectation_2d_from_mbar(obs, cv_2d, mbar, u_kn, n_k, statistical_inefficiencies=True)

    # NaN / Inf / shape mismatch in bin_expectation_2d_from_mbar.
    bad_obs = obs.copy()
    bad_obs[3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        bin_expectation_2d_from_mbar(bad_obs, cv_2d, mbar, u_kn, n_k)
    with pytest.raises(ValueError, match="shape"):
        bin_expectation_2d_from_mbar(obs[:10], cv_2d, mbar, u_kn, n_k)
    with pytest.raises(ValueError, match="pmf.phi_edges"):
        bin_expectation_2d_from_mbar(obs, cv_2d, mbar, u_kn, n_k, bins=6, pmf=pmf)

    # basin_free_energy_difference validation.
    mask_a = np.arange(12) < 6
    mask_b = np.arange(12) >= 6
    with pytest.raises(ValueError, match="real scalar"):
        basin_free_energy_difference(mbar, u_kn, n_k, mask_a=mask_a, mask_b=mask_b, kbt=True)
    with pytest.raises(ValueError, match="positive"):
        basin_free_energy_difference(mbar, u_kn, n_k, mask_a=mask_a, mask_b=mask_b, kbt=0.0)
    with pytest.raises(ValueError, match="boolean"):
        basin_free_energy_difference(
            mbar, u_kn, n_k, mask_a=mask_a.astype(int), mask_b=mask_b, kbt=2.5
        )
    with pytest.raises(ValueError, match="at least one"):
        basin_free_energy_difference(
            mbar, u_kn, n_k, mask_a=np.zeros(12, dtype=bool), mask_b=mask_b, kbt=2.5
        )

    # sample_bin_microstates validation.
    pos = np.zeros((12, 4, 3), dtype=np.float64)
    lw = np.zeros(12, dtype=np.float64)
    with pytest.raises(ValueError, match="integer"):
        sample_bin_microstates(
            cv_2d, lw, pos, bin_bounds=((-3.0, 3.0), (-3.0, 3.0)), max_frames=True
        )
    with pytest.raises(ValueError, match="unique"):
        sample_bin_microstates(
            cv_2d, lw, pos, bin_bounds=((-3.0, 3.0), (-3.0, 3.0)), align_indices=[0, 0, 1]
        )
    bad_lw = lw.copy()
    bad_lw[0] = -np.inf
    with pytest.raises(ValueError, match="finite"):
        sample_bin_microstates(cv_2d, bad_lw, pos, bin_bounds=((-3.0, 3.0), (-3.0, 3.0)))

    # count_basin_transitions validation.
    with pytest.raises(ValueError, match="disjoint"):
        count_basin_transitions(
            np.array([0.0, 1.0]), lambda x: np.ones(2, dtype=bool), lambda x: np.ones(2, dtype=bool)
        )
    with pytest.raises(ValueError, match="finite"):
        count_basin_transitions(
            np.array([0.0, np.nan]), lambda x: x < 0.0, lambda x: x > 0.0
        )

    # tiwary_parrinello_reweight and metadynamics_time_sliced_convergence validation.
    snaps = np.zeros((2, 8, 8), dtype=np.float64)
    metad = _make_synthetic_metad(
        snaps, np.array([0, 10]), np.zeros((3, 2)), np.array([0, 5, 10]), bias_factor=5.0
    )
    for bad_gamma in (1.0, 0.5, -2.0, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="bias_factor"):
            tiwary_parrinello_reweight(metad, kbt=2.5, bias_factor=bad_gamma)
    with pytest.raises(ValueError, match="real scalar"):
        tiwary_parrinello_reweight(metad, kbt=True, bias_factor=5.0)
    with pytest.raises(ValueError, match="both be provided or both be None"):
        metadynamics_time_sliced_convergence(metad, pmf, basin_a_fn=lambda x: x[:, 0] < 0)


def test_neutral_bundle_schema_analysis_section_and_runner_helpers(tmp_path):
    """Verify neutral bundle schema, analysis.npz verification, and renamed runner helpers."""

    assert ENHANCED_SAMPLING_BUNDLE_SCHEMA == "mlx-atomistic.enhanced-sampling.v1"

    bundle_dir = tmp_path / "neutral_bundle"
    write_enhanced_sampling_bundle(
        bundle_dir,
        metadata={"system": "toy", "preset": "smoke"},
        analysis={
            "solute_energy_mean_kj_mol": np.array([[1.0, 2.0]], dtype=np.float64),
            "minus_ts_kj_mol": np.array([[0.0, -0.5]], dtype=np.float64),
        },
    )
    manifest = verify_enhanced_sampling_bundle(bundle_dir)
    assert manifest["schema"] == "mlx-atomistic.enhanced-sampling.v1"
    assert set(manifest["artifacts"]) == {"analysis.npz"}

    bad_analysis_dir = tmp_path / "bad_analysis_bundle"
    with pytest.raises(ValueError, match="analysis must be a mapping"):
        write_enhanced_sampling_bundle(
            bad_analysis_dir,
            metadata={"system": "toy"},
            analysis=[1, 2, 3],  # type: ignore[arg-type]
        )
    assert not bad_analysis_dir.exists()

    # Verify renamed runner module loads cleanly and exposes neutral presets and solute helpers.
    runner_path = (
        Path(__file__).resolve().parent.parent
        / "scripts"
        / "run_alanine_dipeptide_enhanced_sampling.py"
    )
    spec = importlib.util.spec_from_file_location(
        "run_alanine_dipeptide_enhanced_sampling_test",
        runner_path,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)

    assert set(module.PRESETS) == {"smoke", "production"}
    assert module.PRESETS["smoke"].umbrella_warmin_steps > 0
    assert module.PRESETS["production"].umbrella_warmin_steps > 0

    # Verify PBC solute unwrapping repairs a molecule split across a cubic box boundary.
    cell = Cell.cubic(20.0)
    broken = np.zeros((1, 25, 3), dtype=np.float32)
    broken[0, 0] = [19.6, 1.0, 1.0]
    broken[0, 1] = [0.4, 1.0, 1.0]  # 0.8 A away across PBC seam, 19.2 A raw
    unwrapped = module._unwrap_solute_positions(broken, cell, solute_atom_count=22)
    assert unwrapped.shape == (1, 22, 3)
    assert float(unwrapped[0, 1, 0] - unwrapped[0, 0, 0]) == pytest.approx(0.8, abs=1e-5)

    # Verify thermalized 300 K velocity initialization and solute energy evaluation on obc2.
    prepared, system, terms, constraints, _, _ = module._load_system("obc2")
    pos0 = mx.array(prepared.positions, dtype=mx.float32)
    masses = mx.array(prepared.masses, dtype=mx.float32)
    vel0 = module._initial_thermal_velocities(
        pos0,
        masses,
        temperature_k=300.0,
        cell=system.cell,
        constraints=constraints,
        seed=7,
    )
    assert float(mx.max(mx.abs(vel0))) > 0.1
    solute_terms = module._load_solute_energy_terms("obc2", terms)
    solute_energies = module._evaluate_solute_potential_energies(
        np.asarray(pos0, dtype=np.float32)[None, :, :],
        solute_terms,
    )
    assert solute_energies.shape == (1,)
    assert np.isfinite(solute_energies[0])


def test_bin_expectation_without_pmf_singleton_bin_and_unsampled_state():
    """Verify pmf=None mode, non-periodic ranges, singleton bins, and unsampled states."""

    n_k = np.array([0, 4, 4], dtype=np.int64)
    cv_2d = np.array(
        [
            [0.25, 0.25],
            [0.75, 0.25],
            [0.25, 0.75],
            [0.75, 0.75],
            [1.25, 0.25],
            [1.75, 0.25],
            [1.25, 0.75],
            [3.50, 0.50],  # Outside ranges=((0, 2), (0, 1))
        ],
        dtype=np.float64,
    )
    u_kn = np.vstack(
        [
            0.5 * (cv_2d[:, 0] - 0.0) ** 2,
            0.5 * (cv_2d[:, 0] - 0.5) ** 2,
            0.5 * (cv_2d[:, 0] - 1.5) ** 2,
        ]
    )
    obs = np.linspace(1.0, 8.0, 8)
    mbar = solve_mbar(u_kn, n_k, tol=1e-12)
    res = bin_expectation_2d_from_mbar(
        obs,
        cv_2d,
        mbar,
        u_kn,
        n_k,
        bins=(2, 2),
        ranges=((0.0, 2.0), (0.0, 1.0)),
        statistical_inefficiencies=np.array([9.0, 4.0, 4.0]),
        pmf=None,
    )
    assert res.minus_ts is None
    assert res.minus_ts_uncertainty is None
    assert int(np.sum(res.counts)) == 7
    # Bin (1, 1) holds a single sample -> zero intra-bin observable spread.
    assert res.counts[1, 1] == 1
    assert res.mean[1, 1] == pytest.approx(obs[6], abs=1e-12)
    assert res.uncertainty[1, 1] == 0.0
    # Sampled g_k are uniform (= 4.0), so SE scales by 2.0 despite unsampled state 0 having g=9.
    res_iid = bin_expectation_2d_from_mbar(
        obs,
        cv_2d,
        mbar,
        u_kn,
        n_k,
        bins=(2, 2),
        ranges=((0.0, 2.0), (0.0, 1.0)),
        pmf=None,
    )
    occ = res.counts > 0
    np.testing.assert_allclose(res.uncertainty[occ], 2.0 * res_iid.uncertainty[occ], atol=1e-12)


def test_tiwary_parrinello_reweight_refuses_two_endpoint_intervening_history_and_keeps_controls():
    """Verify two-endpoint refusal with intervening deposits and interior frames."""

    import math
    from types import SimpleNamespace

    rng = np.random.default_rng(42)
    grid_n = 64
    edges = np.linspace(-np.pi, np.pi, grid_n + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    kbt = 2.5
    gamma = 5.0
    sigma = 0.35
    h0 = 0.8
    n_deposits = 80
    pace = 10
    n_steps = n_deposits * pace

    v_grid = np.zeros(grid_n, dtype=np.float64)
    exact_snaps = [v_grid.copy()]
    exact_snap_steps = [0]
    cv_steps_list: list[int] = []
    cv_vals_list: list[list[float]] = []
    hill_steps_list: list[int] = []
    hill_centers_list: list[list[float]] = []
    hill_heights_list: list[float] = []
    hill_sigmas_list: list[list[float]] = []

    for dep in range(1, n_deposits + 1):
        for sub in range(pace):
            step = (dep - 1) * pace + sub
            mean_phi = -0.5 * np.pi if dep <= 35 else 0.5 * np.pi
            phi = float(np.clip(mean_phi + rng.normal(0.0, 0.25), -np.pi + 1e-3, np.pi - 1e-3))
            cv_steps_list.append(step)
            cv_vals_list.append([phi])
        step_dep = dep * pace
        phi_dep = cv_vals_list[-1][0]
        dphi = np.angle(np.exp(1j * (centers - phi_dep)))
        v_at_s = float(v_grid[int(np.argmin(np.abs(dphi)))])
        h_eff = h0 * math.exp(-v_at_s / (kbt * (gamma - 1.0)))
        v_grid = v_grid + h_eff * np.exp(-0.5 * (dphi / sigma) ** 2)
        hill_steps_list.append(step_dep)
        hill_centers_list.append([phi_dep])
        hill_heights_list.append(h_eff)
        hill_sigmas_list.append([sigma])
        exact_snaps.append(v_grid.copy())
        exact_snap_steps.append(step_dep)

    cv_steps_list.append(n_steps)
    cv_vals_list.append([0.5 * np.pi])
    cv_steps = np.asarray(cv_steps_list, dtype=np.int64)
    cv_vals = np.asarray(cv_vals_list, dtype=np.float64)
    hill_steps = np.asarray(hill_steps_list, dtype=np.int64)

    def make_result(
        snap_indices: list[int],
        *,
        hills: np.ndarray = hill_steps,
        frame_steps: np.ndarray = cv_steps,
        frame_vals: np.ndarray = cv_vals,
    ) -> MetadynamicsResult:
        snaps = np.stack([exact_snaps[i] for i in snap_indices], axis=0)
        s_steps = np.asarray([exact_snap_steps[i] for i in snap_indices], dtype=np.int64)
        n_h = int(hills.size)
        return MetadynamicsResult(
            result=SimpleNamespace(),  # type: ignore[arg-type]
            bias=SimpleNamespace(bias_factor=gamma),  # type: ignore[arg-type]
            cv_steps=frame_steps,
            cv_time=frame_steps.astype(np.float64),
            cv_trajectory=frame_vals,
            hill_steps=hills,
            hill_time=hills.astype(np.float64),
            hill_centers=np.asarray(hill_centers_list[:n_h], dtype=np.float64).reshape(n_h, 1),
            hill_heights=np.asarray(hill_heights_list[:n_h], dtype=np.float64),
            hill_sigmas=np.asarray(hill_sigmas_list[:n_h], dtype=np.float64).reshape(n_h, 1),
            bias_snapshot_steps=s_steps,
            bias_snapshot_time=s_steps.astype(np.float64),
            bias_snapshots=snaps,
            grid_edges=(edges,),
            grid_centers=(centers,),
            final_bias_grid=v_grid.copy(),
            estimated_free_energy=-(gamma / (gamma - 1.0)) * v_grid,
        )

    # 1. Two endpoint snapshots with intervening hills and interior frames fail explicitly.
    two_snap = make_result([0, len(exact_snaps) - 1])
    with pytest.raises(ValueError, match="grid_snapshot_interval"):
        tiwary_parrinello_reweight(two_snap, kbt=kbt, bias_factor=gamma)

    # 2. Dense intermediate snapshots agree closely with exact per-deposit reweighting.
    exact_res = make_result(list(range(len(exact_snaps))))
    dense_res = make_result(
        sorted(set(list(range(0, len(exact_snaps), 8)) + [len(exact_snaps) - 1]))
    )
    _, lw_exact = tiwary_parrinello_reweight(exact_res, kbt=kbt, bias_factor=gamma)
    _, lw_dense = tiwary_parrinello_reweight(dense_res, kbt=kbt, bias_factor=gamma)
    in_b = cv_vals[:, 0] > 0.0
    pb_exact = float(np.sum(np.exp(lw_exact)[in_b]))
    pb_dense = float(np.sum(np.exp(lw_dense)[in_b]))
    df_exact = -kbt * math.log(pb_exact / (1.0 - pb_exact))
    df_dense = -kbt * math.log(pb_dense / (1.0 - pb_dense))
    assert abs(df_dense - df_exact) < 0.1

    # 3. Valid controls remain accepted: two snapshots with no intervening hills, and
    #    two snapshots with intervening hills when CV frames lie strictly at endpoints.
    no_hills = make_result([0, len(exact_snaps) - 1], hills=np.empty((0,), dtype=np.int64))
    c_nh, lw_nh = tiwary_parrinello_reweight(no_hills, kbt=kbt, bias_factor=gamma)
    assert c_nh.shape == (2,) and lw_nh.shape == (cv_steps.shape[0],)

    endpoint_mask = (cv_steps == 0) | (cv_steps == n_steps)
    endpoint_only = make_result(
        [0, len(exact_snaps) - 1],
        frame_steps=cv_steps[endpoint_mask],
        frame_vals=cv_vals[endpoint_mask],
    )
    c_ep, lw_ep = tiwary_parrinello_reweight(endpoint_only, kbt=kbt, bias_factor=gamma)
    assert c_ep.shape == (2,) and lw_ep.shape == (int(np.sum(endpoint_mask)),)


def test_tiwary_parrinello_reweight_bounds_spline_cache_and_checks_bias_params(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify 2-snapshot spline cache bound, exact parity, and fail-closed parameter checks."""

    import weakref
    from types import SimpleNamespace

    import mlx_atomistic.enhanced_sampling.analysis as es_analysis
    import mlx_atomistic.enhanced_sampling.metadynamics as es_meta

    class _TrackedCoeffs(np.ndarray):
        """Weak-referenceable ndarray view to observe live spline cache residency."""

    temp = 300.0
    kbt = BOLTZMANN_CONSTANT_KJ_MOL_K * temp
    gamma = 5.0
    g_width = 16
    grid = np.linspace(-np.pi, np.pi, g_width, endpoint=False)
    n_snaps = 7
    snapshots = np.stack(
        [0.4 * (k + 1) * np.cos(grid + 0.3 * k) for k in range(n_snaps)],
        axis=0,
    )
    snap_steps = np.arange(n_snaps, dtype=np.int64) * 10
    cv_steps = np.array([0, 5, 12, 24, 37, 45, 51, 60], dtype=np.int64)
    cv_traj = np.linspace(-2.0, 2.0, cv_steps.size)[:, None]
    metad = _make_synthetic_metad(
        snapshots, snap_steps, cv_traj, cv_steps, bias_factor=gamma, temperature=temp
    )

    real_coeffs = es_analysis._snapshot_spline_coeffs
    real_eval = es_meta._eval_periodic_spline_np
    weak_refs: list[weakref.ref[_TrackedCoeffs]] = []
    peak_cache_entries = 0
    coeff_calls = 0

    def _live_cached_arrays() -> int:
        return sum(ref() is not None for ref in weak_refs)

    def _tracked_coeffs(snapshot: np.ndarray) -> np.ndarray:
        nonlocal coeff_calls
        coeff_calls += 1
        arr = real_coeffs(snapshot).view(_TrackedCoeffs)
        weak_refs.append(weakref.ref(arr))
        return arr

    def _tracked_eval(
        coeffs: np.ndarray, points: np.ndarray, widths: tuple[int, ...]
    ) -> np.ndarray:
        nonlocal peak_cache_entries
        peak_cache_entries = max(peak_cache_entries, _live_cached_arrays())
        return real_eval(coeffs, points, widths)

    monkeypatch.setattr(es_analysis, "_snapshot_spline_coeffs", _tracked_coeffs)
    monkeypatch.setattr(es_meta, "_eval_periodic_spline_np", _tracked_eval)

    c_t, log_w = tiwary_parrinello_reweight(metad, kbt=kbt, bias_factor=gamma)
    assert coeff_calls == n_snaps
    assert peak_cache_entries == 2
    assert _live_cached_arrays() == 0

    # Non-contiguous snapshot intervals also bound residency to 2 and skip unused grids.
    weak_refs.clear()
    peak_cache_entries = 0
    coeff_calls = 0
    gap_steps = np.array([0, 5, 35, 45, 60], dtype=np.int64)
    gap_traj = np.linspace(-1.5, 1.5, gap_steps.size)[:, None]
    metad_gap = _make_synthetic_metad(
        snapshots, snap_steps, gap_traj, gap_steps, bias_factor=gamma, temperature=temp
    )
    _, log_w_gap = tiwary_parrinello_reweight(metad_gap, kbt=kbt, bias_factor=gamma)
    assert log_w_gap.shape == (gap_steps.size,)
    assert coeff_calls == n_snaps - 1
    assert peak_cache_entries == 2
    assert _live_cached_arrays() == 0

    # Exact parity against direct per-snapshot spline evaluation without caching.
    beta = 1.0 / kbt
    direct_v = np.empty(cv_steps.size, dtype=np.float64)
    direct_c = np.empty(cv_steps.size, dtype=np.float64)
    for i, step in enumerate(cv_steps.tolist()):
        left = int(np.clip(np.searchsorted(snap_steps, step, side="right") - 1, 0, n_snaps - 1))
        vl = real_eval(real_coeffs(snapshots[left]), cv_traj[i : i + 1], (g_width,))[0]
        if left >= n_snaps - 1:
            direct_v[i] = vl
            direct_c[i] = c_t[left]
        else:
            frac = float((step - snap_steps[left]) / (snap_steps[left + 1] - snap_steps[left]))
            vr = real_eval(real_coeffs(snapshots[left + 1]), cv_traj[i : i + 1], (g_width,))[0]
            direct_v[i] = (1.0 - frac) * vl + frac * vr
            direct_c[i] = (1.0 - frac) * c_t[left] + frac * c_t[left + 1]
    raw_expected = beta * (direct_v - direct_c)
    expected_log_w = raw_expected - float(logsumexp(raw_expected))
    np.testing.assert_allclose(log_w, expected_log_w, rtol=0.0, atol=1e-14)

    # Parameter mismatch discriminators and matched controls.
    with pytest.raises(ValueError, match="bias_factor"):
        tiwary_parrinello_reweight(metad, kbt=kbt, bias_factor=gamma + 0.1)
    with pytest.raises(ValueError, match="kbt"):
        tiwary_parrinello_reweight(metad, kbt=kbt * 1.1, bias_factor=gamma)

    mock_only_gamma = MetadynamicsResult(
        result=SimpleNamespace(),  # type: ignore[arg-type]
        bias=SimpleNamespace(bias_factor=gamma),  # type: ignore[arg-type]
        cv_steps=metad.cv_steps,
        cv_time=metad.cv_time,
        cv_trajectory=metad.cv_trajectory,
        hill_steps=metad.hill_steps,
        hill_time=metad.hill_time,
        hill_centers=metad.hill_centers,
        hill_heights=metad.hill_heights,
        hill_sigmas=metad.hill_sigmas,
        bias_snapshot_steps=metad.bias_snapshot_steps,
        bias_snapshot_time=metad.bias_snapshot_time,
        bias_snapshots=metad.bias_snapshots,
        grid_edges=metad.grid_edges,
        grid_centers=metad.grid_centers,
        final_bias_grid=metad.final_bias_grid,
        estimated_free_energy=metad.estimated_free_energy,
    )
    _, lw_mock = tiwary_parrinello_reweight(mock_only_gamma, kbt=kbt * 1.2, bias_factor=gamma)
    assert lw_mock.shape == (cv_steps.size,)
    with pytest.raises(ValueError, match="bias_factor"):
        tiwary_parrinello_reweight(mock_only_gamma, kbt=kbt, bias_factor=gamma + 0.1)

    mock_bad_kb = MetadynamicsResult(
        result=SimpleNamespace(),  # type: ignore[arg-type]
        bias=SimpleNamespace(
            bias_factor=gamma,
            boltzmann_constant=float("nan"),
            temperature=temp,
        ),  # type: ignore[arg-type]
        cv_steps=metad.cv_steps,
        cv_time=metad.cv_time,
        cv_trajectory=metad.cv_trajectory,
        hill_steps=metad.hill_steps,
        hill_time=metad.hill_time,
        hill_centers=metad.hill_centers,
        hill_heights=metad.hill_heights,
        hill_sigmas=metad.hill_sigmas,
        bias_snapshot_steps=metad.bias_snapshot_steps,
        bias_snapshot_time=metad.bias_snapshot_time,
        bias_snapshots=metad.bias_snapshots,
        grid_edges=metad.grid_edges,
        grid_centers=metad.grid_centers,
        final_bias_grid=metad.final_bias_grid,
        estimated_free_energy=metad.estimated_free_energy,
    )
    with pytest.raises(ValueError, match="boltzmann_constant"):
        tiwary_parrinello_reweight(mock_bad_kb, kbt=kbt, bias_factor=gamma)

    mock_partial_thermal = MetadynamicsResult(
        result=SimpleNamespace(),  # type: ignore[arg-type]
        bias=SimpleNamespace(
            bias_factor=gamma,
            boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
        ),  # type: ignore[arg-type]
        cv_steps=metad.cv_steps,
        cv_time=metad.cv_time,
        cv_trajectory=metad.cv_trajectory,
        hill_steps=metad.hill_steps,
        hill_time=metad.hill_time,
        hill_centers=metad.hill_centers,
        hill_heights=metad.hill_heights,
        hill_sigmas=metad.hill_sigmas,
        bias_snapshot_steps=metad.bias_snapshot_steps,
        bias_snapshot_time=metad.bias_snapshot_time,
        bias_snapshots=metad.bias_snapshots,
        grid_edges=metad.grid_edges,
        grid_centers=metad.grid_centers,
        final_bias_grid=metad.final_bias_grid,
        estimated_free_energy=metad.estimated_free_energy,
    )
    with pytest.raises(ValueError, match="temperature"):
        tiwary_parrinello_reweight(mock_partial_thermal, kbt=kbt, bias_factor=gamma)


def test_metadynamics_time_sliced_convergence_rejects_mismatched_kbt():
    """Require reference_pmf.kbt to match metad.bias thermal energy within rtol=1e-6."""

    from types import SimpleNamespace

    temp = 300.0
    kbt = BOLTZMANN_CONSTANT_KJ_MOL_K * temp
    gamma = 6.0
    snaps = np.zeros((2, 8, 8), dtype=np.float64)
    metad = _make_synthetic_metad(
        snaps,
        np.array([0, 10]),
        np.zeros((3, 2)),
        np.array([0, 5, 10]),
        bias_factor=gamma,
        temperature=temp,
    )
    edges = np.linspace(-np.pi, np.pi, 5)
    centers = 0.5 * (edges[:-1] + edges[1:])

    def _pmf(pmf_kbt: float) -> PMF2DResult:
        return PMF2DResult(
            phi_edges=edges,
            psi_edges=edges,
            phi_centers=centers,
            psi_centers=centers,
            free_energy=np.zeros((4, 4), dtype=np.float64),
            uncertainty=np.zeros((4, 4), dtype=np.float64),
            counts=np.ones((4, 4), dtype=np.int64),
            neff=np.ones((4, 4), dtype=np.float64),
            ref_bin=(0, 0),
            kbt=pmf_kbt,
            window_histograms=None,
        )

    # Matching kbt and just-inside rtol=1e-6 pass.
    res_ok = metadynamics_time_sliced_convergence(metad, _pmf(kbt * (1.0 + 5e-7)))
    assert res_ok.snapshot_steps.tolist() == [0, 10]

    # kcal/mol vs kJ/mol or wrong temperature fails closed.
    for bad_kbt in (0.001987204 * temp, kbt * 1.01, kbt * (1.0 + 2e-6)):
        with pytest.raises(ValueError, match="does not match"):
            metadynamics_time_sliced_convergence(metad, _pmf(bad_kbt))

    # Missing thermal metadata on metad.bias fails closed.
    mock_missing = MetadynamicsResult(
        result=SimpleNamespace(),  # type: ignore[arg-type]
        bias=SimpleNamespace(bias_factor=gamma),  # type: ignore[arg-type]
        cv_steps=metad.cv_steps,
        cv_time=metad.cv_time,
        cv_trajectory=metad.cv_trajectory,
        hill_steps=metad.hill_steps,
        hill_time=metad.hill_time,
        hill_centers=metad.hill_centers,
        hill_heights=metad.hill_heights,
        hill_sigmas=metad.hill_sigmas,
        bias_snapshot_steps=metad.bias_snapshot_steps,
        bias_snapshot_time=metad.bias_snapshot_time,
        bias_snapshots=metad.bias_snapshots,
        grid_edges=metad.grid_edges,
        grid_centers=metad.grid_centers,
        final_bias_grid=metad.final_bias_grid,
        estimated_free_energy=metad.estimated_free_energy,
    )
    with pytest.raises(ValueError, match="boltzmann_constant"):
        metadynamics_time_sliced_convergence(mock_missing, _pmf(kbt))
