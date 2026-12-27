"""Tests for MBAR identifiability enforcement and explicit target potentials."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.enhanced_sampling.alchemical import assemble_abfe_cycle
from mlx_atomistic.enhanced_sampling.analysis import (
    basin_free_energy_difference,
    bin_expectation_2d_from_mbar,
)
from mlx_atomistic.enhanced_sampling.mbar import (
    MBARResult,
    pmf_1d_from_mbar,
    pmf_2d_from_mbar,
    solve_mbar,
)


def _two_window_barrier_problem(b: float) -> tuple[np.ndarray, np.ndarray]:
    u_kn = np.array([[0.0, 0.0, b, b], [b, b, 0.0, 0.0]], dtype=np.float64)
    n_k = np.array([2, 2], dtype=np.int64)
    return u_kn, n_k


def _constant_leg() -> tuple[np.ndarray, np.ndarray]:
    u_kn = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=np.float64)
    n_k = np.array([2, 2], dtype=np.int64)
    return u_kn, n_k


def test_barrier_control_matches_woodbury_cutoff_and_keeps_raw_diagnostics():
    sol_u, sol_n = _constant_leg()
    cv_1d = np.array([0.2, 0.3, 0.7, 0.8], dtype=np.float64)
    cv_2d = np.array([[-1.0, 0.0], [-0.9, 0.0], [1.0, 0.0], [1.1, 0.0]], dtype=np.float64)
    obs = np.array([1.0, 2.0, 10.0, 11.0], dtype=np.float64)
    mask_a = np.array([True, True, False, False], dtype=np.bool_)
    mask_b = ~mask_a

    # Resolved cases (above the Woodbury null cutoff 2 * 1e-10 = 2e-10) succeed unchanged.
    for b, expected_se in ((4.0, 3.62686), (20.0, 11013.23), (23.5, 63376.79)):
        u_kn, n_k = _two_window_barrier_problem(b)
        mbar = solve_mbar(u_kn, n_k)
        assert mbar.converged
        assert mbar.n_sampled_states == 2
        assert mbar.overlap_null_modes == 1
        assert mbar.overlap_connected
        assert mbar.supports_estimate

        cycle = assemble_abfe_cycle(
            u_kn,
            n_k,
            sol_u,
            sol_n,
            restraint_correction_kj_mol=0.0,
            kbt=1.0,
        )
        assert cycle.delta_g_bind == pytest.approx(1.0, abs=1e-10)
        assert cycle.uncertainty == pytest.approx(expected_se, rel=1e-4)

        pmf1 = pmf_1d_from_mbar(cv_1d, mbar, u_kn, n_k, bins=2, range_bounds=(0.0, 1.0), kbt=1.0)
        pmf2 = pmf_2d_from_mbar(cv_2d, mbar, u_kn, n_k, bins=2, kbt=1.0)
        df, se = basin_free_energy_difference(
            mbar, u_kn, n_k, mask_a=mask_a, mask_b=mask_b, kbt=1.0
        )
        exp2 = bin_expectation_2d_from_mbar(obs, cv_2d, mbar, u_kn, n_k, bins=2, pmf=pmf2)
        assert np.all(np.isfinite(pmf1.free_energy))
        assert np.isfinite(df) and np.isfinite(se)
        assert exp2.minus_ts is not None

    # Near-null (b=24, 1 - lambda_2 ~ 1.51e-10 <= 2e-10) and disconnected (b=1000):
    # raw solve_mbar stays diagnostic, while all quantitative reporting functions refuse.
    for b in (24.0, 1000.0):
        u_kn, n_k = _two_window_barrier_problem(b)
        mbar = solve_mbar(u_kn, n_k)
        assert mbar.converged
        assert np.all(np.isfinite(mbar.free_energies))
        assert np.all(np.isfinite(mbar.covariance))
        assert mbar.n_sampled_states == 2
        assert mbar.overlap_null_modes == 2
        assert not mbar.overlap_connected
        assert not mbar.supports_estimate

        # Failing leg is explicitly identified for both complex and solvent legs.
        with pytest.raises(ValueError, match="complex leg:.*sampled overlap"):
            assemble_abfe_cycle(
                u_kn,
                n_k,
                sol_u,
                sol_n,
                restraint_correction_kj_mol=0.0,
                kbt=1.0,
            )
        with pytest.raises(ValueError, match="solvent leg:.*sampled overlap"):
            assemble_abfe_cycle(
                sol_u,
                sol_n,
                u_kn,
                n_k,
                restraint_correction_kj_mol=0.0,
                kbt=1.0,
            )

        with pytest.raises(ValueError, match="sampled overlap"):
            pmf_1d_from_mbar(cv_1d, mbar, u_kn, n_k, bins=2, range_bounds=(0.0, 1.0), kbt=1.0)
        with pytest.raises(ValueError, match="sampled overlap"):
            pmf_2d_from_mbar(cv_2d, mbar, u_kn, n_k, bins=2, kbt=1.0)
        with pytest.raises(ValueError, match="sampled overlap"):
            basin_free_energy_difference(mbar, u_kn, n_k, mask_a=mask_a, mask_b=mask_b, kbt=1.0)
        with pytest.raises(ValueError, match="sampled overlap"):
            bin_expectation_2d_from_mbar(obs, cv_2d, mbar, u_kn, n_k, bins=2)


def test_failed_iteration_is_distinguished_from_overlap_null_mode():
    # Well-connected asymmetric problem where zero iterations fail convergence.
    u_kn = np.array([[0.0, 0.0, 0.5, 0.5], [1.5, 1.5, 0.0, 0.0]], dtype=np.float64)
    n_k = np.array([2, 2], dtype=np.int64)
    unconv = solve_mbar(
        u_kn,
        n_k,
        tol=1e-12,
        max_sc_iter=0,
        max_lbfgs_iter=0,
        max_newton_iter=0,
    )
    assert not unconv.converged
    assert unconv.max_gradient > 1e-3
    assert unconv.overlap_null_modes == 1
    assert unconv.overlap_connected
    assert not unconv.supports_estimate

    cv_1d = np.array([0.2, 0.3, 0.7, 0.8], dtype=np.float64)
    cv_2d = np.array([[-1.0, 0.0], [-0.9, 0.0], [1.0, 0.0], [1.1, 0.0]], dtype=np.float64)
    obs = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    mask_a = np.array([True, True, False, False], dtype=np.bool_)
    mask_b = ~mask_a

    with pytest.raises(ValueError, match="did not converge"):
        pmf_1d_from_mbar(cv_1d, unconv, u_kn, n_k, bins=2, range_bounds=(0.0, 1.0), kbt=1.0)
    with pytest.raises(ValueError, match="did not converge"):
        pmf_2d_from_mbar(cv_2d, unconv, u_kn, n_k, bins=2, kbt=1.0)
    with pytest.raises(ValueError, match="did not converge"):
        basin_free_energy_difference(unconv, u_kn, n_k, mask_a=mask_a, mask_b=mask_b, kbt=1.0)
    with pytest.raises(ValueError, match="did not converge"):
        bin_expectation_2d_from_mbar(obs, cv_2d, unconv, u_kn, n_k, bins=2)

    # Validation errors on bad inputs still take precedence with clear messages.
    with pytest.raises(TypeError, match="MBARResult"):
        pmf_2d_from_mbar(cv_2d, "not-mbar", u_kn, n_k, bins=2, kbt=1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kbt"):
        pmf_1d_from_mbar(cv_1d, unconv, u_kn, n_k, bins=2, range_bounds=(0.0, 1.0), kbt=-1.0)


def test_legitimate_one_state_unsampled_and_nonadjacent_connected_cases_succeed():
    # 1. Single sampled state.
    u_one = np.array([[0.0, 0.2, 0.5, 0.8]], dtype=np.float64)
    n_one = np.array([4], dtype=np.int64)
    mbar_one = solve_mbar(u_one, n_one)
    assert mbar_one.converged and mbar_one.overlap_connected and mbar_one.supports_estimate
    assert mbar_one.n_sampled_states == 1
    assert mbar_one.overlap_null_modes == 1
    df_one, se_one = basin_free_energy_difference(
        mbar_one,
        u_one,
        n_one,
        mask_a=np.array([True, True, False, False]),
        mask_b=np.array([False, False, True, True]),
        kbt=1.0,
    )
    assert np.isfinite(df_one) and np.isfinite(se_one)

    # 2. Single sampled state plus unsampled target state.
    u_unsamp = np.array([[0.0, 0.0, 0.0, 0.0], [0.5, 0.5, 1.5, 1.5]], dtype=np.float64)
    n_unsamp = np.array([4, 0], dtype=np.int64)
    mbar_unsamp = solve_mbar(u_unsamp, n_unsamp)
    assert mbar_unsamp.n_sampled_states == 1
    assert mbar_unsamp.overlap_null_modes == 1
    assert mbar_unsamp.supports_estimate

    # 3. Intermediate unsampled row (counts [2, 0, 2], constant rows 0, 3, 1):
    # zero adjacent overlap does not reject a connected sampled graph.
    u_mid = np.array(
        [[0.0, 0.0, 0.0, 0.0], [3.0, 3.0, 3.0, 3.0], [1.0, 1.0, 1.0, 1.0]],
        dtype=np.float64,
    )
    n_mid = np.array([2, 0, 2], dtype=np.int64)
    mbar_mid = solve_mbar(u_mid, n_mid)
    assert mbar_mid.n_sampled_states == 2
    assert mbar_mid.overlap_null_modes == 1
    assert mbar_mid.supports_estimate
    sol_u, sol_n = _constant_leg()
    cycle_mid = assemble_abfe_cycle(
        u_mid,
        n_mid,
        sol_u,
        sol_n,
        restraint_correction_kj_mol=0.0,
        kbt=1.0,
    )
    assert cycle_mid.complex_min_adjacent_overlap == 0.0
    assert cycle_mid.delta_g_complex == pytest.approx(1.0, abs=1e-12)
    assert cycle_mid.delta_g_bind == pytest.approx(0.0, abs=1e-12)

    # 4. Connected nonadjacent sampled graph: state 0 overlaps state 2 (samples 4, 5),
    # state 2 overlaps state 1 (samples 6, 7), while direct overlap O[0, 1] is near zero.
    u_nonadj = np.array(
        [
            [0.0, 0.0, 40.0, 40.0, 0.0, 0.0, 40.0, 40.0],
            [40.0, 40.0, 0.0, 0.0, 40.0, 40.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    n_nonadj = np.array([2, 2, 4], dtype=np.int64)
    mbar_nonadj = solve_mbar(u_nonadj, n_nonadj)
    assert mbar_nonadj.overlap_matrix[0, 1] < 1e-12
    assert mbar_nonadj.overlap_connected and mbar_nonadj.supports_estimate
    cycle_nonadj = assemble_abfe_cycle(
        u_nonadj,
        n_nonadj,
        sol_u,
        sol_n,
        restraint_correction_kj_mol=0.0,
        kbt=1.0,
    )
    assert np.isfinite(cycle_nonadj.delta_g_bind)
    assert np.isfinite(cycle_nonadj.uncertainty)


def test_explicit_target_u_n_nonuniform_and_column_offset_invariance():
    u_base, n_k = _constant_leg()
    mask_a = np.array([True, True, False, False], dtype=np.bool_)
    mask_b = ~mask_a
    cv_1d = np.array([0.2, 0.3, 0.7, 0.8], dtype=np.float64)
    cv_2d = np.array([[-1.0, 0.0], [-0.9, 0.0], [1.0, 0.0], [1.1, 0.0]], dtype=np.float64)
    obs = np.array([2.0, 2.0, 10.0, 10.0], dtype=np.float64)

    # Wiki control: adding common column offsets [0, 0, 8, 8] to u_kn alone shifts
    # zero-target basin contrast from 0 to -8 kBT while keeping state f[1] - f[0] = 1.
    offsets = np.array([0.0, 0.0, 8.0, 8.0], dtype=np.float64)
    mbar_zero = solve_mbar(u_base, n_k)
    mbar_shifted_zero = solve_mbar(u_base + offsets[None, :], n_k)
    assert mbar_shifted_zero.free_energies[1] == pytest.approx(1.0, abs=1e-12)
    df_zero, _ = basin_free_energy_difference(
        mbar_zero, u_base, n_k, mask_a=mask_a, mask_b=mask_b, kbt=1.0
    )
    df_shifted_zero, _ = basin_free_energy_difference(
        mbar_shifted_zero,
        u_base + offsets[None, :],
        n_k,
        mask_a=mask_a,
        mask_b=mask_b,
        kbt=1.0,
    )
    assert df_zero == pytest.approx(0.0, abs=1e-12)
    assert df_shifted_zero == pytest.approx(-8.0, abs=1e-12)

    # Known nonuniform target: target_u_n = [0, 0, ln(3), ln(3)] -> P_A = 0.75, P_B = 0.25.
    target_base = np.array([0.0, 0.0, math.log(3.0), math.log(3.0)], dtype=np.float64)
    mbar_target = solve_mbar(u_base, n_k, target_u_n=target_base)

    # Explicit target preserves free energies, overlap, and covariance exactly.
    np.testing.assert_allclose(mbar_target.free_energies, mbar_zero.free_energies, atol=1e-14)
    np.testing.assert_allclose(mbar_target.overlap_matrix, mbar_zero.overlap_matrix, atol=1e-14)
    np.testing.assert_allclose(
        mbar_target.overlap_eigenvalues, mbar_zero.overlap_eigenvalues, atol=1e-14
    )
    np.testing.assert_allclose(mbar_target.covariance, mbar_zero.covariance, atol=1e-14)

    weights = np.exp(mbar_target.log_weights)
    np.testing.assert_allclose(weights, [0.375, 0.375, 0.125, 0.125], atol=1e-13)
    assert float(np.dot(weights, obs)) == pytest.approx(0.75 * 2.0 + 0.25 * 10.0, abs=1e-13)

    df_target, se_target = basin_free_energy_difference(
        mbar_target, u_base, n_k, mask_a=mask_a, mask_b=mask_b, kbt=1.0
    )
    assert df_target == pytest.approx(math.log(3.0), abs=1e-12)

    pmf1_target = pmf_1d_from_mbar(
        cv_1d, mbar_target, u_base, n_k, bins=2, range_bounds=(0.0, 1.0), kbt=1.0
    )
    assert pmf1_target.free_energy[1] - pmf1_target.free_energy[0] == pytest.approx(
        math.log(3.0), abs=1e-12
    )
    pmf2_target = pmf_2d_from_mbar(cv_2d, mbar_target, u_base, n_k, bins=2, kbt=1.0)
    exp2_target = bin_expectation_2d_from_mbar(
        obs, cv_2d, mbar_target, u_base, n_k, bins=2, pmf=pmf2_target
    )

    # Column-offset invariance when the same arbitrary offsets (including a large constant
    # shift) are added to all windows and target_u_n.
    for col_shift in (
        offsets,
        np.array([-250.0, 400.0, 1200.0, -50.0], dtype=np.float64),
        np.full(4, 1e6, dtype=np.float64),
    ):
        u_shifted = u_base + col_shift[None, :]
        t_shifted = target_base + col_shift
        mbar_sh = solve_mbar(u_shifted, n_k, target_u_n=t_shifted)
        np.testing.assert_allclose(mbar_sh.log_weights, mbar_target.log_weights, atol=1e-10)
        np.testing.assert_allclose(mbar_sh.free_energies, mbar_target.free_energies, atol=1e-10)
        np.testing.assert_allclose(mbar_sh.covariance, mbar_target.covariance, atol=1e-10)

        df_sh, se_sh = basin_free_energy_difference(
            mbar_sh, u_shifted, n_k, mask_a=mask_a, mask_b=mask_b, kbt=1.0
        )
        assert df_sh == pytest.approx(df_target, abs=1e-10)
        assert se_sh == pytest.approx(se_target, abs=1e-10)

        pmf1_sh = pmf_1d_from_mbar(
            cv_1d, mbar_sh, u_shifted, n_k, bins=2, range_bounds=(0.0, 1.0), kbt=1.0
        )
        np.testing.assert_allclose(pmf1_sh.free_energy, pmf1_target.free_energy, atol=1e-10)
        np.testing.assert_allclose(pmf1_sh.uncertainty, pmf1_target.uncertainty, atol=1e-10)

        pmf2_sh = pmf_2d_from_mbar(cv_2d, mbar_sh, u_shifted, n_k, bins=2, kbt=1.0)
        exp2_sh = bin_expectation_2d_from_mbar(
            obs, cv_2d, mbar_sh, u_shifted, n_k, bins=2, pmf=pmf2_sh
        )
        np.testing.assert_allclose(exp2_sh.mean, exp2_target.mean, atol=1e-10, equal_nan=True)
        np.testing.assert_allclose(
            exp2_sh.uncertainty, exp2_target.uncertainty, atol=1e-10, equal_nan=True
        )
        assert exp2_sh.minus_ts is not None and exp2_target.minus_ts is not None
        np.testing.assert_allclose(
            exp2_sh.minus_ts, exp2_target.minus_ts, atol=1e-10, equal_nan=True
        )

    # Large constant offset on target_u_n alone leaves normalized target weights invariant.
    for target_shift in (1e6, -1e6):
        mbar_tshift = solve_mbar(u_base, n_k, target_u_n=target_base + target_shift)
        np.testing.assert_allclose(mbar_tshift.log_weights, mbar_target.log_weights, atol=1e-10)

    # Default target_u_n=None does not infer target from the first sampled row.
    u_nonuniform_row0 = np.array([[0.0, 0.0, 5.0, 5.0], [0.0, 0.0, 5.0, 5.0]], dtype=np.float64)
    mbar_default = solve_mbar(u_nonuniform_row0, n_k)
    mbar_row0_target = solve_mbar(u_nonuniform_row0, n_k, target_u_n=u_nonuniform_row0[0])
    assert not np.allclose(mbar_default.log_weights, mbar_row0_target.log_weights)
    # Row-0 target cancels the identical +5 column offset, giving uniform weights [0.25]*4.
    np.testing.assert_allclose(np.exp(mbar_row0_target.log_weights), np.full(4, 0.25), atol=1e-13)


def test_target_u_n_validation_and_manual_mbar_result_compatibility():
    u_base, n_k = _constant_leg()

    with pytest.raises(ValueError, match="target_u_n must have shape"):
        solve_mbar(u_base, n_k, target_u_n=np.zeros(3))
    with pytest.raises(ValueError, match="target_u_n must have shape"):
        solve_mbar(u_base, n_k, target_u_n=np.zeros((1, 4)))
    with pytest.raises(ValueError, match="target_u_n values must be finite"):
        solve_mbar(u_base, n_k, target_u_n=np.array([0.0, np.nan, 0.0, 0.0]))
    with pytest.raises(ValueError, match="target_u_n values must be finite"):
        solve_mbar(u_base, n_k, target_u_n=np.array([0.0, np.inf, 0.0, 0.0]))
    with pytest.raises(ValueError, match="target_u_n values must be finite"):
        solve_mbar(u_base, n_k, target_u_n=np.array([0.0, -np.inf, 0.0, 0.0]))
    with pytest.raises(ValueError, match="non-boolean"):
        solve_mbar(u_base, n_k, target_u_n=[True, False, True, False])  # type: ignore[arg-type]

    # Backward-compatible manual MBARResult without n_sampled_states still classifies cleanly.
    manual_disconnected = MBARResult(
        free_energies=np.array([0.0, 0.0]),
        covariance=np.zeros((2, 2)),
        log_weights=np.full(4, -math.log(4.0)),
        overlap_matrix=np.eye(2),
        overlap_eigenvalues=np.array([1.0, 1.0]),
        max_gradient=0.0,
        converged=True,
        n_iterations=1,
    )
    assert manual_disconnected.overlap_null_modes == 2
    assert not manual_disconnected.overlap_connected
    assert not manual_disconnected.supports_estimate


def test_solve_mbar_preflight_admission_once_and_refuses_before_cast(
    monkeypatch: pytest.MonkeyPatch,
):
    rng = np.random.default_rng(11)
    centers = np.linspace(-1.5, 1.5, 5)
    x = np.concatenate([rng.normal(c, 0.5, size=24) for c in centers])
    u_f64 = 0.5 * 4.0 * (x[None, :] - centers[:, None]) ** 2
    u_f32 = u_f64.astype(np.float32)
    n_k = np.full(5, 24, dtype=np.int64)

    admitted: list[int] = []
    orig_admit = _admission.admit

    def spy_admit(*, additional_bytes: int = 0, **kwargs):
        admitted.append(int(additional_bytes))
        return orig_admit(additional_bytes=additional_bytes, **kwargs)

    monkeypatch.setattr(_admission, "admit", spy_admit)

    # Single entry-level admission across SC + L-BFGS-B + Newton iterations.
    res_f64 = solve_mbar(u_f64, n_k, max_sc_iter=2)
    assert res_f64.converged and res_f64.n_iterations > 2
    assert len(admitted) == 1
    req_f64 = admitted[0]
    assert req_f64 > 0

    admitted.clear()
    res_f32 = solve_mbar(u_f32, n_k, max_sc_iter=2)
    assert res_f32.converged
    assert len(admitted) == 1
    req_f32 = admitted[0]
    assert req_f32 >= req_f64

    # Partial sampled states and heterogeneous g_k each admit once.
    admitted.clear()
    n_part = np.array([30, 30, 30, 30, 0], dtype=np.int64)
    res_part = solve_mbar(u_f64, n_part, max_sc_iter=2)
    assert res_part.converged
    assert len(admitted) == 1

    admitted.clear()
    g_k = np.array([1.0, 1.5, 2.0, 2.5, 3.0], dtype=np.float64)
    res_gk = solve_mbar(u_f64, n_k, statistical_inefficiencies=g_k)
    assert res_gk.converged
    assert len(admitted) == 1

    # Refusal propagates before casting a large float32 broadcast view to float64.
    big_row = np.zeros((1, 200_000), dtype=np.float32)
    big_row[0, 0] = np.nan
    big_bcast = np.broadcast_to(big_row, (27, 200_000))
    big_n = np.full(27, 200_000 // 27, dtype=np.int64)
    big_n[0] += 200_000 - int(np.sum(big_n))
    refused_bytes: list[int] = []

    def refuse_admit(*, additional_bytes: int = 0, **kwargs):
        refused_bytes.append(int(additional_bytes))
        raise MemoryError("budget exceeded")

    monkeypatch.setattr(_admission, "admit", refuse_admit)
    with pytest.raises(MemoryError, match="budget exceeded"):
        solve_mbar(big_bcast, big_n)
    assert len(refused_bytes) == 1
    assert refused_bytes[0] >= 8 * 27 * 200_000
