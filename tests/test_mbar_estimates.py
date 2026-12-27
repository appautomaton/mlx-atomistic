"""Tests for MBAR identifiability enforcement and explicit target potentials."""

from __future__ import annotations

import math
from dataclasses import replace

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


def test_reporting_rejects_mixed_matrix_counts_and_protects_solver_arrays():
    # Exact 4-sample counterexample: connected A (zeros) vs disconnected B (1000 barrier).
    counts = np.array([2, 2], dtype=np.int64)
    u_a = np.zeros((2, 4), dtype=np.float64)
    u_b = np.array([[0.0, 0.0, 1000.0, 1000.0], [1000.0, 1000.0, 0.0, 0.0]], dtype=np.float64)
    x = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    cv_2d = np.column_stack([x - 0.5, x - 0.5])
    obs = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    mask_a = np.array([True, True, False, False], dtype=np.bool_)
    mask_b = ~mask_a

    mbar_a = solve_mbar(u_a, counts)
    mbar_b = solve_mbar(u_b, counts)
    assert mbar_a.supports_estimate and mbar_a.has_problem_binding
    assert not mbar_b.supports_estimate and mbar_b.has_problem_binding

    # Solver-owned arrays are read-only while caller inputs stay writeable.
    assert u_a.flags.writeable and counts.flags.writeable
    for arr in (
        mbar_a.free_energies,
        mbar_a.covariance,
        mbar_a.log_weights,
        mbar_a.overlap_matrix,
        mbar_a.overlap_eigenvalues,
    ):
        assert not arr.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        mbar_a.free_energies[0] = 1.0

    # Baseline connected A produces 0 +/- 1 basin contrast and positive PMF uncertainty.
    df_a, se_a = basin_free_energy_difference(
        mbar_a, u_a, counts, mask_a=mask_a, mask_b=mask_b, kbt=1.0
    )
    assert df_a == pytest.approx(0.0, abs=1e-12)
    assert se_a == pytest.approx(1.0, abs=1e-12)
    pmf1_a = pmf_1d_from_mbar(x, mbar_a, u_a, counts, bins=2, range_bounds=(0.0, 1.0), kbt=1.0)
    pmf2_a = pmf_2d_from_mbar(cv_2d, mbar_a, u_a, counts, bins=2, kbt=1.0)
    assert float(np.nanmax(pmf1_a.uncertainty)) > 0.5
    assert float(np.nanmax(pmf2_a.uncertainty)) > 0.5

    # Mixing mbar_a with disconnected u_b OR wrong counts (1, 3) is refused on all four APIs.
    bad_counts = np.array([1, 3], dtype=np.int64)
    for bad_u, bad_n in ((u_b, counts), (u_a, bad_counts)):
        with pytest.raises(ValueError, match="do not match the solved MBARResult"):
            pmf_1d_from_mbar(x, mbar_a, bad_u, bad_n, bins=2, range_bounds=(0.0, 1.0), kbt=1.0)
        with pytest.raises(ValueError, match="do not match the solved MBARResult"):
            pmf_2d_from_mbar(cv_2d, mbar_a, bad_u, bad_n, bins=2, kbt=1.0)
        with pytest.raises(ValueError, match="do not match the solved MBARResult"):
            basin_free_energy_difference(
                mbar_a, bad_u, bad_n, mask_a=mask_a, mask_b=mask_b, kbt=1.0
            )
        with pytest.raises(ValueError, match="do not match the solved MBARResult"):
            bin_expectation_2d_from_mbar(obs, cv_2d, mbar_a, bad_u, bad_n, bins=2)

    # Reordered distinct columns are also refused.
    u_distinct = np.array([[0.0, 0.25, 0.5, 1.0], [1.0, 0.5, 0.25, 0.0]], dtype=np.float64)
    mbar_d = solve_mbar(u_distinct, counts)
    u_perm = u_distinct[:, [1, 0, 2, 3]]
    with pytest.raises(ValueError, match="do not match the solved MBARResult"):
        basin_free_energy_difference(mbar_d, u_perm, counts, mask_a=mask_a, mask_b=mask_b, kbt=1.0)

    # Valid views, equal-valued copies, float32/Fortran views, -0.0, and explicit target_u_n pass.
    target = np.array([0.0, 0.5, 0.25, 0.75], dtype=np.float64)
    mbar_t = solve_mbar(u_distinct, counts, target_u_n=target)
    assert target.flags.writeable
    base_df, base_se = basin_free_energy_difference(
        mbar_t, u_distinct, counts, mask_a=mask_a, mask_b=mask_b, kbt=1.0
    )
    padded = np.full((2, 8), 99.0, dtype=np.float64)
    padded[:, ::2] = u_distinct
    noncontig = padded[:, ::2]
    assert not noncontig.flags.c_contiguous
    u_neg_zero = u_distinct.copy()
    u_neg_zero[0, 0] = -0.0
    for equivalent in (
        u_distinct.copy(),
        noncontig,
        np.asfortranarray(u_distinct),
        u_distinct.astype(np.float32),
        u_neg_zero,
    ):
        df_eq, se_eq = basin_free_energy_difference(
            mbar_t, equivalent, counts, mask_a=mask_a, mask_b=mask_b, kbt=1.0
        )
        assert df_eq == pytest.approx(base_df, abs=1e-12)
        assert se_eq == pytest.approx(base_se, abs=1e-12)

    # Shifted potential fails with old mbar and passes after re-solving with shifted target.
    col_shift = np.array([10.0, -5.0, 20.0, 3.0], dtype=np.float64)
    u_shifted = u_distinct + col_shift[None, :]
    with pytest.raises(ValueError, match="do not match the solved MBARResult"):
        basin_free_energy_difference(
            mbar_t, u_shifted, counts, mask_a=mask_a, mask_b=mask_b, kbt=1.0
        )
    mbar_shifted = solve_mbar(u_shifted, counts, target_u_n=target + col_shift)
    df_sh, se_sh = basin_free_energy_difference(
        mbar_shifted, u_shifted, counts, mask_a=mask_a, mask_b=mask_b, kbt=1.0
    )
    assert df_sh == pytest.approx(base_df, abs=1e-12)
    assert se_sh == pytest.approx(base_se, abs=1e-12)

    # Manual MBARResult (unknown provenance) stays usable on connected inputs,
    # never freezes caller's arrays, and STILL refuses a disconnected matrix.
    caller_fe = np.array([0.0, 0.0], dtype=np.float64)
    manual_ok = MBARResult(
        free_energies=caller_fe,
        covariance=mbar_a.covariance.copy(),
        log_weights=mbar_a.log_weights.copy(),
        overlap_matrix=mbar_a.overlap_matrix.copy(),
        overlap_eigenvalues=mbar_a.overlap_eigenvalues.copy(),
        max_gradient=0.0,
        converged=True,
        n_iterations=1,
        n_sampled_states=2,
    )
    assert not manual_ok.has_problem_binding
    assert manual_ok.problem_digest is None
    assert caller_fe.flags.writeable
    assert not manual_ok.free_energies.flags.writeable

    df_man, se_man = basin_free_energy_difference(
        manual_ok, u_a, counts, mask_a=mask_a, mask_b=mask_b, kbt=1.0
    )
    assert df_man == pytest.approx(0.0, abs=1e-12)
    assert se_man == pytest.approx(1.0, abs=1e-12)

    with pytest.raises(ValueError, match="disconnected"):
        pmf_1d_from_mbar(x, manual_ok, u_b, counts, bins=2, range_bounds=(0.0, 1.0), kbt=1.0)
    with pytest.raises(ValueError, match="disconnected"):
        pmf_2d_from_mbar(cv_2d, manual_ok, u_b, counts, bins=2, kbt=1.0)
    with pytest.raises(ValueError, match="disconnected"):
        basin_free_energy_difference(manual_ok, u_b, counts, mask_a=mask_a, mask_b=mask_b, kbt=1.0)
    with pytest.raises(ValueError, match="disconnected"):
        bin_expectation_2d_from_mbar(obs, cv_2d, manual_ok, u_b, counts, bins=2)

    # Genuine shape errors stay specific rather than reporting digest mismatch.
    with pytest.raises(ValueError, match="mbar.log_weights must have shape"):
        basin_free_energy_difference(
            mbar_a,
            np.zeros((2, 6)),
            np.array([3, 3]),
            mask_a=np.array([True, True, True, False, False, False]),
            mask_b=np.array([False, False, False, True, True, True]),
            kbt=1.0,
        )

    # Mixed-target PMF (same U, counts, and histogram, different target_u_n) is refused,
    # while an additively shifted PMF with another valid occupied ref_bin still passes.
    mbar_other_target = solve_mbar(
        u_a, counts, target_u_n=np.array([0.0, 0.0, 5.0, 5.0], dtype=np.float64)
    )
    pmf_other_target = pmf_2d_from_mbar(
        cv_2d, mbar_other_target, u_a, counts, kbt=1.0, bins=(2, 2)
    )
    with pytest.raises(ValueError, match="pmf.free_energy contrasts do not match"):
        bin_expectation_2d_from_mbar(
            np.zeros(4, dtype=np.float64),
            cv_2d,
            mbar_a,
            u_a,
            counts,
            bins=(2, 2),
            pmf=pmf_other_target,
        )

    pmf_same_target = pmf_2d_from_mbar(cv_2d, mbar_a, u_a, counts, kbt=1.0, bins=(2, 2))
    alt_ref = (1, 1) if pmf_same_target.ref_bin == (0, 0) else (0, 0)
    pmf_shifted = replace(
        pmf_same_target,
        free_energy=pmf_same_target.free_energy + 17.5,
        ref_bin=alt_ref,
    )
    exp_shifted = bin_expectation_2d_from_mbar(
        np.zeros(4, dtype=np.float64),
        cv_2d,
        mbar_a,
        u_a,
        counts,
        bins=(2, 2),
        pmf=pmf_shifted,
    )
    assert exp_shifted.minus_ts is not None
    np.testing.assert_allclose(np.diag(exp_shifted.minus_ts), [0.0, 0.0], atol=1e-12)


def test_reporting_preflight_admission_once_denial_and_layout_scaling(
    monkeypatch: pytest.MonkeyPatch,
):
    counts = np.array([2, 2], dtype=np.int64)
    u_a = np.zeros((2, 4), dtype=np.float64)
    x = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    cv_2d = np.column_stack([x - 0.5, x - 0.5])
    obs = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    mask_a = np.array([True, True, False, False], dtype=np.bool_)
    mask_b = ~mask_a
    mbar_a = solve_mbar(u_a, counts)
    pmf_ref = pmf_2d_from_mbar(cv_2d, mbar_a, u_a, counts, bins=4, kbt=1.0)

    admitted: list[int] = []
    orig_admit = _admission.admit

    def spy_admit(*, additional_bytes: int = 0, **kwargs):
        admitted.append(int(additional_bytes))
        return orig_admit(additional_bytes=additional_bytes, **kwargs)

    monkeypatch.setattr(_admission, "admit", spy_admit)

    # 1. Single admission per call across all four entry points, including sparse 37-bin 1D PMF.
    pmf_1d_small = pmf_1d_from_mbar(
        x, mbar_a, u_a, counts, bins=8, range_bounds=(0.0, 1.0), kbt=1.0
    )
    assert len(admitted) == 1
    req_1d_8 = admitted.pop()
    assert pmf_1d_small.free_energy_covariance is not None

    pmf_1d_sparse = pmf_1d_from_mbar(
        x, mbar_a, u_a, counts, bins=37, range_bounds=(0.0, 1.0), kbt=1.0
    )
    assert len(admitted) == 1
    req_1d_37 = admitted.pop()
    assert pmf_1d_sparse.free_energy_covariance is not None
    assert pmf_1d_sparse.free_energy_covariance.shape == (37, 37)
    # Quadratic reservation in requested 1D bins (including empty bins).
    assert req_1d_37 - req_1d_8 >= 16 * (37 * 37 - 8 * 8)

    # Heterogeneous g_k increases 1D PMF reservation while keeping one call.
    pmf_1d_from_mbar(
        x,
        mbar_a,
        u_a,
        counts,
        bins=8,
        range_bounds=(0.0, 1.0),
        kbt=1.0,
        statistical_inefficiencies=np.array([1.0, 4.0]),
    )
    assert len(admitted) == 1
    req_1d_gk = admitted.pop()
    assert req_1d_gk > req_1d_8

    # 2D PMF reserves linearly in bin count (not quadratically) and scales with windows/samples.
    pmf_2d_from_mbar(cv_2d, mbar_a, u_a, counts, bins=(4, 4), kbt=1.0)
    assert len(admitted) == 1
    req_2d_16 = admitted.pop()
    pmf_2d_from_mbar(cv_2d, mbar_a, u_a, counts, bins=(10, 10), kbt=1.0)
    assert len(admitted) == 1
    req_2d_100 = admitted.pop()
    assert req_2d_100 > req_2d_16
    assert (req_2d_100 - req_2d_16) < 8 * (100 * 100 - 16 * 16)

    # 2D expectation admits once and accounts for optional PMF entropy arrays.
    bin_expectation_2d_from_mbar(obs, cv_2d, mbar_a, u_a, counts, bins=4)
    assert len(admitted) == 1
    req_exp_no_pmf = admitted.pop()
    bin_expectation_2d_from_mbar(obs, cv_2d, mbar_a, u_a, counts, bins=4, pmf=pmf_ref)
    assert len(admitted) == 1
    req_exp_pmf = admitted.pop()
    assert req_exp_pmf > req_exp_no_pmf

    # Basin difference admits once and increases with more windows and samples.
    basin_free_energy_difference(mbar_a, u_a, counts, mask_a=mask_a, mask_b=mask_b, kbt=1.0)
    assert len(admitted) == 1
    req_basin_small = admitted.pop()

    counts_more = np.array([4, 4, 4, 4], dtype=np.int64)
    u_more = np.zeros((4, 16), dtype=np.float64)
    mbar_more = solve_mbar(u_more, counts_more)
    admitted.clear()
    mask_m_a = np.arange(16) < 8
    basin_free_energy_difference(
        mbar_more,
        u_more,
        counts_more,
        mask_a=mask_m_a,
        mask_b=~mask_m_a,
        kbt=1.0,
        statistical_inefficiencies=np.array([1.0, 2.0, 3.0, 4.0]),
    )
    assert len(admitted) == 1
    assert admitted.pop() > req_basin_small

    # 2. Denial sentinel stops all four operations BEFORE float32 cast or bin allocation.
    refused: list[int] = []

    def refuse_admit(*, additional_bytes: int = 0, **kwargs):
        refused.append(int(additional_bytes))
        raise MemoryError("reporting budget exceeded")

    monkeypatch.setattr(_admission, "admit", refuse_admit)

    u_f32_nan = np.zeros((2, 4), dtype=np.float32)
    u_f32_nan[0, 0] = np.nan  # Would raise ValueError if scanned/cast before admission.
    with pytest.raises(MemoryError, match="reporting budget exceeded"):
        pmf_1d_from_mbar(
            x.astype(np.float32),
            mbar_a,
            u_f32_nan,
            counts,
            bins=37,
            range_bounds=(0.0, 1.0),
            kbt=1.0,
        )
    with pytest.raises(MemoryError, match="reporting budget exceeded"):
        pmf_2d_from_mbar(cv_2d.astype(np.float32), mbar_a, u_f32_nan, counts, bins=6, kbt=1.0)
    with pytest.raises(MemoryError, match="reporting budget exceeded"):
        basin_free_energy_difference(
            mbar_a, u_f32_nan, counts, mask_a=mask_a, mask_b=mask_b, kbt=1.0
        )
    with pytest.raises(MemoryError, match="reporting budget exceeded"):
        bin_expectation_2d_from_mbar(
            obs.astype(np.float32), cv_2d.astype(np.float32), mbar_a, u_f32_nan, counts, bins=6
        )
    assert len(refused) == 4
    assert refused[0] >= 16 * 37 * 37
