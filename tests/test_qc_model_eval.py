"""Deterministic CPU tests for candidate model evaluation and quantum fallback."""

from __future__ import annotations

import math
import sys
import tracemalloc
from fractions import Fraction

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.qc import model_eval
from mlx_atomistic.qc.model_eval import (
    CANONICAL_CANDIDATE_SPECS,
    EV_TO_MEV,
    HARTREE_TO_EV,
    HARTREE_TO_MEV,
    ModelDomainSpec,
    PanelGeometryCase,
    PanelPrediction,
    QuantumFallbackPolicy,
    check_model_applicability,
    compute_weighted_block_stats,
    evaluate_candidate_panel,
    evaluate_quantum_fallback,
)


class _CountingArrayProxy:
    """Wrapper counting host conversions via the NumPy array protocol."""

    def __init__(self, value: object) -> None:
        self._arr = np.asarray(value, dtype=np.float32)
        self.array_calls = 0

    def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
        self.array_calls += 1
        if dtype is not None:
            return np.asarray(self._arr, dtype=dtype)
        return self._arr


def _analytic_weighted_block_stats(
    values: list[float],
    weights: list[float],
    block_size: int,
) -> tuple[float, float | None, float | None, float]:
    block_means: list[float] = []
    block_weights: list[float] = []
    for start in range(0, len(values), block_size):
        v_blk = values[start : start + block_size]
        w_blk = weights[start : start + block_size]
        w_sum = sum(w_blk)
        block_weights.append(w_sum)
        block_means.append(sum(w * v for w, v in zip(w_blk, v_blk, strict=True)) / w_sum)
    total_w = sum(block_weights)
    probs = [w / total_w for w in block_weights]
    grand_mean = sum(p * m for p, m in zip(probs, block_means, strict=True))
    sum_p2 = sum(p * p for p in probs)
    k_eff = 1.0 / sum_p2
    if len(block_means) < 2 or sum_p2 >= 1.0:
        return grand_mean, None, None, k_eff
    var_w = sum(p * (m - grand_mean) ** 2 for p, m in zip(probs, block_means, strict=True)) / (
        1.0 - sum_p2
    )
    se_w = math.sqrt(var_w / k_eff)
    return grand_mean, var_w, se_w, k_eff


def test_canonical_specs_and_domain_applicability_gates():
    expected_keys = {
        "aceff2",
        "omni_p3x",
        "uma_ground",
        "logos_sequence",
        "xmace_neutral_singlet",
        "cismace_neutral",
        "native_ri_qc",
    }
    assert set(CANONICAL_CANDIDATE_SPECS) == expected_keys

    logos = CANONICAL_CANDIDATE_SPECS["logos_sequence"]
    assert check_model_applicability(
        logos, observable="sequence_fitness", charge=-1, multiplicity=1
    ).eligible
    for blocked_obs in ("singlet_excitation", "triplet_excitation", "ground_energy_forces"):
        rep = check_model_applicability(logos, observable=blocked_obs, charge=-1, multiplicity=1)
        assert not rep.eligible
        assert "observable_not_supported" in rep.disqualifying_reasons

    uma = CANONICAL_CANDIDATE_SPECS["uma_ground"]
    for charge, mult in ((-3, 1), (-1, 1), (0, 3), (2, 4)):
        assert check_model_applicability(
            uma, observable="ground_energy_forces", charge=charge, multiplicity=mult
        ).eligible
    uma_s1 = check_model_applicability(
        uma, observable="singlet_excitation", charge=-1, multiplicity=1
    )
    assert not uma_s1.eligible
    assert "observable_not_supported" in uma_s1.disqualifying_reasons
    assert "multiplicity_cannot_identify_excited_singlet" in uma_s1.disqualifying_reasons

    uma_root = check_model_applicability(
        uma,
        observable="ground_energy_forces",
        charge=-1,
        multiplicity=1,
        requires_excited_root_identity=True,
    )
    assert not uma_root.eligible
    assert uma_root.disqualifying_reasons == ("multiplicity_cannot_identify_excited_singlet",)

    xmace = CANONICAL_CANDIDATE_SPECS["xmace_neutral_singlet"]
    assert check_model_applicability(
        xmace, observable="singlet_excitation", charge=0, multiplicity=1
    ).eligible
    xmace_anion = check_model_applicability(
        xmace, observable="singlet_excitation", charge=-1, multiplicity=1
    )
    assert not xmace_anion.eligible
    assert "charge_outside_domain" in xmace_anion.disqualifying_reasons

    omni = CANONICAL_CANDIDATE_SPECS["omni_p3x"]
    for obs in ("singlet_excitation", "singlet_excited_gradient"):
        assert check_model_applicability(
            omni, observable=obs, charge=-1, multiplicity=1, has_point_charges=False
        ).eligible
    for blocked_obs in ("triplet_excitation", "spin_orbit_coupling"):
        rep = check_model_applicability(
            omni, observable=blocked_obs, charge=-1, multiplicity=1
        )
        assert not rep.eligible
        assert "observable_not_supported" in rep.disqualifying_reasons
    omni_emb = check_model_applicability(
        omni, observable="singlet_excitation", charge=-1, multiplicity=1, has_point_charges=True
    )
    assert not omni_emb.eligible
    assert "electrostatic_embedding_unsupported" in omni_emb.disqualifying_reasons

    cismace = CANONICAL_CANDIDATE_SPECS["cismace_neutral"]
    assert check_model_applicability(
        cismace, observable="triplet_excitation", charge=0, multiplicity=3
    ).eligible
    assert check_model_applicability(
        cismace, observable="spin_orbit_coupling", charge=0, multiplicity=1
    ).eligible
    cismace_anion = check_model_applicability(
        cismace, observable="triplet_excitation", charge=-1, multiplicity=3
    )
    assert not cismace_anion.eligible
    assert "charge_outside_domain" in cismace_anion.disqualifying_reasons

    aceff2 = CANONICAL_CANDIDATE_SPECS["aceff2"]
    assert check_model_applicability(
        aceff2, observable="ground_energy_forces", charge=-1, multiplicity=1
    ).eligible
    assert not check_model_applicability(
        aceff2, observable="ground_energy_forces", charge=3, multiplicity=1
    ).eligible

    native_qc = CANONICAL_CANDIDATE_SPECS["native_ri_qc"]
    for obs in (
        "ground_energy_forces",
        "singlet_excitation",
        "singlet_excited_gradient",
        "triplet_excitation",
        "spin_orbit_coupling",
    ):
        assert check_model_applicability(
            native_qc,
            observable=obs,
            charge=-1,
            multiplicity=3,
            has_point_charges=True,
            requires_excited_root_identity=True,
        ).eligible
    assert not check_model_applicability(
        native_qc, observable="sequence_fitness", charge=-1, multiplicity=1
    ).eligible


def test_character_matched_state_swap_and_phase_invariance():
    spec = CANONICAL_CANDIDATE_SPECS["omni_p3x"]
    ref_case = PanelGeometryCase(
        case_id="crossing_frame",
        split="holdout",
        variant_group="wt_7pnn",
        charge=-1,
        multiplicity=1,
        has_point_charges=False,
        ref_excitation_energies_ev=np.array([2.37, 2.43]),
        ref_oscillator_strengths=np.array([0.85, 0.04]),
    )
    overlap = np.array([[0.05, 0.98], [0.97, 0.06]])
    pred = PanelPrediction(
        case_id="crossing_frame",
        pred_excitation_energies_ev=np.array([2.42, 2.38]),
        pred_oscillator_strengths=np.array([0.05, 0.83]),
        state_overlap_matrix=overlap,
    )

    result = evaluate_candidate_panel(
        spec,
        [ref_case],
        [pred],
        observable="singlet_excitation",
    )
    assert result.calibration is None
    assert result.holdout is not None
    holdout = result.holdout
    assert holdout.state_order_swaps == 1
    assert holdout.unresolved_state_matches == 0
    assert holdout.state_matches[0].assigned_pred_indices == (1, 0)
    assert holdout.state_matches[0].overlaps == pytest.approx((0.98, 0.97))
    assert holdout.excitation_mae_mev == pytest.approx(10.0, abs=1e-12)
    assert holdout.excitation_max_abs_error_mev == pytest.approx(10.0, abs=1e-12)
    # Character-matched oscillator strengths compare 0.83 vs 0.85 and 0.05 vs 0.04.
    assert holdout.oscillator_strength_mae == pytest.approx(0.015, abs=1e-12)

    # Flip wavefunction global phase signs and confirm identical evaluation.
    signed_overlap = np.array([[-0.05, 0.98], [-0.97, -0.06]])
    signed_result = evaluate_candidate_panel(
        spec,
        [ref_case],
        [
            PanelPrediction(
                case_id="crossing_frame",
                pred_excitation_energies_ev=np.array([2.42, 2.38]),
                pred_oscillator_strengths=np.array([0.05, 0.83]),
                state_overlap_matrix=signed_overlap,
            )
        ],
        observable="singlet_excitation",
    )
    assert signed_result == result


def test_rectangular_overlap_and_unresolved_root_flagging():
    spec = CANONICAL_CANDIDATE_SPECS["omni_p3x"]
    cases = [
        PanelGeometryCase(
            case_id="intruder_ok",
            split="holdout",
            variant_group="wt_7pnn",
            charge=-1,
            multiplicity=1,
            has_point_charges=False,
            ref_excitation_energies_ev=np.array([2.40, 3.10]),
        ),
        PanelGeometryCase(
            case_id="unresolved_t2_like",
            split="holdout",
            variant_group="wt_7pnn",
            charge=-1,
            multiplicity=1,
            has_point_charges=False,
            ref_excitation_energies_ev=np.array([2.40, 3.10]),
        ),
    ]
    preds = [
        PanelPrediction(
            case_id="intruder_ok",
            pred_excitation_energies_ev=np.array([2.41, 2.80, 3.12]),
            state_overlap_matrix=np.array([[0.96, 0.10, 0.02], [0.03, 0.05, 0.95]]),
        ),
        PanelPrediction(
            case_id="unresolved_t2_like",
            pred_excitation_energies_ev=np.array([2.405, 3.90]),
            state_overlap_matrix=np.array([[0.94, 0.04], [0.05, 0.08]]),
        ),
    ]

    result = evaluate_candidate_panel(
        spec,
        cases,
        preds,
        observable="singlet_excitation",
        min_state_overlap=0.70,
    )
    assert result.holdout is not None
    holdout = result.holdout
    assert holdout.state_order_swaps == 0
    assert holdout.unresolved_state_matches == 1
    assert holdout.state_matches[0].assigned_pred_indices == (0, 2)
    assert holdout.state_matches[1].resolved_mask == (True, False)
    # First case resolved mean error = (10 + 20)/2 = 15 meV. Second case resolved error = 5 meV.
    assert holdout.excitation_mae_mev == pytest.approx(10.0, abs=1e-12)
    assert holdout.excitation_max_abs_error_mev == pytest.approx(20.0, abs=1e-12)


def test_paired_stokes_shift_budget_pass_fail_and_boundary():
    spec = CANONICAL_CANDIDATE_SPECS["omni_p3x"]
    refs = [
        PanelGeometryCase(
            case_id="s0_geom",
            split="holdout",
            variant_group="wt_7pnn",
            pair_id="stokes_wt",
            charge=-1,
            multiplicity=1,
            has_point_charges=False,
            ref_excitation_energies_ev=np.array([2.408]),
        ),
        PanelGeometryCase(
            case_id="s1_geom",
            split="holdout",
            variant_group="wt_7pnn",
            pair_id="stokes_wt",
            charge=-1,
            multiplicity=1,
            has_point_charges=False,
            ref_excitation_energies_ev=np.array([2.349]),
        ),
    ]

    # Reference Stokes shift is -59.0 meV. Shift error = +11.5 meV < 15.0 meV -> pass.
    pass_preds = [
        PanelPrediction(case_id="s0_geom", pred_excitation_energies_ev=np.array([2.420])),
        PanelPrediction(case_id="s1_geom", pred_excitation_energies_ev=np.array([2.3725])),
    ]
    pass_res = evaluate_candidate_panel(
        spec, refs, pass_preds, observable="singlet_excitation", paired_shift_budget_mev=15.0
    )
    assert pass_res.holdout is not None
    assert pass_res.holdout.passes_paired_shift_budget is True
    assert pass_res.holdout.max_abs_paired_shift_error_mev == pytest.approx(11.5, abs=1e-12)
    assert pass_res.holdout.paired_shifts[0].shift_error_mev == pytest.approx(11.5, abs=1e-12)

    # Reversing pair input order flips signed shift error while preserving abs error and gate.
    rev_res = evaluate_candidate_panel(
        spec, list(reversed(refs)), pass_preds, observable="singlet_excitation"
    )
    assert rev_res.holdout is not None
    assert rev_res.holdout.passes_paired_shift_budget is True
    assert rev_res.holdout.paired_shifts[0].shift_error_mev == pytest.approx(-11.5, abs=1e-12)
    assert rev_res.holdout.max_abs_paired_shift_error_mev == pytest.approx(11.5, abs=1e-12)

    # Shift error = +18.2 meV >= 15.0 meV -> fail closed.
    fail_preds = [
        PanelPrediction(case_id="s0_geom", pred_excitation_energies_ev=np.array([2.420])),
        PanelPrediction(case_id="s1_geom", pred_excitation_energies_ev=np.array([2.3792])),
    ]
    fail_res = evaluate_candidate_panel(
        spec, refs, fail_preds, observable="singlet_excitation", paired_shift_budget_mev=15.0
    )
    assert fail_res.holdout is not None
    assert fail_res.holdout.passes_paired_shift_budget is False
    assert fail_res.holdout.max_abs_paired_shift_error_mev == pytest.approx(18.2, abs=1e-12)
    assert fail_res.holdout.paired_shifts[0].within_budget is False

    # Exact 15.0 meV boundary fails strict `< 15.0 meV` budget.
    edge_refs = [
        PanelGeometryCase(
            case_id="edge_a",
            split="holdout",
            variant_group="wt_7pnn",
            pair_id="edge_pair",
            charge=-1,
            multiplicity=1,
            ref_excitation_energies_ev=np.array([2.5]),
        ),
        PanelGeometryCase(
            case_id="edge_b",
            split="holdout",
            variant_group="wt_7pnn",
            pair_id="edge_pair",
            charge=-1,
            multiplicity=1,
            ref_excitation_energies_ev=np.array([2.0]),
        ),
    ]
    edge_preds = [
        PanelPrediction(case_id="edge_a", pred_excitation_energies_ev=np.array([2.5])),
        PanelPrediction(
            case_id="edge_b", pred_excitation_energies_ev=np.array([2.0 + 1.0 / 64.0])
        ),
    ]
    edge_res = evaluate_candidate_panel(
        spec,
        edge_refs,
        edge_preds,
        observable="singlet_excitation",
        paired_shift_budget_mev=15.625,
    )
    assert edge_res.holdout is not None
    assert edge_res.holdout.max_abs_paired_shift_error_mev == 15.625
    assert edge_res.holdout.passes_paired_shift_budget is False


def test_paired_stokes_shift_uses_character_matched_root_and_handles_failures():
    spec = CANONICAL_CANDIDATE_SPECS["omni_p3x"]
    refs = [
        PanelGeometryCase(
            case_id="s0_swapped",
            split="holdout",
            variant_group="wt_7pnn",
            pair_id="p_swapped",
            charge=-1,
            multiplicity=1,
            ref_excitation_energies_ev=np.array([2.37, 2.43]),
        ),
        PanelGeometryCase(
            case_id="s1_ordered",
            split="holdout",
            variant_group="wt_7pnn",
            pair_id="p_swapped",
            charge=-1,
            multiplicity=1,
            ref_excitation_energies_ev=np.array([2.31, 2.40]),
        ),
    ]
    preds = [
        PanelPrediction(
            case_id="s0_swapped",
            pred_excitation_energies_ev=np.array([2.42, 2.38]),
            state_overlap_matrix=np.array([[0.05, 0.98], [0.97, 0.06]]),
        ),
        PanelPrediction(
            case_id="s1_ordered",
            pred_excitation_energies_ev=np.array([2.318, 2.405]),
            state_overlap_matrix=np.array([[0.99, 0.02], [0.03, 0.98]]),
        ),
    ]
    res = evaluate_candidate_panel(spec, refs, preds, observable="singlet_excitation")
    assert res.holdout is not None
    assert res.holdout.passes_paired_shift_budget is True
    # Reference shift: (2.31 - 2.37) = -60 meV. Matched pred shift: (2.318 - 2.38) = -62 meV.
    assert res.holdout.paired_shifts[0].shift_error_mev == pytest.approx(-2.0, abs=1e-12)

    # Unresolved target root overlap on a pair member fails closed on paired budget.
    unresolved_pair_preds = [
        preds[0],
        PanelPrediction(
            case_id="s1_ordered",
            pred_excitation_energies_ev=np.array([2.318, 2.405]),
            state_overlap_matrix=np.array([[0.30, 0.25], [0.10, 0.96]]),
        ),
    ]
    unres_pair = evaluate_candidate_panel(
        spec, refs, unresolved_pair_preds, observable="singlet_excitation", min_state_overlap=0.70
    )
    assert unres_pair.holdout is not None
    assert unres_pair.holdout.unresolved_state_matches == 1
    assert unres_pair.holdout.passes_paired_shift_budget is False
    assert unres_pair.holdout.paired_shifts[0].resolved is False

    # Non-converged pair member fails closed and increments convergence_failures.
    unconv_preds = [
        preds[0],
        PanelPrediction(
            case_id="s1_ordered",
            pred_excitation_energies_ev=np.array([float("nan"), float("nan")]),
            converged=False,
        ),
    ]
    unconv_res = evaluate_candidate_panel(spec, refs, unconv_preds, observable="singlet_excitation")
    assert unconv_res.holdout is not None
    assert unconv_res.holdout.convergence_failures == 1
    assert unconv_res.holdout.n_converged == 1
    assert unconv_res.holdout.passes_paired_shift_budget is False
    assert unconv_res.holdout.paired_shifts[0].resolved is False


def test_weighted_cluster_stats_and_analytic_block_variance():
    values = [4.0, 10.0, 14.0, 20.0, 30.0]
    weights = [0.4, 0.2, 0.3, 0.1, 0.5]

    for block_size in (1, 2, 3, 5):
        stats = compute_weighted_block_stats(values, weights, block_size=block_size)
        exp_mean, exp_var, exp_se, exp_keff = _analytic_weighted_block_stats(
            values, weights, block_size
        )
        assert stats.mean == pytest.approx(exp_mean, rel=1e-14, abs=1e-15)
        assert stats.effective_blocks == pytest.approx(exp_keff, rel=1e-14, abs=1e-15)
        if exp_se is None:
            assert stats.block_variance is None
            assert stats.standard_error is None
        else:
            assert stats.block_variance == pytest.approx(exp_var, rel=1e-14, abs=1e-15)
            assert stats.standard_error == pytest.approx(exp_se, rel=1e-14, abs=1e-15)

        # Weight scale invariance across 9 orders of magnitude.
        scaled = compute_weighted_block_stats(
            values, [w * 1e4 for w in weights], block_size=block_size
        )
        assert scaled.mean == pytest.approx(stats.mean, rel=1e-14, abs=1e-15)
        assert scaled.effective_blocks == pytest.approx(stats.effective_blocks, rel=1e-14)
        if stats.standard_error is not None:
            assert scaled.standard_error == pytest.approx(stats.standard_error, rel=1e-14)

    # Verify panel energy/force/excitation block SE matches the analytic formula.
    spec = CANONICAL_CANDIDATE_SPECS["uma_ground"]
    refs = []
    preds = []
    for idx, (err_mev, wt) in enumerate(zip(values, weights, strict=True)):
        refs.append(
            PanelGeometryCase(
                case_id=f"c_{idx}",
                split="holdout",
                variant_group="wt_7pnn",
                charge=-1,
                multiplicity=1,
                ref_energy_ev=-100.0 + 0.1 * idx,
                ref_forces_ev_ang=np.zeros((2, 3)),
                weight=wt,
            )
        )
        preds.append(
            PanelPrediction(
                case_id=f"c_{idx}",
                pred_energy_ev=-100.0 + 0.1 * idx + err_mev / EV_TO_MEV,
                pred_forces_ev_ang=np.full((2, 3), 0.02 * (idx + 1)),
                ensemble_energy_std_ev=0.01,
            )
        )

    panel_res = evaluate_candidate_panel(
        spec, refs, preds, observable="ground_energy_forces", block_size=2
    )
    assert panel_res.holdout is not None
    exp_mean, _, exp_se, _ = _analytic_weighted_block_stats(values, weights, block_size=2)
    assert panel_res.holdout.energy_mae_mev == pytest.approx(exp_mean, rel=1e-12)
    assert panel_res.holdout.energy_mae_block_se_mev == pytest.approx(exp_se, rel=1e-12)
    expected_e_rmse = math.sqrt(
        sum(w * (e**2) for w, e in zip(weights, values, strict=True)) / sum(weights)
    )
    assert panel_res.holdout.energy_rmse_mev == pytest.approx(expected_e_rmse, rel=1e-12)
    expected_f_rmse = math.sqrt(
        sum(w * ((0.02 * (i + 1)) ** 2) for i, w in enumerate(weights)) / sum(weights)
    )
    assert panel_res.holdout.force_rmse_ev_ang == pytest.approx(expected_f_rmse, rel=1e-12)
    assert panel_res.holdout.mean_ensemble_energy_std_mev == pytest.approx(10.0, abs=1e-12)


def test_calibration_holdout_isolation_and_leakage_fail_closed():
    spec = CANONICAL_CANDIDATE_SPECS["omni_p3x"]

    holdout_refs = [
        PanelGeometryCase(
            case_id="h_wt",
            split="holdout",
            variant_group="wt_7pnn",
            pair_id="pair_hold",
            charge=-1,
            multiplicity=1,
            ref_excitation_energies_ev=np.array([2.40]),
        ),
        PanelGeometryCase(
            case_id="h_mut",
            split="holdout",
            variant_group="h148s_7pnn",
            pair_id="pair_hold",
            charge=-1,
            multiplicity=1,
            ref_excitation_energies_ev=np.array([2.44]),
        ),
    ]
    holdout_preds = [
        PanelPrediction(case_id="h_wt", pred_excitation_energies_ev=np.array([2.405])),
        PanelPrediction(case_id="h_mut", pred_excitation_energies_ev=np.array([2.451])),
    ]

    cal_refs = [
        PanelGeometryCase(
            case_id="c_wt",
            split="calibration",
            variant_group="wt_7pnn",
            pair_id="pair_cal",
            charge=-1,
            multiplicity=1,
            ref_excitation_energies_ev=np.array([2.40]),
        ),
        PanelGeometryCase(
            case_id="c_mut",
            split="calibration",
            variant_group="h148s_7pnn",
            pair_id="pair_cal",
            charge=-1,
            multiplicity=1,
            ref_excitation_energies_ev=np.array([2.44]),
        ),
    ]
    cal_preds_bad = [
        PanelPrediction(case_id="c_wt", pred_excitation_energies_ev=np.array([2.50])),
        PanelPrediction(case_id="c_mut", pred_excitation_energies_ev=np.array([2.60])),
    ]

    res_with_cal = evaluate_candidate_panel(
        spec,
        cal_refs + holdout_refs,
        cal_preds_bad + holdout_preds,
        observable="singlet_excitation",
    )
    res_holdout_only = evaluate_candidate_panel(
        spec,
        holdout_refs,
        holdout_preds,
        observable="singlet_excitation",
    )
    assert res_with_cal.calibration is not None
    assert res_with_cal.calibration.passes_paired_shift_budget is False
    assert res_with_cal.calibration.max_abs_paired_shift_error_mev == pytest.approx(60.0)
    assert res_with_cal.holdout == res_holdout_only.holdout
    assert res_with_cal.holdout is not None
    assert res_with_cal.holdout.passes_paired_shift_budget is True
    assert res_with_cal.holdout.max_abs_paired_shift_error_mev == pytest.approx(6.0)

    # Leakage: same case_id in calibration and holdout raises ValueError.
    leaked_refs = [
        PanelGeometryCase(
            case_id="shared_id",
            split="calibration",
            variant_group="wt_7pnn",
            charge=-1,
            multiplicity=1,
            ref_excitation_energies_ev=np.array([2.40]),
        ),
        PanelGeometryCase(
            case_id="shared_id",
            split="holdout",
            variant_group="wt_7pnn",
            charge=-1,
            multiplicity=1,
            ref_excitation_energies_ev=np.array([2.40]),
        ),
    ]
    with pytest.raises(ValueError, match="calibration and holdout case_ids overlap"):
        evaluate_candidate_panel(
            spec,
            leaked_refs,
            [PanelPrediction(case_id="shared_id", pred_excitation_energies_ev=np.array([2.40]))],
            observable="singlet_excitation",
        )

    # Cross-split pair_id leakage raises ValueError.
    cross_pair_refs = [
        PanelGeometryCase(
            case_id="cal_a",
            split="calibration",
            variant_group="wt_7pnn",
            pair_id="leaked_pair",
            charge=-1,
            multiplicity=1,
            ref_excitation_energies_ev=np.array([2.40]),
        ),
        PanelGeometryCase(
            case_id="hold_b",
            split="holdout",
            variant_group="h148s_7pnn",
            pair_id="leaked_pair",
            charge=-1,
            multiplicity=1,
            ref_excitation_energies_ev=np.array([2.44]),
        ),
    ]
    with pytest.raises(ValueError, match="cannot span calibration and holdout"):
        evaluate_candidate_panel(
            spec,
            cross_pair_refs,
            [
                PanelPrediction(case_id="cal_a", pred_excitation_energies_ev=np.array([2.40])),
                PanelPrediction(case_id="hold_b", pred_excitation_energies_ev=np.array([2.44])),
            ],
            observable="singlet_excitation",
        )

    # Duplicate reference case_id in same split fails closed.
    with pytest.raises(ValueError, match="duplicate reference case_id"):
        evaluate_candidate_panel(
            spec,
            [holdout_refs[0], holdout_refs[0]],
            [holdout_preds[0]],
            observable="singlet_excitation",
        )

    # Duplicate prediction case_id fails closed.
    with pytest.raises(ValueError, match="duplicate prediction case_id"):
        evaluate_candidate_panel(
            spec,
            holdout_refs,
            [holdout_preds[0], holdout_preds[0]],
            observable="singlet_excitation",
        )

    # Missing or unexpected prediction case_id fails closed.
    with pytest.raises(ValueError, match="prediction case_ids must match"):
        evaluate_candidate_panel(
            spec,
            holdout_refs,
            [holdout_preds[0]],
            observable="singlet_excitation",
        )

    # Orphan pair_id with only one member fails closed.
    with pytest.raises(ValueError, match="must link exactly 2 cases"):
        evaluate_candidate_panel(
            spec,
            [holdout_refs[0]],
            [holdout_preds[0]],
            observable="singlet_excitation",
        )

    # Out-of-domain case fails closed inside evaluate_candidate_panel.
    with pytest.raises(ValueError, match="charge_outside_domain"):
        evaluate_candidate_panel(
            CANONICAL_CANDIDATE_SPECS["xmace_neutral_singlet"],
            holdout_refs,
            holdout_preds,
            observable="singlet_excitation",
        )


def test_quantum_fallback_gate_triggers_and_ml_pass_path():
    omni = CANONICAL_CANDIDATE_SPECS["omni_p3x"]
    xmace = CANONICAL_CANDIDATE_SPECS["xmace_neutral_singlet"]
    policy = QuantumFallbackPolicy(
        min_adiabatic_gap_ev=0.15,
        max_energy_std_ev=0.05,
        max_force_std_ev_ang=0.10,
        min_tracking_overlap=0.70,
    )

    # In-domain, well-separated (0.65 eV), low uncertainty, high overlap -> stay on ML.
    stay = evaluate_quantum_fallback(
        omni,
        policy=policy,
        observable="singlet_excitation",
        charge=-1,
        multiplicity=1,
        predicted_state_energies_ev=[0.0, 2.40, 3.05],
        target_root_index=1,
        energy_std_ev=0.02,
        force_std_ev_ang=0.04,
        tracking_overlap=0.96,
        tracking_ambiguous=False,
    )
    assert stay.use_quantum_fallback is False
    assert stay.reasons == ()
    assert stay.min_adjacent_gap_ev == pytest.approx(0.65, abs=1e-12)

    # Exact policy thresholds stay on ML path.
    boundary = evaluate_quantum_fallback(
        omni,
        policy=policy,
        observable="singlet_excitation",
        charge=-1,
        multiplicity=1,
        predicted_state_energies_ev=[0.0, 0.15],
        energy_std_ev=0.05,
        force_std_ev_ang=0.10,
        tracking_overlap=0.70,
    )
    assert boundary.use_quantum_fallback is False
    assert boundary.reasons == ()
    assert boundary.min_adjacent_gap_ev == 0.15

    # Small S1/S2 gap (0.08 eV < 0.15 eV) triggers fallback.
    small_gap = evaluate_quantum_fallback(
        omni,
        policy=policy,
        observable="singlet_excitation",
        charge=-1,
        multiplicity=1,
        predicted_state_energies_ev=[0.0, 2.40, 2.48],
        target_root_index=1,
        energy_std_ev=0.01,
        force_std_ev_ang=0.02,
        tracking_overlap=0.95,
    )
    assert small_gap.use_quantum_fallback is True
    assert small_gap.reasons == ("small_adiabatic_gap",)
    assert small_gap.min_adjacent_gap_ev == pytest.approx(0.08, abs=1e-12)

    # Target root gap ignores distant crossing among higher roots, while global detects it.
    targeted_ok = evaluate_quantum_fallback(
        omni,
        policy=policy,
        observable="singlet_excitation",
        charge=-1,
        multiplicity=1,
        predicted_state_energies_ev=[0.0, 2.40, 3.05, 3.10],
        target_root_index=1,
    )
    assert targeted_ok.use_quantum_fallback is False
    assert targeted_ok.min_adjacent_gap_ev == pytest.approx(0.65, abs=1e-12)

    global_crossing = evaluate_quantum_fallback(
        omni,
        policy=policy,
        observable="singlet_excitation",
        charge=-1,
        multiplicity=1,
        predicted_state_energies_ev=[0.0, 2.40, 3.05, 3.10],
        target_root_index=None,
    )
    assert global_crossing.use_quantum_fallback is True
    assert global_crossing.reasons == ("small_adiabatic_gap",)
    assert global_crossing.min_adjacent_gap_ev == pytest.approx(0.05, abs=1e-12)

    # Unsorted character-tracked energies still detect true nearest-state gap around target.
    unsorted_crossing = evaluate_quantum_fallback(
        omni,
        policy=policy,
        observable="singlet_excitation",
        charge=-1,
        multiplicity=1,
        predicted_state_energies_ev=[0.0, 2.48, 3.50, 2.40],
        target_root_index=1,
    )
    assert unsorted_crossing.use_quantum_fallback is True
    assert unsorted_crossing.min_adjacent_gap_ev == pytest.approx(0.08, abs=1e-12)

    # High force uncertainty (0.18 > 0.10 eV/A) triggers fallback.
    high_force = evaluate_quantum_fallback(
        omni,
        policy=policy,
        observable="singlet_excited_gradient",
        charge=-1,
        multiplicity=1,
        force_std_ev_ang=0.18,
    )
    assert high_force.use_quantum_fallback is True
    assert high_force.reasons == ("high_force_uncertainty",)

    # High energy uncertainty triggers fallback.
    high_energy = evaluate_quantum_fallback(
        omni,
        policy=policy,
        observable="singlet_excitation",
        charge=-1,
        multiplicity=1,
        energy_std_ev=0.07,
    )
    assert high_energy.use_quantum_fallback is True
    assert high_energy.reasons == ("high_energy_uncertainty",)

    # Anionic charge on neutral-only X-MACE triggers domain fallback.
    anion_xmace = evaluate_quantum_fallback(
        xmace,
        policy=policy,
        observable="singlet_excitation",
        charge=-1,
        multiplicity=1,
        predicted_state_energies_ev=[0.0, 2.40, 3.05],
        target_root_index=1,
        tracking_overlap=0.96,
    )
    assert anion_xmace.use_quantum_fallback is True
    assert anion_xmace.reasons == ("charge_outside_domain",)

    # Ambiguous tracking and low overlap trigger fallback.
    ambig = evaluate_quantum_fallback(
        omni,
        policy=policy,
        observable="singlet_excitation",
        charge=-1,
        multiplicity=1,
        tracking_overlap=0.52,
        tracking_ambiguous=True,
    )
    assert ambig.use_quantum_fallback is True
    assert ambig.reasons == ("ambiguous_state_tracking", "low_tracking_overlap")

    # Single supplied state energy has no adjacent neighbor gap.
    single_state = evaluate_quantum_fallback(
        omni,
        policy=policy,
        observable="singlet_excitation",
        charge=-1,
        multiplicity=1,
        predicted_state_energies_ev=[2.40],
        target_root_index=0,
    )
    assert single_state.use_quantum_fallback is False
    assert single_state.min_adjacent_gap_ev is None


def test_mlx_single_conversion_handoff_and_precision_constants():
    assert math.isclose(HARTREE_TO_EV, 27.211386245988, rel_tol=0.0, abs_tol=0.0)
    assert math.isclose(HARTREE_TO_MEV, 27.211386245988 * 1000.0, rel_tol=0.0, abs_tol=1e-12)
    for forbidden in ("torch", "fairchem", "pyscf"):
        assert forbidden not in sys.modules

    spec = CANONICAL_CANDIDATE_SPECS["omni_p3x"]
    ref = PanelGeometryCase(
        case_id="mlx_case",
        split="holdout",
        variant_group="wt_7pnn",
        charge=-1,
        multiplicity=1,
        ref_energy_ev=2.40,
        ref_excitation_energies_ev=np.array([2.37, 2.43]),
    )
    mlx_pred = PanelPrediction(
        case_id="mlx_case",
        pred_energy_ev=mx.array(2.41, dtype=mx.float32),
        pred_excitation_energies_ev=mx.array([2.42, 2.38], dtype=mx.float32),
        state_overlap_matrix=mx.array([[0.05, 0.98], [0.97, 0.06]], dtype=mx.float32),
        ensemble_energy_std_ev=mx.array(0.015, dtype=mx.float32),
    )
    assert isinstance(mlx_pred.pred_energy_ev, float)
    assert mlx_pred.pred_excitation_energies_ev is not None
    assert mlx_pred.pred_excitation_energies_ev.dtype == np.float64
    with pytest.raises(ValueError, match="read-only"):
        mlx_pred.pred_excitation_energies_ev[0] = 0.0
    res = evaluate_candidate_panel(spec, [ref], [mlx_pred], observable="singlet_excitation")
    assert res.holdout is not None
    assert res.holdout.state_order_swaps == 1
    assert res.holdout.excitation_mae_mev == pytest.approx(10.0, abs=1e-3)

    # Confirm MLX inputs work in evaluate_quantum_fallback too.
    fb = evaluate_quantum_fallback(
        spec,
        observable="singlet_excitation",
        charge=-1,
        multiplicity=1,
        predicted_state_energies_ev=mx.array([0.0, 2.40, 3.05], dtype=mx.float32),
        target_root_index=1,
        energy_std_ev=mx.array(0.02, dtype=mx.float32),
        force_std_ev_ang=mx.array(0.04, dtype=mx.float32),
        tracking_overlap=mx.array(0.96, dtype=mx.float32),
    )
    assert fb.use_quantum_fallback is False
    assert fb.min_adjacent_gap_ev == pytest.approx(0.65, abs=1e-5)

    # Verify each device-like array/scalar is converted at most once at the boundary.
    e_proxy = _CountingArrayProxy(2.41)
    exc_proxy = _CountingArrayProxy([2.42, 2.38])
    ov_proxy = _CountingArrayProxy([[0.05, 0.98], [0.97, 0.06]])
    std_proxy = _CountingArrayProxy(0.015)
    proxy_pred = PanelPrediction(
        case_id="mlx_case",
        pred_energy_ev=e_proxy,  # type: ignore[arg-type]
        pred_excitation_energies_ev=exc_proxy,  # type: ignore[arg-type]
        state_overlap_matrix=ov_proxy,  # type: ignore[arg-type]
        ensemble_energy_std_ev=std_proxy,  # type: ignore[arg-type]
    )
    evaluate_candidate_panel(spec, [ref], [proxy_pred], observable="singlet_excitation")
    assert e_proxy.array_calls == 1
    assert exc_proxy.array_calls == 1
    assert ov_proxy.array_calls == 1
    assert std_proxy.array_calls == 1

    fb_states = _CountingArrayProxy([0.0, 2.40, 3.05])
    fb_std = _CountingArrayProxy(0.02)
    fb_fstd = _CountingArrayProxy(0.04)
    fb_ov = _CountingArrayProxy(0.96)
    evaluate_quantum_fallback(
        spec,
        observable="singlet_excitation",
        charge=-1,
        multiplicity=1,
        predicted_state_energies_ev=fb_states,  # type: ignore[arg-type]
        target_root_index=1,
        energy_std_ev=fb_std,  # type: ignore[arg-type]
        force_std_ev_ang=fb_fstd,  # type: ignore[arg-type]
        tracking_overlap=fb_ov,  # type: ignore[arg-type]
    )
    assert fb_states.array_calls == 1
    assert fb_std.array_calls == 1
    assert fb_fstd.array_calls == 1
    assert fb_ov.array_calls == 1


@pytest.mark.parametrize(
    "bad_call",
    [
        lambda: ModelDomainSpec(
            model_name=" ",
            supported_observables=frozenset({"ground_energy_forces"}),
            allowed_charges=None,
            allowed_multiplicities=None,
            supports_electrostatic_embedding=False,
            identifies_excited_roots_beyond_multiplicity=False,
        ),
        lambda: check_model_applicability(
            CANONICAL_CANDIDATE_SPECS["omni_p3x"],
            observable="unknown_obs",  # type: ignore[arg-type]
            charge=0,
            multiplicity=1,
        ),
        lambda: check_model_applicability(
            CANONICAL_CANDIDATE_SPECS["omni_p3x"],
            observable="singlet_excitation",
            charge=True,  # type: ignore[arg-type]
            multiplicity=1,
        ),
        lambda: check_model_applicability(
            CANONICAL_CANDIDATE_SPECS["omni_p3x"],
            observable="singlet_excitation",
            charge=0,
            multiplicity=0,
        ),
        lambda: compute_weighted_block_stats([], [], block_size=1),
        lambda: compute_weighted_block_stats([1.0, 2.0], [1.0, 0.0], block_size=1),
        lambda: compute_weighted_block_stats([1.0, 2.0], [1.0, 1.0], block_size=0),
        lambda: PanelGeometryCase(
            case_id="bad_wt",
            split="holdout",
            variant_group="wt",
            weight=-1.0,
        ),
        lambda: PanelPrediction(
            case_id="bad_ov",
            state_overlap_matrix=np.array([[1.2, 0.0], [0.0, 0.9]]),
        ),
        lambda: evaluate_quantum_fallback(
            CANONICAL_CANDIDATE_SPECS["omni_p3x"],
            observable="singlet_excitation",
            charge=-1,
            multiplicity=1,
            predicted_state_energies_ev=[2.4, 3.0],
            target_root_index=5,
        ),
        lambda: evaluate_quantum_fallback(
            CANONICAL_CANDIDATE_SPECS["omni_p3x"],
            observable="singlet_excitation",
            charge=-1,
            multiplicity=1,
            tracking_overlap=1.5,
        ),
    ],
)
def test_malformed_inputs_fail_closed(bad_call):
    with pytest.raises(ValueError):
        bad_call()


def test_weighted_block_stats_extreme_weight_scales_and_peaked_boltzmann_variance():
    # Prescaling weights prevents overflow/underflow in w_slice * v_slice inside each block.
    large_stats = compute_weighted_block_stats([1.0e10, 2.0e10], [1.0e305, 1.0e305], block_size=2)
    assert large_stats.mean == pytest.approx(1.5e10, rel=1e-14, abs=0.0)
    assert large_stats.block_variance is None

    tiny_stats = compute_weighted_block_stats(
        [1.0e-10, 2.0e-10], [1.0e-315, 1.0e-315], block_size=2
    )
    assert tiny_stats.mean == pytest.approx(1.5e-10, rel=1e-14, abs=0.0)
    assert tiny_stats.block_variance is None

    # Peaked Boltzmann weights [1, eps, eps] avoid 1 - sum(p^2) cancellation down to 1e-30.
    vals = [10.0, 20.0, 30.0]
    for eps in (1.0e-12, 1.0e-15, 1.0e-17, 1.0e-30):
        stats = compute_weighted_block_stats(vals, [1.0, eps, eps], block_size=1)
        assert stats.block_variance is not None
        assert stats.standard_error is not None
        # Analytic limit as eps -> 0:
        # wsq = eps * (10^2 + 20^2) = 500 * eps, denom = 4 * eps, var = 125.0.
        assert stats.block_variance == pytest.approx(125.0, rel=1e-11, abs=0.0)
        assert stats.standard_error == pytest.approx(math.sqrt(125.0), rel=1e-11, abs=0.0)

    # Anchored grand mean and deviations prevent catastrophic variance blowup at large offset.
    peaked_w = [1.0, 0.56e-16, 0.56e-16]
    const_offset = compute_weighted_block_stats([8.5e9, 8.5e9, 8.5e9], peaked_w, block_size=1)
    assert const_offset.mean == 8.5e9
    assert const_offset.block_variance == 0.0
    assert const_offset.standard_error == 0.0

    shifted_offset = compute_weighted_block_stats(
        [8.5e9, 8.5e9 + 1.0, 8.5e9 + 2.0], peaked_w, block_size=1
    )
    assert shifted_offset.mean == pytest.approx(8.5e9, rel=1e-15, abs=0.0)
    assert shifted_offset.block_variance == pytest.approx(1.25, rel=1e-11, abs=0.0)
    assert shifted_offset.standard_error == pytest.approx(math.sqrt(1.25), rel=1e-11, abs=0.0)

    # Anchoring inside multi-observation blocks preserves zero variance on constant large offsets.
    multi_blk = compute_weighted_block_stats(
        [8.5e9, 8.5e9, 8.5e9, 8.5e9],
        [1.0, 1.12e-16, 1.0, 1.0],
        block_size=2,
    )
    assert multi_blk.mean == 8.5e9
    assert multi_blk.block_variance == 0.0
    assert multi_blk.standard_error == 0.0

    # Extreme +/-1e308 inputs fall back cleanly when shifted differences overflow float64.
    extreme_single = compute_weighted_block_stats([1.0e308, -1.0e308], [1.0, 1.0], block_size=2)
    assert extreme_single.mean == 0.0
    assert extreme_single.block_variance is None
    with pytest.raises(ValueError, match="overflowed float64"):
        compute_weighted_block_stats([1.0e308, -1.0e308], [1.0, 1.0], block_size=1)
    # Sums that would overflow on the way to a finite mean do not matter.
    crowded = compute_weighted_block_stats([1.7e308, 1.7e308, -1.7e308], [1.0] * 3, block_size=3)
    assert crowded.mean == pytest.approx(1.7e308 / 3.0, rel=1e-15)


def _exact_block_stats(
    values: list[float], weights: list[float], block_size: int
) -> tuple[float, float, float]:
    """Return mean, block variance and standard error, rounded once from exact fractions."""
    sums = []
    for start in range(0, len(values), block_size):
        block = slice(start, start + block_size)
        parts = [Fraction(w) for w in weights[block]]
        moment = sum(w * Fraction(v) for w, v in zip(parts, values[block], strict=True))
        sums.append((sum(parts), moment))
    total = sum(weight for weight, _ in sums)
    mean = sum(moment for _, moment in sums) / total
    sum_p2 = sum((weight / total) ** 2 for weight, _ in sums)
    variance = sum(weight / total * (moment / weight - mean) ** 2 for weight, moment in sums)
    variance /= 1 - sum_p2
    return float(mean), float(variance), math.sqrt(variance * sum_p2)


@pytest.mark.parametrize("values", [[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 1.0, 1.0]])
def test_block_error_does_not_depend_on_the_zero_of_the_values(values):
    near = compute_weighted_block_stats(values, [1.0] * 4, block_size=2)
    assert (near.block_variance, near.standard_error) == (0.125, 0.25)
    moved = [value + 2.0**52 for value in values]
    assert [value - 2.0**52 for value in moved] == values
    far = compute_weighted_block_stats(moved, [1.0] * 4, block_size=2)
    assert (far.block_variance, far.standard_error) == (0.125, 0.25)
    assert far.mean == _exact_block_stats(moved, [1.0] * 4, 2)[0]


@pytest.mark.parametrize(
    ("values", "weights", "block_size"),
    [
        # The last block is partial.
        ([3.0, -1.0, 4.0, 2.0, 9.0], [0.4, 0.2, 0.3, 0.1, 0.5], 2),
        ([3.0, -1.0, 4.0, 2.0, 9.0, 7.0, 7.0], [1.0, 2.0, 0.5, 3.0, 0.1, 5.0, 0.7], 3),
        ([3.0, -1.0, 4.0, 2.0, 9.0], [0.4, 0.2, 0.3, 0.1, 0.5], 1),
    ],
)
@pytest.mark.parametrize("offset", [0.0, -(2.0**51)])
def test_block_statistics_agree_with_exact_fractions(values, weights, block_size, offset):
    moved = [value + offset for value in values]
    stats = compute_weighted_block_stats(moved, weights, block_size=block_size)
    mean, variance, error = _exact_block_stats(moved, weights, block_size)
    assert stats.mean == pytest.approx(mean, rel=1e-15, abs=0.0)
    assert stats.block_variance == pytest.approx(variance, rel=1e-13, abs=0.0)
    assert stats.standard_error == pytest.approx(error, rel=1e-13, abs=0.0)


@pytest.mark.parametrize("weights", [[1.0] * 6, [0.3, 0.2, 0.3, 0.7, 0.1, 0.4]])
def test_large_values_that_cancel_leave_the_small_ones(weights):
    values = [1.0e12, 1.0e-3, -1.0e12, 0.0, 2.0e-3, 0.0]
    whole = compute_weighted_block_stats(values[:3], weights[:3], block_size=3)
    assert whole.mean == pytest.approx(1.0e-3 * weights[1] / sum(weights[:3]), rel=1e-14, abs=0.0)
    stats = compute_weighted_block_stats(values, weights, block_size=3)
    expected = _exact_block_stats(values, weights, 3)
    for found, exact in zip(
        (stats.mean, stats.block_variance, stats.standard_error), expected, strict=True
    ):
        assert found == pytest.approx(exact, rel=1e-13, abs=0.0)


def test_weights_beyond_the_range_of_float64_are_refused_and_small_ones_kept():
    with pytest.raises(ValueError, match="share of block 1 in the total weight is too small"):
        compute_weighted_block_stats([0.0, 1.0], [1.0e280, 1.0e-58])
    # Within one block such a weight has no effect on the mean.
    assert compute_weighted_block_stats([2.0, 1.0], [1.0e280, 1.0e-58], block_size=2).mean == 2.0
    # The products of a small share and a small squared difference would underflow.
    for offset in (0.0, 2.0**52):
        stats = compute_weighted_block_stats([offset, offset + 1.0], [1.0, 1.0e-300])
        assert stats.block_variance == pytest.approx(0.5, rel=1e-14)


def test_constant_values_and_single_blocks_are_exact_far_from_zero():
    for value in (2.0**52 + 1.0, -1.1e9 / 3.0):
        for block_size in (1, 2, 3):
            flat = compute_weighted_block_stats(
                [value] * 7, [0.4, 0.2, 0.3, 0.1, 0.5, 0.7, 0.6], block_size=block_size
            )
            assert (flat.mean, flat.block_variance, flat.standard_error) == (value, 0.0, 0.0)
    whole = compute_weighted_block_stats([2.0**52, 2.0**52 + 4.0], [3.0, 1.0], block_size=10**30)
    assert (whole.mean, whole.n_blocks) == (2.0**52 + 1.0, 1)
    assert whole.block_variance is None and whole.standard_error is None


def test_block_statistics_do_not_depend_on_the_scale_of_the_weights():
    values = [2.0**40 + value for value in (3.0, -1.0, 4.0, 2.0, 9.0)]
    weights = np.array([0.4, 0.2, 0.3, 0.1, 0.5])
    expected = compute_weighted_block_stats(values, weights, block_size=2)
    for scale in (1.0 / math.fsum(weights), 1.0e300, 1.0e-300):
        stats = compute_weighted_block_stats(values, scale * weights, block_size=2)
        for name in ("mean", "block_variance", "standard_error", "effective_blocks"):
            assert getattr(stats, name) == pytest.approx(getattr(expected, name), rel=1e-13)


def test_block_statistics_accept_views_and_device_arrays_without_changing_them():
    values = np.array([3.0, 99.0, -1.0, 99.0, 4.0, 99.0, 2.0, 99.0, 9.0], dtype=np.float32)
    weights = np.array([4.0, 2.0, 3.0, 1.0, 5.0], dtype=np.float32)
    before = values.copy(), weights.copy()
    expected = compute_weighted_block_stats(values[::2].tolist(), weights.tolist(), block_size=2)
    proxies = _CountingArrayProxy(values[::2]), _CountingArrayProxy(weights)
    # Without a length the size is known only after the conversion.
    with pytest.raises(ValueError, match="1D arrays"):
        compute_weighted_block_stats(*proxies, block_size=2)
    assert [proxy.array_calls for proxy in proxies] == [0, 0]
    for proxy in proxies:
        proxy.shape = (5,)
    for inputs in (
        (values[::2], weights),
        (values.astype(np.float64)[::2], weights.astype(np.float64)),
        (mx.array(values)[::2], mx.array(weights)),
        proxies,
    ):
        assert compute_weighted_block_stats(*inputs, block_size=2) == expected
    assert [proxy.array_calls for proxy in proxies] == [1, 1]
    np.testing.assert_array_equal(values, before[0])
    np.testing.assert_array_equal(weights, before[1])


@pytest.mark.parametrize(
    "wrong", [np.ones((3, 3)), [np.ones(3)] * 3, [[1.0], [2.0]], [None, 1.0], 1.0, None, "ab"]
)
def test_input_that_is_no_series_is_refused_before_a_conversion(monkeypatch, wrong):
    monkeypatch.setattr(_admission, "admit", lambda **_: pytest.fail("requested memory"))
    monkeypatch.setattr(model_eval, "_as_cpu_f64_array", lambda *_, **__: pytest.fail("converted"))
    right = [1.0] * (len(wrong) if hasattr(wrong, "__len__") else 1)
    for inputs in ((wrong, right), (right, wrong)):
        with pytest.raises(ValueError, match="1D arrays"):
            compute_weighted_block_stats(*inputs)


def test_block_statistics_request_memory_once_and_first(monkeypatch):
    requests = []

    def record(*, additional_bytes: int) -> None:
        requests.append(additional_bytes)

    monkeypatch.setattr(_admission, "admit", record)
    values = np.random.default_rng(3).normal(size=2000).tolist()
    weights = [1.0] * len(values)
    for block_size in (1, 7):
        compute_weighted_block_stats(values, weights, block_size=block_size)
        requests.clear()
        tracemalloc.start()
        compute_weighted_block_stats(values, weights, block_size=block_size)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert len(requests) == 1
        assert peak < requests[0] < 4 * peak

    # Blocks of one observation need no mean of their own.
    calls = []
    mean = model_eval._weighted_mean
    with monkeypatch.context() as patch:
        patch.setattr(model_eval, "_weighted_mean", lambda *a: calls.append(a) or mean(*a))
        compute_weighted_block_stats(values, weights, block_size=1)
    assert len(calls) == 1

    def refuse(*, additional_bytes: int) -> None:
        raise MemoryError("refused")

    monkeypatch.setattr(_admission, "admit", refuse)
    monkeypatch.setattr(
        model_eval,
        "_as_cpu_f64_array",
        lambda *_, **__: pytest.fail("converted before the request"),
    )
    with pytest.raises(MemoryError, match="refused"):
        compute_weighted_block_stats(values, weights)
