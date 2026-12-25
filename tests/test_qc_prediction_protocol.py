"""Deterministic CPU unit tests for frozen protocols, OADF holdout, and BIC selection."""

from __future__ import annotations

import copy
import math
import pickle
import struct
import subprocess
import sys
from dataclasses import dataclass, fields, replace

import numpy as np
import pytest

from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.embedding_selection import select_embedding_shell
from mlx_atomistic.qc.photophysics import (
    PhotophysicalRates,
    compute_optical_modulation_curve,
    simulate_oadf_gate,
    simulate_safire_frequency_response,
)
from mlx_atomistic.qc.prediction_protocol import (
    FrozenHoldoutReport,
    FrozenPredictionProtocol,
    HoldoutSettings,
    MechanismComparisonResult,
    MechanismHypothesis,
    ProtocolInputs,
    ProtocolIntegrityReport,
    ProtocolInvalidatedError,
    RateParameterEntry,
    UncertaintySweepResult,
    compare_dark_state_mechanisms,
    evaluate_frozen_oadf_holdout,
    freeze_prediction_protocol,
    sweep_assumed_rate_uncertainty,
    verify_protocol_integrity,
)
from mlx_atomistic.qc.state_tracking import match_excited_states


def _mvenus_parent_rates() -> PhotophysicalRates:
    """Return a 4-state mVenus-like rate set with a 0.5 ms triplet lifetime."""

    return PhotophysicalRates(
        k_r=2.0e8,
        k_ic=1.0e8,
        k_isc=1.0e6,
        k_t1_decay=2000.0,
        k_tn_ic=9.0e10,
        k_risc=8.0e9,
        sigma_s0_s1_cm2=2.0e-16,
        sigma_t1_tn_cm2=5.0e-17,
        primary_wavelength_nm=515.0,
        secondary_wavelength_nm=830.0,
        k_tn_to_s0=2.0e9,
    )


def _mvenus_h148s_rates() -> PhotophysicalRates:
    """Return a 5-state mVenus/H148S-like rate set with 0.5 ms T1 and 60 ms D."""

    return PhotophysicalRates(
        k_r=2.0e8,
        k_ic=1.0e8,
        k_isc=1.0e6,
        k_t1_decay=2000.0,
        k_tn_ic=9.0e10,
        k_risc=8.0e9,
        sigma_s0_s1_cm2=2.0e-16,
        sigma_t1_tn_cm2=5.0e-17,
        primary_wavelength_nm=515.0,
        secondary_wavelength_nm=830.0,
        k_tn_to_s0=2.0e9,
        include_second_dark=True,
        k_s1_to_d=1.2e4,
        k_t1_to_d=250.0,
        k_d_decay=1.0 / 0.060,
        sigma_d_to_s0_cm2=4.0e-19,
        sigma_d_to_s1_cm2=1.0e-19,
    )


def _all_nonzero_rates() -> PhotophysicalRates:
    """Return a 5-state model where every rate is nonzero, including any added later."""

    known = _mvenus_h148s_rates()
    return replace(known, **{f.name: getattr(known, f.name) or 1.0 for f in fields(known)})


def _default_oadf_gates() -> np.ndarray:
    """Return six equal-width non-overlapping post-prompt OADF gate windows."""

    t0 = 1.0e-6
    width = 40.0e-6
    return np.array(
        [[t0 + idx * width, t0 + (idx + 1) * width] for idx in range(6)],
        dtype=np.float64,
    )


def _rate_entry(rates: PhotophysicalRates, name: str) -> RateParameterEntry:
    """Return a provenance entry that matches one model rate."""

    unit = "cm^2" if name.endswith("_cm2") else "s^-1"
    return RateParameterEntry(
        name=name, value=getattr(rates, name), unit=unit, origin="experimental_source"
    )


def _sample_protocol_inputs() -> ProtocolInputs:
    """Construct a complete mVenus_7PNN_chainA pre-registered protocol fixture."""

    geom = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.64561657, 0.0, 0.0],
            [3.96842486, 2.29116719, 0.0],
            [1.32280829, 2.29116719, 0.25],
        ],
        dtype=np.float64,
    )
    field = PointChargeField(
        coords_bohr=np.array(
            [
                [0.0, 0.0, 4.0],
                [0.0, 1.4, 4.5],
                [0.0, -1.4, 4.5],
                [0.0, 0.0, 25.0],
            ],
            dtype=np.float64,
        ),
        charges=np.array([-0.834, 0.417, 0.417, -0.5], dtype=np.float64),
    )
    shell = select_embedding_shell(
        field,
        anchors_bohr=geom,
        group_ids=[10, 10, 10, 20],
        cutoff_bohr=10.0,
    )
    ref_states = np.eye(3, dtype=np.float64)
    tgt_states = np.array(
        [
            [0.98, 0.19899749, 0.0],
            [-0.19899749, 0.98, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    tracking = match_excited_states(ref_states, tgt_states)

    rates = _mvenus_parent_rates()
    entries = (
        *(
            _rate_entry(rates, name)
            for name in ("k_ic", "k_isc", "k_tn_ic", "sigma_s0_s1_cm2", "sigma_t1_tn_cm2")
        ),
        RateParameterEntry(
            name="k_r",
            value=2.0e8,
            unit="s^-1",
            origin="experimental_source",
            reference_note="mVenus S1 radiative rate baseline",
        ),
        RateParameterEntry(
            name="k_t1_decay",
            value=2000.0,
            unit="s^-1",
            origin="calibration_fitted",
            uncertainty_bounds=(1500.0, 2500.0),
            reference_note="0.5 ms parent mVenus component",
        ),
        RateParameterEntry(
            name="k_risc",
            value=8.0e9,
            unit="s^-1",
            origin="assumed",
            uncertainty_bounds=(2.0e9, 1.6e10),
            reference_note="Omitted T -> S1 branch in literature Table 1",
        ),
        RateParameterEntry(
            name="k_tn_to_s0",
            value=2.0e9,
            unit="s^-1",
            origin="assumed",
            uncertainty_bounds=(0.0, 8.0e9),
            reference_note="Competing nonemissive Tn -> S0 recovery branch",
        ),
    )

    return ProtocolInputs.from_components(
        construct_id="mVenus_7PNN_chainA",
        geometry_positions_bohr=geom,
        atomic_numbers=(6, 6, 7, 8),
        embedding_shell=shell,
        qm_charge=-1,
        qm_spin=0,
        state_tracking=tracking,
        electronic_method="ri-adc2",
        orbital_basis="def2-svp",
        aux_basis="def2-svp-rifit",
        software_revision="0123abc",
        primary_wavelength_nm=515.0,
        secondary_wavelength_nm=830.0,
        oadf_gate_windows_s=_default_oadf_gates(),
        calibration_secondary_intensities_w_cm2=(200.0, 400.0, 600.0, 800.0),
        safire_frequencies_hz=(1.0, 10.0, 100.0, 1000.0, 10000.0),
        rates=rates,
        rate_parameters=entries,
        holdout_settings=HoldoutSettings(
            holdout_secondary_intensity_w_cm2=500.0, prep_primary_intensity_w_cm2=2.0e4
        ),
        error_budgets={
            "oadf_holdout_rel_rate": 0.05,
            "stokes_shift_mev": 15.0,
            "safire_phase_rad": 0.15,
        },
    )


def test_protocol_freeze_immutability_and_tamper_invalidation():
    inputs = _sample_protocol_inputs()
    frozen = freeze_prediction_protocol(inputs)
    assert isinstance(frozen, FrozenPredictionProtocol)
    assert frozen.construct_id == "mVenus_7PNN_chainA"
    assert len(frozen.protocol_fingerprint) == 64
    assert frozen.assumed_or_fitted_parameters == ("k_risc", "k_t1_decay", "k_tn_to_s0")

    report = verify_protocol_integrity(frozen, inputs)
    assert isinstance(report, ProtocolIntegrityReport)
    assert report.valid is True
    assert report.changed_components == ()
    assert report.expected_fingerprint == report.observed_fingerprint

    # Canonical sorting of rate_parameters and error_budgets preserves exact fingerprint.
    reordered = replace(
        inputs,
        rate_parameters=tuple(reversed(inputs.rate_parameters)),
        error_budgets={
            "safire_phase_rad": 0.15,
            "oadf_holdout_rel_rate": 0.05,
            "stokes_shift_mev": 15.0,
        },
    )
    assert verify_protocol_integrity(frozen, reordered).valid is True
    assert freeze_prediction_protocol(reordered).protocol_fingerprint == frozen.protocol_fingerprint

    # Arrays and budget mappings on ProtocolInputs and FrozenPredictionProtocol are read-only.
    with pytest.raises(ValueError, match="read-only"):
        inputs.geometry_positions_bohr[0, 0] = 99.0
    with pytest.raises(ValueError, match="read-only"):
        inputs.oadf_gate_windows_s[0, 0] = 0.0
    with pytest.raises(TypeError):
        inputs.error_budgets["oadf_holdout_rel_rate"] = 0.99  # type: ignore[index]
    with pytest.raises(TypeError):
        frozen.error_budgets["oadf_holdout_rel_rate"] = 0.99  # type: ignore[index]

    # 1. Perturb geometry by 1e-12 Bohr and by exact 1 ULP.
    geom_pert = inputs.geometry_positions_bohr.copy()
    geom_pert[0, 0] += 1e-12
    live_geom = replace(inputs, geometry_positions_bohr=geom_pert)
    rep_geom = verify_protocol_integrity(frozen, live_geom)
    assert rep_geom.valid is False
    assert rep_geom.changed_components == ("geometry",)

    geom_ulp = inputs.geometry_positions_bohr.copy()
    geom_ulp[1, 0] = float(np.nextafter(geom_ulp[1, 0], math.inf))
    live_ulp = replace(inputs, geometry_positions_bohr=geom_ulp)
    rep_ulp = verify_protocol_integrity(frozen, live_ulp)
    assert rep_ulp.valid is False
    assert rep_ulp.changed_components == ("geometry",)

    # 2. Select a different MM atom.
    live_emb = replace(inputs, selected_mm_indices=(0, 1, 3))
    rep_emb = verify_protocol_integrity(frozen, live_emb)
    assert rep_emb.valid is False
    assert rep_emb.changed_components == ("embedding",)

    # 3. Swap state_assignment_map.
    live_state = replace(inputs, state_assignment_map=(1, 0, 2))
    rep_state = verify_protocol_integrity(frozen, live_state)
    assert rep_state.valid is False
    assert rep_state.changed_components == ("state_map",)

    # 4. Relabel an assumed rate as fitted after freeze.
    tweaked_params = tuple(
        replace(entry, origin="calibration_fitted") if entry.name == "k_risc" else entry
        for entry in inputs.rate_parameters
    )
    live_param = replace(inputs, rate_parameters=tweaked_params)
    rep_param = verify_protocol_integrity(frozen, live_param)
    assert rep_param.valid is False
    assert rep_param.changed_components == ("parameters",)

    # 5. Multi-component tampering pinpoints every mutated component in canonical order.
    live_multi = replace(
        inputs,
        geometry_positions_bohr=geom_pert,
        electronic_method="ri-cis-d",
        error_budgets={**dict(inputs.error_budgets), "oadf_holdout_rel_rate": 0.25},
    )
    rep_multi = verify_protocol_integrity(frozen, live_multi)
    assert rep_multi.valid is False
    assert rep_multi.changed_components == ("geometry", "method", "budgets")

    # Every tampered protocol fails closed with ProtocolInvalidatedError before holdout runs.
    for tampered in (live_geom, live_ulp, live_emb, live_state, live_param, live_multi):
        with pytest.raises(ProtocolInvalidatedError, match="invalidated"):
            evaluate_frozen_oadf_holdout(
                frozen,
                tampered,
            )

    # Holdout equal to or within 1e-9 relative tolerance of a calibration intensity is rejected.
    for leaked_i2 in (400.0, 400.0 * (1.0 + 5.0e-10)):
        leaked = replace(
            inputs,
            holdout_settings=replace(
                inputs.holdout_settings, holdout_secondary_intensity_w_cm2=leaked_i2
            ),
        )
        with pytest.raises(ProtocolInvalidatedError, match="leakage"):
            freeze_prediction_protocol(leaked)

    # Low-overlap unverified state assignment (e.g. unresolved T2 overlap 0.080) is rejected.
    unverified_inputs = replace(inputs, min_state_overlap=0.08)
    with pytest.raises(ProtocolInvalidatedError, match="Unverified state assignment"):
        freeze_prediction_protocol(unverified_inputs)

    # Wavelength drift between the protocol and its rate model is rejected.
    with pytest.raises(ValueError, match="wavelengths"):
        replace(inputs, rates=replace(inputs.rates, secondary_wavelength_nm=800.0))

    # Missing required error budget is rejected.
    no_oadf_budget = replace(inputs, error_budgets={"stokes_shift_mev": 15.0})
    with pytest.raises(ProtocolInvalidatedError, match="oadf_holdout_rel_rate"):
        freeze_prediction_protocol(no_oadf_budget)


def test_protocol_inputs_validation_rejects_unmatched_states_and_bad_gates():
    base = _sample_protocol_inputs()

    # Negative/unmatched state index rejected.
    with pytest.raises(ValueError, match="state_assignment_map"):
        replace(base, state_assignment_map=(0, -1, 2))

    # Duplicate target state index rejected.
    with pytest.raises(ValueError, match="duplicate"):
        replace(base, state_assignment_map=(0, 1, 1))

    # Unequal-width OADF gates rejected.
    with pytest.raises(ValueError, match="equal-width"):
        replace(base, oadf_gate_windows_s=np.array([[1e-6, 21e-6], [21e-6, 81e-6]]))

    # Overlapping OADF gates rejected.
    with pytest.raises(ValueError, match="non-overlapping"):
        replace(base, oadf_gate_windows_s=np.array([[1e-6, 41e-6], [30e-6, 70e-6]]))

    # Fewer than 3 distinct calibration intensities rejected.
    with pytest.raises(ValueError, match="at least 3"):
        replace(base, calibration_secondary_intensities_w_cm2=(200.0, 400.0))
    with pytest.raises(ValueError, match="distinct"):
        replace(base, calibration_secondary_intensities_w_cm2=(200.0, 400.0, 400.0))

    # Invalid RateParameterEntry uncertainty bounds rejected.
    with pytest.raises(ValueError, match="0.0 <= low <= value <= high"):
        RateParameterEntry(
            name="k_risc",
            value=8.0e9,
            unit="s^-1",
            origin="assumed",
            uncertainty_bounds=(9.0e9, 1.2e10),
        )

    # Ambiguous StateTrackingResult rejected by ProtocolInputs.from_components.
    rot45 = np.array(
        [[math.sqrt(0.5), math.sqrt(0.5)], [-math.sqrt(0.5), math.sqrt(0.5)]],
        dtype=np.float64,
    )
    ambig_tracking = match_excited_states(np.eye(2), rot45)
    assert ambig_tracking.is_ambiguous is True
    shell = select_embedding_shell(
        PointChargeField(np.array([[0.0, 0.0, 4.0]]), np.array([-0.5])),
        anchors_bohr=base.geometry_positions_bohr,
        group_ids=[0],
        cutoff_bohr=10.0,
    )
    with pytest.raises(ProtocolInvalidatedError, match="ambiguous"):
        ProtocolInputs.from_components(
            construct_id=base.construct_id,
            geometry_positions_bohr=base.geometry_positions_bohr,
            atomic_numbers=base.atomic_numbers,
            embedding_shell=shell,
            state_tracking=ambig_tracking,
            qm_charge=base.qm_charge,
            qm_spin=base.qm_spin,
            electronic_method=base.electronic_method,
            orbital_basis=base.orbital_basis,
            aux_basis=base.aux_basis,
            software_revision=base.software_revision,
            primary_wavelength_nm=base.primary_wavelength_nm,
            secondary_wavelength_nm=base.secondary_wavelength_nm,
            oadf_gate_windows_s=base.oadf_gate_windows_s,
            calibration_secondary_intensities_w_cm2=base.calibration_secondary_intensities_w_cm2,
            safire_frequencies_hz=base.safire_frequencies_hz,
            rates=base.rates,
            rate_parameters=base.rate_parameters,
            holdout_settings=base.holdout_settings,
            error_budgets=base.error_budgets,
        )


def test_end_to_end_frozen_oadf_multi_intensity_holdout_and_uncertainty_sweep():
    inputs = _sample_protocol_inputs()
    frozen = freeze_prediction_protocol(inputs)
    rates = _mvenus_parent_rates()

    report = evaluate_frozen_oadf_holdout(
        frozen,
        inputs,
    )
    assert isinstance(report, FrozenHoldoutReport)
    assert report.integrity.valid is True
    assert report.calibration_secondary_intensities_w_cm2 == (200.0, 400.0, 600.0, 800.0)
    assert report.holdout_secondary_intensity_w_cm2 == pytest.approx(500.0)
    assert report.simulated_holdout_rel_error < 1e-3
    assert report.passed_error_budget is True
    assert report.holdout_observed_rate_s_inv is None
    assert report.observed_holdout_rel_error is None
    assert report.intensity_fit.lifetime_s is not None
    assert report.intensity_fit.lifetime_s == pytest.approx(1.0 / rates.k_t1_decay, rel=1e-3)
    ci_low, ci_high = report.predicted_holdout_rate_ci95_s_inv
    assert ci_low <= report.predicted_holdout_rate_s_inv <= ci_high

    # Explicit observed calibration rates + known errors produce exact correlated WLS CI
    # strictly tighter at interior I=500 than ignoring Cov(b0, b1).
    obs_cal_rates = [r * 1.002 for r in report.calibration_rates_used_s_inv]
    obs_cal_se = [15.0, 20.0, 25.0, 30.0]
    obs_holdout = report.simulated_holdout_rate_s_inv * 1.002
    measured_inputs = replace(
        inputs,
        holdout_settings=replace(
            inputs.holdout_settings,
            calibration_observed_rates_s_inv=obs_cal_rates,
            calibration_rate_standard_errors_s_inv=obs_cal_se,
        ),
    )
    report_obs = evaluate_frozen_oadf_holdout(
        freeze_prediction_protocol(measured_inputs),
        measured_inputs,
        holdout_observed_rate_s_inv=obs_holdout,
    )
    assert report_obs.observed_holdout_rel_error is not None
    assert report_obs.observed_holdout_rel_error < 1e-3
    assert report_obs.simulated_vs_observed_rel_error == pytest.approx(0.002 / 1.002, rel=1e-6)
    assert report_obs.passed_error_budget is True
    naive_se = math.hypot(
        report_obs.intensity_fit.zero_intensity_rate_se_s_inv,
        500.0 * report_obs.intensity_fit.slope_se_cm2_per_j,
    )
    assert report_obs.predicted_holdout_rate_se_s_inv < naive_se

    # Unresolved calibration trace (blank secondary intensity 0.0) fails closed.
    blank_inputs = replace(
        inputs,
        calibration_secondary_intensities_w_cm2=(0.0, 200.0, 400.0, 600.0),
    )
    frozen_blank = freeze_prediction_protocol(blank_inputs)
    with pytest.raises(ValueError, match="Unresolved calibration OADF trace"):
        evaluate_frozen_oadf_holdout(
            frozen_blank,
            blank_inputs,
        )

    # Assumed branching uncertainty sweep contrasting CW enhancement vs OADF photon yield.
    sweep_entries = (
        RateParameterEntry(
            name="k_r",
            value=rates.k_r,
            unit="s^-1",
            origin="ab_initio",
            uncertainty_bounds=(1.8e8, 2.2e8),
        ),
        RateParameterEntry(
            name="k_risc",
            value=rates.k_risc,
            unit="s^-1",
            origin="assumed",
            uncertainty_bounds=(2.0e9, 1.6e10),
        ),
        RateParameterEntry(
            name="k_tn_to_s0",
            value=rates.k_tn_to_s0,
            unit="s^-1",
            origin="assumed",
            uncertainty_bounds=(0.0, 1.0e10),
        ),
        RateParameterEntry(
            name="k_t1_decay",
            value=rates.k_t1_decay,
            unit="s^-1",
            origin="calibration_fitted",
            uncertainty_bounds=None,
        ),
    )

    def _cw_enhancement(r: PhotophysicalRates) -> float:
        mod = compute_optical_modulation_curve(r, 2.0e4, [5.0e3])
        return float(mod.enhancement_percent[0])

    def _oadf_yield(r: PhotophysicalRates) -> float:
        res = simulate_oadf_gate(
            r,
            gate_windows_s=_default_oadf_gates(),
            prep_primary_intensity_w_cm2=2.0e4,
            secondary_intensity_w_cm2=500.0,
        )
        return float(res.total_net_delayed_photons)

    cw_sweep = sweep_assumed_rate_uncertainty(rates, sweep_entries, _cw_enhancement, n_grid=5)
    oadf_sweep = sweep_assumed_rate_uncertainty(rates, sweep_entries, _oadf_yield, n_grid=5)
    assert isinstance(cw_sweep, UncertaintySweepResult)
    assert isinstance(oadf_sweep, UncertaintySweepResult)

    # Only assumed/fitted entries with bounds are swept, and unbounded fitted entries are flagged.
    assert tuple(s.name for s in cw_sweep.per_parameter_spans) == ("k_risc", "k_tn_to_s0")
    assert cw_sweep.unbounded_assumed_or_fitted == ("k_t1_decay",)
    assert cw_sweep.n_corner_evaluations == 4

    # CW enhancement increases monotonically with both k_risc and k_tn_to_s0.
    cw_risc = cw_sweep.spans_by_name["k_risc"].grid_observables
    cw_s0 = cw_sweep.spans_by_name["k_tn_to_s0"].grid_observables
    assert all(cw_risc[i] < cw_risc[i + 1] for i in range(len(cw_risc) - 1))
    assert all(cw_s0[i] < cw_s0[i + 1] for i in range(len(cw_s0) - 1))
    assert cw_sweep.min_corner_parameters == {"k_risc": 2.0e9, "k_tn_to_s0": 0.0}
    assert cw_sweep.max_corner_parameters == {"k_risc": 1.6e10, "k_tn_to_s0": 1.0e10}
    assert (
        cw_sweep.joint_min_observable
        < cw_sweep.nominal_observable
        < cw_sweep.joint_max_observable
    )

    # OADF photon yield increases monotonically with k_risc but decreases with k_tn_to_s0.
    oadf_risc = oadf_sweep.spans_by_name["k_risc"].grid_observables
    oadf_s0 = oadf_sweep.spans_by_name["k_tn_to_s0"].grid_observables
    assert all(oadf_risc[i] < oadf_risc[i + 1] for i in range(len(oadf_risc) - 1))
    assert all(oadf_s0[i] > oadf_s0[i + 1] for i in range(len(oadf_s0) - 1))
    assert oadf_sweep.min_corner_parameters == {"k_risc": 2.0e9, "k_tn_to_s0": 1.0e10}
    assert oadf_sweep.max_corner_parameters == {"k_risc": 1.6e10, "k_tn_to_s0": 0.0}
    assert (
        oadf_sweep.joint_min_observable
        < oadf_sweep.nominal_observable
        < oadf_sweep.joint_max_observable
    )


def test_dark_state_bic_discrimination_parsimony_and_dual_timescale_selection():
    freqs = np.geomspace(1.0, 1.0e5, 16, dtype=np.float64)
    gates = _default_oadf_gates()
    i1 = 2.0e4
    i2_safire = 2.0e3
    i2_holdout = 500.0

    rates_4 = _mvenus_parent_rates()
    rates_5_decoupled = replace(rates_4, include_second_dark=True)
    rates_5_weak = replace(
        rates_4,
        include_second_dark=True,
        k_s1_to_d=1.0e2,
        k_d_decay=20.0,
        sigma_d_to_s0_cm2=1.0e-19,
    )
    rates_5_h148s = _mvenus_h148s_rates()

    # Case 1: Pure 4-state T1 synthetic data (0.5 ms). Parsimony + BIC selects 4-state T1.
    safire_4 = simulate_safire_frequency_response(
        rates_4,
        primary_intensity_w_cm2=i1,
        secondary_high_w_cm2=i2_safire,
        frequencies_hz=freqs,
    )
    oadf_4 = simulate_oadf_gate(
        rates_4,
        gate_windows_s=gates,
        prep_primary_intensity_w_cm2=i1,
        secondary_intensity_w_cm2=i2_holdout,
    )

    hyp_4 = MechanismHypothesis(
        name="single_triplet_T1",
        rates=rates_4,
        n_free_parameters=4,
        requires_independent_structural_evidence=(
            "triplet_epr_or_transient_absorption_700_900nm",
        ),
    )
    hyp_5_dec = MechanismHypothesis(
        name="triplet_plus_redundant_D",
        rates=rates_5_decoupled,
        n_free_parameters=9,
        requires_independent_structural_evidence=(
            "time_resolved_ir_cis_trans_isomerization_check",
        ),
    )
    hyp_5_weak = MechanismHypothesis(
        name="triplet_plus_weak_D",
        rates=rates_5_weak,
        n_free_parameters=9,
        requires_independent_structural_evidence=(
            "pH_titration_chromophore_protonation_check",
        ),
    )

    res_pure4 = compare_dark_state_mechanisms(
        [hyp_4, hyp_5_dec, hyp_5_weak],
        primary_intensity_w_cm2=i1,
        safire_frequencies_hz=freqs,
        observed_safire_depths=safire_4.modulation_depths,
        observed_safire_phases_rad=safire_4.phase_lags_rad,
        secondary_high_w_cm2=i2_safire,
        holdout_oadf_windows_s=gates,
        holdout_secondary_w_cm2=i2_holdout,
        observed_holdout_oadf_photons=oadf_4.net_delayed_photons,
    )
    assert isinstance(res_pure4, MechanismComparisonResult)
    assert res_pure4.selected_mechanism == "single_triplet_T1"
    assert res_pure4.selected_include_second_dark is False
    assert res_pure4.parsimony_rejected_five_state is True
    assert res_pure4.delta_bic_four_vs_five is not None
    assert res_pure4.delta_bic_four_vs_five < -10.0
    assert res_pure4.n_observations == 2 * len(freqs) + len(gates)
    assert res_pure4.unverified_structural_evidence == (
        "triplet_epr_or_transient_absorption_700_900nm",
    )

    # Case 2: Dual-timescale 0.5 ms + 60 ms H148S-like data.
    # 5-state T1 + D decisively beats 4-state models (Delta BIC > 20) while retaining
    # explicit unverified structural evidence so kinetics alone cannot identify D.
    safire_5 = simulate_safire_frequency_response(
        rates_5_h148s,
        primary_intensity_w_cm2=i1,
        secondary_high_w_cm2=i2_safire,
        frequencies_hz=freqs,
    )
    oadf_5 = simulate_oadf_gate(
        rates_5_h148s,
        gate_windows_s=gates,
        prep_primary_intensity_w_cm2=i1,
        secondary_intensity_w_cm2=i2_holdout,
    )
    # Confirm the synthetic H148S trace has a clear low-frequency SAFIRe shoulder vs 4-state.
    assert float(safire_5.modulation_depths[0]) > float(safire_4.modulation_depths[0])

    rates_4_slow_attempt = replace(rates_4, k_t1_decay=120.0)
    hyp_4_slow = MechanismHypothesis(
        name="single_triplet_slow_fit",
        rates=rates_4_slow_attempt,
        n_free_parameters=4,
        requires_independent_structural_evidence=("transient_absorption_700_900nm",),
    )
    hyp_5_iso = MechanismHypothesis(
        name="triplet_plus_photoisomer_D",
        rates=rates_5_h148s,
        n_free_parameters=9,
        requires_independent_structural_evidence=(
            "cryo_or_time_resolved_ir_chromophore_cis_trans",
            "qm_mm_excited_state_torsion_barrier",
        ),
    )
    hyp_5_prot = MechanismHypothesis(
        name="triplet_plus_protonated_D",
        rates=rates_5_h148s,
        n_free_parameters=9,
        requires_independent_structural_evidence=(
            "pH_dependent_390_515nm_absorption_band",
            "h148s_proton_wire_qm_mm_pka",
        ),
    )

    res_dual = compare_dark_state_mechanisms(
        [hyp_4, hyp_4_slow, hyp_5_iso, hyp_5_prot],
        primary_intensity_w_cm2=i1,
        safire_frequencies_hz=freqs,
        observed_safire_depths=safire_5.modulation_depths,
        observed_safire_phases_rad=safire_5.phase_lags_rad,
        secondary_high_w_cm2=i2_safire,
        holdout_oadf_windows_s=gates,
        holdout_secondary_w_cm2=i2_holdout,
        observed_holdout_oadf_photons=oadf_5.net_delayed_photons,
    )
    assert res_dual.selected_include_second_dark is True
    assert res_dual.selected_mechanism in (
        "triplet_plus_photoisomer_D",
        "triplet_plus_protonated_D",
    )
    assert res_dual.parsimony_rejected_five_state is False
    assert res_dual.delta_bic_four_vs_five is not None
    assert res_dual.delta_bic_four_vs_five > 20.0
    assert len(res_dual.unverified_structural_evidence) >= 2
    # Kinetically identical photoisomer vs protonation models are explicitly flagged as
    # indistinguishable by kinetics alone.
    other_5 = (
        "triplet_plus_protonated_D"
        if res_dual.selected_mechanism == "triplet_plus_photoisomer_D"
        else "triplet_plus_photoisomer_D"
    )
    assert other_5 in res_dual.indistinguishable_hypotheses

    # Case 3: A 5-state model that lowers BIC on SAFIRe (Delta BIC > 6) but fails to improve
    # held-out OADF error under pulsed preparation is strictly rejected in favor of 4-state T1.
    oadf_4_pulsed = simulate_oadf_gate(
        rates_4,
        gate_windows_s=gates,
        prep_primary_intensity_w_cm2=i1,
        secondary_intensity_w_cm2=i2_holdout,
        prep_duration_s=2.0e-4,
    )
    res_holdout_guard = compare_dark_state_mechanisms(
        [hyp_4, hyp_5_iso],
        primary_intensity_w_cm2=i1,
        safire_frequencies_hz=freqs,
        observed_safire_depths=safire_5.modulation_depths,
        observed_safire_phases_rad=safire_5.phase_lags_rad,
        secondary_high_w_cm2=i2_safire,
        holdout_oadf_windows_s=gates,
        holdout_secondary_w_cm2=i2_holdout,
        observed_holdout_oadf_photons=oadf_4_pulsed.net_delayed_photons,
        prep_duration_s=2.0e-4,
    )
    assert res_holdout_guard.delta_bic_four_vs_five is not None
    assert res_holdout_guard.delta_bic_four_vs_five > 20.0
    assert (
        res_holdout_guard.scores_by_name["triplet_plus_photoisomer_D"].holdout_oadf_rel_error
        > res_holdout_guard.scores_by_name["single_triplet_T1"].holdout_oadf_rel_error
    )
    assert res_holdout_guard.selected_mechanism == "single_triplet_T1"
    assert res_holdout_guard.selected_include_second_dark is False
    assert res_holdout_guard.parsimony_rejected_five_state is True

    # Case 4: Raising delta_bic_threshold above the observed BIC advantage rejects 5-state.
    res_high_thresh = compare_dark_state_mechanisms(
        [hyp_4, hyp_5_iso],
        primary_intensity_w_cm2=i1,
        safire_frequencies_hz=freqs,
        observed_safire_depths=safire_5.modulation_depths,
        observed_safire_phases_rad=safire_5.phase_lags_rad,
        secondary_high_w_cm2=i2_safire,
        holdout_oadf_windows_s=gates,
        holdout_secondary_w_cm2=i2_holdout,
        observed_holdout_oadf_photons=oadf_5.net_delayed_photons,
        delta_bic_threshold=float(res_dual.delta_bic_four_vs_five) + 50.0,
    )
    assert res_high_thresh.selected_mechanism == "single_triplet_T1"
    assert res_high_thresh.parsimony_rejected_five_state is True


def test_protocol_tamper_edges_budget_failure_and_sweep_guards():
    inputs = _sample_protocol_inputs()
    frozen = freeze_prediction_protocol(inputs)
    rates = _mvenus_parent_rates()

    # Exact equality and negative-zero canonicalization.
    assert inputs == _sample_protocol_inputs()
    assert (inputs == "not_a_protocol") is False
    geom_neg_zero = inputs.geometry_positions_bohr.copy()
    geom_neg_zero[0, 0] = -0.0
    inputs_neg_zero = replace(inputs, geometry_positions_bohr=geom_neg_zero)
    assert verify_protocol_integrity(frozen, inputs_neg_zero).valid is True

    # Forged master fingerprint is detected even when component hashes are untouched.
    forged = replace(frozen, protocol_fingerprint="0" * 64)
    rep_forged = verify_protocol_integrity(forged, inputs)
    assert rep_forged.valid is False
    assert rep_forged.changed_components == ("protocol_fingerprint",)

    # A rate model that disagrees with its provenance entries cannot be built.
    with pytest.raises(ValueError, match="k_risc"):
        replace(inputs, rates=replace(rates, k_risc=1.2e10))

    # Observed holdout rate far outside the frozen 5% budget grades as failed.
    baseline_rep = evaluate_frozen_oadf_holdout(
        frozen,
        inputs,
    )
    failed_rep = evaluate_frozen_oadf_holdout(
        frozen,
        inputs,
        holdout_observed_rate_s_inv=baseline_rep.simulated_holdout_rate_s_inv * 1.25,
    )
    assert failed_rep.passed_error_budget is False
    assert failed_rep.observed_holdout_rel_error is not None
    assert failed_rep.observed_holdout_rel_error > failed_rep.oadf_holdout_rel_rate_budget

    # Sweep with no bounded assumed/fitted parameters returns exact nominal envelope.
    no_sweep = sweep_assumed_rate_uncertainty(
        rates,
        [
            RateParameterEntry(
                name="k_r",
                value=rates.k_r,
                unit="s^-1",
                origin="ab_initio",
                uncertainty_bounds=(1.9e8, 2.1e8),
            )
        ],
        lambda r: r.quantum_yield_s1,
    )
    assert no_sweep.per_parameter_spans == ()
    assert no_sweep.joint_span == 0.0
    assert no_sweep.n_corner_evaluations == 1

    # Sweep guards against field-name typos, value mismatch, and corner overflow.
    with pytest.raises(ValueError, match="not a numeric field"):
        sweep_assumed_rate_uncertainty(
            rates,
            [
                RateParameterEntry(
                    name="nonexistent_rate",
                    value=1.0,
                    unit="s^-1",
                    origin="assumed",
                    uncertainty_bounds=(0.5, 2.0),
                )
            ],
            lambda r: r.quantum_yield_s1,
        )
    with pytest.raises(ValueError, match="does not match"):
        sweep_assumed_rate_uncertainty(
            rates,
            [
                RateParameterEntry(
                    name="k_risc",
                    value=rates.k_risc * 1.1,
                    unit="s^-1",
                    origin="assumed",
                    uncertainty_bounds=(rates.k_risc, rates.k_risc * 1.2),
                )
            ],
            lambda r: r.quantum_yield_s1,
        )
    with pytest.raises(ValueError, match="max_joint_corners"):
        sweep_assumed_rate_uncertainty(
            rates,
            [
                RateParameterEntry(
                    name="k_risc",
                    value=rates.k_risc,
                    unit="s^-1",
                    origin="assumed",
                    uncertainty_bounds=(2.0e9, 1.6e10),
                ),
                RateParameterEntry(
                    name="k_tn_to_s0",
                    value=rates.k_tn_to_s0,
                    unit="s^-1",
                    origin="assumed",
                    uncertainty_bounds=(0.0, 8.0e9),
                ),
            ],
            lambda r: r.risc_efficiency,
            max_joint_corners=2,
        )

    # Mechanism comparison single-class and validation edge cases.
    freqs = np.array([10.0, 100.0, 1000.0], dtype=np.float64)
    gates = _default_oadf_gates()
    safire_4 = simulate_safire_frequency_response(
        rates,
        primary_intensity_w_cm2=2.0e4,
        secondary_high_w_cm2=2.0e3,
        frequencies_hz=freqs,
    )
    oadf_4 = simulate_oadf_gate(
        rates,
        gate_windows_s=gates,
        prep_primary_intensity_w_cm2=2.0e4,
        secondary_intensity_w_cm2=500.0,
    )
    hyp_a = MechanismHypothesis("m_a", rates, 4, ("epr",))
    hyp_b = MechanismHypothesis("m_b", replace(rates, k_t1_decay=500.0), 4, ("epr",))
    res_only4 = compare_dark_state_mechanisms(
        [hyp_a, hyp_b],
        primary_intensity_w_cm2=2.0e4,
        safire_frequencies_hz=freqs,
        observed_safire_depths=safire_4.modulation_depths,
        observed_safire_phases_rad=safire_4.phase_lags_rad,
        secondary_high_w_cm2=2.0e3,
        holdout_oadf_windows_s=gates,
        holdout_secondary_w_cm2=500.0,
        observed_holdout_oadf_photons=oadf_4.net_delayed_photons,
    )
    assert res_only4.selected_mechanism == "m_a"
    assert res_only4.delta_bic_four_vs_five is None
    assert res_only4.parsimony_rejected_five_state is False

    with pytest.raises(ValueError, match="at least one"):
        compare_dark_state_mechanisms(
            [],
            primary_intensity_w_cm2=2.0e4,
            safire_frequencies_hz=freqs,
            observed_safire_depths=safire_4.modulation_depths,
            observed_safire_phases_rad=safire_4.phase_lags_rad,
            secondary_high_w_cm2=2.0e3,
            holdout_oadf_windows_s=gates,
            holdout_secondary_w_cm2=500.0,
            observed_holdout_oadf_photons=oadf_4.net_delayed_photons,
        )
    with pytest.raises(ValueError, match="Duplicate"):
        compare_dark_state_mechanisms(
            [hyp_a, hyp_a],
            primary_intensity_w_cm2=2.0e4,
            safire_frequencies_hz=freqs,
            observed_safire_depths=safire_4.modulation_depths,
            observed_safire_phases_rad=safire_4.phase_lags_rad,
            secondary_high_w_cm2=2.0e3,
            holdout_oadf_windows_s=gates,
            holdout_secondary_w_cm2=500.0,
            observed_holdout_oadf_photons=oadf_4.net_delayed_photons,
        )


def test_cross_section_precision_and_hardening_invariants():
    inputs = _sample_protocol_inputs()
    rates = _mvenus_parent_rates()

    # Optical cross sections (1e-17 cm^2) must not be masked by an absolute tolerance.
    sigma_entry = RateParameterEntry(
        name="sigma_t1_tn_cm2",
        value=rates.sigma_t1_tn_cm2,
        unit="cm^2",
        origin="assumed",
        uncertainty_bounds=(1.0e-17, 1.0e-15),
    )
    frozen = freeze_prediction_protocol(inputs)

    for tampered_sigma in (5.0e-16, 0.0):
        tampered_rates = replace(rates, sigma_t1_tn_cm2=tampered_sigma)
        with pytest.raises(ValueError, match="sigma_t1_tn_cm2"):
            replace(inputs, rates=tampered_rates)
        with pytest.raises(ValueError, match="sigma_t1_tn_cm2"):
            sweep_assumed_rate_uncertainty(
                tampered_rates,
                [sigma_entry],
                lambda r: r.sigma_t1_tn_cm2,
            )

    # Exact zero matches exact zero cleanly under abs_tol=0.0.
    zero_entry = RateParameterEntry(
        name="k_tn_to_s0",
        value=0.0,
        unit="s^-1",
        origin="assumed",
        uncertainty_bounds=(0.0, 2.0e9),
    )
    zero_sweep = sweep_assumed_rate_uncertainty(
        replace(rates, k_tn_to_s0=0.0),
        [zero_entry],
        lambda r: r.tn_depletion_yield,
        n_grid=3,
    )
    assert zero_sweep.per_parameter_spans[0].low_bound == 0.0

    # ProtocolInputs.from_components preserves strict validation without pre-casting.
    shell = select_embedding_shell(
        PointChargeField(np.array([[0.0, 0.0, 4.0]]), np.array([-0.5])),
        anchors_bohr=inputs.geometry_positions_bohr,
        group_ids=[0],
        cutoff_bohr=10.0,
    )
    tracking = match_excited_states(np.eye(3), np.eye(3))
    with pytest.raises(ValueError, match="booleans"):
        ProtocolInputs.from_components(
            construct_id=inputs.construct_id,
            geometry_positions_bohr=inputs.geometry_positions_bohr,
            atomic_numbers=(True, 6, 7, 8),  # type: ignore[arg-type]
            embedding_shell=shell,
            state_tracking=tracking,
            qm_charge=inputs.qm_charge,
            qm_spin=inputs.qm_spin,
            electronic_method=inputs.electronic_method,
            orbital_basis=inputs.orbital_basis,
            aux_basis=inputs.aux_basis,
            software_revision=inputs.software_revision,
            primary_wavelength_nm=inputs.primary_wavelength_nm,
            secondary_wavelength_nm=inputs.secondary_wavelength_nm,
            oadf_gate_windows_s=inputs.oadf_gate_windows_s,
            calibration_secondary_intensities_w_cm2=inputs.calibration_secondary_intensities_w_cm2,
            safire_frequencies_hz=inputs.safire_frequencies_hz,
            rates=inputs.rates,
            rate_parameters=inputs.rate_parameters,
            holdout_settings=inputs.holdout_settings,
            error_budgets=inputs.error_budgets,
        )
    with pytest.raises(ValueError, match="real numeric"):
        ProtocolInputs.from_components(
            construct_id=inputs.construct_id,
            geometry_positions_bohr=inputs.geometry_positions_bohr,
            atomic_numbers=inputs.atomic_numbers,
            embedding_shell=shell,
            state_tracking=tracking,
            qm_charge=inputs.qm_charge,
            qm_spin=inputs.qm_spin,
            electronic_method=inputs.electronic_method,
            orbital_basis=inputs.orbital_basis,
            aux_basis=inputs.aux_basis,
            software_revision=inputs.software_revision,
            primary_wavelength_nm=inputs.primary_wavelength_nm,
            secondary_wavelength_nm=inputs.secondary_wavelength_nm,
            oadf_gate_windows_s=inputs.oadf_gate_windows_s,
            calibration_secondary_intensities_w_cm2=("200", "400", "600"),  # type: ignore[arg-type]
            safire_frequencies_hz=inputs.safire_frequencies_hz,
            rates=inputs.rates,
            rate_parameters=inputs.rate_parameters,
            holdout_settings=inputs.holdout_settings,
            error_budgets=inputs.error_budgets,
        )

    # Int64 overflow is rejected at ProtocolInputs construction before SHA-256 hashing.
    with pytest.raises(ValueError, match="selected_mm_indices"):
        replace(inputs, selected_mm_indices=(2**63,))

    # Bare str is rejected on FrozenPredictionProtocol.assumed_or_fitted_parameters.
    with pytest.raises(ValueError, match="not str or bytes"):
        replace(frozen, assumed_or_fitted_parameters="k_risc")  # type: ignore[arg-type]

    # Oversized corner sweeps fail fast before invoking observable_fn.
    call_count = 0

    def _counting_observable(r: PhotophysicalRates) -> float:
        nonlocal call_count
        call_count += 1
        return r.risc_efficiency

    with pytest.raises(ValueError, match="max_joint_corners"):
        sweep_assumed_rate_uncertainty(
            rates,
            [
                RateParameterEntry(
                    name="k_risc",
                    value=rates.k_risc,
                    unit="s^-1",
                    origin="assumed",
                    uncertainty_bounds=(2.0e9, 1.6e10),
                ),
                RateParameterEntry(
                    name="k_tn_to_s0",
                    value=rates.k_tn_to_s0,
                    unit="s^-1",
                    origin="assumed",
                    uncertainty_bounds=(0.0, 8.0e9),
                ),
            ],
            _counting_observable,
            max_joint_corners=2,
        )
    assert call_count == 0

    # Phase-wrap invariance, wavelength mismatch guard, and exact tie flagging at thresh=0.
    freqs = np.geomspace(1.0, 1.0e5, 8, dtype=np.float64)
    gates = _default_oadf_gates()
    rates_5 = _mvenus_h148s_rates()
    safire_5 = simulate_safire_frequency_response(
        rates_5,
        primary_intensity_w_cm2=2.0e4,
        secondary_high_w_cm2=2.0e3,
        frequencies_hz=freqs,
    )
    oadf_5 = simulate_oadf_gate(
        rates_5,
        gate_windows_s=gates,
        prep_primary_intensity_w_cm2=2.0e4,
        secondary_intensity_w_cm2=500.0,
    )
    hyp_4 = MechanismHypothesis("h4", rates, 4, ("epr",))
    hyp_5a = MechanismHypothesis("h5_iso", rates_5, 9, ("ir_torsion",))
    hyp_5b = MechanismHypothesis("h5_prot", rates_5, 9, ("ph_band",))

    base_cmp = compare_dark_state_mechanisms(
        [hyp_4, hyp_5a, hyp_5b],
        primary_intensity_w_cm2=2.0e4,
        safire_frequencies_hz=freqs,
        observed_safire_depths=safire_5.modulation_depths,
        observed_safire_phases_rad=safire_5.phase_lags_rad,
        secondary_high_w_cm2=2.0e3,
        holdout_oadf_windows_s=gates,
        holdout_secondary_w_cm2=500.0,
        observed_holdout_oadf_photons=oadf_5.net_delayed_photons,
        delta_bic_threshold=0.0,
    )
    assert "h5_prot" in base_cmp.indistinguishable_hypotheses

    for shift in (2.0 * math.pi, -2.0 * math.pi):
        wrapped_cmp = compare_dark_state_mechanisms(
            [hyp_4, hyp_5a, hyp_5b],
            primary_intensity_w_cm2=2.0e4,
            safire_frequencies_hz=freqs,
            observed_safire_depths=safire_5.modulation_depths,
            observed_safire_phases_rad=safire_5.phase_lags_rad + shift,
            secondary_high_w_cm2=2.0e3,
            holdout_oadf_windows_s=gates,
            holdout_secondary_w_cm2=500.0,
            observed_holdout_oadf_photons=oadf_5.net_delayed_photons,
            delta_bic_threshold=0.0,
        )
        assert wrapped_cmp.selected_mechanism == base_cmp.selected_mechanism
        assert wrapped_cmp.scores_by_name["h4"].safire_phase_sse == pytest.approx(
            base_cmp.scores_by_name["h4"].safire_phase_sse,
            rel=1e-12,
            abs=1e-15,
        )
        assert wrapped_cmp.scores_by_name["h4"].bic == pytest.approx(
            base_cmp.scores_by_name["h4"].bic,
            rel=1e-12,
            abs=1e-12,
        )
        assert wrapped_cmp.delta_bic_four_vs_five == pytest.approx(
            base_cmp.delta_bic_four_vs_five,
            rel=1e-12,
            abs=1e-12,
        )

    hyp_wrong_wl = MechanismHypothesis(
        "h4_wrong_wl",
        replace(rates, secondary_wavelength_nm=800.0),
        4,
        ("epr",),
    )
    with pytest.raises(ValueError, match="laser wavelengths"):
        compare_dark_state_mechanisms(
            [hyp_4, hyp_wrong_wl],
            primary_intensity_w_cm2=2.0e4,
            safire_frequencies_hz=freqs,
            observed_safire_depths=safire_5.modulation_depths,
            observed_safire_phases_rad=safire_5.phase_lags_rad,
            secondary_high_w_cm2=2.0e3,
            holdout_oadf_windows_s=gates,
            holdout_secondary_w_cm2=500.0,
            observed_holdout_oadf_photons=oadf_5.net_delayed_photons,
        )


def test_every_protocol_field_changes_the_fingerprint():
    """Change each input in turn, and fail when a new field has no check here."""

    rates = _all_nonzero_rates()
    rate_names = [f.name for f in fields(PhotophysicalRates) if f.name != "include_second_dark"]
    settings = HoldoutSettings(
        holdout_secondary_intensity_w_cm2=500.0,
        prep_primary_intensity_w_cm2=2.0e4,
        prep_duration_s=1.0e-3,
        calibration_observed_rates_s_inv=(6e3, 1e4, 1.4e4, 1.8e4),
        calibration_rate_standard_errors_s_inv=(15.0, 20.0, 25.0, 30.0),
    )
    # An entry that is not a model rate can be renamed. The first entry carries bounds.
    extra = RateParameterEntry(name="note_a", value=1.0, unit="1", origin="assumed")
    entries = [
        _rate_entry(rates, name) for name in rate_names if not name.endswith("_wavelength_nm")
    ]
    entries[0] = replace(entries[0], uncertainty_bounds=(1.0e8, 3.0e8))
    base = replace(
        _sample_protocol_inputs(),
        rates=rates,
        rate_parameters=(*entries, extra),
        holdout_settings=settings,
    )
    frozen = freeze_prediction_protocol(base)
    assert verify_protocol_integrity(frozen, base).valid is True

    def up(value: float) -> float:
        return float(np.nextafter(value, math.inf))

    moved = np.array(base.mm_field.coords_bohr)
    moved[0, 0] = up(moved[0, 0])
    recharged = np.array(base.mm_field.charges)
    recharged[0] = up(recharged[0])
    geometry = np.array(base.geometry_positions_bohr)
    geometry[1, 0] = up(geometry[1, 0])
    budgets = dict(base.error_budgets)
    # One field at a time, by the smallest possible step where the field is a number.
    variants: dict[str, list[object]] = {
        "construct_id": ["other"],
        "geometry_positions_bohr": [geometry],
        "atomic_numbers": [(6, 6, 7, 7)],
        "selected_mm_indices": [(0, 1, 3)],
        "mm_net_charge": [up(base.mm_net_charge)],
        "mm_field": [
            replace(base.mm_field, coords_bohr=moved),
            replace(base.mm_field, charges=recharged),
            replace(base.mm_field, include_nuc_mm=False),
        ],
        "qm_charge": [0],
        "qm_spin": [2],
        "state_assignment_map": [(1, 0, 2)],
        "min_state_overlap": [up(base.min_state_overlap)],
        "electronic_method": ["ri-cis-d"],
        "orbital_basis": ["def2-tzvp"],
        "aux_basis": [None],
        "software_revision": ["0123abd"],
        "primary_wavelength_nm": [up(base.primary_wavelength_nm)],
        "secondary_wavelength_nm": [up(base.secondary_wavelength_nm)],
        "oadf_gate_windows_s": [base.oadf_gate_windows_s[:-1]],
        "calibration_secondary_intensities_w_cm2": [(up(200.0), 400.0, 600.0, 800.0)],
        "safire_frequencies_hz": [(1.0, 10.0)],
        "rates": [replace(rates, **{name: up(getattr(rates, name))}) for name in rate_names],
        "rate_parameters": [
            (*entries, replace(extra, name="note_b")),
            *(
                (replace(entries[0], **change), *entries[1:], extra)
                for change in (
                    {"value": up(entries[0].value)},
                    {"unit": "1/s"},
                    {"origin": "assumed"},
                    {"uncertainty_bounds": None},
                    {"uncertainty_bounds": (up(1.0e8), 3.0e8)},
                    {"uncertainty_bounds": (1.0e8, up(3.0e8))},
                    {"reference_note": "note"},
                )
            ),
        ],
        "holdout_settings": [
            replace(settings, **change)
            for change in (
                {"holdout_secondary_intensity_w_cm2": up(500.0)},
                {"prep_primary_intensity_w_cm2": up(2.0e4)},
                {"prep_duration_s": None},
                {"calibration_observed_rates_s_inv": (up(6e3), 1e4, 1.4e4, 1.8e4)},
                {"calibration_rate_standard_errors_s_inv": None},
                {"min_state_overlap_threshold": up(0.5)},
                {"detection_efficiency": 0.5},
                {"include_stimulated_emission": True},
                {"signal_floor": up(1e-12)},
            )
        ],
        "error_budgets": [
            {**base.error_budgets, "oadf_holdout_rel_rate": up(0.05)},
            {k.replace("stokes_shift_mev", "stokes_shift_new"): v for k, v in budgets.items()},
        ],
    }
    assert set(variants) == {f.name for f in fields(ProtocolInputs)}
    assert len(variants["mm_field"]) == len(fields(PointChargeField))
    # Two more than the fields, because each uncertainty bound is changed separately.
    assert len(variants["rate_parameters"]) == len(fields(RateParameterEntry)) + 2
    assert len(variants["holdout_settings"]) == len(fields(HoldoutSettings))

    fingerprints = {frozen.protocol_fingerprint}
    for name, values in variants.items():
        for value in values:
            tampered = replace(base, **{name: value})
            assert verify_protocol_integrity(frozen, tampered).valid is False, name
            assert tampered != base, name
            fingerprints.add(freeze_prediction_protocol(tampered).protocol_fingerprint)
    assert len(fingerprints) == 1 + sum(len(values) for values in variants.values())

    # The second dark state is a separate switch, even while all of its rates are zero.
    plain = _sample_protocol_inputs()
    switched = replace(plain, rates=replace(plain.rates, include_second_dark=True))
    assert verify_protocol_integrity(freeze_prediction_protocol(plain), switched).valid is False


def test_undeclared_rates_mismatched_fields_and_v1_records_are_rejected():
    """Reject incomplete inputs, and tell owners of v1 records to freeze again."""

    inputs = _sample_protocol_inputs()
    renamed = tuple(
        replace(entry, name="k_isc_ab_initio") if entry.name == "k_isc" else entry
        for entry in inputs.rate_parameters
    )
    with pytest.raises(ValueError, match="entry for nonzero PhotophysicalRates.k_isc"):
        replace(inputs, rate_parameters=renamed)
    model = _all_nonzero_rates()
    names = [f.name for f in fields(model) if f.name.startswith(("k_", "sigma_"))]
    for missing in names:
        declared = tuple(_rate_entry(model, name) for name in names if name != missing)
        with pytest.raises(ValueError, match=f"entry for nonzero PhotophysicalRates.{missing}"):
            replace(inputs, rates=model, rate_parameters=declared)
    with pytest.raises(ValueError, match="mm_field rows"):
        replace(inputs, selected_mm_indices=(0, 1))
    with pytest.raises(ValueError, match="sum of the mm_field charges"):
        replace(inputs, mm_net_charge=inputs.mm_net_charge + 1.0e-3)
    with pytest.raises(ValueError, match="must match calibration intensities"):
        replace(
            inputs,
            holdout_settings=replace(
                inputs.holdout_settings, calibration_observed_rates_s_inv=(1.0, 2.0)
            ),
        )
    for bad in ({"detection_efficiency": 1.5}, {"signal_floor": -1.0}, {"prep_duration_s": 0.0}):
        with pytest.raises(ValueError, match=next(iter(bad))):
            replace(inputs.holdout_settings, **bad)

    v1_record = replace(freeze_prediction_protocol(inputs), evaluation_sha256=None)
    for check in (verify_protocol_integrity, evaluate_frozen_oadf_holdout):
        with pytest.raises(ProtocolInvalidatedError, match="Freeze the protocol again before"):
            check(v1_record, inputs)


def test_pickled_records_verify_in_another_process_and_reject_tampering():
    """Carry a protocol to a later session, and catch edits made to the stored bytes."""

    inputs = _sample_protocol_inputs()
    frozen = freeze_prediction_protocol(inputs)

    def edited(record: object, old: float, new: float) -> bytes:
        """Return the pickled record with one stored array or scalar value replaced."""

        data = pickle.dumps(record)
        for order in ("<d", ">d"):
            data = data.replace(struct.pack(order, old), struct.pack(order, new))
        assert data != pickle.dumps(record)
        return data

    stored_inputs, stored_frozen = pickle.dumps(inputs), pickle.dumps(frozen)
    cases = [
        (stored_frozen, stored_inputs),
        (stored_frozen, edited(inputs, 2.64561657, 2.64561658)),
        (stored_frozen, edited(inputs, 500.0, 550.0)),
        (edited(frozen, 0.05, 0.5), stored_inputs),
    ]
    child = (
        "import pickle, sys\n"
        "from mlx_atomistic.qc.prediction_protocol import verify_protocol_integrity\n"
        "for pair in pickle.load(sys.stdin.buffer):\n"
        "    report = verify_protocol_integrity(*map(pickle.loads, pair))\n"
        "    print(report.valid, *report.changed_components)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", child], input=pickle.dumps(cases), capture_output=True, check=True
    )
    assert result.stdout.decode().splitlines() == [
        "True",
        "False geometry",
        "False evaluation",
        "False protocol_fingerprint",
    ]

    # Loading goes through the constructors, so an invalid stored value is refused at once.
    for record in (inputs, frozen):
        with pytest.raises(ValueError, match="error_budgets"):
            pickle.loads(edited(record, 0.05, -0.05))

    # Copies stay read-only, and the evaluation report can be stored as well.
    report = evaluate_frozen_oadf_holdout(copy.deepcopy(frozen), copy.deepcopy(inputs))
    assert pickle.loads(pickle.dumps(report)).integrity == report.integrity
    for mapping in (
        copy.deepcopy(inputs).error_budgets,
        copy.deepcopy(frozen).parameter_origins,
        copy.deepcopy(report).integrity.component_matches,
    ):
        with pytest.raises(TypeError):
            mapping["geometry"] = True  # type: ignore[index]


@dataclass(frozen=True)
class _TaggedPointChargeField(PointChargeField):
    """Frozen subclass used to verify PointChargeField.__reduce__ preserves extra fields."""

    tag: str = "default"


def test_nested_record_deserialization_readonly_arrays_and_finiteness_guards():
    """Verify nested record pickle/deepcopy validation, read-only flags, and digest guards."""

    import hashlib

    from mlx_atomistic.qc.prediction_protocol import (
        _predict_rate_se_and_halfwidth,
        _update_f64,
        _update_f64_array,
        _update_f64_seq,
    )

    def _replace_f64_bytes(blob: bytes, old: float, new: float) -> bytes:
        out = blob
        for order in ("<d", ">d"):
            out = out.replace(struct.pack(order, old), struct.pack(order, new))
        assert out != blob
        return out

    # 1. PointChargeField round-trip for angstrom, bohr, and empty fields preserves
    #    exact Bohr coordinates without double conversion and restores WRITEABLE=False.
    coords_ang = np.array([[1.25, -2.5, 3.75], [0.0, 4.0, -1.5]], dtype=np.float64)
    charges = np.array([-0.834, 0.417], dtype=np.float64)
    field_ang = PointChargeField.from_positions(
        coords_ang, charges, unit="angstrom", include_nuc_mm=False
    )
    field_bohr = PointChargeField.from_positions(
        field_ang.coords_bohr, charges, unit="bohr", include_nuc_mm=True
    )
    field_empty = PointChargeField.from_positions([], [], unit="bohr")

    for field in (field_ang, field_bohr, field_empty):
        for restored in (
            pickle.loads(pickle.dumps(field)),
            copy.deepcopy(field),
            copy.copy(field),
        ):
            assert restored == field
            assert restored.include_nuc_mm is field.include_nuc_mm
            np.testing.assert_array_equal(restored.coords_bohr, field.coords_bohr)
            np.testing.assert_array_equal(restored.charges, field.charges)
            assert restored.coords_bohr.flags.writeable is False
            assert restored.charges.flags.writeable is False
            with pytest.raises(ValueError, match="read-only"):
                restored.coords_bohr[...] = 0.0
            with pytest.raises(ValueError, match="read-only"):
                restored.charges[...] = 0.0

    # Tampered pickle payloads on PointChargeField (NaN coords or charges) fail closed.
    raw_field = pickle.dumps(field_bohr)
    with pytest.raises(ValueError, match="coords_bohr"):
        pickle.loads(_replace_f64_bytes(raw_field, float(field_bohr.coords_bohr[0, 0]), math.nan))
    with pytest.raises(ValueError, match="charges"):
        pickle.loads(_replace_f64_bytes(raw_field, -0.834, math.nan))

    # In-memory mutation bypassing __post_init__ is rejected on deepcopy and pickle.
    bad_field = copy.deepcopy(field_bohr)
    object.__setattr__(bad_field, "charges", np.array([math.nan, 0.417], dtype=np.float64))
    with pytest.raises(ValueError, match="charges"):
        copy.deepcopy(bad_field)
    with pytest.raises(ValueError, match="charges"):
        pickle.loads(pickle.dumps(bad_field))

    # Frozen PointChargeField subclass preserves extra dataclass fields and read-only flags.
    tagged = _TaggedPointChargeField(
        coords_bohr=field_bohr.coords_bohr,
        charges=field_bohr.charges,
        include_nuc_mm=False,
        tag="protein_shell_a",
    )
    for restored_sub in (
        pickle.loads(pickle.dumps(tagged)),
        copy.copy(tagged),
        copy.deepcopy(tagged),
    ):
        assert type(restored_sub) is _TaggedPointChargeField
        assert restored_sub.tag == "protein_shell_a"
        assert restored_sub.include_nuc_mm is False
        np.testing.assert_array_equal(restored_sub.coords_bohr, tagged.coords_bohr)
        np.testing.assert_array_equal(restored_sub.charges, tagged.charges)
        assert restored_sub.coords_bohr.flags.writeable is False
        assert restored_sub.charges.flags.writeable is False

    # 2. Nested HoldoutSettings, RateParameterEntry, PhotophysicalRates, and mm_field
    #    re-run constructor validation both standalone and inside ProtocolInputs.
    inputs = _sample_protocol_inputs()
    inputs_dc = copy.deepcopy(inputs)
    inputs_pk = pickle.loads(pickle.dumps(inputs))
    for restored_inputs in (inputs_dc, inputs_pk):
        assert restored_inputs == inputs
        assert restored_inputs.mm_field.coords_bohr.flags.writeable is False
        assert restored_inputs.mm_field.charges.flags.writeable is False

    # Standalone tampered pickles for nested records.
    hs = inputs.holdout_settings
    assert pickle.loads(pickle.dumps(hs)) == hs
    assert copy.deepcopy(hs) == hs
    with pytest.raises(ValueError, match="holdout_secondary_intensity_w_cm2"):
        pickle.loads(_replace_f64_bytes(pickle.dumps(hs), 500.0, math.nan))
    with pytest.raises(ValueError, match="signal_floor"):
        pickle.loads(_replace_f64_bytes(pickle.dumps(hs), 1e-12, -1e-12))

    entry = next(e for e in inputs.rate_parameters if e.name == "k_risc")
    assert pickle.loads(pickle.dumps(entry)) == entry
    assert copy.deepcopy(entry) == entry
    with pytest.raises(ValueError, match="value"):
        pickle.loads(_replace_f64_bytes(pickle.dumps(entry), 8.0e9, math.nan))
    with pytest.raises(ValueError, match="uncertainty_bounds"):
        pickle.loads(_replace_f64_bytes(pickle.dumps(entry), 2.0e9, 1.0e10))

    rates = inputs.rates
    assert pickle.loads(pickle.dumps(rates)) == rates
    assert copy.deepcopy(rates) == rates
    with pytest.raises(ValueError, match="k_r"):
        pickle.loads(_replace_f64_bytes(pickle.dumps(rates), 2.0e8, math.nan))
    with pytest.raises(ValueError, match="primary_wavelength_nm"):
        pickle.loads(_replace_f64_bytes(pickle.dumps(rates), 515.0, -515.0))
    bad_rates = copy.deepcopy(rates)
    object.__setattr__(bad_rates, "k_s1_to_d", 10.0)
    with pytest.raises(ValueError, match="include_second_dark"):
        pickle.loads(pickle.dumps(bad_rates))

    # Tampered nested fields inside a pickled ProtocolInputs fail on pickle.loads.
    raw_inputs = pickle.dumps(inputs)
    with pytest.raises(ValueError, match="signal_floor"):
        pickle.loads(_replace_f64_bytes(raw_inputs, 1e-12, math.nan))
    with pytest.raises(ValueError, match="coords_bohr"):
        pickle.loads(_replace_f64_bytes(raw_inputs, 4.5, math.nan))
    with pytest.raises(ValueError, match="k_tn_ic"):
        pickle.loads(_replace_f64_bytes(raw_inputs, 9.0e10, math.nan))

    # 3. ProtocolInputs.__post_init__ mm_net_charge overflow, non-finite, and formatting guards.
    huge_field = PointChargeField(
        coords_bohr=np.array([[0.0, 0.0, 4.0], [0.0, 1.4, 4.5]], dtype=np.float64),
        charges=np.array([1e308, 1e308], dtype=np.float64),
    )
    with pytest.raises(ValueError, match="overflowed float64"):
        replace(inputs, selected_mm_indices=(0, 1), mm_field=huge_field, mm_net_charge=0.0)

    nan_field = PointChargeField(
        coords_bohr=np.array([[0.0, 0.0, 4.0]], dtype=np.float64),
        charges=np.array([0.0], dtype=np.float64),
    )
    object.__setattr__(nan_field, "charges", np.array([math.nan], dtype=np.float64))
    with pytest.raises(ValueError, match="must be finite"):
        replace(inputs, selected_mm_indices=(0,), mm_field=nan_field, mm_net_charge=0.0)

    offset_field = PointChargeField(
        coords_bohr=np.array([[0.0, 0.0, 4.0]], dtype=np.float64),
        charges=np.array([100.00001], dtype=np.float64),
    )
    with pytest.raises(ValueError) as exc_info:
        replace(inputs, selected_mm_indices=(0,), mm_field=offset_field, mm_net_charge=100.0)
    err_text = str(exc_info.value)
    assert "100.00001" in err_text
    assert "100)" in err_text
    assert "diff=+1e-05" in err_text

    # 4. Digest helpers refuse NaN and Inf so non-finite values can never be hashed.
    for bad_val in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="non-finite"):
            _update_f64(hashlib.sha256(), bad_val)
        with pytest.raises(ValueError, match="non-finite"):
            _update_f64_seq(hashlib.sha256(), (1.0, bad_val))
        with pytest.raises(ValueError, match="non-finite"):
            _update_f64_array(hashlib.sha256(), np.array([[1.0, bad_val]], dtype=np.float64))

    corrupt_inputs = copy.deepcopy(inputs)
    object.__setattr__(corrupt_inputs, "min_state_overlap", math.nan)
    with pytest.raises(ValueError, match="non-finite"):
        freeze_prediction_protocol(corrupt_inputs)

    corrupt_geom = copy.deepcopy(inputs)
    bad_geom = inputs.geometry_positions_bohr.copy()
    bad_geom[0, 0] = math.inf
    object.__setattr__(corrupt_geom, "geometry_positions_bohr", bad_geom)
    with pytest.raises(ValueError, match="non-finite"):
        verify_protocol_integrity(freeze_prediction_protocol(inputs), corrupt_geom)

    # 5. _predict_rate_se_and_halfwidth avoids discarded residuals in WLS mode and
    #    anchors OLS residuals against baseline cancellation.
    cal_i2 = (200.0, 400.0, 600.0, 800.0)
    cal_sigma = (10.0, 20.0, 30.0, 40.0)
    se_wls_normal, half_wls_normal = _predict_rate_se_and_halfwidth(
        cal_i2, (100.0, 200.0, 300.0, 400.0), 500.0, rate_standard_errors_s_inv=cal_sigma
    )
    se_wls_extreme, half_wls_extreme = _predict_rate_se_and_halfwidth(
        cal_i2, (1e308, 1.0, 2.0, 3.0), 500.0, rate_standard_errors_s_inv=cal_sigma
    )
    assert se_wls_extreme == se_wls_normal
    assert half_wls_extreme == half_wls_normal

    # Large baseline offset with tiny exact-float64 signal preserves full OLS SE precision.
    # Multiples of 2^-18 are exact when added to 1e10, isolating residual cancellation.
    step_exact = 2.0**-18
    delta_rates = np.array(
        [0.0, step_exact + 2.0 * step_exact, 2.0 * step_exact, 3.0 * step_exact],
        dtype=np.float64,
    )
    offset = 1.0e10
    se_base, half_base = _predict_rate_se_and_halfwidth(
        cal_i2, delta_rates, 500.0, rate_standard_errors_s_inv=None
    )
    se_offset, half_offset = _predict_rate_se_and_halfwidth(
        cal_i2, offset + delta_rates, 500.0, rate_standard_errors_s_inv=None
    )
    assert se_offset == pytest.approx(se_base, rel=1e-13, abs=0.0)
    assert half_offset == pytest.approx(half_base, rel=1e-13, abs=0.0)

    # Exact flat offset line has essentially zero OLS residual SE.
    se_flat, _ = _predict_rate_se_and_halfwidth(
        cal_i2,
        np.array([1.0e10, 1.0e10 + 1.0, 1.0e10 + 2.0, 1.0e10 + 3.0], dtype=np.float64),
        500.0,
        rate_standard_errors_s_inv=None,
    )
    assert se_flat < 1e-14
