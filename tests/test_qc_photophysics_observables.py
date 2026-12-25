"""Deterministic CPU unit tests for three-observable photophysics and fixed-protocol spectra."""

from __future__ import annotations

import math

import numpy as np
import pytest

import mlx_atomistic.qc as qc_pkg
import mlx_atomistic.qc.photophysics as photophysics_mod
from mlx_atomistic.qc.photophysics import (
    EV_NM_PRODUCT,
    STATE_LABELS_4STATE,
    STATE_LABELS_5STATE,
    OADFGateResult,
    OpticalModulationResult,
    PhotophysicalRates,
    ProtocolSpectrumSummary,
    SAFIReFrequencyResult,
    build_rate_matrix,
    compute_optical_modulation_curve,
    evaluate_spectrum_at_protocol,
    simulate_oadf_gate,
    simulate_safire_frequency_response,
    solve_master_equation,
)


def _baseline_rates() -> PhotophysicalRates:
    """Return a legacy 10-argument positional 4-state photophysical rate fixture."""

    return PhotophysicalRates(
        2.0e8,
        1.0e8,
        1.0e6,
        4.0e4,
        1.0e11,
        1.0e10,
        2.0e-16,
        5.0e-17,
        515.0,
        800.0,
    )


def test_photophysical_rates_backward_compat_five_state_and_fail_closed():
    assert STATE_LABELS_4STATE == ("S0", "S1", "T1", "Tn")
    assert STATE_LABELS_5STATE == ("S0", "S1", "T1", "Tn", "D")

    rates4 = _baseline_rates()
    assert rates4.k_tn_to_s0 == 0.0
    assert rates4.include_second_dark is False
    assert rates4.k_s1_to_d == 0.0
    assert rates4.k_t1_to_d == 0.0
    assert rates4.k_d_decay == 0.0
    assert rates4.sigma_d_to_s0_cm2 == 0.0
    assert rates4.sigma_d_to_s1_cm2 == 0.0
    assert rates4.risc_efficiency == pytest.approx(1.0e10 / 1.1e11, rel=1e-14, abs=0.0)
    assert rates4.tn_depletion_yield == pytest.approx(1.0e10 / 1.1e11, rel=1e-14, abs=0.0)

    # Nonzero direct Tn -> S0 updates both risc_efficiency denominator and tn_depletion_yield.
    rates_split = PhotophysicalRates(
        2.0e8,
        1.0e8,
        1.0e6,
        4.0e4,
        8.0e10,
        1.0e10,
        2.0e-16,
        5.0e-17,
        515.0,
        800.0,
        k_tn_to_s0=1.0e10,
    )
    assert rates_split.risc_efficiency == pytest.approx(0.1, rel=1e-14, abs=0.0)
    assert rates_split.tn_depletion_yield == pytest.approx(0.2, rel=1e-14, abs=0.0)

    rates_zero_tn = PhotophysicalRates(
        2.0e8, 1.0e8, 1.0e6, 4.0e4, 0.0, 0.0, 2.0e-16, 5.0e-17, 515.0, 800.0
    )
    assert rates_zero_tn.risc_efficiency == 0.0
    assert rates_zero_tn.tn_depletion_yield == 0.0

    # Fail-closed validation when include_second_dark=False has any nonzero D rate.
    for field_name, val in (
        ("k_s1_to_d", 1.0e3),
        ("k_t1_to_d", 1.0e2),
        ("k_d_decay", 1.0e1),
        ("sigma_d_to_s0_cm2", 1.0e-17),
        ("sigma_d_to_s1_cm2", 1.0e-17),
    ):
        with pytest.raises(ValueError, match="include_second_dark=True"):
            PhotophysicalRates(
                2.0e8,
                1.0e8,
                1.0e6,
                4.0e4,
                1.0e11,
                1.0e10,
                2.0e-16,
                5.0e-17,
                515.0,
                800.0,
                **{field_name: val},
            )
    with pytest.raises(ValueError, match="include_second_dark must be a bool"):
        PhotophysicalRates(
            2.0e8,
            1.0e8,
            1.0e6,
            4.0e4,
            1.0e11,
            1.0e10,
            2.0e-16,
            5.0e-17,
            515.0,
            800.0,
            include_second_dark=1,  # type: ignore[arg-type]
        )

    # Decoupled 5-state model (all D rates zero) matches 4-state exactly.
    rates5_decoupled = PhotophysicalRates(
        2.0e8,
        1.0e8,
        1.0e6,
        4.0e4,
        1.0e11,
        1.0e10,
        2.0e-16,
        5.0e-17,
        515.0,
        800.0,
        include_second_dark=True,
    )
    k4 = build_rate_matrix(rates4, primary_intensity_w_cm2=1.0e4, secondary_intensity_w_cm2=5.0e4)
    k5 = build_rate_matrix(
        rates5_decoupled, primary_intensity_w_cm2=1.0e4, secondary_intensity_w_cm2=5.0e4
    )
    assert k4.shape == (4, 4)
    assert k5.shape == (5, 5)
    np.testing.assert_allclose(np.sum(k4, axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.sum(k5, axis=0), 0.0, atol=1e-12)
    np.testing.assert_array_equal(k5[:4, :4], k4)
    np.testing.assert_array_equal(k5[4, :], np.zeros(5))
    np.testing.assert_array_equal(k5[:, 4], np.zeros(5))

    mod4 = compute_optical_modulation_curve(rates4, 1.0e4, [0.0, 1.0e4, 5.0e4])
    mod5 = compute_optical_modulation_curve(rates5_decoupled, 1.0e4, [0.0, 1.0e4, 5.0e4])
    assert mod4.steady_state_populations.shape == (3, 4)
    assert mod5.steady_state_populations.shape == (3, 5)
    np.testing.assert_allclose(
        mod5.fluorescence_rates, mod4.fluorescence_rates, rtol=1e-13, atol=0.0
    )
    np.testing.assert_allclose(
        mod5.enhancement_percent, mod4.enhancement_percent, rtol=1e-13, atol=1e-12
    )
    np.testing.assert_allclose(
        mod5.dark_state_fractions, mod4.dark_state_fractions, rtol=1e-13, atol=0.0
    )
    np.testing.assert_array_equal(mod5.steady_state_populations[:, 4], np.zeros(3))

    # Active 5-state reservoir D conserves probability and responds to optical D recovery.
    rates5_active = PhotophysicalRates(
        2.0e8,
        1.0e8,
        1.0e6,
        4.0e4,
        1.0e11,
        1.0e10,
        2.0e-16,
        5.0e-17,
        515.0,
        800.0,
        include_second_dark=True,
        k_s1_to_d=5.0e5,
        k_t1_to_d=1.0e4,
        k_d_decay=2.0e3,
        sigma_d_to_s0_cm2=3.0e-17,
        sigma_d_to_s1_cm2=1.0e-17,
    )
    k5_act = build_rate_matrix(
        rates5_active, primary_intensity_w_cm2=1.0e4, secondary_intensity_w_cm2=2.0e4
    )
    np.testing.assert_allclose(np.sum(k5_act, axis=0), 0.0, atol=1e-10)
    kin5 = solve_master_equation(
        k5_act, [1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0e-7, 1.0e-4, 1.0e-2]
    )
    np.testing.assert_allclose(np.sum(kin5.populations, axis=1), 1.0, atol=1e-12)
    assert float(kin5.steady_state[4]) > 0.0


def test_optical_modulation_zero_baseline_nan_enhancement_and_equality():
    # 1. Zero baseline with zero fluorescence everywhere yields 0.0% enhancement.
    rates = _baseline_rates()
    mod_dark = compute_optical_modulation_curve(rates, 0.0, [0.0, 1.0e4])
    np.testing.assert_array_equal(mod_dark.fluorescence_rates, np.zeros(2))
    np.testing.assert_array_equal(mod_dark.enhancement_percent, np.zeros(2))

    # 2. Permanent 4-state T1 trap (k_t1_decay == 0): f_base == 0 at I_2 == 0,
    #    reopened by I_2 > 0 so fluor > 0 yields NaN percentage enhancement.
    rates_trap4 = PhotophysicalRates(
        2.0e8, 1.0e8, 1.0e6, 0.0, 1.0e11, 1.0e10, 2.0e-16, 5.0e-17, 515.0, 800.0
    )
    mod_t4_a = compute_optical_modulation_curve(rates_trap4, 1.0e4, [0.0, 1.0e4, 5.0e4])
    mod_t4_b = compute_optical_modulation_curve(rates_trap4, 1.0e4, [0.0, 1.0e4, 5.0e4])
    assert isinstance(mod_t4_a, OpticalModulationResult)
    assert mod_t4_a.fluorescence_rates[0] == 0.0
    assert mod_t4_a.enhancement_percent[0] == 0.0
    assert mod_t4_a.fluorescence_rates[1] > 0.0
    assert mod_t4_a.fluorescence_rates[2] > 0.0
    assert math.isnan(float(mod_t4_a.enhancement_percent[1]))
    assert math.isnan(float(mod_t4_a.enhancement_percent[2]))
    assert mod_t4_a == mod_t4_b

    # 3. Permanent 5-state D trap (k_d_decay == 0) reopened by secondary D -> S1 recovery.
    rates_trap5 = PhotophysicalRates(
        2.0e8,
        1.0e8,
        1.0e6,
        4.0e4,
        1.0e11,
        1.0e10,
        2.0e-16,
        5.0e-17,
        515.0,
        800.0,
        include_second_dark=True,
        k_s1_to_d=1.0e6,
        k_d_decay=0.0,
        sigma_d_to_s1_cm2=4.0e-17,
    )
    mod_t5 = compute_optical_modulation_curve(rates_trap5, 1.0e4, [0.0, 2.0e4])
    assert mod_t5.fluorescence_rates[0] == 0.0
    assert mod_t5.enhancement_percent[0] == 0.0
    assert mod_t5.dark_state_fractions[0] == pytest.approx(1.0, abs=1e-12)
    assert mod_t5.fluorescence_rates[1] > 0.0
    assert math.isnan(float(mod_t5.enhancement_percent[1]))


def test_direct_tn_to_s0_reroute_vs_emissive_tn_to_s1_oadf_separation():
    # Identical total Tn exit rate (1e10 s^-1), contrasting Tn -> S1 vs Tn -> S0.
    rates_s1 = PhotophysicalRates(
        2.0e8,
        1.0e8,
        1.0e6,
        4.0e3,
        1.0e11,
        1.0e10,
        2.0e-16,
        5.0e-17,
        515.0,
        800.0,
        k_tn_to_s0=0.0,
    )
    rates_s0 = PhotophysicalRates(
        2.0e8,
        1.0e8,
        1.0e6,
        4.0e3,
        1.0e11,
        0.0,
        2.0e-16,
        5.0e-17,
        515.0,
        800.0,
        k_tn_to_s0=1.0e10,
    )
    assert rates_s1.tn_depletion_yield == pytest.approx(rates_s0.tn_depletion_yield, rel=1e-14)
    assert rates_s1.risc_efficiency > 0.0
    assert rates_s0.risc_efficiency == 0.0

    # Both channels produce a large steady-state CW fluorescence increase (> 400%).
    cw_s1 = compute_optical_modulation_curve(rates_s1, 1.0e4, [0.0, 1.0e5])
    cw_s0 = compute_optical_modulation_curve(rates_s0, 1.0e4, [0.0, 1.0e5])
    assert cw_s1.enhancement_percent[1] > 400.0
    assert cw_s0.enhancement_percent[1] > 400.0

    # Fixed-gate dark-primary OADF cleanly separates the two mechanisms.
    gates = [(0.0, 1.0e-6), (1.0e-6, 2.0e-6), (2.0e-6, 3.0e-6), (3.0e-6, 4.0e-6)]
    oadf_s1 = simulate_oadf_gate(
        rates_s1,
        gate_windows_s=gates,
        prep_primary_intensity_w_cm2=1.0e4,
        secondary_intensity_w_cm2=1.0e5,
    )
    oadf_s0 = simulate_oadf_gate(
        rates_s0,
        gate_windows_s=gates,
        prep_primary_intensity_w_cm2=1.0e4,
        secondary_intensity_w_cm2=1.0e5,
    )

    assert isinstance(oadf_s1, OADFGateResult)
    assert oadf_s1.total_net_delayed_photons > 0.4
    assert np.all(oadf_s1.net_delayed_photons > 0.0)
    assert oadf_s1.inferred_decay_lifetime_s is not None
    assert 0.2e-6 < oadf_s1.inferred_decay_lifetime_s < 1.0e-6

    # Direct Tn -> S0 produces exact zero net delayed photons and None observable lifetime.
    np.testing.assert_array_equal(oadf_s0.net_delayed_photons, np.zeros(len(gates)))
    assert oadf_s0.total_net_delayed_photons == 0.0
    assert oadf_s0.inferred_decay_lifetime_s is None


def test_oadf_gate_analytical_stiff_coarse_split_invariance_and_blanks():
    # Fast 10 us effective OADF decay integrated over a coarse 1 ms gate (100x lifetime)
    # alongside 1e12 s^-1 Tn internal conversion stiffness.
    rates = PhotophysicalRates(
        2.0e8,
        1.0e8,
        1.0e6,
        1.0e5,  # 10 us intrinsic T1 lifetime
        9.9e11,
        1.0e10,
        2.0e-16,
        1.0e-17,
        515.0,
        830.0,
    )

    # Analytical benchmark starting in T1 with weak secondary probe (k_exc2 << k_t1_decay).
    res_coarse = simulate_oadf_gate(
        rates,
        gate_windows_s=[(0.0, 1.0e-3)],
        prep_primary_intensity_w_cm2=0.0,
        secondary_intensity_w_cm2=10.0,
        prep_duration_s=1.0e-15,
        initial_populations=[0.0, 0.0, 1.0, 0.0],
        detection_efficiency=0.25,
    )
    # Build exact analytical slow-manifold formula for comparison:
    # Effective T1 -> S1 rate = k_exc2 * Y1, S1 fluorescence yield = k_r / (k_r + k_ic + k_isc).
    k_gate = build_rate_matrix(
        rates, primary_intensity_w_cm2=0.0, secondary_intensity_w_cm2=10.0
    )
    k_exc2 = float(k_gate[3, 2])
    y1 = rates.risc_efficiency
    qy = rates.quantum_yield_s1
    # Effective T1 decay rate accounting for ISC recycling: k_t1 + k_exc2 * y1 * (1 - phi_isc).
    k_eff = rates.k_t1_decay + k_exc2 * y1 * (1.0 - rates.triplet_yield)
    expected_photons = 0.25 * qy * (k_exc2 * y1 / k_eff) * (-math.expm1(-k_eff * 1.0e-3))
    assert float(res_coarse.both_photons[0]) == pytest.approx(expected_photons, rel=1e-4, abs=0.0)
    # Single gate bin must never infer a lifetime.
    assert res_coarse.inferred_decay_lifetime_s is None

    # Equal-width multi-bin regression recovers the exact analytical decay lifetime 1 / k_eff.
    bins = [(k * 5.0e-6, (k + 1) * 5.0e-6) for k in range(6)]
    res_bins = simulate_oadf_gate(
        rates,
        gate_windows_s=bins,
        prep_primary_intensity_w_cm2=5.0e4,
        secondary_intensity_w_cm2=10.0,
        detection_efficiency=0.5,
    )
    assert res_bins.inferred_decay_lifetime_s is not None
    assert res_bins.inferred_decay_lifetime_s == pytest.approx(1.0 / k_eff, rel=1e-3, abs=0.0)

    # Split-interval invariance: [0, t1] + [t1, t2] == [0, t2] across all four controls.
    t1, t2 = 7.5e-6, 1.0e-3
    res_split = simulate_oadf_gate(
        rates,
        gate_windows_s=[(0.0, t1), (t1, t2)],
        prep_primary_intensity_w_cm2=5.0e4,
        secondary_intensity_w_cm2=2.0e3,
    )
    res_whole = simulate_oadf_gate(
        rates,
        gate_windows_s=[(0.0, t2)],
        prep_primary_intensity_w_cm2=5.0e4,
        secondary_intensity_w_cm2=2.0e3,
    )
    assert float(np.sum(res_split.both_photons)) == pytest.approx(
        float(res_whole.both_photons[0]), rel=1e-12, abs=0.0
    )
    assert float(np.sum(res_split.pump_only_photons)) == pytest.approx(
        float(res_whole.pump_only_photons[0]), rel=1e-12, abs=0.0
    )
    assert float(np.sum(res_split.net_delayed_photons)) == pytest.approx(
        float(res_whole.net_delayed_photons[0]), rel=1e-12, abs=0.0
    )

    # Four-condition blank cancellation: zero-light, zero-secondary, and zero-prep-primary.
    for prep_i1, gate_i2 in ((0.0, 0.0), (5.0e4, 0.0), (0.0, 2.0e3)):
        blank = simulate_oadf_gate(
            rates,
            gate_windows_s=bins,
            prep_primary_intensity_w_cm2=prep_i1,
            secondary_intensity_w_cm2=gate_i2,
        )
        np.testing.assert_array_equal(blank.net_delayed_photons, np.zeros(len(bins)))
        assert blank.total_net_delayed_photons == 0.0
        assert blank.inferred_decay_lifetime_s is None

    # Overlapping cumulative windows return None for inferred_decay_lifetime_s.
    res_overlap = simulate_oadf_gate(
        rates,
        gate_windows_s=[(0.0, 1.0e-5), (0.0, 2.0e-5)],
        prep_primary_intensity_w_cm2=5.0e4,
        secondary_intensity_w_cm2=2.0e3,
    )
    assert res_overlap.inferred_decay_lifetime_s is None

    # Unequal-width gate bins must return None for inferred_decay_lifetime_s (avoiding
    # sinh(w / (2 * tau)) / (w / (2 * tau)) width bias), while preserving exact photon counts
    # and matching equal-width 10 us bins on a pure 10 us exponential decay.
    from mlx_atomistic.qc.photophysics import _infer_oadf_decay_lifetime

    tau_ref = 10.0e-6
    unequal_edges = np.array([1.0e-6, 11.0e-6, 101.0e-6], dtype=np.float64)
    unequal_windows = np.column_stack((unequal_edges[:-1], unequal_edges[1:]))
    unequal_counts = -np.diff(np.exp(-unequal_edges / tau_ref))
    assert _infer_oadf_decay_lifetime(unequal_windows, unequal_counts, 1.0e-12) is None

    equal_edges = np.linspace(1.0e-6, 101.0e-6, 11, dtype=np.float64)
    equal_windows = np.column_stack((equal_edges[:-1], equal_edges[1:]))
    equal_counts = -np.diff(np.exp(-equal_edges / tau_ref))
    tau_equal = _infer_oadf_decay_lifetime(equal_windows, equal_counts, 1.0e-12)
    assert tau_equal is not None
    assert tau_equal == pytest.approx(tau_ref, rel=1e-12, abs=0.0)

    # End-to-end simulate_oadf_gate with unequal [1, 11, 101] us vs equal 10 us bins.
    res_unequal = simulate_oadf_gate(
        rates,
        gate_windows_s=unequal_windows,
        prep_primary_intensity_w_cm2=5.0e4,
        secondary_intensity_w_cm2=10.0,
    )
    assert np.all(res_unequal.net_delayed_photons > 0.0)
    assert res_unequal.total_net_delayed_photons > 0.0
    assert res_unequal.inferred_decay_lifetime_s is None

    res_equal_10us = simulate_oadf_gate(
        rates,
        gate_windows_s=equal_windows,
        prep_primary_intensity_w_cm2=5.0e4,
        secondary_intensity_w_cm2=10.0,
    )
    assert res_equal_10us.inferred_decay_lifetime_s is not None
    assert res_equal_10us.inferred_decay_lifetime_s == pytest.approx(
        1.0 / k_eff, rel=1e-3, abs=0.0
    )
    assert float(np.sum(res_unequal.net_delayed_photons)) == pytest.approx(
        float(np.sum(res_equal_10us.net_delayed_photons)), rel=1e-12, abs=0.0
    )

    # Equality and read-only enforcement.
    res_bins_dup = simulate_oadf_gate(
        rates,
        gate_windows_s=bins,
        prep_primary_intensity_w_cm2=5.0e4,
        secondary_intensity_w_cm2=10.0,
        detection_efficiency=0.5,
    )
    assert res_bins == res_bins_dup
    assert not res_bins.net_delayed_photons.flags.writeable


def test_oadf_gate_whole_protocol_factorial_controls_and_gate_primary_suppression():
    rates = PhotophysicalRates(
        2.0e8,
        1.0e8,
        1.0e6,
        1.0e5,  # 10 us intrinsic T1 lifetime
        9.9e11,
        1.0e10,
        2.0e-16,
        1.0e-17,
        515.0,
        830.0,
    )
    gate_2bin = [(1.0e-6, 11.0e-6), (11.0e-6, 21.0e-6)]

    # (a) Secondary-off blank with nonzero gate_primary_intensity_w_cm2.
    res_gate_primary_blank = simulate_oadf_gate(
        rates,
        gate_windows_s=gate_2bin,
        prep_primary_intensity_w_cm2=5.0e4,
        secondary_intensity_w_cm2=0.0,
        gate_primary_intensity_w_cm2=100.0,
        detection_efficiency=0.5,
    )
    np.testing.assert_array_equal(
        res_gate_primary_blank.both_photons, res_gate_primary_blank.pump_only_photons
    )
    np.testing.assert_array_equal(
        res_gate_primary_blank.secondary_only_photons, res_gate_primary_blank.dark_photons
    )
    np.testing.assert_array_equal(res_gate_primary_blank.net_delayed_photons, np.zeros(2))
    assert res_gate_primary_blank.total_net_delayed_photons == 0.0
    assert res_gate_primary_blank.inferred_decay_lifetime_s is None

    # (b) Secondary-off and primary-off blanks with nonzero active beams on the other channel.
    blank_specs = [
        (5.0e4, 0.0, 0.0, 100.0),
        (0.0, 1.0e3, 2.0e3, 0.0),
        (0.0, 1.0e3, 0.0, 0.0),
    ]
    for i1_p, i2_p, i2_g, i1_g in blank_specs:
        res_blank = simulate_oadf_gate(
            rates,
            gate_windows_s=gate_2bin,
            prep_primary_intensity_w_cm2=i1_p,
            prep_secondary_intensity_w_cm2=i2_p,
            secondary_intensity_w_cm2=i2_g,
            gate_primary_intensity_w_cm2=i1_g,
            detection_efficiency=0.5,
        )
        np.testing.assert_array_equal(res_blank.net_delayed_photons, np.zeros(2))
        assert res_blank.total_net_delayed_photons == 0.0
        assert res_blank.inferred_decay_lifetime_s is None

    # (c) Nonzero prep_secondary_intensity_w_cm2 must stay excluded from pump_only prep.
    #     Use a high-yield OADF rate set where prep_secondary strongly alters T1 shelving.
    rates_strong = PhotophysicalRates(
        2.0e8,
        1.0e8,
        1.0e6,
        4.0e3,
        1.0e11,
        1.0e10,
        2.0e-16,
        5.0e-17,
        515.0,
        800.0,
    )
    res_prep_sec = simulate_oadf_gate(
        rates_strong,
        gate_windows_s=gate_2bin,
        prep_primary_intensity_w_cm2=5.0e4,
        prep_secondary_intensity_w_cm2=1.0e3,
        secondary_intensity_w_cm2=2.0e3,
        gate_primary_intensity_w_cm2=0.0,
        detection_efficiency=0.5,
    )
    res_pump_ctrl = simulate_oadf_gate(
        rates_strong,
        gate_windows_s=gate_2bin,
        prep_primary_intensity_w_cm2=5.0e4,
        prep_secondary_intensity_w_cm2=0.0,
        secondary_intensity_w_cm2=0.0,
        gate_primary_intensity_w_cm2=0.0,
        detection_efficiency=0.5,
    )
    # pump_only uses (i1_prep, 0.0) preparation, matching the explicit secondary-off control.
    np.testing.assert_allclose(
        res_prep_sec.pump_only_photons, res_pump_ctrl.both_photons, rtol=1e-14, atol=0.0
    )
    # Confirm prep_secondary actually shifted the both prepared state relative to pump_only prep.
    assert not np.allclose(
        res_prep_sec.prepared_populations, res_pump_ctrl.prepared_populations, rtol=1e-3
    )
    # Also verify pump_only differs from leaking i2_prep into pump_only on a short early gate
    # where prompt S1 emission depends on prep_secondary depletion of T1.
    early_gate = [(0.0, 20.0e-9)]
    res_early = simulate_oadf_gate(
        rates_strong,
        gate_windows_s=early_gate,
        prep_primary_intensity_w_cm2=5.0e4,
        prep_secondary_intensity_w_cm2=1.0e5,
        secondary_intensity_w_cm2=2.0e3,
    )
    res_early_pump = simulate_oadf_gate(
        rates_strong,
        gate_windows_s=early_gate,
        prep_primary_intensity_w_cm2=5.0e4,
        prep_secondary_intensity_w_cm2=0.0,
        secondary_intensity_w_cm2=0.0,
    )
    np.testing.assert_allclose(
        res_early.pump_only_photons, res_early_pump.both_photons, rtol=1e-14, atol=0.0
    )
    # Prompt S1 photons under leaked prep_secondary=1e5 would exceed pump_only by > 4x.
    leaked_s1_ratio = float(
        res_early.prepared_populations[1] / res_early_pump.prepared_populations[1]
    )
    assert leaked_s1_ratio > 4.0

    # Active OADF with gate_primary_intensity_w_cm2 > 0 produces nonzero net signal
    # while suppressing pump-off inferred_decay_lifetime_s to None.
    res_active_gp = simulate_oadf_gate(
        rates_strong,
        gate_windows_s=gate_2bin,
        prep_primary_intensity_w_cm2=5.0e4,
        secondary_intensity_w_cm2=2.0e3,
        gate_primary_intensity_w_cm2=50.0,
        detection_efficiency=0.5,
    )
    assert np.all(res_active_gp.net_delayed_photons > 0.0)
    assert res_active_gp.total_net_delayed_photons > 0.0
    assert res_active_gp.inferred_decay_lifetime_s is None


def test_tn_branching_product_equivalence_fast_vs_slow_relaxation():
    # Product-equivalent (sigma, Y1, Y0) Tn branching models match asymptotically
    # in the fast-Tn relaxation limit (Gamma >> k_exc2, 1/dt) and diverge at slow finite Gamma.
    def _make_model(sigma_cm2: float, y1: float, y0: float, gamma: float) -> PhotophysicalRates:
        return PhotophysicalRates(
            k_r=2.0e8,
            k_ic=1.0e8,
            k_isc=1.0e6,
            k_t1_decay=2000.0,
            k_tn_ic=(1.0 - y1 - y0) * gamma,
            k_risc=y1 * gamma,
            sigma_s0_s1_cm2=2.0e-16,
            sigma_t1_tn_cm2=sigma_cm2,
            primary_wavelength_nm=515.0,
            secondary_wavelength_nm=830.0,
            k_tn_to_s0=y0 * gamma,
        )

    windows = [(0.0, 100.0e-9), (0.0, 50.0e-6), (0.0, 1.0e-3)]

    # Fast-Tn limit (Gamma = 1e12 s^-1): models match to O(k_exc2 / Gamma) ~ 1e-7.
    m1_fast = _make_model(1.0e-17, 0.02, 0.04, 1.0e12)
    m2_fast = _make_model(2.0e-17, 0.01, 0.02, 1.0e12)
    o1_fast = simulate_oadf_gate(
        m1_fast,
        gate_windows_s=windows,
        prep_primary_intensity_w_cm2=0.0,
        secondary_intensity_w_cm2=1000.0,
        prep_duration_s=1.0e-15,
        initial_populations=[0.0, 0.0, 1.0, 0.0],
    )
    o2_fast = simulate_oadf_gate(
        m2_fast,
        gate_windows_s=windows,
        prep_primary_intensity_w_cm2=0.0,
        secondary_intensity_w_cm2=1000.0,
        prep_duration_s=1.0e-15,
        initial_populations=[0.0, 0.0, 1.0, 0.0],
    )
    expected_ref = np.array([0.00005367, 0.02486, 0.12191], dtype=np.float64)
    np.testing.assert_allclose(o1_fast.both_photons, expected_ref, rtol=1e-3, atol=0.0)
    np.testing.assert_allclose(o2_fast.both_photons, expected_ref, rtol=1e-3, atol=0.0)
    np.testing.assert_allclose(o1_fast.both_photons, o2_fast.both_photons, rtol=1e-6, atol=0.0)

    # Slow finite Gamma = 1e4 s^-1: explicit Tn residence separates the two parameterizations.
    m1_slow = _make_model(1.0e-17, 0.02, 0.04, 1.0e4)
    m2_slow = _make_model(2.0e-17, 0.01, 0.02, 1.0e4)
    o1_slow = simulate_oadf_gate(
        m1_slow,
        gate_windows_s=windows,
        prep_primary_intensity_w_cm2=0.0,
        secondary_intensity_w_cm2=1000.0,
        prep_duration_s=1.0e-15,
        initial_populations=[0.0, 0.0, 1.0, 0.0],
    )
    o2_slow = simulate_oadf_gate(
        m2_slow,
        gate_windows_s=windows,
        prep_primary_intensity_w_cm2=0.0,
        secondary_intensity_w_cm2=1000.0,
        prep_duration_s=1.0e-15,
        initial_populations=[0.0, 0.0, 1.0, 0.0],
    )
    rel_div_50us = abs(float(o1_slow.both_photons[1] - o2_slow.both_photons[1])) / float(
        o1_slow.both_photons[1]
    )
    rel_div_1ms = abs(float(o1_slow.both_photons[2] - o2_slow.both_photons[2])) / float(
        o1_slow.both_photons[2]
    )
    assert rel_div_50us > 0.2
    assert rel_div_1ms > 0.2


def test_safire_frequency_response_one_pole_transfer_waveforms_and_reachable_closure():
    # 1. Pure first-order one-pole transfer function via small-signal Tn -> S0 modulation.
    #    Verifies explicit Hz -> 2*pi*f angular frequency conversion, 1/sqrt(2) amplitude,
    #    and +pi/4 (45 deg) phase lag at 2 * pi * f * tau == 1 for both square and sine drives.
    rates_1pole = PhotophysicalRates(
        k_r=2.0e8,
        k_ic=1.0e8,
        k_isc=1.0e6,
        k_t1_decay=2000.0,
        k_tn_ic=1.0e12,
        k_risc=0.0,
        sigma_s0_s1_cm2=2.0e-16,
        sigma_t1_tn_cm2=5.0e-17,
        primary_wavelength_nm=515.0,
        secondary_wavelength_nm=800.0,
        k_tn_to_s0=1.0e11,
    )
    i1_lin = 200.0
    k_base = build_rate_matrix(rates_1pole, primary_intensity_w_cm2=i1_lin)
    k_exc1 = -float(k_base[0, 0])
    phi_isc = rates_1pole.triplet_yield
    tau_pole = 1.0 / (rates_1pole.k_t1_decay + k_exc1 * phi_isc)
    f_corner = 1.0 / (2.0 * math.pi * tau_pole)
    freqs = np.array([0.05, f_corner, 10.0 * f_corner], dtype=np.float64)

    for wf in ("square", "sine"):
        res = simulate_safire_frequency_response(
            rates_1pole,
            primary_intensity_w_cm2=i1_lin,
            secondary_high_w_cm2=1.0e-2,
            secondary_low_w_cm2=0.0,
            frequencies_hz=freqs,
            waveform=wf,
            duty_cycle=0.5,
            sine_steps_per_cycle=128,
        )
        assert isinstance(res, SAFIReFrequencyResult)
        np.testing.assert_allclose(
            res.angular_frequencies_rad_s, 2.0 * math.pi * freqs, rtol=1e-14, atol=0.0
        )
        assert res.reachable_states == (0, 1, 2, 3)
        assert float(np.max(res.cycle_residuals)) < 1e-11
        # Quasi-DC limit approaches zero phase lag for both waveforms.
        assert abs(float(res.phase_lags_rad[0])) < 1e-3
        # Corner frequency 2*pi*f*tau == 1: normalized amplitude == 1/sqrt(2) and lag == pi/4.
        norm_gain = float(res.modulation_amplitudes[1] / res.modulation_amplitudes[0])
        assert norm_gain == pytest.approx(1.0 / math.sqrt(2.0), rel=2e-3, abs=0.0)
        assert float(res.phase_lags_rad[1]) == pytest.approx(math.pi / 4.0, rel=2e-3, abs=0.0)
        # High-frequency point (10x corner) has lag close to atan(10).
        assert float(res.phase_lags_rad[2]) == pytest.approx(math.atan(10.0), rel=5e-3, abs=0.0)

    # 2. Verify square-wave -pi*d drive argument and exp(+1j*pi*d) demodulation across duty cycles.
    for duty in (0.25, 0.5, 0.75):
        res_d = simulate_safire_frequency_response(
            rates_1pole,
            primary_intensity_w_cm2=i1_lin,
            secondary_high_w_cm2=1.0e-2,
            frequencies_hz=[0.05, f_corner],
            waveform="square",
            duty_cycle=duty,
        )
        assert abs(float(res_d.phase_lags_rad[0])) < 1e-3
        assert float(res_d.phase_lags_rad[1]) == pytest.approx(math.pi / 4.0, rel=2e-3, abs=0.0)

    # 3. Reachable-subspace closure under disconnected 5-state D and f = 1e7 Hz.
    rates4 = _baseline_rates()
    rates5_disc = PhotophysicalRates(
        2.0e8,
        1.0e8,
        1.0e6,
        4.0e4,
        1.0e11,
        1.0e10,
        2.0e-16,
        5.0e-17,
        515.0,
        800.0,
        include_second_dark=True,
    )
    f_hi = np.array([1.0e3, 1.0e5, 1.0e7], dtype=np.float64)
    res4_hi = simulate_safire_frequency_response(
        rates4,
        primary_intensity_w_cm2=1.0e4,
        secondary_high_w_cm2=5.0e4,
        frequencies_hz=f_hi,
        waveform="square",
    )
    res5_hi = simulate_safire_frequency_response(
        rates5_disc,
        primary_intensity_w_cm2=1.0e4,
        secondary_high_w_cm2=5.0e4,
        frequencies_hz=f_hi,
        waveform="square",
    )
    assert res5_hi.reachable_states == (0, 1, 2, 3)
    assert float(np.max(res4_hi.cycle_residuals)) < 1e-12
    assert float(np.max(res5_hi.cycle_residuals)) < 1e-12
    np.testing.assert_allclose(
        res5_hi.dc_fluorescence_rates, res4_hi.dc_fluorescence_rates, rtol=1e-13
    )
    np.testing.assert_allclose(res5_hi.modulation_depths, res4_hi.modulation_depths, rtol=1e-13)
    np.testing.assert_allclose(res5_hi.phase_lags_rad, res4_hi.phase_lags_rad, rtol=1e-13)
    np.testing.assert_array_equal(res5_hi.cycle_start_populations[:, 4], np.zeros(3))

    # 4. Zero modulation amplitude (secondary_high == secondary_low) yields NaN phase lag.
    res_zero_a = simulate_safire_frequency_response(
        rates4,
        primary_intensity_w_cm2=1.0e4,
        secondary_high_w_cm2=1.0e4,
        secondary_low_w_cm2=1.0e4,
        frequencies_hz=[1.0e3, 1.0e5],
        waveform="square",
    )
    res_zero_b = simulate_safire_frequency_response(
        rates4,
        primary_intensity_w_cm2=1.0e4,
        secondary_high_w_cm2=1.0e4,
        secondary_low_w_cm2=1.0e4,
        frequencies_hz=[1.0e3, 1.0e5],
        waveform="square",
    )
    np.testing.assert_array_equal(res_zero_a.modulation_amplitudes, np.zeros(2))
    assert np.all(np.isnan(res_zero_a.phase_lags_rad))
    assert res_zero_a == res_zero_b

    # 5. Ambiguous multi-sink reachable subspace fails closed with ValueError.
    rates_multisink = PhotophysicalRates(
        2.0e8,
        1.0e8,
        1.0e6,
        0.0,
        1.0e11,
        0.0,
        2.0e-16,
        0.0,
        515.0,
        800.0,
        include_second_dark=True,
        k_s1_to_d=1.0e6,
        k_d_decay=0.0,
    )
    with pytest.raises(ValueError, match="ambiguous reducible periodic steady state"):
        simulate_safire_frequency_response(
            rates_multisink,
            primary_intensity_w_cm2=1.0e4,
            secondary_high_w_cm2=1.0e4,
            frequencies_hz=[1.0e3],
        )


def test_fixed_protocol_spectrum_peak_vs_probe_ranking_reversal():
    # Two single-transition spectra, A (730 nm, f=0.6) and B (830 nm, f=0.5),
    # broadened with a Gaussian fwhm_ev=0.25 at n=1.333 and probed at 830 nm.
    e_a = EV_NM_PRODUCT / 730.0
    e_b = EV_NM_PRODUCT / 830.0

    sum_a = evaluate_spectrum_at_protocol(
        [e_a],
        [0.6],
        probe_wavelength_nm=830.0,
        fwhm_ev=0.25,
        lineshape="gaussian",
        refractive_index=1.333,
    )
    sum_b = evaluate_spectrum_at_protocol(
        [e_b],
        [0.5],
        probe_wavelength_nm=830.0,
        fwhm_ev=0.25,
        lineshape="gaussian",
        refractive_index=1.333,
    )
    assert isinstance(sum_a, ProtocolSpectrumSummary)
    assert sum_a.probe_wavelength_nm == pytest.approx(830.0)
    assert sum_a.fwhm_ev == pytest.approx(0.25)
    assert sum_a.lineshape == "gaussian"
    assert sum_a.refractive_index == pytest.approx(1.333)
    assert sum_a.local_field == "strickler_berg"
    assert sum_a.strongest_stick_index == 0
    assert sum_a.strongest_stick_wavelength_nm == pytest.approx(730.0, rel=1e-12)
    assert sum_a.broadened_peak_wavelength_nm == pytest.approx(730.0, rel=1e-12)
    assert sum_b.broadened_peak_wavelength_nm == pytest.approx(830.0, rel=1e-12)

    # Peak ranking puts A above B (ratio 1.20), while 830 nm probe reverses to B > A (~0.1873).
    peak_ratio = sum_a.broadened_peak_cross_section_cm2 / sum_b.broadened_peak_cross_section_cm2
    probe_ratio = sum_a.probe_cross_section_cm2 / sum_b.probe_cross_section_cm2
    assert peak_ratio == pytest.approx(1.20, rel=1e-12, abs=0.0)
    assert probe_ratio == pytest.approx(0.18726884, rel=1e-4, abs=0.0)
    assert sum_a.broadened_peak_cross_section_cm2 > sum_b.broadened_peak_cross_section_cm2
    assert sum_b.probe_cross_section_cm2 > sum_a.probe_cross_section_cm2

    # Custom grid and Lorentzian profile support.
    sum_lor = evaluate_spectrum_at_protocol(
        [e_a, e_b],
        [0.6, 0.5],
        probe_wavelength_nm=830.0,
        wavelength_grid_nm=np.linspace(650.0, 900.0, 251),
        fwhm_ev=0.25,
        lineshape="lorentzian",
        refractive_index=1.333,
    )
    assert sum_lor.strongest_stick_index == 0
    assert sum_lor.probe_cross_section_cm2 > 0.0
    assert sum_lor.probe_molar_extinction > 0.0


def test_photophysics_new_apis_validation_and_qc_export_parity():
    rates = _baseline_rates()

    with pytest.raises(ValueError, match="detection_efficiency"):
        simulate_oadf_gate(
            rates,
            gate_windows_s=[(0.0, 1.0e-5)],
            prep_primary_intensity_w_cm2=1.0e3,
            secondary_intensity_w_cm2=1.0e4,
            detection_efficiency=1.5,
        )
    with pytest.raises(ValueError, match="t_start < t_end"):
        simulate_oadf_gate(
            rates,
            gate_windows_s=[(1.0e-5, 1.0e-5)],
            prep_primary_intensity_w_cm2=1.0e3,
            secondary_intensity_w_cm2=1.0e4,
        )
    with pytest.raises(ValueError, match="prep_duration_s"):
        simulate_oadf_gate(
            rates,
            gate_windows_s=[(0.0, 1.0e-5)],
            prep_primary_intensity_w_cm2=1.0e3,
            secondary_intensity_w_cm2=1.0e4,
            prep_duration_s=0.0,
        )
    with pytest.raises(ValueError, match="frequencies_hz"):
        simulate_safire_frequency_response(
            rates,
            primary_intensity_w_cm2=1.0e3,
            secondary_high_w_cm2=1.0e4,
            frequencies_hz=[0.0, 100.0],
        )
    with pytest.raises(ValueError, match="duty_cycle"):
        simulate_safire_frequency_response(
            rates,
            primary_intensity_w_cm2=1.0e3,
            secondary_high_w_cm2=1.0e4,
            frequencies_hz=[100.0],
            duty_cycle=1.0,
        )
    with pytest.raises(ValueError, match="sine_steps_per_cycle"):
        simulate_safire_frequency_response(
            rates,
            primary_intensity_w_cm2=1.0e3,
            secondary_high_w_cm2=1.0e4,
            frequencies_hz=[100.0],
            waveform="sine",
            sine_steps_per_cycle=8,
        )
    # Unused waveform parameters are not rejected for the inactive waveform.
    res_sq_unused = simulate_safire_frequency_response(
        rates,
        primary_intensity_w_cm2=1.0e3,
        secondary_high_w_cm2=1.0e4,
        frequencies_hz=[100.0],
        waveform="square",
        sine_steps_per_cycle=4,
    )
    assert res_sq_unused.waveform == "square"
    res_sin_unused = simulate_safire_frequency_response(
        rates,
        primary_intensity_w_cm2=1.0e3,
        secondary_high_w_cm2=1.0e4,
        frequencies_hz=[100.0],
        waveform="sine",
        duty_cycle=1.0,
    )
    assert res_sin_unused.waveform == "sine"
    with pytest.raises(ValueError, match="secondary_high_w_cm2"):
        simulate_safire_frequency_response(
            rates,
            primary_intensity_w_cm2=1.0e3,
            secondary_high_w_cm2=1.0e2,
            secondary_low_w_cm2=1.0e3,
            frequencies_hz=[100.0],
            waveform="sine",
        )
    with pytest.raises(ValueError, match="probe_wavelength_nm"):
        evaluate_spectrum_at_protocol([2.0], [0.5], probe_wavelength_nm=-830.0)

    for name in photophysics_mod.__all__:
        assert name in qc_pkg.__all__, f"{name} missing from mlx_atomistic.qc.__all__"
        assert getattr(qc_pkg, name) is getattr(photophysics_mod, name)


def test_stiff_defective_master_equation_unit_sum_and_clean_fail_closed():
    from mlx_atomistic.qc.photophysics import _clean_population_vector

    # Defective 4-state chain: repeated fast rate 1e12 s^-1 + slow rate 10 s^-1.
    a_rate = 1.0e12
    b_rate = 10.0
    k4 = np.array(
        [
            [-a_rate, 0.0, 0.0, 0.0],
            [a_rate, -a_rate, 0.0, 0.0],
            [0.0, a_rate, -b_rate, 0.0],
            [0.0, 0.0, b_rate, 0.0],
        ],
        dtype=np.float64,
    )
    times = np.logspace(-12, -2, 41)
    res4 = solve_master_equation(k4, [1.0, 0.0, 0.0, 0.0], times)
    assert float(np.max(np.abs(np.sum(res4.populations, axis=1) - 1.0))) < 1e-14
    assert float(np.min(res4.populations)) >= 0.0

    # Verify close agreement against the closed-form defective chain solution.
    for idx, t_val in enumerate(times):
        t_f = float(t_val)
        ea = math.exp(-a_rate * t_f) if (a_rate * t_f) < 745.0 else 0.0
        eb = math.exp(-b_rate * t_f)
        p0_ex = ea
        p1_ex = (a_rate * t_f) * ea if ea > 0.0 else 0.0
        p2_ex = ((a_rate / (a_rate - b_rate)) ** 2) * (eb - ea * (1.0 + (a_rate - b_rate) * t_f))
        p3_ex = 1.0 - p0_ex - p1_ex - p2_ex
        np.testing.assert_allclose(
            res4.populations[idx], [p0_ex, p1_ex, p2_ex, p3_ex], atol=1e-11, rtol=0.0
        )

    # Defective 5-state chain with three repeated 1e12 s^-1 rates + 100 s^-1 slow rate.
    k5 = np.array(
        [
            [-a_rate, 0.0, 0.0, 0.0, 0.0],
            [a_rate, -a_rate, 0.0, 0.0, 0.0],
            [0.0, a_rate, -a_rate, 0.0, 0.0],
            [0.0, 0.0, a_rate, -100.0, 0.0],
            [0.0, 0.0, 0.0, 100.0, 0.0],
        ],
        dtype=np.float64,
    )
    res5 = solve_master_equation(k5, [1.0, 0.0, 0.0, 0.0, 0.0], times)
    assert float(np.max(np.abs(np.sum(res5.populations, axis=1) - 1.0))) < 1e-14
    assert float(np.min(res5.populations)) >= 0.0

    # _clean_population_vector renormalizes positive drift and fails closed on large errors.
    cleaned_pos = _clean_population_vector(np.array([0.5, 0.5 + 1.0e-9]))
    assert abs(float(np.sum(cleaned_pos)) - 1.0) < 1e-15
    cleaned_neg = _clean_population_vector(np.array([-1.0e-10, 1.0 + 1.0e-10]))
    assert float(np.min(cleaned_neg)) == 0.0
    assert abs(float(np.sum(cleaned_neg)) - 1.0) < 1e-15

    with pytest.raises(ValueError, match="negative entry"):
        _clean_population_vector(np.array([-1.0e-8, 1.0 + 1.0e-8]))
    with pytest.raises(ValueError, match="deviated from 1.0"):
        _clean_population_vector(np.array([0.5, 0.5 + 2.0e-6]))


def test_stiff_propagator_conserves_population_before_the_final_cleanup():
    """Column rescaling keeps the propagator accurate, not only the reported sum."""

    from mlx_atomistic.qc.photophysics import _gth_extrap_propagate

    # Without rescaling, this step loses about 1e-9 of the population.
    fast, slow, t_val = 1.0e12, 1.0e4, 10.0**-8.5
    rates = np.zeros((4, 4), dtype=np.float64)
    rates[1, 0] = rates[2, 1] = fast
    rates[3, 2] = slow
    pops = _gth_extrap_propagate(rates, np.array([1.0, 0.0, 0.0, 0.0]), t_val)
    remaining = (fast / (fast - slow)) ** 2 * math.exp(-slow * t_val)
    expected = [0.0, 0.0, remaining, 1.0 - remaining]
    np.testing.assert_allclose(pops, expected, rtol=0.0, atol=1e-11)


def test_safire_weak_modulation_cancellation_and_sine_half_cycle_symmetry(
    monkeypatch: pytest.MonkeyPatch,
):
    rates = PhotophysicalRates(
        k_r=2.0e8,
        k_ic=1.0e8,
        k_isc=1.0e6,
        k_t1_decay=2000.0,
        k_tn_ic=1.0e11,
        k_risc=1.0e10,
        sigma_s0_s1_cm2=2.0e-16,
        sigma_t1_tn_cm2=5.0e-17,
        primary_wavelength_nm=515.0,
        secondary_wavelength_nm=800.0,
    )

    # Weak modulation at high frequency preserves linear-response scaling without p_cur - p_c loss.
    ref_res = simulate_safire_frequency_response(
        rates,
        primary_intensity_w_cm2=1.0e7,
        secondary_high_w_cm2=1.0e-3,
        frequencies_hz=[1.0e7],
        waveform="sine",
        sine_steps_per_cycle=128,
        phase_amplitude_floor=0.0,
    )
    weak_res = simulate_safire_frequency_response(
        rates,
        primary_intensity_w_cm2=1.0e7,
        secondary_high_w_cm2=1.0e-10,
        frequencies_hz=[1.0e7],
        waveform="sine",
        sine_steps_per_cycle=128,
        phase_amplitude_floor=0.0,
    )
    gain_ref = float(ref_res.modulation_amplitudes[0]) / 1.0e-3
    gain_weak = float(weak_res.modulation_amplitudes[0]) / 1.0e-10
    assert gain_weak == pytest.approx(gain_ref, rel=1e-3, abs=0.0)
    assert float(weak_res.phase_lags_rad[0]) == pytest.approx(
        float(ref_res.phase_lags_rad[0]), rel=1e-3, abs=0.0
    )

    # Half-cycle cosine symmetry halves segment-integral evaluations for both even and odd N.
    orig_seg = photophysics_mod._segment_periodic_integrals
    for n_steps in (32, 17):
        call_count = 0

        def _counting_seg(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return orig_seg(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(photophysics_mod, "_segment_periodic_integrals", _counting_seg)
            res_sym = simulate_safire_frequency_response(
                rates,
                primary_intensity_w_cm2=1.0e4,
                secondary_high_w_cm2=5.0e3,
                frequencies_hz=[1.0e3, 1.0e5],
                waveform="sine",
                sine_steps_per_cycle=n_steps,
            )
        expected_calls = 2 * ((n_steps + 1) // 2)
        assert call_count == expected_calls
        assert float(np.max(res_sym.cycle_residuals)) < 1e-11
        assert np.all(res_sym.modulation_amplitudes > 0.0)
