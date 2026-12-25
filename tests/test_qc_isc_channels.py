"""Tests for intersystem crossing rates from explicitly identified states."""

import math

import pytest

from mlx_atomistic.qc.isc_channels import ISCChannelCoupling, compute_isc_channel_rates


def _analytic_isc_rate(delta_e_ev, soc_cm_inv, lam_ev, temp_k, mode_ev, huang_rhys, quanta):
    # SI constants give the conversion from inverse centimeters to eV.
    joules_per_ev = 1.602176634e-19
    planck_j_s = 6.62607015e-34
    speed_of_light_cm_s = 2.99792458e10
    soc_ev = soc_cm_inv * planck_j_s * speed_of_light_cm_s / joules_per_ev
    kbt_ev = 1.380649e-23 * temp_k / joules_per_ev
    variance = 2.0 * lam_ev * kbt_ev
    density = sum(
        math.exp(-huang_rhys)
        * huang_rhys**n
        / math.factorial(n)
        * math.exp(-((delta_e_ev + lam_ev + n * mode_ev) ** 2) / (2.0 * variance))
        / math.sqrt(2.0 * math.pi * variance)
        for n in range(quanta + 1)
    )
    return 4.0 * math.pi**2 * joules_per_ev / planck_j_s * soc_ev**2 * density


def test_isc_channel_rates_match_by_identity_and_are_order_independent():
    energies = {"T2": 2.35, "S1": 2.05, "T1": 1.70}
    couplings = [ISCChannelCoupling("S1", "T1", 1.5), ISCChannelCoupling("S1", "T2", 4.0)]
    options = dict(
        initial_spin="singlet",
        temperature_k=315.0,
        high_freq_mode_ev=0.14,
        huang_rhys=0.65,
        max_quanta=4,
    )

    result = compute_isc_channel_rates("S1", energies, couplings, 0.25, **options)
    reversed_result = compute_isc_channel_rates(
        "S1", dict(reversed(list(energies.items()))), reversed(couplings), 0.25, **options
    )
    assert result == reversed_result
    assert result.initial_state == "S1"
    assert result.initial_spin == "singlet"
    assert [channel.final_state for channel in result.channels] == ["T1", "T2"]
    assert [channel.delta_e_ev for channel in result.channels] == pytest.approx([-0.35, 0.30])
    assert [channel.spin_summed_soc_cm_inv for channel in result.channels] == [1.5, 4.0]

    expected = [
        _analytic_isc_rate(-0.35, 1.5, 0.25, 315.0, 0.14, 0.65, 4),
        _analytic_isc_rate(0.30, 4.0, 0.25, 315.0, 0.14, 0.65, 4),
    ]
    assert [channel.rate_s_inv for channel in result.channels] == pytest.approx(expected, rel=1e-13)
    assert result.total_rate_s_inv == pytest.approx(sum(expected), rel=1e-13)


def test_thermal_triplet_average_and_signed_reverse_gap():
    energies = {"S": 0.5, "T": 0.375}
    forward = compute_isc_channel_rates(
        "S", energies, [ISCChannelCoupling("S", "T", 2.5)], 0.3, initial_spin="singlet"
    )
    reverse = compute_isc_channel_rates(
        "T", energies, [ISCChannelCoupling("T", "S", 2.5)], 0.3, initial_spin="triplet"
    )
    assert forward.channels[0].delta_e_ev == -0.125
    assert reverse.channels[0].delta_e_ev == 0.125
    assert reverse.channels[0].spin_summed_soc_cm_inv == 2.5
    kbt_ev = 1.380649e-23 * 298.15 / 1.602176634e-19
    assert reverse.total_rate_s_inv / forward.total_rate_s_inv == pytest.approx(
        math.exp(-0.125 / kbt_ev) / 3.0, rel=1e-13
    )


def test_isc_keeps_distinct_degenerate_states_and_zero_coupling():
    result = compute_isc_channel_rates(
        "S",
        {"S": 1.0, "T:first": 1.0, "T:second": 1.0},
        [ISCChannelCoupling("S", "T:first", 1.0), ISCChannelCoupling("S", "T:second", 0.0)],
        0.3,
        initial_spin="singlet",
    )
    first, second = result.channels
    assert first.final_state == "T:first"
    assert second.final_state == "T:second"
    assert first.delta_e_ev == second.delta_e_ev == 0.0
    assert first.rate_s_inv > 0.0
    assert second.rate_s_inv == 0.0
    assert result.total_rate_s_inv == first.rate_s_inv


@pytest.mark.parametrize(
    ("energies", "pairs", "message"),
    [
        ({"T1": 1.0}, [("S1", "T1")], "Missing energy for initial state"),
        ({"S1": 2.0, "T1": 1.0}, [("S1", "t1")], "Final-state labels must match"),
        ({"S1": 2.0, "T1": 1.0, "T2": 1.5}, [("S1", "T1")], "unmatched energies"),
        (
            {"S1": 2.0, "T1": 1.0, "T2": 1.5},
            [("S1", "T1"), ("S2", "T2")],
            "different initial state",
        ),
        ({"S1": 2.0, "T1": 1.0}, [("S1", "T1"), ("S1", "T1")], "Duplicate coupling"),
        ({"S1": 2.0}, [("S1", "S1")], "equals the initial state"),
        ({"S1": 2.0}, [("S1", " ")], "coupling final_state"),
        ({"S1": 2.0, 1: 1.0}, [("S1", "T1")], "energy key"),
        ({"S1": 2.0}, [(False, "T1")], "coupling initial_state"),
        ({"S1": 2.0}, [], "At least one coupling"),
    ],
)
def test_isc_rejects_mismatched_or_ambiguous_identities(energies, pairs, message):
    couplings = [ISCChannelCoupling(initial, final, 1.0) for initial, final in pairs]
    with pytest.raises(ValueError, match=message):
        compute_isc_channel_rates("S1", energies, couplings, 0.3, initial_spin="singlet")


@pytest.mark.parametrize(
    ("initial_ev", "final_ev", "soc", "message"),
    [
        (float("inf"), 1.0, 1.0, "energy for 'S'"),
        (2.0, float("nan"), 1.0, "energy for 'T'"),
        (2.0, True, 1.0, "energy for 'T'"),
        (2.0, 1.0, -1.0, "spin_summed_soc_cm_inv"),
        (2.0, 1.0, float("inf"), "spin_summed_soc_cm_inv"),
        (2.0, 1.0, True, "spin_summed_soc_cm_inv"),
    ],
)
def test_isc_rejects_invalid_energies_and_couplings(initial_ev, final_ev, soc, message):
    with pytest.raises(ValueError, match=message):
        compute_isc_channel_rates(
            "S",
            {"S": initial_ev, "T": final_ev},
            [ISCChannelCoupling("S", "T", soc)],
            0.3,
            initial_spin="triplet",
        )


@pytest.mark.parametrize(
    ("initial_state", "initial_spin", "temperature_k", "message"),
    [
        ("", "singlet", 298.15, "initial_state"),
        ("S", "doublet", 298.15, "initial_spin"),
        ("S", "singlet", 0.0, "temperature_k"),
    ],
)
def test_isc_rejects_invalid_initial_state_and_model_parameters(
    initial_state, initial_spin, temperature_k, message
):
    with pytest.raises(ValueError, match=message):
        compute_isc_channel_rates(
            initial_state,
            {"S": 2.0, "T": 1.0},
            [ISCChannelCoupling("S", "T", 0.0)],
            0.3,
            initial_spin=initial_spin,
            temperature_k=temperature_k,
        )
