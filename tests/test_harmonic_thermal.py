"""Thermal quantities of harmonic modes against sums over levels and known limits."""

from __future__ import annotations

import math
from dataclasses import astuple

import numpy as np
import pytest

from mlx_atomistic import harmonic_thermal
from mlx_atomistic.harmonic_thermal import compute_harmonic_thermal

_GAS = 0.00831446261815324
_QUANTUM = 0.011962656563869701


def _level_sum(wavenumber: float, temperature: float, levels: int) -> tuple[float, ...]:
    """Return zero-point energy, U, F, S and heat capacity from the energy levels."""

    energy = _QUANTUM * wavenumber * np.arange(levels)
    boltzmann = np.exp(-energy / (_GAS * temperature))
    partition = np.sum(boltzmann)
    population = boltzmann / partition
    mean = population @ energy
    ground = 0.5 * _QUANTUM * wavenumber
    occupied = population[population > 0.0]
    return (
        ground,
        ground + mean,
        ground - _GAS * temperature * math.log(partition),
        -_GAS * float(occupied @ np.log(occupied)),
        (population @ (energy - mean) ** 2) / (_GAS * temperature**2),
    )


def test_matches_a_sum_over_levels():
    # The sum ends at 48 and more times the thermal energy above the ground state.
    modes = {90.0: 250, 400.0: 60, 1500.0: 20}
    expected = np.sum([_level_sum(w, 220.0, n) for w, n in modes.items()], axis=0)
    result = compute_harmonic_thermal(list(modes), 220.0)
    np.testing.assert_allclose(astuple(result)[1:], expected, rtol=1e-12)
    assert result.helmholtz_energy_kj_mol == pytest.approx(
        result.internal_energy_kj_mol - 220.0 * result.entropy_kj_mol_k, abs=1e-12
    )


@pytest.mark.parametrize(
    ("modes", "expected"),
    [
        ([20, 150, 950], (6.699088, 10.866634, -0.885428, 0.03941661, 0.01808985)),
        ([50, 150, 950], (6.878528, 10.876725, 1.391066, 0.03181506, 0.01805608)),
    ],
)
def test_soft_mode_controls(modes, expected):
    # Sums over 26000 levels at 298.15 K.
    result = astuple(compute_harmonic_thermal(np.array(modes), 298.15))[1:]
    np.testing.assert_allclose(result[:3], expected[:3], atol=6e-7)
    np.testing.assert_allclose(result[3:], expected[3:], atol=6e-9)


def test_entropy_and_heat_capacity_are_the_temperature_derivatives():
    modes, step = [35.0, 300.0, 3100.0], 0.02
    below, middle, above = (
        compute_harmonic_thermal(modes, 310.0 + shift) for shift in (-step, 0.0, step)
    )
    assert -(above.helmholtz_energy_kj_mol - below.helmholtz_energy_kj_mol) / (
        2.0 * step
    ) == pytest.approx(middle.entropy_kj_mol_k, rel=1e-8)
    assert (above.internal_energy_kj_mol - below.internal_energy_kj_mol) / (
        2.0 * step
    ) == pytest.approx(middle.heat_capacity_kj_mol_k, rel=1e-8)


def test_weights_multiply_the_contributions(monkeypatch):
    modes = [60.0, 60.0, 60.0, 500.0, 900.0, 900.0]
    repeated = astuple(compute_harmonic_thermal(modes, 300.0))
    weighted = compute_harmonic_thermal([60, 500, 900], 300.0, weights=[3, 1, 2])
    np.testing.assert_allclose(astuple(weighted), repeated, rtol=1e-14)
    # Weights are not normalized, and a fraction is used as it is.
    half = compute_harmonic_thermal(modes, 300.0, weights=np.full(6, 0.5))
    np.testing.assert_allclose(astuple(half)[1:], 0.5 * np.array(repeated[1:]), rtol=1e-14)
    # The result does not depend on the block that a mode falls into.
    monkeypatch.setattr(harmonic_thermal, "_BLOCK", 2)
    blocks = compute_harmonic_thermal([60, 500, 900], 300.0, weights=[3, 1, 2])
    np.testing.assert_allclose(astuple(blocks), repeated, rtol=1e-14)


def test_only_one_block_of_a_sequence_is_converted_at_a_time(monkeypatch):
    modes, weights = range(100, 119), [1.0 + 0.1 * index for index in range(19)]
    expected = compute_harmonic_thermal(np.array(modes), 300.0, weights=np.array(weights))
    sizes = []
    convert = np.asarray

    def recorded(values, *args, **kwargs):
        sizes.append(len(values))
        return convert(values, *args, **kwargs)

    monkeypatch.setattr(harmonic_thermal, "_BLOCK", 4)
    monkeypatch.setattr(np, "asarray", recorded)
    result = compute_harmonic_thermal(modes, 300.0, weights=weights)
    monkeypatch.undo()
    assert max(sizes) == 4
    np.testing.assert_allclose(astuple(result), astuple(expected), rtol=1e-14)
    # A bad value in a later block keeps its own index.
    weights[17] = 0.0
    with pytest.raises(ValueError, match="value 17"):
        compute_harmonic_thermal(modes, 300.0, weights=weights)


def test_zero_temperature_leaves_the_zero_point_energy():
    ground = 0.5 * _QUANTUM * 330.0
    for temperature in (0, 1e-300, 0.05):
        result = compute_harmonic_thermal([30.0, 300.0], temperature)
        assert astuple(result)[1:] == pytest.approx((ground, ground, ground, 0.0, 0.0), rel=1e-15)


def test_stiff_and_soft_limits_keep_their_digits():
    # For x = h c w / k T = 60 the leading terms in exp(-x) are exact to about 1e-26.
    temperature = 300.0
    thermal = _GAS * temperature
    decay = math.exp(-60.0)
    stiff = compute_harmonic_thermal([60.0 * thermal / _QUANTUM], temperature)
    assert stiff.entropy_kj_mol_k == pytest.approx(_GAS * 61.0 * decay, rel=1e-12, abs=0.0)
    assert stiff.heat_capacity_kj_mol_k == pytest.approx(_GAS * 3600.0 * decay, rel=1e-12, abs=0.0)
    # For a small x: U = kT (1 + x**2 / 12), S = k (1 - ln x) and a heat capacity of k.
    x = 1e-12
    soft = compute_harmonic_thermal([x * thermal / _QUANTUM], temperature)
    assert soft.internal_energy_kj_mol == pytest.approx(thermal, rel=1e-14)
    assert soft.helmholtz_energy_kj_mol == pytest.approx(thermal * math.log(x), rel=1e-14)
    assert soft.entropy_kj_mol_k == pytest.approx(_GAS * (1.0 - math.log(x)), rel=1e-14)
    assert soft.heat_capacity_kj_mol_k == pytest.approx(_GAS, rel=1e-14)


@pytest.mark.parametrize("value", [-685.05, 0.0, -0.0, math.nan, math.inf])
def test_modes_and_weights_that_are_not_positive_are_refused(value):
    for modes, weights, name in (
        ([value, 400.0, 1200.0], None, "wavenumbers_cm1 .* value 0"),
        ([300.0, 400.0], [1.0, value], "weights .* value 1"),
    ):
        with pytest.raises(ValueError, match=name):
            compute_harmonic_thermal(modes, 298.15, weights=weights)


def test_other_invalid_inputs_are_refused():
    for modes in ([], 100.0, [[100.0, 200.0]]):
        with pytest.raises(ValueError, match="one-dimensional"):
            compute_harmonic_thermal(modes, 298.15)
    for modes in ([100.0 + 0j], [True, 100.0], np.array([True]), ["100"], [100.0, None]):
        with pytest.raises(TypeError, match="real numbers"):
            compute_harmonic_thermal(modes, 298.15)
    for weights in ([1.0], [1.0, 1.0, 1.0]):
        with pytest.raises(ValueError, match="shape"):
            compute_harmonic_thermal([100.0, 200.0], 298.15, weights=weights)
    for temperature in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="temperature_k"):
            compute_harmonic_thermal([100.0], temperature)
    for temperature in (True, "300", None):
        with pytest.raises(TypeError, match="temperature_k"):
            compute_harmonic_thermal([100.0], temperature)
    # Too large a sum, and a quantum that underflows to zero.
    for modes, weights in (([100.0, 100.0], [1e308, 1e308]), ([5e-324], None)):
        with pytest.raises(ValueError, match="range of float64"):
            compute_harmonic_thermal(modes, 298.15, weights=weights)
