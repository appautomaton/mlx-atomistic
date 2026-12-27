"""Translation of an ideal gas against measured entropies and exact pressure changes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mlx_atomistic.ideal_gas import compute_ideal_gas_translation

_GAS = 0.00831446261815324
_BAR, _ATM = 1.0e5, 101325.0


def _translation(mass=18.015, temperature=300.0, pressure=_BAR):
    return compute_ideal_gas_translation(
        mass_da=mass, temperature_k=temperature, pressure_pa=pressure
    )


@pytest.mark.parametrize(
    ("mass", "measured", "uncertainty", "exact"),
    [(4.002602, 126.153, 0.002, 126.152857167), (39.948, 154.846, 0.003, 154.845659739)],
)
def test_entropy_of_noble_gases(mass, measured, uncertainty, exact):
    # NIST WebBook, gas at 298.15 K and 1 bar. The last column is a 47-digit evaluation.
    entropy = 1000.0 * _translation(mass, 298.15).entropy_kj_mol_k
    assert abs(entropy - measured) < uncertainty
    assert entropy == pytest.approx(exact, abs=1e-9)
    # The older standard of 1 atm does not match these values.
    at_one_atm = 1000.0 * _translation(mass, 298.15, _ATM).entropy_kj_mol_k
    assert at_one_atm == pytest.approx(exact - 0.1094, abs=1e-4)
    assert abs(at_one_atm - measured) > uncertainty


@pytest.mark.parametrize(("temperature", "shift"), [(298.15, 7.925870216), (300.0, 7.990479068)])
def test_one_molar_gas_has_a_higher_gibbs_energy(temperature, shift):
    one_molar = 1000.0 * (1000.0 * _GAS) * temperature
    changes = [
        _translation(mass, temperature, one_molar).gibbs_energy_kj_mol
        - _translation(mass, temperature, _ATM).gibbs_energy_kj_mol
        for mass in (30.0, 12.0, 42.0)
    ]
    # The change is the same for every mass and has a sign.
    assert changes == pytest.approx([shift] * 3, abs=1e-8)
    # A + B -> AB has one gas less, so the reaction changes by the opposite amount.
    assert changes[2] - changes[0] - changes[1] == pytest.approx(-shift, abs=1e-8)


def test_quantities_belong_together():
    result = _translation()
    thermal = _GAS * 300.0
    assert (result.mass_da, result.temperature_k, result.pressure_pa) == (18.015, 300.0, _BAR)
    assert result.internal_energy_kj_mol == pytest.approx(1.5 * thermal, rel=1e-15)
    assert result.enthalpy_kj_mol == pytest.approx(2.5 * thermal, rel=1e-15)
    product = 300.0 * result.entropy_kj_mol_k
    assert result.gibbs_energy_kj_mol == pytest.approx(result.enthalpy_kj_mol - product, rel=1e-14)

    # G at constant pressure has the slopes -S and, with ln p, R T. The Helmholtz energy, which
    # is lower by R T, has another slope with the temperature.
    slope = (
        _translation(temperature=300.01).gibbs_energy_kj_mol
        - _translation(temperature=299.99).gibbs_energy_kj_mol
    ) / 0.02
    assert slope == pytest.approx(-result.entropy_kj_mol_k, abs=1e-9)

    heavier = _translation(mass=36.03)
    gain = heavier.log_partition_function - result.log_partition_function
    assert gain == pytest.approx(1.5 * math.log(2.0), abs=1e-13)
    denser = _translation(pressure=3.0 * _BAR)
    loss = denser.entropy_kj_mol_k - result.entropy_kj_mol_k
    assert loss == pytest.approx(-_GAS * math.log(3.0), abs=1e-15)


def test_extreme_inputs_keep_a_finite_logarithm():
    # The partition function itself is far outside the range of float64.
    large = _translation(1e300, 1e5, 1e-300)
    assert large.log_partition_function == pytest.approx(
        _translation(1.0, 1e5, 1.0).log_partition_function + 750.0 * math.log(10.0), rel=1e-15
    )
    assert _translation(1e-300, 1e-5, 1e300).entropy_kj_mol_k < 0.0
    assert _translation(np.float32(18.0), np.int64(300), 100_000) == _translation(18.0, 300.0)
    for temperature in (1e308, 1e-307):
        with pytest.raises(ValueError, match="exceed the range"):
            _translation(temperature=temperature)


@pytest.mark.parametrize("name", ["mass", "temperature", "pressure"])
def test_unusable_inputs_are_refused(name):
    for value in (True, np.True_, "300", 300.0 + 0.0j, None, np.array(300.0), np.ones(2)):
        with pytest.raises(TypeError, match=f"{name}_.* must be a real number"):
            _translation(**{name: value})
    for value in (0.0, -1.0, math.nan, math.inf, -math.inf, 10**400):
        with pytest.raises(ValueError, match=f"{name}_.* must be finite and positive"):
            _translation(**{name: value})
