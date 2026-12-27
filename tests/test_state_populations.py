"""Populations of discrete states against exact weights and published butane energies."""

from __future__ import annotations

import math
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest

from mlx_atomistic import _admission, state_populations
from mlx_atomistic.dihedral_observables import KarplusParameters, average_karplus_coupling
from mlx_atomistic.state_populations import compute_state_populations

_GAS = 0.00831446261815324
# Gauche minus trans n-butane from the ACONF benchmark, electronic energy only.
_GAUCHE = 0.598 * 4.184


def test_butane_needs_both_gauche_wells():
    pair = compute_state_populations([0.0, _GAUCHE], 298.15, multiplicities=[1, 2])
    assert pair.probabilities[0] == pytest.approx(0.578388413, abs=1e-9)
    lost = compute_state_populations([0.0, _GAUCHE], 298.15, multiplicities=[1, 1])
    assert lost.probabilities[0] == pytest.approx(0.732884768, abs=1e-9)

    rows = compute_state_populations([_GAUCHE, 0.0, _GAUCHE], 298.15, multiplicities=[1, 1, 1])
    half = 0.5 * pair.probabilities[1]
    np.testing.assert_allclose(rows.probabilities, [half, pair.probabilities[0], half], rtol=1e-15)
    assert rows.ensemble_free_energy_kj_mol == pytest.approx(
        pair.ensemble_free_energy_kj_mol, rel=1e-15
    )


def test_populations_follow_from_the_weights_in_the_order_of_the_input():
    energies, counts = np.array([-3.0, 1.5, -4.0, 0.0]), np.array([2, 5, 1, 3])
    before = energies.copy(), counts.copy()
    result = compute_state_populations(energies, 320.0, multiplicities=counts)
    weights = counts * np.exp(-(energies + 4.0) / (_GAS * 320.0))
    np.testing.assert_allclose(result.probabilities, weights / np.sum(weights), rtol=1e-14)
    np.testing.assert_allclose(np.exp(result.log_probabilities), result.probabilities, rtol=1e-14)
    assert math.fsum(result.probabilities) == pytest.approx(1.0, abs=1e-15)
    assert (result.temperature_k, result.reference_free_energy_kj_mol) == (320.0, -4.0)
    assert result.ensemble_free_energy_kj_mol == pytest.approx(
        -_GAS * 320.0 * math.log(np.sum(weights)), rel=1e-14
    )
    for array in (result.log_probabilities, result.probabilities):
        assert array.dtype == np.float64 and not array.flags.writeable
    np.testing.assert_array_equal(energies, before[0])
    np.testing.assert_array_equal(counts, before[1])
    assert energies.flags.writeable and counts.flags.writeable

    # A common shift moves only the reference. These values stay exact in float64.
    shifted = compute_state_populations(energies + 2.0**40, 320.0, multiplicities=counts)
    np.testing.assert_array_equal(shifted.log_probabilities, result.log_probabilities)
    assert shifted.ensemble_free_energy_kj_mol == result.ensemble_free_energy_kj_mol
    assert shifted.reference_free_energy_kj_mol == 2.0**40 - 4.0

    order = [2, 0, 3, 1]
    turned = compute_state_populations(
        energies[order].tolist(), 320, multiplicities=counts[order].tolist()
    )
    np.testing.assert_allclose(turned.probabilities, result.probabilities[order], rtol=1e-15)


def test_equal_wells_share_the_population():
    result = compute_state_populations([7.0] * 3, 250.0, multiplicities=[4, 4, 4])
    np.testing.assert_allclose(result.probabilities, [1.0 / 3.0] * 3, rtol=1e-15)
    # Twelve equal wells lower the free energy by R T ln 12.
    assert result.ensemble_free_energy_kj_mol == pytest.approx(
        -_GAS * 250.0 * math.log(12.0), rel=1e-15
    )
    single = compute_state_populations([7.0], 250.0, multiplicities=[1])
    assert (single.probabilities[0], single.log_probabilities[0]) == (1.0, 0.0)
    assert single.ensemble_free_energy_kj_mol == 0.0


def test_rare_states_keep_their_logarithm():
    result = compute_state_populations([0.0, 100.0, 1.0e5], 300.0, multiplicities=[1, 1, 3])
    exponents = np.array([100.0, 1.0e5]) / (_GAS * 300.0)
    assert result.probabilities[2] == 0.0
    np.testing.assert_allclose(
        result.log_probabilities[1:], [-exponents[0], math.log(3.0) - exponents[1]], rtol=1e-14
    )
    # The population of the common state rounds to one, but its logarithm shows the rest.
    assert result.probabilities[0] == 1.0
    assert result.log_probabilities[0] == pytest.approx(-math.exp(-exponents[0]), rel=1e-12)


def test_log_populations_weight_an_existing_observable():
    # The two gauche wells have torsions of opposite sign, so each one needs its own row.
    angles = np.radians([180.0, 63.694, -63.694])
    parameters = KarplusParameters(a_hz=7.0, b_hz=-1.0, c_hz=1.5, phase_rad=0.4)
    states = compute_state_populations([0.0, _GAUCHE, _GAUCHE], 298.15, multiplicities=[1, 1, 1])
    average = average_karplus_coupling(angles, parameters, log_weights=states.log_probabilities)
    cosines = np.cos(angles + 0.4)
    couplings = 7.0 * cosines**2 - cosines + 1.5
    assert average.mean_hz[0] == pytest.approx(states.probabilities @ couplings, rel=1e-14)

    # One row for both wells gives the same average if its value is their mean.
    pair = compute_state_populations([0.0, _GAUCHE], 298.15, multiplicities=[1, 2])
    grouped = [couplings[0], 0.5 * (couplings[1] + couplings[2])]
    assert pair.probabilities @ grouped == pytest.approx(average.mean_hz[0], rel=1e-14)
    assert abs(couplings[1] - couplings[2]) > 1.0


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"energies": []}, ValueError, "one-dimensional"),
        ({"energies": 1.0}, ValueError, "one-dimensional"),
        ({"energies": None}, ValueError, "one-dimensional"),
        ({"energies": "12"}, ValueError, "one-dimensional"),
        ({"energies": np.zeros((2, 1))}, ValueError, "one-dimensional"),
        ({"energies": [np.zeros(2)] * 2}, ValueError, "one-dimensional"),
        ({"energies": [0.0, 1.0, 2.0]}, ValueError, "one value for each"),
        ({"energies": [0.0, True]}, TypeError, "truth values"),
        ({"energies": [0.0, 1.0j]}, TypeError, "real numbers"),
        ({"energies": np.array([False, True])}, TypeError, "real numbers"),
        ({"energies": [0.0, math.nan]}, ValueError, "finite"),
        ({"energies": [0.0, math.inf]}, ValueError, "finite"),
        ({"energies": [-1.0e308, 1.0e308]}, ValueError, "exceed"),
        ({"multiplicities": [1]}, ValueError, "one value for each"),
        ({"multiplicities": [1, 1.5]}, TypeError, "integers"),
        ({"multiplicities": [1.0, 2.0]}, TypeError, "integers"),
        ({"multiplicities": [1, True]}, TypeError, "truth values"),
        ({"multiplicities": [1, 0]}, ValueError, "at least 1"),
        ({"multiplicities": np.array([1, -2])}, ValueError, "at least 1"),
        ({"temperature_k": 0.0}, ValueError, "positive"),
        ({"temperature_k": math.nan}, ValueError, "finite"),
        ({"temperature_k": True}, TypeError, "real number"),
        ({"temperature_k": [300.0]}, TypeError, "real number"),
        ({"temperature_k": 5e-324}, ValueError, "exceed"),
    ],
)
def test_unsuitable_input_is_refused(changes, error, message):
    inputs = {"energies": [0.0, 1.0], "temperature_k": 300.0, "multiplicities": [1, 2]} | changes
    with pytest.raises(error, match=message):
        compute_state_populations(
            inputs["energies"], inputs["temperature_k"], multiplicities=inputs["multiplicities"]
        )


def test_one_memory_request_comes_first_and_covers_the_work(monkeypatch):
    requests = []
    monkeypatch.setattr(
        _admission, "admit", lambda *, additional_bytes: requests.append(additional_bytes)
    )
    energies = np.random.default_rng(8).normal(size=4000).tolist()
    counts = [1] * len(energies)
    compute_state_populations(energies, 300.0, multiplicities=counts)
    requests.clear()
    tracemalloc.start()
    compute_state_populations(energies, 300.0, multiplicities=counts)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(requests) == 1
    assert peak < requests[0] < 3 * peak

    def refuse(*, additional_bytes: int) -> None:
        raise MemoryError("refused")

    # Only the scalar types are left, so any conversion before the request would fail.
    types = SimpleNamespace(bool_=np.bool_, integer=np.integer, floating=np.floating)
    monkeypatch.setattr(state_populations, "np", types)
    monkeypatch.setattr(_admission, "admit", refuse)
    with pytest.raises(MemoryError, match="refused"):
        compute_state_populations(energies, 300.0, multiplicities=counts)
