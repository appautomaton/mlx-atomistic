"""Levels and thermal quantities of one torsion against sums, a grid and known limits."""

from __future__ import annotations

import math
import tracemalloc
from collections.abc import Sequence
from dataclasses import astuple

import numpy as np
import pytest

from mlx_atomistic import _admission, hindered_rotor
from mlx_atomistic.harmonic_thermal import compute_harmonic_thermal
from mlx_atomistic.hindered_rotor import compute_hindered_rotor_thermal

_GAS = 0.00831446261815324
_KJ_MOL_PER_CM1 = 0.011962656563869701
# hbar**2 / 2 for a moment of inertia in Da Angstrom**2: 505379.005 MHz over the speed of light.
_ROTATIONAL = 505379.005 / 29979.2458 * _KJ_MOL_PER_CM1
_COSINE, _SINE = [6.0, -4.0, 1.5], [2.0, 0.0, -1.0]


def _direct(levels: np.ndarray, temperature: float) -> tuple[float, ...]:
    """Return the lowest level, the gap, U, F, S and the heat capacity from plain sums."""

    levels = np.sort(levels)
    thermal = _GAS * temperature
    population = np.exp(-(levels - levels[0]) / thermal)
    partition = math.fsum(population)
    population /= partition
    energy = math.fsum(population * levels)
    free = levels[0] - thermal * math.log(partition)
    variance = math.fsum(population * (levels - energy) ** 2)
    return (
        levels[0],
        levels[1] - levels[0],
        energy,
        free,
        (energy - free) / temperature,
        variance / (_GAS * temperature**2),
    )


def _grid_levels(rotational: float, points: int, cosine, sine, offset: float) -> np.ndarray:
    """Return the levels on an odd number of angles, with the potential evaluated at each one."""

    angles = 2.0 * np.pi * np.arange(points) / points
    potential = offset + sum(
        a * np.cos(n * angles) + b * np.sin(n * angles)
        for n, (a, b) in enumerate(zip(cosine, sine, strict=True), start=1)
    )
    momenta = np.fft.fftfreq(points, 1.0 / points)
    kinetic = np.fft.ifft(
        rotational * momenta[:, None] ** 2 * np.fft.fft(np.eye(points), axis=0), axis=0
    )
    return np.linalg.eigvalsh(kinetic.real + np.diag(potential))


def _assert_equal(result, expected, temperature: float) -> None:
    assert result.temperature_k == temperature
    np.testing.assert_allclose(astuple(result)[1:5], expected[:4], rtol=0.0, atol=2e-6)
    np.testing.assert_allclose(astuple(result)[5:], expected[4:], rtol=0.0, atol=1e-8)


def test_free_rotor_is_a_sum_over_both_directions():
    inertia, temperature, offset = 2.5, 250.0, -7.5
    levels = _ROTATIONAL / inertia * np.arange(-150, 151) ** 2.0 + offset
    result = compute_hindered_rotor_thermal(
        inertia, temperature, max_angular_momentum=60, offset_kj_mol=offset
    )
    _assert_equal(result, _direct(levels, temperature), temperature)
    assert result.first_excitation_kj_mol == pytest.approx(_ROTATIONAL / inertia, rel=1e-8)


@pytest.mark.parametrize("temperature", [40.0, 298.15, 600.0])
def test_barriers_agree_with_a_grid_of_angles(temperature):
    inertia, offset = 0.8, 3.0
    levels = _grid_levels(_ROTATIONAL / inertia, 121, _COSINE, _SINE, offset)
    result = compute_hindered_rotor_thermal(
        inertia,
        temperature,
        max_angular_momentum=50,
        cosine_kj_mol=_COSINE,
        sine_kj_mol=np.array(_SINE),
        offset_kj_mol=offset,
    )
    _assert_equal(result, _direct(levels, temperature), temperature)
    assert result.helmholtz_energy_kj_mol == pytest.approx(
        result.internal_energy_kj_mol - temperature * result.entropy_kj_mol_k, abs=1e-11
    )


def test_origin_and_sense_of_the_angle_do_not_matter():
    options = {"max_angular_momentum": 50}
    expected = astuple(
        compute_hindered_rotor_thermal(
            0.8, 300.0, cosine_kj_mol=_COSINE, sine_kj_mol=_SINE, **options
        )
    )
    order = np.arange(1, 4)
    turn = np.exp(1j * order * 0.7) * (np.array(_COSINE) - 1j * np.array(_SINE))
    for cosine, sine in ((turn.real, -turn.imag), (_COSINE, -np.array(_SINE))):
        found = compute_hindered_rotor_thermal(
            0.8, 300.0, cosine_kj_mol=cosine, sine_kj_mol=sine, **options
        )
        np.testing.assert_allclose(astuple(found), expected, rtol=0.0, atol=1e-11)
    # The same barriers from sines alone and from cosines alone.
    sines, cosines = (
        compute_hindered_rotor_thermal(0.8, 300.0, **{name: values}, **options)
        for name, values in (("sine_kj_mol", [5.0]), ("cosine_kj_mol", [-5.0]))
    )
    np.testing.assert_allclose(astuple(sines), astuple(cosines), rtol=0.0, atol=1e-11)


def test_two_deep_wells_are_two_harmonic_ones():
    inertia, barrier, temperature = 100.0, 500.0, 300.0
    result = compute_hindered_rotor_thermal(
        inertia, temperature, max_angular_momentum=300, cosine_kj_mol=[0.0, barrier]
    )
    # The curvature at each minimum is 4 * barrier.
    quantum = math.sqrt(2.0 * _ROTATIONAL / inertia * 4.0 * barrier)
    well = compute_harmonic_thermal([quantum / _KJ_MOL_PER_CM1], temperature)
    # Both wells are in the levels already.
    assert result.entropy_kj_mol_k == pytest.approx(
        well.entropy_kj_mol_k + _GAS * math.log(2.0), abs=2e-5
    )
    assert result.helmholtz_energy_kj_mol + barrier == pytest.approx(
        well.helmholtz_energy_kj_mol - _GAS * temperature * math.log(2.0), abs=5e-3
    )


def test_offset_and_zero_temperature():
    options = {"max_angular_momentum": 50, "cosine_kj_mol": _COSINE, "sine_kj_mol": _SINE}
    warm = compute_hindered_rotor_thermal(0.8, 300.0, **options)
    far = compute_hindered_rotor_thermal(0.8, 300.0, offset_kj_mol=1e14, **options)
    assert far.first_excitation_kj_mol == warm.first_excitation_kj_mol
    assert far.entropy_kj_mol_k == warm.entropy_kj_mol_k
    assert far.heat_capacity_kj_mol_k == warm.heat_capacity_kj_mol_k
    assert far.helmholtz_energy_kj_mol == 1e14 + warm.helmholtz_energy_kj_mol
    for temperature in (0, 5e-324, 1e-300, 1e-3):
        cold = compute_hindered_rotor_thermal(0.8, temperature, **options)
        ground = cold.ground_energy_kj_mol
        assert ground == warm.ground_energy_kj_mol
        assert astuple(cold)[3:] == (ground, ground, 0.0, 0.0)
    # The lowest level lies above the minimum of the potential and below its mean.
    assert -12.0 < ground < 0.0


def test_an_insufficient_cutoff_is_refused():
    def run(temperature, cutoff, inertia=1.0, **potential):
        return compute_hindered_rotor_thermal(
            inertia, temperature, max_angular_momentum=cutoff, **potential
        )

    # The basis cannot follow the narrow wells, even at 0 K.
    with pytest.raises(ValueError, match="ground_energy_kj_mol changes .* Raise max_angular"):
        run(0.0, 60, inertia=100.0, cosine_kj_mol=[0.0, 500.0])
    with pytest.raises(ValueError, match="internal_energy_kj_mol changes .* Raise max_angular"):
        run(3000.0, 40)
    # Both cutoffs agree here, but the levels above them are not excluded strictly enough.
    with pytest.raises(ValueError, match="levels above the cutoff 40 .* Raise max_angular"):
        run(950.0, 40)
    assert run(950.0, 60).entropy_kj_mol_k > 0.0
    # Each harmonic has to fit into the smaller basis.
    assert run(0.0, 40, cosine_kj_mol=[0.0] * 29 + [1e-3]).first_excitation_kj_mol > 0.0
    with pytest.raises(ValueError, match="harmonics up to 31"):
        run(0.0, 40, cosine_kj_mol=[0.0] * 30 + [1e-3])


def test_unresolved_splitting_is_refused_close_to_zero_temperature():
    options = {"max_angular_momentum": 300, "cosine_kj_mol": [0.0, 500.0]}
    cold = compute_hindered_rotor_thermal(100.0, 1e-2, **options)
    # Far above the splitting, two wells are occupied equally.
    assert cold.entropy_kj_mol_k == pytest.approx(_GAS * math.log(2.0), rel=1e-6)
    for temperature in (1e-9, 1e-300):
        with pytest.raises(ValueError, match="float64 does not resolve"):
            compute_hindered_rotor_thermal(100.0, temperature, **options)
    assert compute_hindered_rotor_thermal(100.0, 0.0, **options).entropy_kj_mol_k == 0.0


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"inertia_da_angstrom2": 0.0}, ValueError, "inertia"),
        ({"inertia_da_angstrom2": 1e-320}, ValueError, "range of float64"),
        ({"temperature_k": -1.0}, ValueError, "temperature_k"),
        ({"temperature_k": math.nan}, ValueError, "temperature_k"),
        ({"offset_kj_mol": math.inf}, ValueError, "offset_kj_mol"),
        ({"max_angular_momentum": 1}, ValueError, "at least 2"),
        ({"max_angular_momentum": 20.0}, TypeError, "integer"),
        ({"max_angular_momentum": True}, TypeError, "integer"),
        ({"cosine_kj_mol": [1.0, math.nan]}, ValueError, r"cosine_kj_mol\[1\]"),
        ({"cosine_kj_mol": [1.0, True]}, TypeError, r"cosine_kj_mol\[1\]"),
        ({"cosine_kj_mol": [1.0, 1.0 + 0j]}, TypeError, r"cosine_kj_mol\[1\]"),
        ({"cosine_kj_mol": [1e308, 1e308]}, ValueError, "range of float64"),
        ({"cosine_kj_mol": 1.0}, ValueError, "one-dimensional"),
        ({"sine_kj_mol": np.ones((2, 2))}, ValueError, "one-dimensional"),
        ({"cosine_kj_mol": [1.0], "sine_kj_mol": [1.0, 2.0]}, ValueError, "same length"),
    ],
)
def test_invalid_inputs_are_refused(changes, error, message):
    inputs = {"inertia_da_angstrom2": 1.0, "temperature_k": 300.0, "max_angular_momentum": 40}
    with pytest.raises(error, match=message):
        compute_hindered_rotor_thermal(**(inputs | changes))


def test_one_request_comes_first_and_covers_the_peak(monkeypatch):
    requests = []
    monkeypatch.setattr(
        _admission, "admit", lambda *, additional_bytes: requests.append(additional_bytes)
    )
    options = {
        "max_angular_momentum": 200,
        "cosine_kj_mol": [0.01] * 60,
        "sine_kj_mol": [0.01] * 60,
    }
    tracemalloc.start()
    compute_hindered_rotor_thermal(1.0, 300.0, **options)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(requests) == 1
    assert 61 * 401 * 16 < peak <= requests[0]

    class Unread(Sequence):
        def __len__(self):
            return 3

        def __getitem__(self, index):
            raise AssertionError("the potential was read before the request")

    def refuse(*, additional_bytes):
        raise MemoryError("refused")

    monkeypatch.setattr(_admission, "admit", refuse)
    monkeypatch.setattr(hindered_rotor, "eig_banded", lambda *_, **__: pytest.fail("solved"))
    with pytest.raises(MemoryError, match="refused"):
        compute_hindered_rotor_thermal(1.0, 300.0, max_angular_momentum=40, cosine_kj_mol=Unread())
