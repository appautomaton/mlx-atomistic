"""Checks that drift, kinetic energy and thermal modes stay distinct."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.core import Cell
from mlx_atomistic.md import (
    LangevinThermostat,
    MonteCarloBarostat,
    NoseHooverThermostat,
    SimulationConfig,
    instantaneous_temperature,
    simulate_npt,
    simulate_nve,
    simulate_nvt,
)
from mlx_atomistic.prep.runner import _project_and_rescale_velocities


class _Free:
    def energy_forces(self, positions, cell=None, pairs=None):
        return mx.sum(positions[:, 0] * 0.0), mx.zeros_like(positions)


@pytest.mark.parametrize("interval", [None, 1, 2])
@pytest.mark.parametrize("ensemble", ["nve", "nvt", "npt"])
def test_uniform_translation_has_no_internal_temperature(interval, ensemble):
    positions = np.array([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]], np.float32)
    velocities = np.array([[1.0, 0.0, 0.0]] * 2, np.float32)
    extra = {}
    if ensemble != "nve":
        extra["thermostat"] = LangevinThermostat(temperature=1.0, friction=0.0, seed=5)
    if ensemble == "npt":
        extra.update(
            barostat=MonteCarloBarostat(pressure=0.0, temperature=1.0, interval=1, seed=5),
            cell=Cell.cubic(8.0),
        )
    result = {"nve": simulate_nve, "nvt": simulate_nvt, "npt": simulate_npt}[ensemble](
        positions,
        velocities,
        masses=[1.0, 1.0],
        force_terms=_Free(),
        config=SimulationConfig(dt=0.001, steps=2, center_of_mass_motion_interval=interval),
        **extra,
    )
    expected_ke = [1.0, 1.0, 1.0] if interval is None else [1.0, float(interval == 2), 0.0]
    np.testing.assert_allclose(result.kinetic_energy, expected_ke, atol=1e-6)
    np.testing.assert_allclose(result.temperature, 1 / 3 if interval is None else 0.0, atol=1e-6)


def test_scheduled_nose_hoover_ignores_drift_between_removals():
    masses = np.array([1.0, 2.0], np.float32)
    velocities = np.array([[2.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], np.float32)
    boost = np.array([2.0, 1.0, -1.0], np.float32)

    def run(v):
        return simulate_nvt(
            np.zeros_like(v),
            v,
            masses=masses,
            force_terms=_Free(),
            config=SimulationConfig(dt=0.01, steps=3, center_of_mass_motion_interval=4),
            thermostat=NoseHooverThermostat(temperature=1.5, relaxation_time=0.2),
        )

    normal, moving = run(velocities), run(velocities + boost)
    assert moving.thermostat_metadata["thermal_mass"] == pytest.approx(3 * 1.5 * 0.2**2)
    np.testing.assert_allclose(normal.temperature, moving.temperature, atol=2e-6)
    np.testing.assert_allclose(
        moving.final_state.velocities, np.asarray(normal.final_state.velocities) + boost, atol=1e-6
    )
    assert moving.thermostat_metadata["chain_velocity"] == pytest.approx(
        normal.thermostat_metadata["chain_velocity"], abs=2e-6
    )


def test_singleton_and_mass_weighted_rescale():
    assert float(instantaneous_temperature(mx.ones((1, 3)), mx.ones(1), remove_com=True)) == 1.0
    masses = np.array([1.0, 2.0], np.float32)
    v = np.array([[3.0, 1.0, 0.0], [0.0, 1.0, 0.0]], np.float32)
    scaled = _project_and_rescale_velocities(
        v,
        positions=np.zeros_like(v),
        masses=masses,
        constraints=None,
        cell=None,
        temperature=5.0,
        kinetic_energy_scale=1.0,
        boltzmann_constant=1.0,
        remove_com=True,
    )
    np.testing.assert_allclose(
        np.average(scaled, axis=0, weights=masses), [1.0, 1.0, 0.0], atol=2e-7
    )
    assert float(instantaneous_temperature(scaled, masses, remove_com=True)) == pytest.approx(5.0)


@pytest.mark.parametrize("interval", [None, 2])
def test_thermostat_modes_survive_an_off_cycle_checkpoint(interval):
    from mlx_atomistic.lj import LennardJonesPotential
    from mlx_atomistic.simulation import Simulation

    x = np.array([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]], dtype=np.float32)
    v = np.array([[1.0, 1.0, 0.0], [1.0, -1.0, 0.0]], dtype=np.float32)
    term = LennardJonesPotential(epsilon=0.0, cutoff=None)

    def start():
        return Simulation(
            x,
            v,
            force_terms=term,
            dt=0.001,
            center_of_mass_motion_interval=interval,
            thermostat=NoseHooverThermostat(temperature=2.0, relaxation_time=0.2),
        )

    direct, partial = start(), start()
    direct.run(4)
    partial.run(1)
    continued = Simulation.from_checkpoint(partial.checkpoint(), force_terms=term)
    continued.run(3)
    np.testing.assert_allclose(continued.state.velocities, direct.state.velocities, atol=2e-7)
    np.testing.assert_allclose(continued.state.positions, direct.state.positions, atol=2e-7)
    mean_v = np.mean(np.array(continued.state.velocities), axis=0)
    assert abs(mean_v[0]) < 1e-6 if interval else mean_v[0] > 0.99
