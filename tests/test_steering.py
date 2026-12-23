from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.md import LangevinThermostat, SimulationConfig
from mlx_atomistic.steering import SteeredCOMBiasPotential, simulate_steered_nvt
from mlx_atomistic.virtual_sites import VirtualSiteManager, tip4p_ew_virtual_site


class _ZeroForce:
    name = "zero"

    def energy_forces(self, positions, cell=None, pairs=None):
        del cell, pairs
        positions = mx.array(positions)
        return mx.sum(positions[:, 0] * 0.0), mx.zeros_like(positions)


def test_steered_com_bias_matches_finite_difference_force():
    positions = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
        ],
        dtype=np.float32,
    )
    masses = np.asarray([12.0, 1.0, 1.0], dtype=np.float32)
    bias = SteeredCOMBiasPotential(
        ligand_indices=np.asarray([0, 1], dtype=np.int32),
        direction=np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
        target=0.25,
        k=7.0,
        masses=masses,
    )

    energy, forces = bias.energy_forces(mx.array(positions))
    epsilon = 1e-3
    shifted_plus = positions.copy()
    shifted_minus = positions.copy()
    shifted_plus[0, 0] += epsilon
    shifted_minus[0, 0] -= epsilon
    energy_plus = float(np.asarray(bias.potential_energy(mx.array(shifted_plus))))
    energy_minus = float(np.asarray(bias.potential_energy(mx.array(shifted_minus))))
    finite_difference_force = -(energy_plus - energy_minus) / (2.0 * epsilon)

    assert float(np.asarray(energy)) > 0.0
    np.testing.assert_allclose(
        float(np.asarray(forces)[0, 0]),
        finite_difference_force,
        rtol=2e-3,
        atol=2e-3,
    )


def test_tiny_steered_nvt_moves_ligand_com_along_target():
    positions = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    velocities = np.zeros_like(positions)
    masses = np.asarray([12.0, 12.0, 12.0], dtype=np.float32)

    result = simulate_steered_nvt(
        positions,
        velocities,
        masses=masses,
        ligand_indices=np.asarray([0, 1], dtype=np.int32),
        direction=np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
        target_start=0.5,
        target_velocity=2.0,
        k=50.0,
        force_terms=[_ZeroForce()],
        config=SimulationConfig(
            dt=0.001,
            steps=20,
            sample_interval=5,
            diagnostic_interval=5,
        ),
        thermostat=LangevinThermostat(
            temperature=0.0,
            friction=1.0,
            seed=3,
        ),
    )

    sampled_cv = np.asarray(result.sampled_cv)
    sampled_target = np.asarray(result.sampled_target)

    assert np.all(np.diff(sampled_target) > 0.0)
    assert sampled_cv[-1] > sampled_cv[0]
    assert "steered_com_bias" in result.potential_energy_by_term


def test_steered_com_bias_unwraps_periodic_boundary_crossing_ligand():
    from mlx_atomistic.core import Cell

    cell = Cell.cubic(10.0)
    positions = np.asarray(
        [
            [9.9, 5.0, 5.0],
            [0.1, 5.0, 5.0],
            [5.0, 5.0, 5.0],
        ],
        dtype=np.float32,
    )
    masses = np.asarray([12.0, 12.0, 12.0], dtype=np.float32)
    bias = SteeredCOMBiasPotential(
        ligand_indices=np.asarray([0, 1], dtype=np.int32),
        direction=np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
        target=10.2,
        k=8.0,
        masses=masses,
    )

    cv = float(np.asarray(bias.collective_variable(mx.array(positions), cell=cell)))
    np.testing.assert_allclose(cv, 10.0, atol=1e-5)

    energy, forces = bias.energy_forces(mx.array(positions), cell=cell)
    np.testing.assert_allclose(float(np.asarray(energy)), 0.5 * 8.0 * (-0.2) ** 2, atol=1e-5)

    epsilon = 1e-3
    for atom_idx in (0, 1):
        plus = positions.copy()
        minus = positions.copy()
        plus[atom_idx, 0] += epsilon
        minus[atom_idx, 0] -= epsilon
        e_plus = float(np.asarray(bias.potential_energy(mx.array(plus), cell=cell)))
        e_minus = float(np.asarray(bias.potential_energy(mx.array(minus), cell=cell)))
        fd_force = -(e_plus - e_minus) / (2.0 * epsilon)
        np.testing.assert_allclose(
            float(np.asarray(forces)[atom_idx, 0]),
            fd_force,
            rtol=2e-3,
            atol=2e-3,
        )


def test_simulate_steered_nvt_honors_initial_step_time_and_reuses_weights():
    positions = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    velocities = np.zeros_like(positions)
    masses = np.asarray([12.0, 12.0, 12.0], dtype=np.float32)

    result = simulate_steered_nvt(
        positions,
        velocities,
        masses=masses,
        ligand_indices=np.asarray([0, 1], dtype=np.int32),
        direction=np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
        target_start=0.5,
        target_velocity=2.0,
        k=50.0,
        force_terms=[_ZeroForce()],
        config=SimulationConfig(
            dt=0.002,
            steps=4,
            sample_interval=2,
            diagnostic_interval=2,
            initial_step=10,
            initial_time=0.02,
        ),
        thermostat=LangevinThermostat(temperature=1.0, friction=1.0, seed=5),
    )

    np.testing.assert_array_equal(np.asarray(result.sampled_steps), [10, 12, 14])
    np.testing.assert_allclose(np.asarray(result.sampled_time), [0.02, 0.024, 0.028], atol=1e-6)
    np.testing.assert_array_equal(np.asarray(result.diagnostic_steps), [10, 12, 14])
    assert result.final_state.step == 14
    np.testing.assert_allclose(result.final_state.time, 0.028, atol=1e-6)

    # Different rng_step_offset produces a different thermal trajectory.
    shifted = simulate_steered_nvt(
        positions,
        velocities,
        masses=masses,
        ligand_indices=np.asarray([0, 1], dtype=np.int32),
        direction=np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
        target_start=0.5,
        target_velocity=2.0,
        k=50.0,
        force_terms=[_ZeroForce()],
        config=SimulationConfig(
            dt=0.002,
            steps=4,
            sample_interval=2,
            diagnostic_interval=2,
            initial_step=10,
            initial_time=0.02,
        ),
        thermostat=LangevinThermostat(
            temperature=1.0,
            friction=1.0,
            seed=5,
            rng_step_offset=0,
        ),
    )
    assert not np.allclose(
        np.asarray(result.final_state.velocities),
        np.asarray(shifted.final_state.velocities),
        atol=1e-5,
    )


def test_steered_work_matches_the_dragged_oscillator():
    """Without friction the spring does the work m v^2 (1 - cos wt) on a free particle."""

    mass, k, speed, dt, steps = 4.0, 25.0, 1.5, 1.0e-3, 800
    frequency = np.sqrt(k / mass)
    result = simulate_steered_nvt(
        np.zeros((1, 3), dtype=np.float32),
        np.zeros((1, 3), dtype=np.float32),
        masses=np.array([mass], dtype=np.float32),
        ligand_indices=[0],
        direction=[1.0, 0.0, 0.0],
        target_start=0.0,
        target_velocity=speed,
        k=k,
        force_terms=_ZeroForce(),
        config=SimulationConfig(dt=dt, steps=steps, sample_interval=100, diagnostic_interval=100),
        thermostat=LangevinThermostat(temperature=1.0, friction=0.0, seed=1),
    )
    time = np.arange(0, steps + 1, 100) * dt
    exact = mass * speed**2 * (1.0 - np.cos(frequency * time))
    # The work sum evaluates the spring force at the end of each step, which leaves an
    # error of k v^2 t dt / 2. That is at most 0.023 here, and the final work is 12.8.
    np.testing.assert_allclose(result.sampled_work, exact, atol=0.03)
    # All of the work becomes kinetic and spring energy.
    np.testing.assert_allclose(result.total_energy, exact, atol=0.03)


def test_steered_langevin_variance_is_kt_over_m_for_mixed_masses():
    count, temperature = 4000, 1.7
    masses = np.resize([1.0, 4.0, 16.0], count).astype(np.float32)
    steps, friction, dt = 4, 1.0e5, 1.0e-5
    result = simulate_steered_nvt(
        np.zeros((count, 3), dtype=np.float32),
        np.zeros((count, 3), dtype=np.float32),
        masses=masses,
        ligand_indices=[0],
        direction=[1.0, 0.0, 0.0],
        target_start=0.0,
        target_velocity=0.0,
        k=1.0e-6,
        force_terms=_ZeroForce(),
        config=SimulationConfig(
            dt=dt, steps=steps, sample_interval=steps, diagnostic_interval=steps
        ),
        thermostat=LangevinThermostat(temperature=temperature, friction=friction, seed=2027),
    )
    velocities = np.asarray(result.final_state.velocities, dtype=np.float64)
    reached = 1.0 - np.exp(-2.0 * friction * dt * steps)
    for mass in (1.0, 4.0, 16.0):
        # 4,000 components give a standard error of 2.2 percent.
        variance = np.mean(velocities[masses == mass] ** 2)
        assert variance == pytest.approx(reached * temperature / mass, rel=0.12)


def test_steered_nvt_rejects_virtual_sites():
    sites = VirtualSiteManager((tip4p_ew_virtual_site(0, 1, 2),), n_real_atoms=3)
    with pytest.raises(ValueError, match="virtual sites"):
        simulate_steered_nvt(
            np.eye(3, dtype=np.float32),
            np.zeros((3, 3), dtype=np.float32),
            ligand_indices=[0],
            direction=[1.0, 0.0, 0.0],
            target_start=0.0,
            target_velocity=0.0,
            k=1.0,
            force_terms=_ZeroForce(),
            config=SimulationConfig(steps=1, virtual_sites=sites),
        )
