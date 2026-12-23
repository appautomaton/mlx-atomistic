"""Tests for the ForwardEuler diagnostic integrator."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.md import ForwardEuler, VelocityVerlet


class _HarmonicOscillator1D:
    """1D harmonic potential U(x) = 0.5 * k * x^2 along the x axis."""

    def __init__(self, k: float) -> None:
        self.k = float(k)
        self.eval_count = 0

    def energy_forces(self, positions: mx.array, cell: Cell | None = None, pairs=None):
        del cell, pairs
        self.eval_count += 1
        x = positions[:, 0]
        energy = 0.5 * self.k * mx.sum(x * x)
        fx = -self.k * x
        zeros = mx.zeros_like(fx)
        forces = mx.stack([fx, zeros, zeros], axis=-1)
        return energy, forces


def test_forward_euler_exact_harmonic_energy_growth_reduced_units():
    k = 4.0
    mass = 1.6
    dt = 0.1
    omega = np.sqrt(k / mass)
    expected_ratio = 1.0 + (omega * dt) ** 2

    potential = _HarmonicOscillator1D(k)
    integrator = ForwardEuler(dt=dt)
    positions = as_mx_array([[1.25, 0.0, 0.0]])
    velocities = as_mx_array([[0.35, 0.0, 0.0]])
    masses = as_mx_array([mass])

    e0, f0 = potential.energy_forces(positions)
    total_energy_prev = float(e0) + 0.5 * mass * float(np.sum(np.asarray(velocities) ** 2))
    initial_energy = total_energy_prev

    forces = f0
    for step in range(1, 21):
        state = integrator.step(
            positions,
            velocities,
            masses,
            potential,
            forces=forces,
        )
        total_energy = float(state.total_energy)
        np.testing.assert_allclose(total_energy / total_energy_prev, expected_ratio, rtol=1e-5)
        np.testing.assert_allclose(
            total_energy / initial_energy,
            expected_ratio**step,
            rtol=1e-4,
        )
        positions = state.positions
        velocities = state.velocities
        forces = state.forces
        total_energy_prev = total_energy


def test_forward_euler_exact_harmonic_energy_growth_physical_units():
    k = 120.0
    mass = 12.0
    force_scale = 100.0
    dt = 0.005
    omega = np.sqrt(force_scale * k / mass)
    expected_ratio = 1.0 + (omega * dt) ** 2

    potential = _HarmonicOscillator1D(k)
    integrator = ForwardEuler(dt=dt)
    positions = as_mx_array([[0.2, 0.0, 0.0]])
    velocities = as_mx_array([[1.5, 0.0, 0.0]])
    masses = as_mx_array([mass])

    e0, f0 = potential.energy_forces(positions)
    total_energy_prev = float(e0) + (0.5 / force_scale) * mass * float(
        np.sum(np.asarray(velocities) ** 2)
    )
    forces = f0
    for _ in range(15):
        state = integrator.step(
            positions,
            velocities,
            masses,
            potential,
            forces=forces,
            force_to_acceleration_scale=force_scale,
        )
        total_energy = float(state.total_energy)
        np.testing.assert_allclose(total_energy / total_energy_prev, expected_ratio, rtol=1e-5)
        positions = state.positions
        velocities = state.velocities
        forces = state.forces
        total_energy_prev = total_energy


def test_forward_euler_diverges_while_velocity_verlet_stays_bounded():
    k = 4.0
    mass = 1.0
    omega = np.sqrt(k / mass)
    dt = 0.1
    assert omega * dt < 2.0

    euler_potential = _HarmonicOscillator1D(k)
    verlet_potential = _HarmonicOscillator1D(k)
    euler = ForwardEuler(dt=dt)
    verlet = VelocityVerlet(dt=dt)

    pos_e = as_mx_array([[1.0, 0.0, 0.0]])
    vel_e = as_mx_array([[0.0, 0.0, 0.0]])
    pos_v = as_mx_array([[1.0, 0.0, 0.0]])
    vel_v = as_mx_array([[0.0, 0.0, 0.0]])
    masses = as_mx_array([mass])

    e0_val, f_e = euler_potential.energy_forces(pos_e)
    _, f_v = verlet_potential.energy_forces(pos_v)
    e0 = float(e0_val)

    verlet_energies = [e0]
    euler_energies = [e0]
    for _ in range(200):
        state_e = euler.step(pos_e, vel_e, masses, euler_potential, forces=f_e)
        state_v = verlet.step(pos_v, vel_v, masses, verlet_potential, forces=f_v)
        pos_e, vel_e, f_e = state_e.positions, state_e.velocities, state_e.forces
        pos_v, vel_v, f_v = state_v.positions, state_v.velocities, state_v.forces
        euler_energies.append(float(state_e.total_energy))
        verlet_energies.append(float(state_v.total_energy))

    verlet_arr = np.asarray(verlet_energies, dtype=np.float64)
    assert float(np.max(np.abs(verlet_arr - e0)) / e0) < 0.02

    expected_final_euler = e0 * (1.0 + (omega * dt) ** 2) ** 200
    np.testing.assert_allclose(euler_energies[-1], expected_final_euler, rtol=1e-3)
    assert euler_energies[-1] > 1000.0 * e0


def test_forward_euler_wraps_cell_reuses_forces_and_validates_inputs():
    potential = _HarmonicOscillator1D(0.0)
    integrator = ForwardEuler(dt=0.5)
    cell = Cell.cubic(10.0)
    positions = as_mx_array([[9.8, 0.1, 5.0]])
    velocities = as_mx_array([[1.0, -0.5, 0.0]])
    masses = as_mx_array([2.0])
    forces = as_mx_array([[0.0, 0.0, 0.0]])

    state = integrator.step(
        positions,
        velocities,
        masses,
        potential,
        cell=cell,
        forces=forces,
    )
    assert potential.eval_count == 1
    np.testing.assert_allclose(np.asarray(state.positions), [[0.3, 9.85, 5.0]], atol=1e-5)

    with pytest.raises(ValueError, match="dt"):
        ForwardEuler(dt=0.0)
    with pytest.raises(ValueError, match="dt"):
        ForwardEuler(dt=-0.01)
    with pytest.raises(ValueError, match="dt"):
        ForwardEuler(dt=float("nan"))
    with pytest.raises(ValueError, match="dt"):
        ForwardEuler(dt=True)
    with pytest.raises(ValueError, match="dt"):
        ForwardEuler(dt=np.array([0.1]))
    with pytest.raises(ValueError, match="force_to_acceleration_scale"):
        integrator.step(
            positions,
            velocities,
            masses,
            potential,
            force_to_acceleration_scale=0.0,
        )
    with pytest.raises(ValueError, match="force_to_acceleration_scale"):
        integrator.step(
            positions,
            velocities,
            masses,
            potential,
            force_to_acceleration_scale=True,
        )
    with pytest.raises(ValueError, match="force_to_acceleration_scale"):
        integrator.step(
            positions,
            velocities,
            masses,
            potential,
            force_to_acceleration_scale=np.array([1.0]),
        )


def test_forward_euler_rejects_bad_shapes_and_boolean_arrays():
    potential = _HarmonicOscillator1D(1.0)
    integrator = ForwardEuler(dt=0.1)
    pos = as_mx_array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    vel = as_mx_array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    masses = as_mx_array([1.0, 1.0])

    bool_matrix = mx.array([[True, False, True], [False, True, False]])
    for bad_call in (
        lambda: integrator.step(mx.zeros((0, 3)), mx.zeros((0, 3)), mx.zeros((0,)), potential),
        lambda: integrator.step(as_mx_array([[1.0, 0.0]]), vel, masses, potential),
        lambda: integrator.step(pos, as_mx_array([[0.0, 0.0, 0.0]]), masses, potential),
        lambda: integrator.step(pos, vel, as_mx_array([1.0]), potential),
        lambda: integrator.step(pos, vel, masses, potential, forces=as_mx_array([[0.0, 0.0, 0.0]])),
        lambda: integrator.step(bool_matrix, vel, masses, potential),
        lambda: integrator.step(pos, np.ones((2, 3), dtype=bool), masses, potential),
        lambda: integrator.step(pos, vel, np.ones(2, dtype=bool), potential),
        lambda: integrator.step(pos, vel, masses, potential, forces=bool_matrix),
    ):
        with pytest.raises(ValueError):
            bad_call()
