"""Check the batched replica integrator against exact statistics."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.prep.replicas import _batched_over_replicas, _simulate_batched_nvt
from mlx_atomistic.units import MDUnitSystem


class ZeroForce:
    """Leave every atom free."""

    def energy_forces(self, positions, cell=None, pairs=None):
        del cell, pairs
        return mx.sum(positions[:, 0] * 0.0), mx.zeros_like(positions)


def test_replica_langevin_variance_is_kt_over_m_for_mixed_masses():
    """Free atoms reach the Maxwell-Boltzmann variance and replicas use separate noise."""

    replicas, count, temperature = 2, 2000, 300.0
    masses = np.resize([1.0, 4.0, 16.0], count).astype(np.float32)
    steps, friction, dt = 4, 1.0e5, 1.0e-5
    units = MDUnitSystem()
    rest = np.zeros((replicas, count, 3), dtype=np.float32)
    result = _simulate_batched_nvt(
        rest,
        rest,
        masses=masses,
        cell=None,
        force_terms=(ZeroForce(),),
        constraints=None,
        steps=steps,
        dt=dt,
        sample_interval=steps,
        diagnostic_interval=steps,
        temperature=temperature,
        friction=friction,
        seed=2027,
        unit_system=units,
        selected_replica=0,
    )
    velocities = np.asarray(result.final_state.velocities, dtype=np.float64)
    reached = 1.0 - np.exp(-2.0 * friction * dt * steps)
    thermal = units.boltzmann_constant * temperature / units.kinetic_energy_scale
    for mass in (1.0, 4.0, 16.0):
        # 4,000 components give a standard error of 2.2 percent.
        variance = np.mean(velocities[:, masses == mass] ** 2)
        assert variance == pytest.approx(reached * thermal / mass, rel=0.12)
    correlation = np.corrcoef(velocities[0].ravel(), velocities[1].ravel())[0, 1]
    # 6,000 independent components have a standard error of 0.013.
    assert abs(correlation) < 0.08


def test_replica_functions_that_cannot_be_vectorized_run_one_by_one():
    def through_numpy(left, right):
        total = np.asarray(left) + 2.0 * np.asarray(right)
        return mx.array(total), mx.array(total.sum())

    left = mx.arange(12, dtype=mx.float32).reshape(2, 2, 3)
    right = mx.ones((2, 2, 3))
    values, sums = _batched_over_replicas(through_numpy, left, right)(left, right)
    np.testing.assert_array_equal(values, np.arange(12).reshape(2, 2, 3) + 2.0)
    np.testing.assert_array_equal(sums, [27.0, 63.0])
