"""Check that rigid water keeps its energy, geometry and image during dynamics.

Nothing acts on the waters in these tests, so their kinetic energy is constant and
every change comes from the integrator and the constraints.
"""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.constraints import SettleWaterConstraints, _constraint_step_displacement
from mlx_atomistic.core import Cell
from mlx_atomistic.md import LangevinThermostat, SimulationConfig, simulate_nve, simulate_nvt
from mlx_atomistic.prep.replicas import _simulate_batched_nvt
from mlx_atomistic.steering import simulate_steered_nvt
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K, MDUnitSystem
from tests.helpers.metal import metal_device

OH = 0.9572
HH = 1.5136
MASSES = np.array([15.9994, 1.008, 1.008])
HALF = 0.5 * HH
WATER = np.array([[0.0, 0.0, 0.0], [HALF, 0.0, 0.0], [-HALF, 0.0, 0.0]])
WATER[1:, 1] = np.sqrt(OH**2 - HALF**2)
# FP32 represents this box edge exactly, so FP64 references see the same box.
EDGE = 28.75
ENSEMBLES = ("nve", "nvt", "steered", "replicas")


class ZeroForce:
    """Leave every atom free."""

    def energy_forces(self, positions, cell=None, pairs=None):
        del cell, pairs
        return mx.sum(positions[:, 0] * 0.0), mx.zeros_like(positions)


def _config(steps, dt, **settings):
    return SimulationConfig(
        steps=steps,
        dt=dt,
        kinetic_energy_scale=0.01,
        force_to_acceleration_scale=100.0,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
        sample_interval=steps,
        diagnostic_interval=steps,
        **settings,
    )


def _waters(count, *, seed=11):
    """Return randomly placed waters with thermal velocities at 300 K."""

    rng = np.random.default_rng(seed)
    rotations = np.linalg.qr(rng.normal(size=(count, 3, 3)))[0]
    centers = rng.uniform(size=(count, 1, 3)) * EDGE
    positions = np.einsum("nij,aj->nai", rotations, WATER) + centers
    masses = np.tile(MASSES, count)
    thermal = np.sqrt(100.0 * BOLTZMANN_CONSTANT_KJ_MOL_K * 300.0 / masses)
    velocities = rng.normal(size=(3 * count, 3)) * thermal[:, None]
    constraints = SettleWaterConstraints(
        np.arange(3 * count).reshape(-1, 3), oh_distance=OH, hh_distance=HH
    )
    # Atoms are wrapped one by one, so some waters lie across the boundary.
    wrapped = np.mod(positions.reshape(-1, 3), EDGE)
    return wrapped.astype(np.float32), velocities.astype(np.float32), masses, constraints


def _run(ensemble, positions, velocities, config, *, masses, constraints, cell):
    settings = {
        "masses": masses,
        "cell": cell,
        "force_terms": ZeroForce(),
        "constraints": constraints,
        "config": config,
    }
    if ensemble == "nve":
        return simulate_nve(positions, velocities, **settings)
    # Without friction the Langevin integrators are velocity Verlet too.
    thermostat = LangevinThermostat(temperature=300.0, friction=0.0, seed=1)
    if ensemble == "steered":
        # The spring is too weak to act on the water.
        return simulate_steered_nvt(
            positions,
            velocities,
            thermostat=thermostat,
            ligand_indices=[0],
            direction=[1.0, 0.0, 0.0],
            target_start=0.0,
            target_velocity=0.0,
            k=1.0e-9,
            **settings,
        )
    if ensemble == "replicas":
        return _run_replicas(positions, velocities, config, masses, constraints, cell)
    return simulate_nvt(positions, velocities, thermostat=thermostat, **settings)


def _run_replicas(positions, velocities, config, masses, constraints, cell):
    """Run two replicas, the second one mirrored in time, and return the first."""

    result = _simulate_batched_nvt(
        np.stack([positions, positions]),
        np.stack([velocities, -velocities]),
        masses=masses.astype(np.float32),
        cell=cell,
        force_terms=(ZeroForce(),),
        constraints=constraints,
        steps=config.steps,
        dt=config.dt,
        sample_interval=config.sample_interval,
        diagnostic_interval=config.diagnostic_interval,
        temperature=300.0,
        friction=0.0,
        seed=1,
        unit_system=MDUnitSystem(),
        selected_replica=0,
    )
    return SimpleNamespace(
        kinetic_energy=result.kinetic_energy[:, 0],
        constraint_max_error=result.constraint_max_error[:, 0],
        final_state=SimpleNamespace(
            positions=result.final_state.positions[0],
            velocities=result.final_state.velocities[0],
        ),
    )


def _bonds(positions, edge=None):
    atoms = np.asarray(positions, dtype=np.float64).reshape(-1, 3, 3)
    vectors = np.stack(
        [atoms[:, 0] - atoms[:, 1], atoms[:, 0] - atoms[:, 2], atoms[:, 1] - atoms[:, 2]], axis=1
    )
    return vectors if edge is None else vectors - edge * np.round(vectors / edge)


def _exact_displacement(reference, predicted):
    """Solve the rigid-water step in FP64 with a general linear solver."""

    old, new = _bonds(reference, EDGE), _bonds(predicted, EDGE)
    # Rows are bonds and columns are atoms.
    signs = np.array([[1.0, -1.0, 0.0], [1.0, 0.0, -1.0], [0.0, 1.0, -1.0]])
    targets = np.array([OH, OH, HH]) ** 2
    coupling = signs @ np.diag(1.0 / MASSES) @ signs.T
    multipliers = np.zeros((old.shape[0], 3))
    for _ in range(12):
        bonds = new + np.einsum("kl,nl,nlx->nkx", coupling, multipliers, old)
        jacobian = 2.0 * coupling * np.einsum("nkx,nlx->nkl", bonds, old)
        error = targets - np.sum(bonds**2, axis=-1)
        multipliers += np.linalg.solve(jacobian, error[..., None])[..., 0]
    impulses = np.einsum("nl,nlx,la->nax", multipliers, old, signs)
    return (impulses / MASSES[None, :, None]).reshape(-1, 3)


def _drifted_waters(count, dt):
    """Return rigid waters and their wrapped positions after one free drift."""

    positions, velocities, masses, constraints = _waters(count)
    cell = Cell.cubic(EDGE)
    masses = mx.array(masses.astype(np.float32))
    start, _ = constraints.apply_positions(positions, masses, cell)
    start = np.array(start)
    predicted = np.mod(start + dt * velocities.astype(np.float64), EDGE).astype(np.float32)
    return start, predicted, masses, constraints


def _displacement(reference, predicted, masses, constraints):
    return np.asarray(
        _constraint_step_displacement(
            constraints, mx.array(reference), mx.array(predicted), masses, Cell.cubic(EDGE)
        )
    )


def test_spinning_water_keeps_its_energy_in_every_integrator():
    """Without the RATTLE impulse this water lost 31% of its energy per ps at 0.5 fs."""

    dt = 0.0005
    steps = round(0.125 / dt)
    offset = WATER - (MASSES[:, None] * WATER).sum(axis=0) / MASSES.sum()
    # Spin about the symmetry axis and tilt it so that all components take part.
    velocities = np.cross([4.0, 30.0, -7.0], offset)
    constraints = SettleWaterConstraints([(0, 1, 2)], oh_distance=OH, hh_distance=HH)
    results = [
        _run(
            ensemble,
            WATER.astype(np.float32),
            velocities.astype(np.float32),
            _config(steps, dt),
            masses=MASSES,
            constraints=constraints,
            cell=None,
        )
        for ensemble in ENSEMBLES
    ]
    for result in results:
        energy = np.asarray(result.kinetic_energy, dtype=np.float64)
        assert abs(energy[-1] / energy[0] - 1.0) < 1.0e-3
        assert float(np.asarray(result.constraint_max_error).max()) < 1.0e-6
        lengths = np.linalg.norm(_bonds(result.final_state.positions), axis=-1)
        np.testing.assert_allclose(lengths, [[OH, OH, HH]], atol=1.0e-6)
    # Rounding of the rotation angle grows with time but stays far below a degree.
    for result in results[1:]:
        np.testing.assert_allclose(
            np.asarray(result.final_state.positions),
            np.asarray(results[0].final_state.positions),
            atol=1.0e-2,
        )


# Kinetic energy change per step of 749 waters, in kJ/mol. The earlier position kernel
# added 2.5e-4 and dividing the difference of two stored positions added 4.4e-3.
STEP_LIMIT = 1.0e-4


def test_free_waters_do_not_heat():
    # Position rounding becomes a velocity error divided by the time step, so the
    # smallest step is the most sensitive one.
    dt = 0.00025
    positions, velocities, masses, constraints = _waters(749)
    result = _run(
        "nve",
        positions,
        velocities,
        _config(1000, dt),
        masses=masses,
        constraints=constraints,
        cell=Cell.cubic(EDGE),
    )
    energy = np.asarray(result.kinetic_energy, dtype=np.float64)
    assert abs(energy[-1] - energy[0]) / 1000 < STEP_LIMIT


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("ensemble", "dt"), [("nve", 0.0005), ("nve", 0.00025), ("nvt", 0.0005), ("nvt", 0.002)]
)
def test_free_waters_do_not_heat_on_metal(monkeypatch, ensemble, dt):
    positions, velocities, masses, constraints = _waters(749)
    with metal_device(monkeypatch):
        result = _run(
            ensemble,
            positions,
            velocities,
            _config(8000, dt),
            masses=masses,
            constraints=constraints,
            cell=Cell.cubic(EDGE),
        )
        energy = np.asarray(result.kinetic_energy, dtype=np.float64)
    assert abs(energy[-1] - energy[0]) / 8000 < STEP_LIMIT


@pytest.mark.parametrize("ensemble", ENSEMBLES)
def test_water_crosses_the_boundary_without_a_kick(ensemble):
    """A water that crosses a box corner moves exactly like one in free space."""

    offset = WATER - (MASSES[:, None] * WATER).sum(axis=0) / MASSES.sum()
    velocities = np.cross([4.0, 30.0, -7.0], offset) + np.array([18.0, 14.0, 16.0])
    positions = offset + EDGE - 0.4
    constraints = SettleWaterConstraints([(0, 1, 2)], oh_distance=OH, hh_distance=HH)
    config = _config(200, 0.0005)
    wrapped, free = (
        _run(
            ensemble,
            positions.astype(np.float32),
            velocities.astype(np.float32),
            config,
            masses=MASSES,
            constraints=constraints,
            cell=cell,
        )
        for cell in (Cell.cubic(EDGE), None)
    )
    final = np.asarray(wrapped.final_state.positions, dtype=np.float64)
    difference = final - np.asarray(free.final_state.positions, dtype=np.float64)
    images = np.round(difference / EDGE)
    # Steering toward an absolute position keeps continuous coordinates.
    crossed = 0.0 if ensemble == "steered" else -1.0
    np.testing.assert_array_equal(images, np.full((3, 3), crossed))
    np.testing.assert_allclose(difference, EDGE * images, atol=2.0e-3)
    np.testing.assert_allclose(
        np.asarray(wrapped.final_state.velocities),
        np.asarray(free.final_state.velocities),
        atol=2.0e-2,
    )
    energy = np.asarray(wrapped.kinetic_energy, dtype=np.float64)
    assert abs(energy[-1] / energy[0] - 1.0) < 1.0e-3


def test_nve_returns_wrapped_waters():
    """Every atom of a constrained water ends inside the box, also at the boundary."""

    positions, velocities, masses, constraints = _waters(200)
    result = _run(
        "nve",
        positions,
        velocities,
        _config(100, 0.001),
        masses=masses,
        constraints=constraints,
        cell=Cell.cubic(EDGE),
    )
    final = np.asarray(result.final_state.positions)
    assert final.min() >= 0.0
    assert final.max() <= np.float32(EDGE)
    # The sample must contain waters that lie across the boundary.
    assert np.any(np.abs(_bonds(final)) > 0.5 * EDGE)
    lengths = np.linalg.norm(_bonds(final, EDGE), axis=-1)
    np.testing.assert_allclose(lengths, np.tile([OH, OH, HH], (200, 1)), atol=1.0e-5)


@pytest.mark.parametrize("dt", [0.00025, 0.002, 0.004])
def test_position_step_matches_an_fp64_solution(dt):
    start, predicted, masses, constraints = _drifted_waters(200, dt)
    actual = _displacement(start, predicted, masses, constraints)
    error = np.abs(actual - _exact_displacement(start, predicted)).reshape(-1, 9).max(axis=1)
    across = (np.abs(np.stack([_bonds(start), _bonds(predicted)])) > 0.5 * EDGE).any(axis=(0, 2, 3))
    assert 0 < across.sum() < 100
    assert error[~across].max() < 3.0e-7
    # Bonds across the boundary lose one FP32 step of a coordinate difference.
    assert error[across].max() < 2.0e-6
    # A displacement never includes a box edge, so the image of every atom is kept.
    assert np.abs(actual).max() < 1.0
    momentum = (np.asarray(masses)[:, None] * actual).reshape(-1, 3, 3).sum(axis=1)
    np.testing.assert_allclose(momentum, 0.0, atol=1.0e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("dt", [0.00025, 0.002, 0.004])
def test_metal_position_step_matches_the_cpu(monkeypatch, dt):
    inputs = _drifted_waters(200, dt)
    expected = _displacement(*inputs)
    calls = []
    solve = SettleWaterConstraints._metal_position_deltas

    def counted(self, *args):
        calls.append(1)
        return solve(self, *args)

    monkeypatch.setattr(SettleWaterConstraints, "_metal_position_deltas", counted)
    with metal_device(monkeypatch):
        actual = _displacement(*inputs)
    assert calls == [1]
    np.testing.assert_allclose(actual, expected, atol=1.0e-6)


def test_degenerate_reference_stays_finite():
    """Coincident atoms make the system singular. The step must not return NaN."""

    constraints = SettleWaterConstraints([(0, 1, 2)], oh_distance=OH, hh_distance=HH)
    collapsed = mx.zeros((3, 3))
    masses = mx.array(MASSES.astype(np.float32))
    projected, _ = constraints.apply_position_step(collapsed, mx.array(WATER, mx.float32), masses)
    assert np.isfinite(np.asarray(projected)).all()
