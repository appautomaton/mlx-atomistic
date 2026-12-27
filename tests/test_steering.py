from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.core import Cell
from mlx_atomistic.lj import LennardJonesPotential
from mlx_atomistic.md import LangevinThermostat, SimulationConfig
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.simulation import Simulation
from mlx_atomistic.steering import (
    SteeredCOMBiasPotential,
    _simulate_steered_nvt,
    _SteeredSegmentCarry,
    simulate_steered_nvt,
)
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


SIDE = 12.0
# The first two atoms are a rigid ligand. The other atoms interact with it across the x face.
CROSSING = np.array(
    [[11.0, 5.0, 5.0], [11.0, 6.1, 5.0], [0.9, 6.0, 6.2], [2.0, 4.2, 4.1], [9.5, 7.0, 7.0]],
    dtype=np.float32,
)


def _pulled(shift, matrix=None, **kwargs):
    """Pull the ligand 2 units along x, starting ``shift`` away from the cell face."""

    cell = Cell.cubic(SIDE) if matrix is None else Cell(matrix)
    positions = CROSSING + np.array([shift, 0.0, 0.0], dtype=np.float32)
    return dict(
        positions=np.asarray(cell.wrap(mx.array(positions))),
        velocities=np.zeros_like(positions),
        masses=np.full(5, 2.0, dtype=np.float32),
        ligand_indices=[0, 1],
        direction=[1.0, 0.0, 0.0],
        target_start=11.0 + shift,
        target_velocity=2.0,
        cell=cell,
        force_terms=LennardJonesPotential(cutoff=3.0),
        neighbor_manager=NeighborListManager(cell, cutoff=3.0, skin=0.5),
        constraints=DistanceConstraints([(0, 1)], distances=1.1),
        thermostat=LangevinThermostat(temperature=0.1, friction=0.5, seed=11),
        **kwargs,
    )


def _run_pulled(arguments, **settings):
    config = SimulationConfig(
        dt=2e-3, steps=500, sample_interval=50, diagnostic_interval=50, **settings
    )
    return simulate_steered_nvt(k=50.0, config=config, **arguments)


@pytest.mark.parametrize(
    "matrix",
    [None, np.array([[12.0, 0, 0], [3.0, 11.0, 0], [-2.0, 1.0, 12.0]], dtype=np.float32)],
    ids=["cubic", "triclinic"],
)
def test_absolute_steering_does_the_same_work_across_a_cell_face(matrix):
    crossing = _run_pulled(_pulled(0.0, matrix))
    # The same system moved back by 5 units never crosses the face.
    interior = _run_pulled(_pulled(-5.0, matrix))
    assert np.asarray(crossing.sampled_cv)[-1] > 12.5
    np.testing.assert_allclose(
        crossing.sampled_cv, np.asarray(interior.sampled_cv) + 5.0, atol=2e-3
    )
    np.testing.assert_allclose(crossing.sampled_work, interior.sampled_work, atol=2e-2)
    np.testing.assert_allclose(crossing.total_energy, interior.total_energy, atol=2e-2)
    assert float(mx.max(crossing.constraint_max_error)) < 1e-4


def test_absolute_steering_wraps_frames_but_not_the_state_to_continue_from():
    wrapped = _run_pulled(_pulled(0.7))
    continuous = _run_pulled(_pulled(0.7), wrap_positions=False)
    # The integrated trajectory does not depend on how frames are reported.
    for name in ("positions", "velocities", "forces"):
        np.testing.assert_array_equal(
            getattr(wrapped.final_state, name), getattr(continuous.final_state, name)
        )
    np.testing.assert_array_equal(wrapped.sampled_work, continuous.sampled_work)
    np.testing.assert_array_equal(wrapped.sampled_cv, continuous.sampled_cv)
    assert np.asarray(wrapped.final_state.positions)[0, 0] > SIDE

    frames, path = (np.asarray(run.sampled_positions) for run in (wrapped, continuous))
    assert frames.min() >= 0.0 and frames.max() <= SIDE
    np.testing.assert_array_equal(path[-1], continuous.final_state.positions)
    np.testing.assert_allclose(frames - path, SIDE * np.round((frames - path) / SIDE), atol=2e-6)


def test_relative_steering_still_wraps_and_uses_the_nearest_image():
    arguments = _pulled(0.7, reference_indices=[4])
    arguments["masses"][4] = 500.0
    arguments["target_start"] = 1.5
    result = _run_pulled(arguments)
    positions = np.asarray(result.sampled_positions)
    assert positions.min() >= 0.0 and positions.max() <= SIDE
    assert np.ptp(positions[:, 0, 0]) > 10.0
    np.testing.assert_allclose(result.sampled_cv, result.sampled_target, atol=0.6)


def test_steered_session_keeps_its_image_through_segments_minimization_and_restart():
    events = []
    arguments = _pulled(0.7, bias_k=50.0, dt=2e-3, sample_interval=50, sinks=[events.append])
    session = Simulation.steered(**arguments)
    session.run(300)
    assert np.asarray(session.state.positions)[0, 0] > SIDE
    single = _run_pulled(_pulled(0.7))
    session.run(200)
    np.testing.assert_allclose(session.state.positions, single.final_state.positions, atol=1e-4)
    assert session.summary()["steering"]["accumulated_work"] == pytest.approx(
        float(single.sampled_work[-1]), abs=1e-3
    )

    # Streamed frames are wrapped like retained ones.
    frames = [event.state.positions for event in events if event.event_type == "sample"]
    np.testing.assert_allclose(np.stack(frames), single.sampled_positions, atol=1e-4)

    checkpoint = session.checkpoint()
    restored = Simulation.from_checkpoint(
        checkpoint,
        force_terms=arguments["force_terms"],
        constraints=arguments["constraints"],
        neighbor_manager=NeighborListManager(arguments["cell"], cutoff=3.0, skin=0.5),
    )
    np.testing.assert_array_equal(restored.state.positions, checkpoint.positions)

    minimized = session.minimize(max_steps=3)
    assert np.asarray(minimized.positions)[:, 0].max() <= SIDE
    assert np.asarray(session.state.positions)[0, 0] > SIDE
    for resumed in (session, restored):
        work = resumed.summary()["steering"]["accumulated_work"]
        resumed.run(10)
        # A lost image would add about 50 * 12 * 2 * 0.02 = 24.
        assert resumed.summary()["steering"]["accumulated_work"] == pytest.approx(work, abs=1.0)


def test_steered_work_accumulates_in_float64_without_fp32_swallowing(monkeypatch):
    """Tiny work increments starting at 100.0 must not vanish to FP32 rounding."""

    positions = np.zeros((1, 3), dtype=np.float32)
    velocities = np.zeros((1, 3), dtype=np.float32)
    # Heavy particle keeps cv near zero so each step adds ~2e-6 work.
    masses = np.array([1.0e6], dtype=np.float32)
    target_start = 1.0
    target_velocity = 1.0e-3
    k = 2.0
    dt = 1.0e-3
    steps = 1000
    initial_work = 100.0

    # Verify a naive FP32 running sum from 100.0 loses >80% (in fact 100%) of the increment.
    fp32_work = np.float32(initial_work)
    fp64_expected_increment = 0.0
    prev_target = target_start
    for step in range(1, steps + 1):
        target = target_start + target_velocity * (step * dt)
        delta = target - prev_target
        inc = (-k * (0.0 - target)) * delta
        fp64_expected_increment += inc
        fp32_work = np.float32(fp32_work + np.float32(inc))
        prev_target = target
    assert float(fp32_work) - initial_work == 0.0
    assert fp64_expected_increment == pytest.approx(0.002001, rel=1e-4)

    carry = _SteeredSegmentCarry(accumulated_work=mx.array(initial_work, dtype=mx.float32))
    result = _simulate_steered_nvt(
        positions,
        velocities,
        masses=masses,
        ligand_indices=[0],
        direction=[1.0, 0.0, 0.0],
        target_start=target_start,
        target_velocity=target_velocity,
        k=k,
        force_terms=[_ZeroForce()],
        config=SimulationConfig(
            dt=dt,
            steps=steps,
            sample_interval=250,
            diagnostic_interval=250,
            evaluation_interval=50,
        ),
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=1),
        segment_carry=carry,
    )

    assert carry.accumulated_work_f64 is not None
    assert carry.accumulated_work_f64 - initial_work == pytest.approx(
        fp64_expected_increment, rel=1e-3
    )
    assert result.sampled_work.dtype == mx.float32
    assert result.diagnostic_work.dtype == mx.float32
    sampled_increment = float(result.sampled_work[-1]) - initial_work
    diagnostic_increment = float(result.diagnostic_work[-1]) - initial_work
    assert sampled_increment == pytest.approx(fp64_expected_increment, rel=1e-2)
    assert diagnostic_increment == pytest.approx(fp64_expected_increment, rel=1e-2)

    # Multi-segment continuation preserves float64 precision across sub-ULP segments.
    split_carry = _SteeredSegmentCarry(accumulated_work=initial_work)
    state = None
    for seg_idx in range(10):
        seg_res = _simulate_steered_nvt(
            positions if state is None else state.positions,
            velocities if state is None else state.velocities,
            masses=masses,
            ligand_indices=[0],
            direction=[1.0, 0.0, 0.0],
            target_start=target_start,
            target_velocity=target_velocity,
            k=k,
            force_terms=[_ZeroForce()],
            config=SimulationConfig(
                dt=dt,
                steps=100,
                initial_step=seg_idx * 100,
                initial_time=seg_idx * 100 * dt,
                sample_interval=100,
                diagnostic_interval=100,
                evaluation_interval=50,
            ),
            thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=1),
            initial_forces=None if state is None else state.forces,
            resumed_boundary=state is not None,
            record_initial_frame=state is None,
            segment_carry=split_carry,
        )
        state = seg_res.final_state
    assert split_carry.accumulated_work_f64 is not None
    assert split_carry.accumulated_work_f64 == pytest.approx(
        carry.accumulated_work_f64, rel=0.0, abs=1e-10
    )

    # Work accumulation must not introduce per-step mx.eval synchronizations,
    # even when diagnostic_interval=1 with evaluation_interval=50.
    eval_calls = 0
    original_eval = mx.eval

    def _counting_eval(*args, **kwargs):
        nonlocal eval_calls
        eval_calls += 1
        return original_eval(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", _counting_eval)
    diag_res = simulate_steered_nvt(
        positions,
        velocities,
        masses=masses,
        ligand_indices=[0],
        direction=[1.0, 0.0, 0.0],
        target_start=target_start,
        target_velocity=target_velocity,
        k=k,
        force_terms=[_ZeroForce()],
        config=SimulationConfig(
            dt=dt,
            steps=200,
            sample_interval=200,
            diagnostic_interval=1,
            evaluation_interval=50,
        ),
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=1),
    )
    assert eval_calls <= 6
    assert diag_res.diagnostic_work.shape == (201,)
    expected_200 = sum(
        (-k * (0.0 - (target_start + target_velocity * s * dt))) * (target_velocity * dt)
        for s in range(1, 201)
    )
    assert float(diag_res.diagnostic_work[-1]) == pytest.approx(expected_200, rel=1e-3)
    assert float(diag_res.sampled_work[-1]) == pytest.approx(expected_200, rel=1e-3)


def test_steered_work_retain_diagnostics_false_keeps_latest_work(monkeypatch):
    """retain_diagnostics=False must keep the latest work on direct and session runs."""

    positions = np.zeros((1, 3), dtype=np.float32)
    velocities = np.zeros((1, 3), dtype=np.float32)
    masses = np.array([1.0e6], dtype=np.float32)
    target_start = 1.0
    target_velocity = 1.0e-3
    k = 2.0
    dt = 1.0e-3
    # Non-multiple of evaluation_interval=50 to exercise final-step flush.
    steps = 63
    expected_work = sum(
        (-k * (0.0 - (target_start + target_velocity * s * dt))) * (target_velocity * dt)
        for s in range(1, steps + 1)
    )

    eval_calls = 0
    original_eval = mx.eval

    def _counting_eval(*args, **kwargs):
        nonlocal eval_calls
        eval_calls += 1
        return original_eval(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", _counting_eval)
    carry = _SteeredSegmentCarry()
    direct = _simulate_steered_nvt(
        positions,
        velocities,
        masses=masses,
        ligand_indices=[0],
        direction=[1.0, 0.0, 0.0],
        target_start=target_start,
        target_velocity=target_velocity,
        k=k,
        force_terms=[_ZeroForce()],
        config=SimulationConfig(
            dt=dt,
            steps=steps,
            sample_interval=63,
            diagnostic_interval=1,
            evaluation_interval=50,
            retain_diagnostics=False,
        ),
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=1),
        segment_carry=carry,
    )
    assert eval_calls <= 6
    assert direct.diagnostic_steps.tolist() == [steps]
    assert direct.diagnostic_work.shape == (1,)
    assert carry.accumulated_work_f64 is not None
    assert float(direct.diagnostic_work[-1]) == pytest.approx(
        carry.accumulated_work_f64, rel=1e-6, abs=1e-7
    )
    assert float(direct.diagnostic_work[-1]) == pytest.approx(expected_work, rel=1e-3)

    # Simulation.steered defaults to retain_diagnostics=False across segments.
    monkeypatch.setattr(mx, "eval", original_eval)
    session = Simulation.steered(
        positions=positions,
        velocities=velocities,
        masses=masses,
        ligand_indices=[0],
        direction=[1.0, 0.0, 0.0],
        target_start=target_start,
        target_velocity=target_velocity,
        bias_k=k,
        force_terms=[_ZeroForce()],
        dt=dt,
        diagnostic_interval=10,
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=1),
    )
    session.run(30)
    session.run(30)
    seg_result = session._carry.last_result
    assert seg_result is not None
    assert seg_result.diagnostic_steps.tolist() == [60]
    assert seg_result.diagnostic_work.shape == (1,)
    assert session._carry.segment_carry.accumulated_work_f64 is not None
    assert float(seg_result.diagnostic_work[-1]) == pytest.approx(
        session._carry.segment_carry.accumulated_work_f64, rel=1e-6, abs=1e-7
    )
    expected_60 = sum(
        (-k * (0.0 - (target_start + target_velocity * s * dt))) * (target_velocity * dt)
        for s in range(1, 61)
    )
    assert float(seg_result.diagnostic_work[-1]) == pytest.approx(expected_60, rel=1e-3)

    # When a session segment finishes between diagnostic ticks, diagnostic_work still
    # records the exact work at that last diagnostic tick (step 60), not 0.0 or step 63.
    session.run(3)
    session_partial = Simulation.steered(
        positions=positions,
        velocities=velocities,
        masses=masses,
        ligand_indices=[0],
        direction=[1.0, 0.0, 0.0],
        target_start=target_start,
        target_velocity=target_velocity,
        bias_k=k,
        force_terms=[_ZeroForce()],
        dt=dt,
        diagnostic_interval=10,
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=1),
    )
    session_partial.run(30)
    session_partial.run(33)
    partial_result = session_partial._carry.last_result
    assert partial_result is not None
    assert partial_result.diagnostic_steps.tolist() == [60]
    assert partial_result.diagnostic_work.shape == (1,)
    assert float(partial_result.diagnostic_work[-1]) == pytest.approx(expected_60, rel=1e-3)
    assert session_partial._carry.segment_carry.accumulated_work_f64 == pytest.approx(
        carry.accumulated_work_f64, rel=1e-6, abs=1e-7
    )


def test_steered_work_float64_persists_across_multiple_checkpoint_roundtrips():
    """Steered work must keep float64 precision across checkpoint serialization and resume."""

    import io
    from dataclasses import replace

    from mlx_atomistic._session.carry import _session_boundary_identity
    from mlx_atomistic.io import load_simulation_checkpoint, save_simulation_checkpoint

    positions = np.zeros((1, 3), dtype=np.float32)
    velocities = np.zeros((1, 3), dtype=np.float32)
    # Heavy particle keeps cv near zero so each step adds ~2e-6 work (< 0.5 FP32 ULP at 100.0).
    masses = np.array([1.0e6], dtype=np.float32)
    target_start = 1.0
    target_velocity = 1.0e-3
    bias_k = 2.0
    dt = 1.0e-3
    initial_work = 100.0
    terms = (_ZeroForce(),)

    base = Simulation.steered(
        positions=positions,
        velocities=velocities,
        masses=masses,
        ligand_indices=[0],
        direction=[1.0, 0.0, 0.0],
        target_start=target_start,
        target_velocity=target_velocity,
        bias_k=bias_k,
        force_terms=terms,
        dt=dt,
        sample_interval=10,
        diagnostic_interval=10,
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=1),
    )
    assert base._carry.segment_carry.accumulated_work_f64 == 0.0
    base_ckpt = base.checkpoint()
    seeded_steering = {**base_ckpt.steering, "accumulated_work": initial_work}
    seeded_meta = dict(base_ckpt.metadata)
    seeded_ckpt = replace(base_ckpt, steering=seeded_steering, metadata=seeded_meta)
    seeded_ckpt.metadata["session_boundary_sha256"] = _session_boundary_identity(seeded_ckpt)

    # Round-trip the seeded checkpoint through the binary NPZ checkpoint codec.
    seed_stream = io.BytesIO()
    save_simulation_checkpoint(
        seed_stream,
        seeded_ckpt.state(),
        thermostat=seeded_ckpt.thermostat,
        neighbor_policy=seeded_ckpt.neighbor_policy,
        force_terms=seeded_ckpt.force_terms,
        diagnostic_cursor=seeded_ckpt.diagnostic_cursor,
        metadata=seeded_ckpt.metadata,
        prng_key=seeded_ckpt.prng_key,
        steering=seeded_ckpt.steering,
    )
    seed_stream.seek(0)
    seed_loaded = load_simulation_checkpoint(seed_stream)

    # 1. Ten 1-step checkpoint round-trips where every single increment (~2e-6) is below
    # half an FP32 ULP at 100.0 (~3.81e-6), so FP32 checkpoint narrowing would lose 100%.
    sim_continuous = Simulation.from_checkpoint(seed_loaded, force_terms=terms)
    sim_continuous.run(10)

    sim_split = Simulation.from_checkpoint(seed_loaded, force_terms=terms)
    for _ in range(10):
        sim_split.run(1)
        buf = io.BytesIO()
        sim_split.export(buf, fmt="checkpoint")
        buf.seek(0)
        loaded = load_simulation_checkpoint(buf)
        saved_work = loaded.steering["accumulated_work"]
        assert isinstance(saved_work, float)
        assert saved_work != float(np.float32(saved_work))
        sim_split = Simulation.from_checkpoint(loaded, force_terms=terms)
        assert sim_split.summary()["steering"]["accumulated_work"] == saved_work

    work_continuous = sim_continuous.summary()["steering"]["accumulated_work"]
    work_split = sim_split.summary()["steering"]["accumulated_work"]
    assert work_split - initial_work > 1.5e-5
    assert abs(work_split - work_continuous) < 1e-12

    # 2. Multi-segment run (5 x 100 = 500 steps) across checkpoint boundaries.
    sim_long_continuous = Simulation.from_checkpoint(seed_loaded, force_terms=terms)
    sim_long_continuous.run(500)

    sim_long_split = Simulation.from_checkpoint(seed_loaded, force_terms=terms)
    for _ in range(5):
        sim_long_split.run(100)
        buf = io.BytesIO()
        sim_long_split.export(buf, fmt="checkpoint")
        buf.seek(0)
        loaded = load_simulation_checkpoint(buf)
        sim_long_split = Simulation.from_checkpoint(loaded, force_terms=terms)

    long_continuous = sim_long_continuous.summary()["steering"]["accumulated_work"]
    long_split = sim_long_split.summary()["steering"]["accumulated_work"]
    assert abs(long_split - long_continuous) < 1e-12


def test_steered_v1_checkpoint_backward_compatibility():
    """Legacy v1 checkpoints with float32-rounded or omitted work must restore cleanly."""

    import io
    from dataclasses import replace

    from mlx_atomistic._session.carry import _session_boundary_identity
    from mlx_atomistic.io import load_simulation_checkpoint, save_simulation_checkpoint

    positions = np.zeros((1, 3), dtype=np.float32)
    velocities = np.zeros((1, 3), dtype=np.float32)
    masses = np.array([1.0e6], dtype=np.float32)
    terms = (_ZeroForce(),)
    dt = 1.0e-3

    base = Simulation.steered(
        positions=positions,
        velocities=velocities,
        masses=masses,
        ligand_indices=[0],
        direction=[1.0, 0.0, 0.0],
        target_start=1.0,
        target_velocity=1.0e-3,
        bias_k=2.0,
        force_terms=terms,
        dt=dt,
        sample_interval=10,
        diagnostic_interval=10,
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=1),
    )
    base_ckpt = base.checkpoint()

    # Legacy v1 checkpoint carrying a float32-rounded accumulated_work scalar.
    v1_work = float(np.float32(100.123456))
    v1_ckpt = replace(
        base_ckpt,
        steering={**base_ckpt.steering, "accumulated_work": v1_work},
        metadata=dict(base_ckpt.metadata),
    )
    v1_ckpt.metadata["session_boundary_sha256"] = _session_boundary_identity(v1_ckpt)

    stream = io.BytesIO()
    save_simulation_checkpoint(
        stream,
        v1_ckpt.state(),
        thermostat=v1_ckpt.thermostat,
        neighbor_policy=v1_ckpt.neighbor_policy,
        force_terms=v1_ckpt.force_terms,
        diagnostic_cursor=v1_ckpt.diagnostic_cursor,
        metadata=v1_ckpt.metadata,
        prng_key=v1_ckpt.prng_key,
        steering=v1_ckpt.steering,
    )
    stream.seek(0)
    resumed_v1 = Simulation.from_checkpoint(load_simulation_checkpoint(stream), force_terms=terms)
    assert resumed_v1.summary()["steering"]["accumulated_work"] == v1_work
    assert resumed_v1._carry.segment_carry.accumulated_work_f64 == v1_work

    # Subsequent tiny increments accumulate in float64 without FP32 swallowing.
    resumed_v1.run(10)
    work_after = resumed_v1.summary()["steering"]["accumulated_work"]
    expected_delta = sum(
        (-2.0 * (0.0 - (1.0 + 1.0e-3 * s * dt))) * (1.0e-3 * dt) for s in range(1, 11)
    )
    assert work_after - v1_work == pytest.approx(expected_delta, rel=1e-4, abs=1e-10)

    # Direct carry mutation of accumulated_work remains consistent with steering.py.
    resumed_v1._carry.segment_carry.accumulated_work = mx.array(7.5, dtype=mx.float32)
    assert resumed_v1._carry.accumulated_work == pytest.approx(7.5, abs=0.0)

    # Legacy checkpoint omitting accumulated_work from steering metadata defaults to 0.0.
    omitted_steering = {k: v for k, v in base_ckpt.steering.items() if k != "accumulated_work"}
    omitted_ckpt = replace(
        base_ckpt,
        steering=omitted_steering,
        metadata=dict(base_ckpt.metadata),
    )
    omitted_ckpt.metadata["session_boundary_sha256"] = _session_boundary_identity(omitted_ckpt)
    resumed_omitted = Simulation.from_checkpoint(omitted_ckpt, force_terms=terms)
    assert resumed_omitted.summary()["steering"]["accumulated_work"] == 0.0
    assert resumed_omitted._carry.segment_carry.accumulated_work_f64 == 0.0
