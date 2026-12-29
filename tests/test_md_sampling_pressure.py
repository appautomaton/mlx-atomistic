"""Continuing MD checks on tiny CPU systems with an injected pressure clock."""

from dataclasses import asdict, replace
from itertools import count

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import Simulation, _admission, md, replica_exchange
from mlx_atomistic.enhanced_sampling.cv import DihedralCV
from mlx_atomistic.enhanced_sampling.metadynamics import (
    WellTemperedMetadynamicsBias,
    simulate_metadynamics_nvt,
)
from mlx_atomistic.prep import replicas, run_steered_mlx, synthetic_prepared_system
from mlx_atomistic.steering import simulate_steered_nvt
from mlx_atomistic.units import MDUnitSystem


class _Well:
    def energy_forces(self, positions, cell=None, pairs=None):
        return 0.5 * mx.sum(positions * positions), -positions


@pytest.fixture
def prepared(monkeypatch):
    # Only bypass the bundled example's dataset validation for the two-atom fixture.
    monkeypatch.setattr(
        replicas, "validate_complete_solvated_ligand_receptor_system", lambda _: None
    )
    base = synthetic_prepared_system()
    return replace(base, metadata=replace(base.metadata, units=asdict(MDUnitSystem())))


def _clock(patch, interval, *, deny=False):
    ticks = count()
    checks = []
    patch.setattr(md, "monotonic", lambda: interval * next(ticks))

    def admit(*args, **kwargs):
        if kwargs.get("refresh"):
            assert not args and kwargs == {"refresh": True}
            checks.append(True)
            if deny:
                raise MemoryError("injected pressure")
        return 2**30

    patch.setattr(_admission, "admit", admit)
    return checks


def _steer(prepared):
    return simulate_steered_nvt(
        prepared.positions, prepared.velocities, ligand_indices=[1], direction=[1, 0, 0],
        target_start=1.25, target_velocity=0.2, k=0.5, force_terms=_Well(),
        config=md.SimulationConfig(initial_step=3, steps=5, evaluation_interval=2),
        thermostat=md.LangevinThermostat(seed=17),
    )


def _prepared_steer(prepared):
    return run_steered_mlx(
        prepared, minimize_steps=0, equilibration_steps=2, steps=26, seed=17,
        temperature=1.0, sample_interval=5, retain_sampled_frames=True,
    )


def _batch(prepared):
    return replicas.run_ligand_receptor_replicas(
        prepared, replicas=2, minimize_steps=0, equilibration_steps=2, steps=26,
        temperature=1.0, seed=17, sample_interval=5, retain_sampled_frames=True,
    ).batched_result


def _bias():
    return WellTemperedMetadynamicsBias(
        DihedralCV([0, 1, 2, 3]), height=0.1, sigmas=0.35, bias_factor=6.0,
        temperature=300.0, grid_widths=32,
    )


def _meta(prepared, *, bias=None, reporters=None):
    positions = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 1, 1]], dtype=np.float32)
    return simulate_metadynamics_nvt(
        positions, np.zeros_like(positions), base_force_terms=_Well(),
        bias=_bias() if bias is None else bias, pace=3, grid_snapshot_interval=3,
        config=md.SimulationConfig(steps=6, evaluation_interval=2),
        thermostat=md.LangevinThermostat(seed=17), reporters=reporters,
    )


def _exchange(prepared):
    states = [
        replica_exchange.replica_exchange_initial_state(
            prepared.positions + shift, prepared.velocities, prepared.masses
        )
        for shift in (0.0, 0.5, 1.0)
    ]
    return replica_exchange.simulate_replica_exchange(
        states, _Well(), temperatures=[1.0, 1.25, 1.5], seed=17, swap_interval=2,
        config=md.SimulationConfig(steps=5, evaluation_interval=1),
    )


def _assert_state(actual, expected):
    assert actual.step == expected.step
    for name in ("positions", "velocities", "forces"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


@pytest.mark.parametrize(
    ("run", "expected_checks"),
    [(_steer, 2), (_prepared_steer, 1), (_batch, 2), (_meta, 3), (_exchange, 2)],
)
def test_refresh_preserves_work_and_seeded_results(monkeypatch, prepared, run, expected_checks):
    def exercise(interval):
        work = []

        def trace(name, function):
            def wrapper(*args, **kwargs):
                work.append((name, len(args)))
                return function(*args, **kwargs)

            return wrapper

        with monkeypatch.context() as patch:
            checks = _clock(patch, interval)
            for name in ("eval", "async_eval", "synchronize"):
                patch.setattr(mx, name, trace(name, getattr(mx, name)))
            result = run(prepared)
        return result, work, len(checks)

    expected, baseline, quiet = exercise(0.0)
    actual, work, checked = exercise(1.1)
    # Every continuing boundary is due, including the last partial swap
    # interval's predecessor. No check may run after the final step.
    assert quiet == 0 and checked == expected_checks
    assert work == baseline and work
    if run is _exchange:
        for a, b in zip(actual.replica_states, expected.replica_states, strict=True):
            _assert_state(a, b)
        assert actual.swap_attempts == expected.swap_attempts
        np.testing.assert_array_equal(actual.state_index_history, expected.state_index_history)
        np.testing.assert_array_equal(actual.energy_history, expected.energy_history)
        return
    if run is _meta:
        np.testing.assert_array_equal(actual.hill_steps, [3, 6])
        np.testing.assert_array_equal(actual.hill_centers, expected.hill_centers)
        np.testing.assert_array_equal(actual.bias_snapshots, expected.bias_snapshots)
        actual, expected = actual.result, expected.result
    if run in (_steer, _prepared_steer):
        np.testing.assert_array_equal(actual.sampled_work, expected.sampled_work)
    _assert_state(actual.final_state, expected.final_state)
    np.testing.assert_array_equal(actual.sampled_positions, expected.sampled_positions)


@pytest.mark.parametrize(
    ("run", "interval", "boundary"),
    [
        (_steer, 0.6, "Steered NVT .*step 6"),
        (_prepared_steer, 1.1, "Steered NVT .*step 25"),
        (_batch, 1.1, "Batched replica equilibration .*step 2"),
        (_batch, 0.6, "Batched replica production .*step 25"),
    ],
)
def test_refusal_uses_one_clock_through_equilibration(
    monkeypatch, prepared, run, interval, boundary
):
    checks = _clock(monkeypatch, interval, deny=True)
    with pytest.raises(MemoryError, match=boundary + " .*injected pressure"):
        run(prepared)
    assert len(checks) == 1


def test_prepared_steering_uses_required_grant_at_phase_change(monkeypatch, prepared):
    import mlx_atomistic.steering as steering

    checks = _clock(monkeypatch, 1.1)
    grants = []

    def deny(*args, **kwargs):
        grants.append(True)
        raise MemoryError("steering forecast denied")

    monkeypatch.setattr(steering, "_admit_direct_md", deny)
    with pytest.raises(MemoryError, match="NVT equilibration .*step 2 .*steering forecast denied"):
        _prepared_steer(prepared)
    assert len(grants) == 1 and not checks


@pytest.mark.parametrize(("minimize", "equilibrate"), [(1, 0), (0, 2)])
def test_zero_steering_steps_skip_the_handoff_check(monkeypatch, prepared, minimize, equilibrate):
    checks = _clock(monkeypatch, 1.1, deny=True)
    ticks = iter([0.0])  # One clock initialization, no continuing boundary.
    monkeypatch.setattr(md, "monotonic", lambda: next(ticks))
    result = run_steered_mlx(
        prepared, minimize_steps=minimize, equilibration_steps=equilibrate, steps=0,
        temperature=1.0, seed=17,
    )
    assert result.final_state.step == 0 and not checks


@pytest.mark.parametrize(("interval", "step", "hills"), [(1.1, 2, []), (0.6, 3, [3])])
def test_refusal_finishes_metadynamics_events_and_due_hills(
    monkeypatch, prepared, interval, step, hills
):
    bias = _bias()
    events = []
    _clock(monkeypatch, interval, deny=True)
    with pytest.raises(MemoryError, match=rf"Metadynamics .*step {step} .*injected pressure"):
        _meta(prepared, bias=bias, reporters=events.append)
    for kind in ("sample", "diagnostic"):
        assert [e.step for e in events if e.event_type == kind] == list(range(step + 1))
    np.testing.assert_array_equal(bias.hill_history()["steps"], hills)


def test_refusal_finishes_whole_swap_round(monkeypatch, prepared):
    swaps = []
    attempt = replica_exchange._attempt_adjacent_swaps

    def record(*args, **kwargs):
        result = attempt(*args, **kwargs)
        swaps.extend((a.step, a.left, a.right) for a in result[-1])
        return result

    monkeypatch.setattr(replica_exchange, "_attempt_adjacent_swaps", record)
    _clock(monkeypatch, 0.6, deny=True)
    with pytest.raises(MemoryError, match="Replica exchange .*step 4 .*injected pressure"):
        _exchange(prepared)
    assert swaps == [(2, 0, 1), (4, 1, 2)]


def test_live_steering_does_not_start_a_direct_timer(monkeypatch, prepared):
    monkeypatch.setattr(md, "monotonic", lambda: pytest.fail("nested direct timer"))
    sim = Simulation.steered(
        prepared.positions, prepared.velocities, ligand_indices=[1], direction=[1, 0, 0],
        target_start=1.25, target_velocity=0.2, bias_k=0.5, force_terms=_Well(),
        thermostat=md.LangevinThermostat(seed=17), evaluation_interval=2,
    )
    sim.run(5)
    assert sim.step == 5 and not sim.advance_incomplete
