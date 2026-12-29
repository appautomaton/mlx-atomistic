"""Constraint validity at MD, storage and publication boundaries."""

from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import md
from mlx_atomistic._session.carry import _session_boundary_identity
from mlx_atomistic.constraints import (
    CompositeConstraints,
    DistanceConstraints,
    SettleWaterConstraints,
    _ConstraintMonitor,
    _require_valid_distances,
)
from mlx_atomistic.core import Cell
from mlx_atomistic.lj import LennardJonesPotential
from mlx_atomistic.simulation import Simulation

_TERM = LennardJonesPotential(epsilon=0.0, cutoff=None)
_VALID = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], np.float32)
_BATH = md.LangevinThermostat(temperature=1.0, friction=0.0, seed=3)


def _chain():
    return DistanceConstraints([(0, 1), (1, 2)], [1.0, 1.0], max_iterations=1)


@pytest.mark.parametrize("steps", [0, 1])
@pytest.mark.parametrize("mode", ["nve", "nvt", "npt", "steered"])
def test_failed_initial_projection_cannot_be_published(mode, steps):
    x = _VALID * 2
    v = np.zeros_like(x)
    c = _chain()
    trial, error = c.apply_positions(x, mx.ones(3))
    np.testing.assert_array_equal(np.asarray(trial)[:, 0], [0.5, 2.0, 3.5])
    assert float(error) == 0.5
    kwargs = dict(constraints=c, force_terms=_TERM)
    if mode == "nve":
        with pytest.raises(FloatingPointError, match="constraint tolerance.*0.5"):
            md.simulate_nve(x, v, config=md.SimulationConfig(steps=steps), **kwargs)
        return
    if mode == "npt":
        kwargs.update(
            cell=Cell.cubic(12.0),
            molecule_ids=[0, 0, 0],
            barostat=md.MonteCarloBarostat(pressure=0.0, temperature=1.0, interval=1),
        )
    if mode == "steered":
        sim = Simulation.steered(
            x,
            v,
            ligand_indices=[0],
            direction=[1.0, 0.0, 0.0],
            target_start=0.0,
            target_velocity=0.0,
            bias_k=1.0,
            dt=0.001,
            thermostat=_BATH,
            **kwargs,
        )
    else:
        sim = Simulation(x, v, dt=0.001, thermostat=_BATH, **kwargs)
    with pytest.raises(FloatingPointError, match="constraint tolerance.*0.5"):
        sim.run(steps)
    assert sim.step == 0 and sim.advance_incomplete
    with pytest.raises(RuntimeError, match="incomplete"):
        sim.checkpoint()


def test_restore_validates_initialized_distances_even_with_consistent_checksum():
    sim = Simulation(
        _VALID,
        np.zeros_like(_VALID),
        force_terms=_TERM,
        thermostat=_BATH,
        dt=0.001,
        constraints=_chain(),
    )
    sim.run(1)
    ckpt = sim.checkpoint()
    options = dict(force_terms=_TERM, constraints=_chain())
    restored = Simulation.from_checkpoint(ckpt, **options)
    restored.run(1)
    bad = replace(ckpt, positions=2 * ckpt.positions, metadata=dict(ckpt.metadata))
    bad.metadata["session_boundary_sha256"] = _session_boundary_identity(bad)
    with pytest.raises(FloatingPointError, match="initialized checkpoint"):
        Simulation.from_checkpoint(bad, **options)


@pytest.mark.parametrize("fn", [md.simulate_nvt, md.simulate_nve])
def test_unsampled_failed_drift_survives_a_later_good_projection(monkeypatch, fn):
    # A controlled projector leaves a stretched pair at step 1 and repairs it at step 2.
    seen = []

    def displacement(self, reference, predicted, masses, cell):
        target = _VALID[:2].copy()
        if not seen:
            target[1, 0] = 1.25
        seen.append(target[1, 0])
        return mx.array(target) - predicted

    monkeypatch.setattr(DistanceConstraints, "_position_step_displacement", displacement)
    samples = []
    with pytest.raises(FloatingPointError, match="constraint tolerance.*step 2"):
        fn(
            _VALID[:2],
            np.zeros_like(_VALID[:2]),
            force_terms=_TERM,
            constraints=DistanceConstraints([(0, 1)], [1.0]),
            config=md.SimulationConfig(
                dt=0.001,
                steps=2,
                sample_interval=20,
                diagnostic_interval=20,
                evaluation_interval=20,
            ),
            reporters=lambda event: samples.append(event.step),
            **({"thermostat": _BATH} if fn is md.simulate_nvt else {}),
        )
    assert seen == [1.25, 1.0]
    assert set(samples) <= {0}


def test_mixed_tolerance_respects_every_child_and_real_geometry():
    # A global minimum or maximum tolerance would misclassify one of these frames.
    loose = DistanceConstraints([(0, 1)], [1.0], tolerance=0.05)
    strict = DistanceConstraints([(1, 2)], [1.0], tolerance=0.001)
    c = CompositeConstraints((loose, strict))
    monitor = _ConstraintMonitor(c, None)
    for err in (0.0, 0.01):
        x = mx.array([[0.0, 0.0, 0.0], [1.03, 0.0, 0.0], [2.03 + err, 0.0, 0.0]])
        monitor.observe(x, c.max_error(x))
        mx.eval(*monitor.values())
        if not err:
            monitor.check(10)
        else:
            with pytest.raises(FloatingPointError, match="step 20"):
                monitor.check(20)


def test_periodic_water_acceptance_is_measured_after_storage():
    water = SettleWaterConstraints([[0, 1, 2]], oh_distance=1.0, hh_distance=np.sqrt(2.0))
    cell = Cell.cubic(64.0)
    x = mx.array([[63.5, 0.0, 0.0], [0.5, 0.0, 0.0], [63.5, 1.0, 0.0]])
    _require_valid_distances(water, x, cell, label="water")
    with pytest.raises(FloatingPointError, match="water"):
        _require_valid_distances(water, x, None, label="water")


def test_one_device_flag_per_evaluation_interval(monkeypatch):
    original_eval = mx.eval
    original_check = _ConstraintMonitor.check
    evaluations = []
    checks = []

    def record_eval(*arrays):
        evaluations.append(arrays)
        return original_eval(*arrays)

    def check(self, step):
        if self.pending is not None:
            assert any(len(row) > 1 and any(x is self.pending for x in row) for row in evaluations)
            checks.append(step)
        original_check(self, step)

    monkeypatch.setattr(mx, "eval", record_eval)
    monkeypatch.setattr(_ConstraintMonitor, "check", check)
    md.simulate_nvt(
        _VALID,
        np.zeros_like(_VALID),
        force_terms=_TERM,
        constraints=_chain(),
        thermostat=_BATH,
        config=md.SimulationConfig(
            steps=11, evaluation_interval=5, sample_interval=30, diagnostic_interval=20
        ),
    )
    assert checks == [5, 10, 11]


def test_bad_grouped_trial_cannot_commit_neighbor_change(monkeypatch):
    from mlx_atomistic.neighbors import NeighborListManager

    cell = Cell.cubic(8.0)
    manager = NeighborListManager(cell, cutoff=2.5, skin=0.3)
    original = md._strained_positions_from_topology
    proposals = []

    def bad_strain(*args, **kwargs):
        positions = original(*args, **kwargs)
        proposals.append(positions)
        return positions.at[1, 0].add(0.25)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid molecular move committed a new neighbor list")

    monkeypatch.setattr(md, "_strained_positions_from_topology", bad_strain)
    monkeypatch.setattr(NeighborListManager, "commit_cell_candidate", forbidden)
    with pytest.raises(FloatingPointError, match="MC proposal"):
        md.simulate_npt(
            _VALID[:2],
            np.zeros_like(_VALID[:2]),
            cell=cell,
            force_terms=LennardJonesPotential(epsilon=0.0, cutoff=2.5),
            constraints=DistanceConstraints([[0, 1]], [1.0]),
            molecule_ids=[0, 0],
            thermostat=_BATH,
            config=md.SimulationConfig(steps=1),
            barostat=md.MonteCarloBarostat(
                pressure=0.0, temperature=1.0, interval=1, seed=5, max_log_volume_scale=0.1
            ),
            neighbor_manager=manager,
        )
    assert proposals
    np.testing.assert_array_equal(manager.cell.matrix, cell.matrix)


@pytest.mark.gpu
def test_metal_sparse_projection_gate(monkeypatch):
    from tests.helpers.metal import metal_device

    with metal_device(monkeypatch):
        assert mx.default_device() == mx.gpu
        x = mx.array(_VALID)
        monitor = _ConstraintMonitor(_chain(), None)
        monitor.observe(x * 2, None)
        monitor.observe(x, None)
        mx.eval(x, *monitor.values())
        with pytest.raises(FloatingPointError, match="constraint tolerance"):
            monitor.check(2)
        run = md.simulate_nvt(
            x,
            mx.zeros_like(x),
            force_terms=_TERM,
            constraints=_chain(),
            thermostat=_BATH,
            config=md.SimulationConfig(steps=3, diagnostic_interval=3, sample_interval=3),
        )
        np.testing.assert_array_equal(run.final_state.positions, _VALID)


@pytest.mark.parametrize(
    "coordinates",
    [
        [
            [100.40512990572527, 100.0371817738686, 100.70544099367339],
            [100.5638009377058, 100.71979937736445, 99.99209906233345],
        ],
        [
            [175.39810944940976, 175.58877164325747, 175.8731769360711],
            [174.59268880124853, 175.3671602018257, 175.3234625115359],
        ],
    ],
)
def test_unit_bond_fp32_rounding_is_local_to_that_pair(coordinates):
    # These are unit vectors in FP64. Both endpoints round away from each other.
    assert np.linalg.norm(np.diff(coordinates, axis=0)) == pytest.approx(1.0, abs=1e-12)
    pair = DistanceConstraints([(0, 1)], [1.0])
    x = mx.array(coordinates, dtype=mx.float32)
    assert float(pair.max_error(x)) > pair.tolerance
    _require_valid_distances(pair, x, None, label="rounded bond")
    corrected, error = pair.apply_positions(x, mx.ones(2))
    _require_valid_distances(pair, corrected, None, label="projected bond", error=error)
    with pytest.raises(FloatingPointError, match="stretched bond"):
        _require_valid_distances(pair, x.at[1, 2].add(0.003), None, label="stretched bond")

    # Remote coordinates may not grant a local pair a larger tolerance.
    both = DistanceConstraints([(0, 1), (2, 3)], [1.0, 1.0])
    near = mx.array([[0.0, 0.0, 0.0], [1.00002, 0.0, 0.0]])
    with pytest.raises(FloatingPointError):
        _require_valid_distances(both, mx.concatenate([x, near]), None, label="local error")

    options = dict(constraints=pair, force_terms=_TERM, molecule_ids=[0, 0])
    sim = Simulation(
        x,
        mx.zeros_like(x),
        dt=0.001,
        cell=Cell.cubic(256.0),
        thermostat=_BATH,
        barostat=md.MonteCarloBarostat(
            pressure=0.0, temperature=1.0, interval=1, seed=5, max_log_volume_scale=0.1
        ),
        **options,
    )
    sim.run(1)
    checkpoint = sim.checkpoint()
    restored = Simulation.from_checkpoint(checkpoint, **options)
    np.testing.assert_array_equal(restored.state.positions, sim.state.positions)


def test_roundoff_cannot_hide_a_broken_bond_at_a_huge_translation():
    pair = DistanceConstraints([(0, 1)], [1.0])
    x = mx.array([[1e8, 0.0, 0.0], [1e8, 0.0, 0.0]])
    with pytest.raises(FloatingPointError):
        _require_valid_distances(pair, x, None, label="unresolvable")
