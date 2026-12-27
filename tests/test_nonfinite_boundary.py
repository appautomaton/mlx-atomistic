"""A diverged state is a failed advance and never becomes a restart point."""

from __future__ import annotations

import io
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import md, steering
from mlx_atomistic.core import Cell
from mlx_atomistic.io import (
    _require_finite_checkpoint,
    load_simulation_checkpoint,
    save_simulation_checkpoint,
)
from mlx_atomistic.lj import LennardJonesPotential
from mlx_atomistic.md import (
    LangevinThermostat,
    MonteCarloBarostat,
    NoseHooverThermostat,
    SimulationConfig,
    simulate_nve,
)
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.prep import cli, run_mlx, simulation_from_prepared, synthetic_prepared_system
from mlx_atomistic.prep._worker import _Owner
from mlx_atomistic.simulation import RetentionPolicy, Simulation
from tests.helpers.metal import metal_device

SIDE = 6.8
SITES = np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
RANDOM = np.random.default_rng(1)
POSITIONS = (SITES * 1.7 + 0.5 + RANDOM.normal(0, 0.05, SITES.shape)).astype(np.float32)
VELOCITIES = RANDOM.normal(0, 0.5, SITES.shape).astype(np.float32)
TERM = LennardJonesPotential(cutoff=2.5)
STABLE, DIVERGING = 1e-3, 1e9
ENSEMBLES = ["nvt", "nvt_blocks", "nose_hoover", "npt", "steered"]


def _session(ensemble, *, dt=STABLE, positions=POSITIONS, term=TERM, **options):
    cell = Cell.cubic(SIDE)
    options = {
        "cell": cell,
        "force_terms": term,
        "thermostat": LangevinThermostat(temperature=1.0, friction=1.0, seed=5),
        "neighbor_manager": NeighborListManager(cell, cutoff=2.5, skin=0.3),
        "dt": dt,
        "sample_interval": 5,
        # No diagnostic step falls inside these runs, so no energy reveals the failure.
        "diagnostic_interval": 1000,
        "retention": RetentionPolicy.strict(max_bytes=1 << 20),
        **options,
    }
    if ensemble == "steered":
        return Simulation.steered(
            positions, VELOCITIES, ligand_indices=[0], direction=[1.0, 0.0, 0.0],
            target_start=0.5, target_velocity=0.1, bias_k=1.0, **options,
        )
    if ensemble == "nvt_blocks":
        options["block_size"] = 4
    if ensemble == "nose_hoover":
        options["thermostat"] = NoseHooverThermostat(temperature=1.0)
    if ensemble == "npt":
        options["barostat"] = MonteCarloBarostat(
            temperature=1.0, pressure=1.0, interval=10, seed=3
        )
        options["molecule_ids"] = np.arange(len(positions))
    return Simulation(positions, VELOCITIES, **options)


class _LostForces:
    """Zero forces at the reference positions and NaN after any step away from them."""

    name = "lost_forces"

    def __init__(self, reference):
        self.reference = reference

    def potential_energy(self, positions, cell=None):
        return mx.sum(positions) * 0.0

    def energy_forces(self, positions, cell=None, pairs=None):
        forces = mx.where(positions == self.reference, 0.0, mx.nan)
        return self.potential_energy(positions), forces


def _assert_nothing_is_published(session):
    assert session.advance_incomplete
    for name in ("state", "frames", "diagnostics"):
        with pytest.raises(RuntimeError, match="incomplete"):
            getattr(session, name)
    for call in (session.summary, session.inspect, session.checkpoint, lambda: session.run(1)):
        with pytest.raises(RuntimeError, match="incomplete"):
            call()
    for fmt in ("npz", "dcd", "checkpoint", "json"):
        target = io.BytesIO()
        with pytest.raises(RuntimeError, match="incomplete"):
            session.export(target, fmt=fmt)
        assert not target.getvalue()


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("ensemble", ENSEMBLES)
def test_diverged_advance_keeps_the_session_locked(ensemble, device, monkeypatch):
    with metal_device(monkeypatch) if device == "gpu" else nullcontext():
        session = _session(ensemble)
        session.run(10)
        before = session.checkpoint()
        # Positions stay finite, so the neighbor list accepts them and only the flag sees it.
        session.set_force_terms([TERM, _LostForces(session.state.positions)])
        with pytest.raises(FloatingPointError, match="not finite at step 11"):
            session.run(1)
        # The step stays at the last committed boundary, as for any failed advance.
        assert session.step == 10
        _assert_nothing_is_published(session)

        manager = NeighborListManager(Cell.cubic(SIDE), cutoff=2.5, skin=0.3)
        restored = Simulation.from_checkpoint(before, force_terms=TERM, neighbor_manager=manager)
        assert restored.run(5).end_step == 15
        assert np.isfinite(np.asarray(restored.state.positions)).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("ensemble", ENSEMBLES)
@pytest.mark.parametrize("parts", [(60,), (35, 25), (0, 60)])
def test_one_flag_per_boundary_joins_an_existing_evaluation(ensemble, device, parts, monkeypatch):
    boundaries = sum(max(1, -(-steps // 25)) for steps in parts)
    with metal_device(monkeypatch) if device == "gpu" else nullcontext():
        session = _session(ensemble)
        read, joined, requested = [], [], []
        original_eval, original_check = mx.eval, md._require_finite_boundary

        def observe_eval(*values):
            joined.append(values)
            return original_eval(*values)

        def observe_check(finite, state):
            assert finite.shape == () and finite.dtype == mx.bool_
            calls = [call for call in joined if any(value is finite for value in call)]
            assert calls
            # Every flag shares an evaluation that already ran at this boundary. Only a
            # deterministic run without steps has none to share.
            if requested[-1] or ensemble != "nose_hoover":
                assert all(len(call) > 1 for call in calls)
            read.append(state.step)
            return original_check(finite, state)

        monkeypatch.setattr(mx, "eval", observe_eval)
        monkeypatch.setattr("mlx_atomistic._session.carry._require_finite_boundary", observe_check)
        for steps in parts:
            requested.append(steps)
            session.run(steps)
        assert len(read) == boundaries
        assert read[-1] == session.step == 60


@pytest.mark.parametrize("ensemble", ENSEMBLES)
def test_zero_step_run_refuses_a_nonfinite_input(ensemble):
    positions = POSITIONS.copy()
    positions[3, 1] = np.nan
    # A neighbor list cannot be built from such coordinates, so use the all-pairs route.
    session = _session(ensemble, positions=positions, neighbor_manager=None)
    with pytest.raises(ValueError, match="checkpoint positions must be finite"):
        session.checkpoint()
    with pytest.raises(FloatingPointError):
        session.run(0)
    _assert_nothing_is_published(session)


@pytest.mark.parametrize("steps", [0, 3])
@pytest.mark.parametrize("ensemble", ["nose_hoover", "npt"])
def test_thermostat_chain_is_checked_without_steps(ensemble, steps):
    for velocity, accepted in ((0.2, True), (float("nan"), False)):
        thermostat = NoseHooverThermostat(temperature=1.0, chain_velocity=velocity)
        # The neighbor list would reject the later positions first, so use all pairs here.
        session = _session(
            "npt" if ensemble == "npt" else "nvt", thermostat=thermostat, neighbor_manager=None
        )
        if accepted:
            assert session.run(steps).end_step == steps
        else:
            with pytest.raises(FloatingPointError):
                session.run(steps)
            assert session.advance_incomplete


@pytest.mark.parametrize("steps", [0, 3])
@pytest.mark.parametrize("ensemble", ["nvt", "npt", "steered"])
def test_simulation_time_must_be_finite(ensemble, steps):
    assert _session(ensemble, initial_time=1.5).run(steps).time == pytest.approx(1.5 + steps * 1e-3)
    session = _session(ensemble, initial_time=float("nan"))
    with pytest.raises(FloatingPointError):
        session.run(steps)
    assert session.advance_incomplete


@pytest.mark.parametrize("ensemble", ["nvt", "npt", "steered"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_masses_are_checked_once_at_setup(ensemble, value):
    masses = np.full(len(POSITIONS), 2.0, dtype=np.float32)
    assert _session(ensemble, masses=masses).run(3).end_step == 3
    masses[4] = value
    with pytest.raises(ValueError, match="masses must"):
        _session(ensemble, masses=masses)


@pytest.mark.parametrize("carried", ["cell", "chain", "work"])
def test_carried_values_count_as_restart_state(carried, monkeypatch):
    """A finite particle state is not enough when a carried scalar is lost."""

    original = md._finite_boundary
    ensemble = {"cell": "npt", "chain": "nose_hoover", "work": "steered"}[carried]
    seen = []

    def lose_carried(state, *values):
        seen.extend(values)
        return original(state, *(value * float("nan") for value in values))

    monkeypatch.setattr(steering if carried == "work" else md, "_finite_boundary", lose_carried)
    session = _session(ensemble)
    with pytest.raises(FloatingPointError):
        session.run(10)
    assert len(seen) == {"cell": 1, "chain": 2, "work": 1}[carried]
    assert session.advance_incomplete and session.step == 0


class _OverflowingEnergy:
    """Finite forces with an energy that a diagnostic cannot represent."""

    name = "overflow"

    def potential_energy(self, positions, cell=None):
        return mx.sum(positions) * 0.0 + mx.inf

    def energy_forces(self, positions, cell=None, pairs=None):
        return self.potential_energy(positions), mx.zeros_like(positions)


def test_nonfinite_energy_with_a_finite_state_stays_a_diagnostic():
    session = _session("nvt", term=[TERM, _OverflowingEnergy()], diagnostic_interval=5)
    summary = session.run(10)
    energy = summary.diagnostics["stats"]["potential_energy"]
    assert energy["nonfinite_count"] == 3 and energy["count"] == 0
    assert summary.diagnostics["stats"]["temperature"]["nonfinite_count"] == 0
    assert np.isfinite(session.checkpoint().positions).all()


@pytest.mark.parametrize(
    "field",
    ["positions", "velocities", "forces", "masses", "cell", "neighbor_reference_positions"],
)
def test_checkpoint_arrays_must_be_finite(field):
    session = _session("nvt")
    session.run(5)
    saved = session.checkpoint()
    values = getattr(saved, field).copy()
    values.flat[0] = np.inf
    broken = replace(saved, **{field: values})
    with pytest.raises(ValueError, match=f"checkpoint {field} must be finite"):
        Simulation.from_checkpoint(broken, force_terms=TERM)


@pytest.mark.parametrize(
    ("ensemble", "section", "name"),
    [("nose_hoover", "thermostat", "chain_velocity"), ("steered", "steering", "accumulated_work")],
)
def test_checkpoint_control_values_must_be_finite(ensemble, section, name):
    session = _session(ensemble)
    session.run(5)
    saved = session.checkpoint()
    _require_finite_checkpoint(saved)
    broken = replace(saved, **{section: {**getattr(saved, section), name: float("nan")}})
    with pytest.raises(ValueError, match=f"checkpoint {section} {name} must be finite"):
        Simulation.from_checkpoint(broken, force_terms=TERM)


@pytest.mark.parametrize(
    ("section", "values", "message"),
    [
        ("state", {"velocities": mx.full(POSITIONS.shape, mx.nan)}, "velocities"),
        ("state", {"time": float("nan")}, "time"),
        ("barostat", {"proposal_volume_step": float("nan")}, "barostat proposal_volume_step"),
        ("barostat", {"proposal_volume_steps": {"x": float("inf")}}, "barostat proposal_volume"),
        ("steering", {"direction": [float("nan"), 0.0, 0.0]}, "steering direction"),
    ],
)
def test_checkpoint_writer_leaves_the_target_empty(section, values, message):
    session = _session("npt")
    session.run(5)
    inputs = {"state": session.state, "barostat": session.checkpoint().barostat, "steering": {}}
    valid, target = io.BytesIO(), io.BytesIO()
    save_simulation_checkpoint(valid, inputs["state"], barostat=inputs["barostat"])
    assert valid.getvalue()
    changed = (
        replace(inputs["state"], **values)
        if section == "state"
        else {**inputs[section], **values}
    )
    inputs[section] = changed
    with pytest.raises(ValueError, match=f"checkpoint {message}"):
        save_simulation_checkpoint(target, inputs.pop("state"), **inputs)
    assert not target.getvalue()


def test_file_from_an_earlier_version_can_be_inspected_but_not_restarted():
    session = _session("nvt")
    session.run(5)
    exported, damaged = io.BytesIO(), io.BytesIO()
    session.export(exported, fmt="checkpoint")
    exported.seek(0)
    with np.load(exported) as data:
        columns = dict(data)
    columns["velocities"] = np.full_like(columns["velocities"], np.nan)
    np.savez(damaged, **columns)
    damaged.seek(0)
    loaded = load_simulation_checkpoint(damaged)
    assert np.isnan(loaded.velocities).all()
    with pytest.raises(ValueError, match="checkpoint velocities must be finite"):
        loaded.state()


class _Wall:
    """An infinite energy for any other cell, so every volume move is rejected."""

    name = "wall"
    supports_npt = True

    def potential_energy(self, positions, cell=None):
        inside = mx.all(cell.matrix == Cell.cubic(SIDE).matrix)
        return mx.sum(positions) * 0.0 + mx.where(inside, 0.0, mx.inf)

    def energy_forces(self, positions, cell=None, pairs=None):
        return self.potential_energy(positions, cell), mx.zeros_like(positions)


def test_infinite_energy_of_a_rejected_proposal_does_not_block_a_restart():
    terms = [TERM, _Wall()]
    continuous, split = (_session("npt", term=terms) for _ in range(2))
    continuous.run(30)
    split.run(20)
    target = io.BytesIO()
    split.export(target, fmt="checkpoint")
    target.seek(0)
    saved = load_simulation_checkpoint(target)
    history = saved.barostat["proposal_history"]
    assert [record["delta_energy"] for record in history] == [float("inf")] * 2
    manager = NeighborListManager(Cell.cubic(SIDE), cutoff=2.5, skin=0.3)
    restored = Simulation.from_checkpoint(saved, force_terms=terms, neighbor_manager=manager)
    restored.run(10)
    np.testing.assert_array_equal(
        np.asarray(restored.state.positions), np.asarray(continuous.state.positions)
    )
    # The recorded value is still part of the boundary identity.
    history[0]["delta_energy"] = float("-inf")
    with pytest.raises(ValueError, match="checksum"):
        Simulation.from_checkpoint(saved, force_terms=terms)


def test_failed_minimization_is_a_diagnostic_and_keeps_the_last_state():
    session = _session("nvt")
    session.run(5)
    before = np.asarray(session.state.positions).copy()
    lost = _LostForces(session.state.positions + 1.0)
    session.set_force_terms([TERM, lost])
    result = session.minimize(max_steps=5)
    assert not result.converged and result.convergence_reason == "non_finite" and result.steps == 0
    shift = Cell.cubic(SIDE).minimum_image(session.state.positions - mx.array(before))
    np.testing.assert_allclose(np.asarray(shift), 0.0, atol=1e-6)


def test_worker_reports_a_diverged_run_as_incomplete():
    session = simulation_from_prepared(synthetic_prepared_system(), temperature=1.0, dt=1e6)
    guard = SimpleNamespace(identity="source", check=lambda: None)
    owner = _Owner(session, guard, "cpu", None)
    command = {
        "op": "run", "identity": "source", "request_id": "one",
        "revision": 0, "step": 0, "steps": 6,
    }
    reply, _ = owner.dispatch(command)
    assert reply["state"] == "incomplete" and reply["error"].startswith("FloatingPointError")
    assert "step" not in reply and "diagnostics" not in reply
    assert owner.dispatch(command)[0] == reply
    retry, _ = owner.dispatch({**command, "request_id": "two", "revision": 1, "step": None})
    assert "incomplete" in retry["error"]


def test_prepared_run_publishes_no_final_artifact(tmp_path):
    captured = {}
    with pytest.raises(FloatingPointError, match="not finite at step 6"):
        run_mlx(
            synthetic_prepared_system(), out=tmp_path / "trajectory.npz",
            checkpoint_out=tmp_path / "restart.npz", steps=6, dt=1e6, temperature=1.0,
            diagnostic_interval=1000, _capture_outputs=captured,
        )
    assert not captured
    assert not list(tmp_path.glob("*.npz"))


@pytest.mark.parametrize("stage", ["heat", "equil", None])
def test_staged_protocol_publishes_only_a_finite_equilibrated_system(stage, monkeypatch):
    published = []
    monkeypatch.setattr(cli, "save_prepared_system", lambda system, path: published.append(system))
    steps = {"heat_steps": 6, "equil_steps": 6} if stage is None else {
        "heat_steps": 0, "equil_steps": 0, f"{stage}_steps": 6,
    }
    config = cli.StagedProtocolConfig(
        minimize_steps=0, production_steps=2, temperature=1.0, require_production=False,
        dt=1e-4 if stage is None else 1e6, **steps,
    )
    prepared = synthetic_prepared_system()
    if stage is None:
        cli.run_staged_protocol(prepared, config=config, equilibrated_out="unused")
        assert len(published) == 1 and np.isfinite(published[0].velocities).all()
        return
    with pytest.raises(FloatingPointError, match="No equilibrated system is written"):
        cli.run_staged_protocol(prepared, config=config, equilibrated_out="unused")
    assert not published


def test_low_level_integrator_still_returns_its_arrays():
    result = simulate_nve(
        POSITIONS, VELOCITIES, cell=Cell.cubic(SIDE), force_terms=TERM,
        config=SimulationConfig(dt=DIVERGING, steps=8),
    )
    assert not np.isfinite(np.asarray(result.final_state.positions)).all()
