"""Check scientific continuity at prepared MD stage boundaries without writing files."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mlx_atomistic import _admission, md
from mlx_atomistic.forcefields import PositionalRestraintPotential
from mlx_atomistic.prep import cli, runner
from mlx_atomistic.prep.io import synthetic_prepared_system


def _prepared(ensemble):
    prepared = synthetic_prepared_system()
    if ensemble == "npt":
        return replace(
            prepared,
            cell_lengths=np.full(3, 12.0, dtype=np.float32),
            molecule_ids=np.zeros(prepared.atom_count, dtype=np.int32),
        )
    return prepared


@pytest.mark.parametrize("ensemble", ["nvt", "npt"])
def test_equilibrated_export_never_becomes_the_production_input(monkeypatch, ensemble):
    prepared = _prepared(ensemble)
    config = cli.StagedProtocolConfig(
        minimize_steps=0,
        heat_steps=0,
        equil_steps=2,
        production_steps=5,
        sample_interval=2,
        diagnostic_interval=2,
        barostat_interval=2,
        dt=0.001,
        temperature=1.0,
        friction=0.1,
        seed=31,
        ensemble=ensemble,
        require_production=False,
    )
    exports = []
    inputs = []

    def record_export(system, path):
        exports.append((system, path))

    def run_production(system, **kwargs):
        inputs.append(system)
        return runner.run_mlx(system, **kwargs)

    def reject_read(*args, **kwargs):
        pytest.fail("production attempted to reload the exported prepared system")

    monkeypatch.setattr(cli, "save_prepared_system", record_export)
    monkeypatch.setattr(cli, "run_mlx", run_production)
    monkeypatch.setattr(cli, "load_prepared_system", reject_read)
    monkeypatch.setattr(runner, "load_prepared_mlx_artifact", reject_read)
    direct = cli.run_staged_protocol(prepared, config=config, retain_sampled_frames=True)
    assert not exports
    destination = Path("equilibrated")
    exported = cli.run_staged_protocol(
        prepared, config=config, equilibrated_out=destination, retain_sampled_frames=True
    )

    assert len(exports) == 1 and exports[0][1] == destination
    assert len(inputs) == 2 and inputs[1] is exports[0][0]
    assert inputs[1] is not prepared
    assert exported.summary == {**direct.summary, "equilibrated_out": str(destination)}
    left, right = direct.production_result, exported.production_result
    for key in ("sampled_steps", "sampled_time", "sampled_positions", "sampled_velocities"):
        np.testing.assert_array_equal(
            np.asarray(getattr(left, key)), np.asarray(getattr(right, key))
        )
    a, b = direct.checkpoint, exported.checkpoint
    assert a is not None and b is not None
    assert a.metadata["prepared_artifact"] is b.metadata["prepared_artifact"] is None
    assert a.thermostat == b.thermostat
    if ensemble == "npt":
        assert a.barostat["rng_state"] == b.barostat["rng_state"]
        np.testing.assert_array_equal(a.cell, b.cell)
    assert a.prng_key is not None
    np.testing.assert_array_equal(a.prng_key, b.prng_key)


@pytest.mark.parametrize("ids", [[], [0, 1]])
def test_prepared_npt_checks_groups_before_velocities_stages_and_output(monkeypatch, tmp_path, ids):
    source = _prepared("npt")
    prepared = replace(
        source,
        constraints=source.bonds,
        constraint_distance=source.bond_length,
        molecule_ids=np.asarray(ids, dtype=np.int32),
    )
    outputs = dict(topology_out=tmp_path / "view.pdb", thermo_log_out=tmp_path / "thermo.log")

    def unexpected(*args, **kwargs):
        pytest.fail("invalid NPT groups reached velocity initialization or a preparation stage")

    monkeypatch.setattr(runner, "_initialize_system_velocities", unexpected)
    monkeypatch.setattr(cli, "build_mlx_simulation_bundle", unexpected)
    message = "molecule_ids covering all constrained bonds"
    with pytest.raises(ValueError, match=message):
        runner.simulation_from_prepared(prepared, ensemble="npt")
    with pytest.raises(ValueError, match=message):
        runner.run_mlx(
            prepared,
            steps=1,
            protocol_overrides=cli._production_protocol("npt", "isotropic"),
            **outputs,
        )
    with pytest.raises(ValueError, match=message):
        cli.run_staged_protocol(
            prepared,
            config=cli.StagedProtocolConfig(ensemble="npt", require_production=False),
            **outputs,
        )
    assert not list(tmp_path.iterdir())


def test_prepared_npt_checkpoint_resumes_both_random_streams_without_replay(monkeypatch):
    prepared = _prepared("npt")
    monkeypatch.setattr(md, "monotonic", lambda: 0.0)

    def run(steps, checkpoint=None):
        outputs = {}
        result = runner.run_mlx(
            prepared,
            steps=steps,
            seed=31,
            temperature=1.0,
            dt=0.001,
            friction=0.1,
            barostat_interval=2,
            sample_interval=1,
            diagnostic_interval=1,
            minimize_steps=0,
            equilibration_steps=0,
            restraint_k=0.0,
            protocol_overrides={
                "ensemble": "NPT",
                "proof_mode": "short_npt",
                "barostat": "isotropic",
                "npt_barostat": True,
            },
            resume_checkpoint=checkpoint,
            _capture_outputs=outputs,
        )
        return result.final_state, outputs["checkpoint"]

    whole, expected = run(7)
    _, boundary = run(3)
    assert boundary.prng_key is not None
    assert boundary.prng_key.shape == (2,) and boundary.prng_key.dtype == np.uint32

    def no_replay(*args, **kwargs):
        pytest.fail("restoring a live key must not replay earlier Langevin steps")

    monkeypatch.setattr(md, "_advance_prng_key", no_replay)
    # Start the two attempts at the same saved step 3. Check at completed
    # barostat steps 4 and 6 even though the evaluation interval is 25.
    times = iter([0.0, 0.6, 1.1, 5.0, 6.1, 6.9])
    monkeypatch.setattr(md, "monotonic", lambda: next(times))
    original = _admission.admit
    refreshes = []

    def reserve(*args, **kwargs):
        if kwargs.get("refresh"):
            refreshes.append(kwargs)
            if len(refreshes) == 1:
                raise MemoryError("test pressure")
            return 2**30
        return original(*args, **kwargs)

    monkeypatch.setattr(_admission, "admit", reserve)
    with pytest.raises(MemoryError, match="NPT .*step 6 .*test pressure"):
        run(4, boundary)
    resumed, actual = run(4, boundary)
    assert refreshes == [{"refresh": True}] * 2
    assert resumed.step == whole.step == 7
    for key in ("positions", "velocities", "forces"):
        np.testing.assert_array_equal(
            np.asarray(getattr(resumed, key)), np.asarray(getattr(whole, key))
        )
    np.testing.assert_array_equal(actual.cell, expected.cell)
    np.testing.assert_array_equal(actual.prng_key, expected.prng_key)
    assert actual.thermostat == expected.thermostat
    assert actual.barostat["rng_state"] == expected.barostat["rng_state"]
    assert actual.barostat["attempts"] == expected.barostat["attempts"] == 3


@pytest.mark.parametrize(("minimize", "equilibrate"), [(1, 0), (0, 2), (1, 2)])
def test_prepared_nvt_respects_diagnostic_retention_after_preparation(minimize, equilibrate):
    """The setup protocol must not override the production retention policy."""
    prepared = _prepared("nvt")

    def run(**kwargs):
        return runner.run_mlx(
            prepared,
            steps=5,
            sample_interval=2,
            diagnostic_interval=1,
            temperature=1.0,
            minimize_steps=minimize,
            equilibration_steps=equilibrate,
            **kwargs,
        )

    bounded = run()
    full = run(retain_diagnostics=True)
    frames_only = run(retain_diagnostics=False, retain_sampled_frames=True)
    np.testing.assert_array_equal(np.asarray(bounded.diagnostic_steps), [5])
    np.testing.assert_array_equal(np.asarray(frames_only.diagnostic_steps), [5])
    np.testing.assert_array_equal(np.asarray(frames_only.sampled_steps), [0, 2, 4, 5])
    np.testing.assert_array_equal(np.asarray(full.diagnostic_steps), np.arange(6))
    np.testing.assert_array_equal(
        np.asarray(bounded.final_state.positions), np.asarray(full.final_state.positions)
    )


def _npt_tagged():
    prepared = _prepared("npt")
    protocol = {
        "ensemble": "NPT",
        "proof_mode": "short_npt",
        "barostat": "membrane",
        "npt_barostat": True,
        "membrane_barostat": True,
        "center_of_mass_motion": {
            "force": "CMMotionRemover",
            "enabled": True,
            "frequency_steps": 3,
        },
    }
    return replace(prepared, metadata=replace(prepared.metadata, protocol_metadata=protocol))


@pytest.mark.parametrize("stage", ["minimize_steps", "equilibration_steps"])
def test_direct_npt_rejects_preparation_before_startup(stage, monkeypatch):
    monkeypatch.setattr(runner, "build_mlx_system_from_artifact", lambda *a, **kw: pytest.fail())
    with pytest.raises(ValueError, match="run_staged_protocol"):
        runner.run_mlx(_npt_tagged(), **{stage: 1})


def test_npt_metadata_counts_only_executed_dynamics(monkeypatch):
    prepared = _prepared("npt")
    captured = {}

    def save(target, result, **kwargs):
        captured.update(kwargs["metadata"])

    monkeypatch.setattr(runner, "save_npz_trajectory", save)
    runner.run_mlx(
        prepared, steps=1, temperature=1.0, out="intercepted.npz",
        protocol_overrides=cli._production_protocol("npt", "isotropic"),
    )
    assert captured["minimize_steps"] == captured["equilibration_steps"] == 0
    assert captured["integration_steps_per_second"] * captured["elapsed_wall_seconds"] == (
        pytest.approx(1)
    )


def test_staged_nvt_replaces_source_barostat_and_keeps_velocities(monkeypatch):
    prepared = _npt_tagged()
    velocities = np.full_like(prepared.positions, 0.25)
    prepared = replace(prepared, velocities=velocities)
    observed = {}
    real_nvt = cli.simulate_nvt

    def check_eq(positions, initial_velocities, **kwargs):
        np.testing.assert_array_equal(np.asarray(initial_velocities), velocities)
        assert kwargs["config"].center_of_mass_motion_interval == 3
        result = real_nvt(positions, initial_velocities, **kwargs)
        observed["velocities"] = np.asarray(result.final_state.velocities)
        return result

    def check_production(system, **kwargs):
        assert kwargs["rescale_initial_velocities"] is False
        np.testing.assert_array_equal(system.velocities, observed["velocities"])
        return runner.run_mlx(system, **kwargs)

    monkeypatch.setattr(cli, "simulate_nvt", check_eq)
    monkeypatch.setattr(cli, "run_mlx", check_production)
    result = cli.run_staged_protocol(
        prepared,
        config=cli.StagedProtocolConfig(
            minimize_steps=0, heat_steps=0, equil_steps=1, production_steps=0,
            require_production=False, ensemble="nvt", temperature=1.0,
        ),
    )
    resolved = result.checkpoint.metadata["protocol_identity"]["validation_protocol_resolved"]
    assert resolved["ensemble"] == "NVT"
    assert resolved["barostat_mode"] == "none"
    assert result.summary["stages"][-1]["ensemble"] == "nvt"
    assert not result.checkpoint.barostat
    np.testing.assert_array_equal(result.final_prepared.velocities, observed["velocities"])


def test_direct_cli_selects_nvt_over_an_npt_source(monkeypatch):
    prepared = _npt_tagged()

    def run_from_memory(path, **kwargs):
        result = runner.run_mlx(prepared, **kwargs)
        assert not hasattr(result, "barostat_attempts")
        return result

    monkeypatch.setattr(cli, "run_mlx", run_from_memory)
    args = cli.build_parser().parse_args(
        ["run", "in-memory", "--ensemble", "nvt", "--steps", "0", "--allow-nonproduction"]
    )
    monkeypatch.setattr(cli, "_select_device", lambda *args: None)
    assert cli._cmd_run(args)["ensemble"] == "nvt"


def test_resume_rejects_existing_xtc_before_loading_checkpoint(monkeypatch):
    existing = Path("existing.xtc")
    exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda p: p == existing or exists(p))
    monkeypatch.setattr(runner, "load_simulation_checkpoint", lambda *args: pytest.fail())
    with pytest.raises(ValueError, match="overwrite existing xtc_out"):
        runner.run_mlx(_prepared("nvt"), resume_checkpoint="resume.npz", xtc_out=existing)


def test_source_nvt_stage_checkpoint_resumes_with_its_constraint_limit():
    prepared = _prepared("nvt")
    prepared = replace(
        prepared, constraints=prepared.bonds, constraint_distance=prepared.bond_length
    )
    config = cli.StagedProtocolConfig(
        minimize_steps=0, heat_steps=0, equil_steps=0, production_steps=1,
        temperature=1.0, require_production=False,
    )
    staged = cli.run_staged_protocol(prepared, config=config)
    assert staged.checkpoint.metadata["protocol_identity"]["kind"] == "source"
    options = dict(
        steps=0, dt=config.dt, seed=config.seed + 1000, temperature=config.temperature,
        restraint_k=0.0, resume_checkpoint=staged.checkpoint,
    )
    resumed = runner.run_mlx(prepared, **options)
    assert resumed.final_state.step == 1
    with pytest.raises(ValueError, match="force identity"):
        runner.run_mlx(prepared, constraint_max_iterations=4, **options)


@pytest.mark.parametrize("initial", [0.0, 1e-12, 0.1])
def test_explicit_velocity_boundary_never_seeds_or_rescales(initial, monkeypatch):
    prepared = _prepared("nvt")
    prepared = replace(prepared, velocities=np.full_like(prepared.velocities, initial))
    monkeypatch.setattr(runner, "_initialize_system_velocities", lambda *a, **kw: pytest.fail())
    result = runner.run_mlx(
        prepared, steps=0, minimize_steps=0, equilibration_steps=0,
        rescale_initial_velocities=False,
    )
    np.testing.assert_array_equal(result.final_state.velocities, prepared.velocities)


@pytest.mark.parametrize("restraint_k", [0.0, 5.0])
def test_heated_molecule_across_a_face_enters_npt_whole(monkeypatch, restraint_k):
    prepared = _prepared("npt")
    positions = np.asarray(prepared.positions)
    # Heating wraps each atom, which splits the molecule at the x face.
    positions = (positions - positions.mean(axis=0) + [0.0, 6.0, 6.0]).astype(np.float32)
    prepared = replace(
        prepared,
        positions=positions,
        reference_positions=positions.copy(),
        restraint_mask=np.ones(prepared.atom_count, dtype=bool),
    )
    extents = {"input": [], "move": []}
    restraint_energies = []
    simulate_npt, attempt = cli.simulate_npt, md._attempt_barostat_move

    def record_input(coordinates, velocities, **kwargs):
        extents["input"].append(np.ptp(np.asarray(coordinates)[:, 0]))
        return simulate_npt(coordinates, velocities, **kwargs)

    def record_move(state, terms, cell, **kwargs):
        extents["move"].append(np.ptp(np.asarray(state.positions)[:, 0]))
        restraint_energies.extend(
            float(term.potential_energy(state.positions, cell))
            for term in terms
            if isinstance(term, PositionalRestraintPotential)
        )
        return attempt(state, terms, cell, **kwargs)

    monkeypatch.setattr(cli, "simulate_npt", record_input)
    monkeypatch.setattr(md, "_attempt_barostat_move", record_move)
    cli.run_staged_protocol(
        prepared,
        config=cli.StagedProtocolConfig(
            ensemble="npt",
            minimize_steps=0,
            heat_steps=2,
            equil_steps=4,
            production_steps=0,
            barostat_interval=2,
            sample_interval=2,
            diagnostic_interval=2,
            restraint_k=restraint_k,
            temperature=1.0,
            dt=1e-4,
            require_production=False,
        ),
    )
    assert extents["input"][0] > 6.0
    assert extents["move"] and max(extents["move"]) < 2.0
    # Atoms barely move in four steps. A lost image would cost k * 12**2 / 2 = 360.
    # The protocol releases the restraints before its last volume moves.
    assert bool(restraint_energies) == (restraint_k > 0.0)
    assert all(energy < 0.01 for energy in restraint_energies)
