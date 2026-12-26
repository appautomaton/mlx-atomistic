"""Check scientific continuity at prepared MD stage boundaries without writing files."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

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


def test_prepared_npt_checkpoint_resumes_both_random_streams_without_replay(monkeypatch):
    import mlx_atomistic.md as md

    prepared = _prepared("npt")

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
    resumed, actual = run(4, boundary)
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
