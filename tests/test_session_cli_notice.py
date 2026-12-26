"""Exercise CLI export estimates before any output is opened."""

from __future__ import annotations

import io
import json

import pytest

from mlx_atomistic.io import StreamingDCDReporter
from mlx_atomistic.prep import cli, runner, synthetic_prepared_system


@pytest.fixture
def prepared(monkeypatch):
    system = synthetic_prepared_system()
    monkeypatch.setattr(cli, "load_prepared_system", lambda path: system)
    monkeypatch.setattr(
        runner,
        "load_prepared_mlx_artifact",
        lambda *a, **kw: runner._artifact_from_prepared_system(system, require_production=False),
    )
    return system


def _command(staged, steps=6):
    return [
        "--json",
        "run",
        "fixture",
        "--allow-nonproduction",
        "--steps",
        str(steps),
        "--temperature",
        "1",
        "--sample-interval",
        "2",
        "--diagnostic-interval",
        "1",
        *(
            ["--staged", "--equil-steps", "0", "--heat-steps", "0", "--minimize-steps", "0"]
            if staged
            else []
        ),
    ]


@pytest.mark.parametrize("staged", [False, True])
def test_only_explicit_trajectories_announce_one_plan_before_open(
    staged, prepared, monkeypatch, capsys
):
    stream = io.BytesIO()
    notices = []

    def dcd(path, **kwargs):
        notices.append(capsys.readouterr().err)
        return StreamingDCDReporter(stream, **kwargs)

    for module in (runner, cli):
        monkeypatch.setattr(module, "StreamingDCDReporter", dcd)
    monkeypatch.setattr(runner, "_save_trajectory", lambda *a, **kw: None)
    assert cli.main(_command(staged)) == 0
    assert not capsys.readouterr().err
    assert cli.main(_command(staged) + ["--dcd-out", "out.dcd", "--out", "out.npz"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)
    assert captured.err == "" and len(notices) == 1
    notice = notices[0]
    assert notice.count("Trajectory:") == 1
    assert f"4 frames x {prepared.atom_count} atoms" in notice
    assert f"DCD {len(stream.getvalue()):,} bytes" in notice
    assert "NPZ ~" in notice and "before compression" in notice
    assert "velocities and diagnostics" in notice


@pytest.mark.parametrize("staged", [False, True])
def test_irregular_dcd_rejected_before_opening_outputs(staged, prepared, monkeypatch):
    def forbidden(*a, **kw):
        pytest.fail("opened an output before checking DCD sampling")

    for module in (runner, cli):
        monkeypatch.setattr(module, "StreamingDCDReporter", forbidden)
        monkeypatch.setattr(module, "write_view_pdb", forbidden)
    with pytest.raises(ValueError, match="uniform step spacing"):
        cli.main(
            _command(staged, steps=5) + ["--dcd-out", "out.dcd", "--topology-out", "view.pdb"]
        )
    with pytest.raises(ValueError, match="uniform step spacing"):
        runner.run_mlx(prepared, steps=5, sample_interval=2, dcd_out="out.dcd")


@pytest.mark.parametrize("staged", [False, True])
def test_rejected_output_does_not_open_any_sink_or_leak_notice_to_python(
    staged, prepared, monkeypatch, capsys
):
    def forbidden(*a, **kw):
        pytest.fail("opened a sink before checking the byte limit")

    for module in (runner, cli):
        monkeypatch.setattr(module, "StreamingDCDReporter", forbidden)
    with pytest.raises(MemoryError, match="max_trajectory_bytes"):
        cli.main(_command(staged) + ["--dcd-out", "out.dcd", "--max-trajectory-bytes", "1"])
    assert capsys.readouterr().err.count("Trajectory:") == 1
    with pytest.raises(MemoryError, match="max_trajectory_bytes"):
        runner.run_mlx(prepared, steps=5, dcd_out="out.dcd", max_trajectory_bytes=1)
    assert not capsys.readouterr().err
