"""Exercise diagnostic and checkpoint codecs in memory without advancing MD."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic._session import carry, sinks
from mlx_atomistic._session.retention import BoundedFrameStore, RetentionPolicy
from mlx_atomistic.core import Cell
from mlx_atomistic.io import (
    ScalarLogReporter,
    SimulationCheckpoint,
    StreamingDCDReporter,
    load_simulation_checkpoint,
    read_dcd_frames,
    save_simulation_checkpoint,
)
from mlx_atomistic.md import MonteCarloBarostat, ReporterEvent
from mlx_atomistic.prep.runner import _preflight_trajectory_outputs
from mlx_atomistic.simulation import Simulation


def _session(**kwargs):
    positions = np.array([[0, 0, 0], [1.25, 0, 0]], dtype=np.float32)
    return Simulation(positions, np.zeros_like(positions), **kwargs)


def _event(step):
    return ReporterEvent(
        ensemble="nvt",
        event_type="diagnostic",
        step=step,
        time=step * 0.001,
        state=_session().state,
    )


def test_scalar_csv_rejects_schema_changes_and_appends_after_seek():
    stream = io.StringIO()
    with ScalarLogReporter(stream, file_format="csv") as log:
        log(_event(0))
        with pytest.raises(ValueError, match="include_stage"):
            log.set_stage("prod")
        log(_event(1))
    stream.seek(0)
    with ScalarLogReporter(stream, append=True, file_format="csv") as log:
        log(_event(2))
    with (
        ScalarLogReporter(stream, append=True, file_format="csv", stage="bad") as mismatch,
        pytest.raises(ValueError, match="CSV header"),
    ):
        mismatch(_event(3))
    stream.seek(0)
    assert [row["step"] for row in csv.DictReader(stream)] == ["0", "1", "2"]

    staged = io.StringIO()
    with ScalarLogReporter(staged, file_format="csv", include_stage=True) as log:
        for i, name in enumerate(("heat", "prod")):
            log.set_stage(name)
            log(_event(i))
    staged.seek(0)
    assert [row["stage"] for row in csv.DictReader(staged)] == ["heat", "prod"]


def test_jsonl_nonfinite_scalars_are_null_including_term_energies():
    stream = io.StringIO()
    event = replace(
        _event(1),
        time=float("inf"),
        temperature=mx.array(float("nan")),
        energy_by_term={"bad": mx.array(-float("inf")), "zero": mx.array(0.0)},
    )
    with ScalarLogReporter(stream, file_format="jsonl") as log:
        log(event)
    row = json.loads(stream.getvalue(), parse_constant=pytest.fail)
    assert row["time"] is row["temperature"] is None
    assert row["energy_by_term"] == {"bad": None, "zero": 0.0}


@pytest.mark.parametrize("fmt", ["csv", "jsonl"])
def test_log_append_requires_final_newline_with_bounded_reads(fmt):
    class CheckedLog(io.StringIO):
        def read(self, size=-1):
            assert size == 1
            return super().read(size)

        def readline(self, size=-1):
            assert 0 < size <= 256
            return super().readline(size)

    source = io.StringIO()
    with ScalarLogReporter(source, file_format=fmt) as log:
        log(_event(0))
    original = source.getvalue().rstrip("\r\n")
    stream = CheckedLog(original)
    with (
        ScalarLogReporter(stream, append=True, file_format=fmt) as log,
        pytest.raises(ValueError, match="final newline"),
    ):
        log(_event(1))
    assert stream.getvalue() == original and log.record_count == 0
    stream = CheckedLog(original + "\n")
    with ScalarLogReporter(stream, append=True, file_format=fmt) as log:
        log(_event(1))
    assert len(stream.getvalue().splitlines()) == (3 if fmt == "csv" else 2)


@pytest.mark.parametrize(
    "options",
    [
        {"dt": 1e-60},
        {"dt": 1e60},
        {"dt": True},
        {"istart": -(2**31) - 1},
        {"nsavc": 2**31},
        {"nsavc": 1.5},
        {"n_atoms": 2**29},
    ],
)
def test_dcd_header_limits_are_checked_before_writing(options):
    stream = io.BytesIO()
    with pytest.raises(ValueError):
        StreamingDCDReporter(stream, **options)
    assert not stream.getvalue()


def test_dcd_bad_first_frame_does_not_truncate_existing_path(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("DCD writer touched the target before validating the first frame")

    monkeypatch.setattr(Path, "mkdir", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    coords = np.zeros((2, 3), dtype=np.float32)
    with StreamingDCDReporter(Path("existing.dcd")) as writer:
        for step in (2**31, np.uint64(2**63), 0.25, True):
            with pytest.raises(ValueError, match="step"):
                writer.write_frame(coords, step=step)
        with pytest.raises(ValueError, match="real numeric"):
            writer.write_frame(coords.astype(complex))
        with pytest.raises(ValueError, match="finite"):
            writer.write_frame(np.full_like(coords, 1e100, dtype=np.float64))
        assert writer.frame_count == 0


def test_dcd_signed_overflow_preserves_last_representable_frame():
    maximum = 2**31 - 1
    stream = io.BytesIO()
    coords = np.zeros((2, 3), dtype=np.float32)
    with StreamingDCDReporter(stream, nsavc=1, flush_interval=1) as writer:
        writer.write_frame(coords, step=np.int64(maximum))
        previous = stream.getvalue()
        for step in (None, maximum + 1):
            with pytest.raises(ValueError, match="32-bit"):
                writer.write_frame(coords, step=step)
            assert stream.getvalue() == previous and writer.frame_count == 1
    stream.seek(0)
    assert read_dcd_frames(stream).nstep == maximum
    with StreamingDCDReporter(io.BytesIO()) as writer:
        writer.write_frame(coords, step=-1)
        with pytest.raises(ValueError, match="nsavc"):
            writer.write_frame(coords, step=maximum)


def test_dcd_range_is_checked_for_the_whole_requested_segment():
    with pytest.raises(ValueError, match="final step"):
        _preflight_trajectory_outputs(
            n_atoms=2,
            start_step=2**31 - 1,
            steps=1,
            sample_interval=1,
            diagnostic_interval=1,
            has_cell=False,
            dcd_requested=True,
            npz_requested=False,
            max_trajectory_bytes=None,
        )


def test_live_and_retained_dcd_reject_unrepresentable_box_before_header():
    coords = np.zeros((2, 3), dtype=np.float32)
    invalid = Cell.triclinic([[10, 0.5, 0], [0, 10, 0], [0, 0, 10]])
    stream = io.BytesIO()
    with StreamingDCDReporter(stream) as writer:
        with pytest.raises(ValueError, match="lower triangular"):
            writer.write_frame(coords, cell=invalid, step=0)
        assert stream.tell() == 0
        valid = Cell.triclinic([[10, 0, 0], [0.5, 10, 0], [0, 0, 10]])
        writer.write_frame(coords, cell=valid, step=0)
        with pytest.raises(ValueError, match="lower triangular"):
            writer.write_frame(coords, cell=invalid, step=1)
    stream.seek(0)
    assert read_dcd_frames(stream).n_frames == 1

    frames = BoundedFrameStore(
        n_atoms=2, policy=RetentionPolicy.strict(max_bytes=1024), store_cells=True
    )
    frames.append(positions=coords, step=0, time=0.0, cell=invalid)
    retained = io.BytesIO()
    with pytest.raises(ValueError, match="lower triangular"):
        sinks.export_dcd(retained, frames, dt=0.001)
    assert retained.tell() == 0


def test_checkpoint_estimate_reads_no_mlx_values_or_force_digests(monkeypatch):
    session = _session(cell=Cell.cubic(10), barostat=MonteCarloBarostat())
    coords = np.zeros((2, 3), dtype=np.float32)
    steered = Simulation.steered(
        coords,
        coords,
        ligand_indices=[0],
        direction=[1, 0, 0],
        target_start=1.0,
        target_velocity=1.0,
        bias_k=1.0,
    )

    def forbidden(*args, **kwargs):
        pytest.fail("estimate must not materialize or fingerprint the checkpoint")

    monkeypatch.setattr(Simulation, "checkpoint", forbidden)
    monkeypatch.setattr(carry, "force_terms_identity", forbidden)
    monkeypatch.setattr(mx, "eval", forbidden)
    asarray = np.asarray

    def host_only(value, *args, **kwargs):
        if isinstance(value, mx.array):
            forbidden()
        return asarray(value, *args, **kwargs)

    monkeypatch.setattr(np, "asarray", host_only)
    base = session.estimate_export_bytes("checkpoint")
    assert base.includes_cells and base.atom_count == 2
    assert steered.estimate_export_bytes("ckpt").estimated_bytes > 0
    history = session._carry.segment_carry.proposal_history
    history.append({"note": "x" * 1000})
    assert session.estimate_export_bytes("ckpt").estimated_bytes >= base.estimated_bytes + 1000


def test_checkpoint_export_uses_host_arrays_and_checks_exact_cap(monkeypatch):
    session = _session(cell=Cell.cubic(10))
    checkpoint = replace(
        session.checkpoint(),
        prng_key=np.asarray([7, 99], dtype=np.uint32),
        barostat={"proposal_history": [{"details": "x" * 1024}]},
        steering={"reference_indices": [0, 1]},
        molecule_ids=np.array([0, 1], dtype=np.int32),
        neighbor_reference_positions=np.ones((2, 3), dtype=np.float32),
    )

    def forbidden(*args, **kwargs):
        pytest.fail("host checkpoint was transferred back to MLX")

    monkeypatch.setattr(SimulationCheckpoint, "state", forbidden)
    monkeypatch.setattr(Cell, "orthorhombic", forbidden)
    build = sinks._simulation_checkpoint_payload
    builds = []

    def payload(ckpt):
        arrays = build(ckpt)
        for name in ("positions", "velocities", "forces", "masses"):
            assert arrays[name] is getattr(ckpt, name)
        builds.append(arrays)
        return arrays

    monkeypatch.setattr(sinks, "_simulation_checkpoint_payload", payload)
    stream = io.BytesIO()
    info = sinks.export_checkpoint(stream, checkpoint)
    size = stream.tell()
    assert size == info["written_bytes"]
    assert info["estimated_bytes"] >= sum(col.nbytes for col in builds[0].values())
    with pytest.raises(MemoryError, match="max_bytes"):
        sinks.export_checkpoint(empty := io.BytesIO(), checkpoint, max_bytes=size - 1)
    assert empty.tell() == 0
    capped = io.BytesIO()
    sinks.export_checkpoint(capped, checkpoint, max_bytes=size)
    assert len(builds) == 3
    assert capped.tell() == size
    capped.seek(0)
    actual = load_simulation_checkpoint(capped)
    for name in (
        "positions",
        "velocities",
        "masses",
        "forces",
        "cell",
        "prng_key",
        "molecule_ids",
        "neighbor_reference_positions",
    ):
        np.testing.assert_array_equal(getattr(actual, name), getattr(checkpoint, name))
    assert actual.barostat == checkpoint.barostat
    assert actual.steering == checkpoint.steering
    assert actual.metadata == checkpoint.metadata


def test_runner_checkpoint_keeps_attribution_and_thermostat_defaults():
    session = _session(cell=Cell.cubic(10))
    report = {}
    stream = io.BytesIO()
    save_simulation_checkpoint(
        stream,
        session.state,
        cell=session.cell,
        thermostat={"family": "nose_hoover"},
        runtime_sync_report=report,
        runtime_nonbonded_report=report,
    )
    stream.seek(0)
    checkpoint = load_simulation_checkpoint(stream)
    assert report["runtime_materialization_checkpoint_count"] == 1
    assert checkpoint.thermostat == {"family": "nose_hoover", "deterministic_state": True}
    np.testing.assert_array_equal(checkpoint.cell, [10.0, 10.0, 10.0])
    np.testing.assert_array_equal(checkpoint.positions, np.asarray(session.state.positions))
