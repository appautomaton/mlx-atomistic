"""Exercise bounded NPZ trajectory exports without creating files."""

from __future__ import annotations

import io
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from mlx_atomistic._session import npz, retention, sinks
from mlx_atomistic._session.observation import BoundedDiagnosticSummary
from mlx_atomistic._session.retention import (
    BoundedFrameStore,
    RetentionPolicy,
    frame_record_bytes,
)
from mlx_atomistic.core import Cell
from mlx_atomistic.io import load_npz_trajectory


@pytest.mark.parametrize("policy", [RetentionPolicy.ring, RetentionPolicy.strict])
@pytest.mark.parametrize("supply_cell", [True, False])
def test_imported_fixed_cell_keeps_exact_matrix_without_storing_history(policy, supply_cell):
    from mlx_atomistic.prep._parsing import cell_matrix_from_lengths_angles

    matrix = cell_matrix_from_lengths_angles([10, 11, 12], [90, 90, 90])
    cell = Cell(matrix)
    frames = BoundedFrameStore(n_atoms=2, policy=policy(max_bytes=1024), fixed_cell=cell)
    for i in range(3):
        frames.append(positions=np.zeros((2, 3)), step=i, time=i, cell=cell)
    assert frames.cells().strides[0] == 0
    stream = io.BytesIO()
    sinks.export_npz(
        stream, frames, BoundedDiagnosticSummary(), cell=cell if supply_cell else None
    )
    stream.seek(0)
    with np.load(stream, allow_pickle=False) as payload:
        assert "cell_history" not in payload.files
    stream.seek(0)
    record = load_npz_trajectory(stream)
    assert record.cell_history.strides[0] == 0
    np.testing.assert_array_equal(record.cell_history, np.broadcast_to(matrix, (3, 3, 3)))


def test_direct_append_preserves_changed_box_after_a_broadcast_chunk():
    first, second = Cell.cubic(10), Cell.cubic(11)
    frames = BoundedFrameStore(
        n_atoms=2, policy=RetentionPolicy.ring(max_bytes=512), fixed_cell=first
    )
    for i, cell in enumerate((first, first, second)):
        frames.append(positions=np.zeros((2, 3)), step=i, time=i, cell=cell)
    assert frames.allocated_bytes <= frames.policy.max_bytes
    stream = io.BytesIO()
    sinks.export_npz(stream, frames, BoundedDiagnosticSummary(), cell=second)
    stream.seek(0)
    np.testing.assert_array_equal(load_npz_trajectory(stream).cell_history[:, 0, 0], [10, 10, 11])


def test_npz_strided_views_stream_bounded_c_order_blocks(monkeypatch):
    from zipfile import ZipFile

    monkeypatch.setattr(npz, "_BLOCK_BYTES", 16)
    source = np.arange(9, dtype=np.float32).reshape(3, 3).T
    cells = np.broadcast_to(source, (13, 3, 3))
    writes = []
    original = ZipFile.open

    def observe(archive, *args, **kwargs):
        member = original(archive, *args, **kwargs)
        write = member.write

        def track(data):
            writes.append(len(data))
            return write(data)

        member.write = track
        return member

    stream = io.BytesIO()
    with monkeypatch.context() as patch, ZipFile(stream, "w") as archive:
        patch.setattr(ZipFile, "open", observe)
        npz._write_member(archive, "cell_history", cells.shape, cells.dtype, (cells,))
    assert sum(writes[1:]) == cells.nbytes
    assert max(writes[1:]) <= npz._BLOCK_BYTES
    stream.seek(0)
    with np.load(stream, allow_pickle=False) as payload:
        np.testing.assert_array_equal(payload["cell_history"], cells)


@pytest.mark.parametrize("ring", [False, True])
@pytest.mark.parametrize("velocities", [False, True])
def test_chunked_npz_preserves_retained_rows(monkeypatch, ring, velocities):
    """Both strict chunks and a split ring must export in chronological order."""
    monkeypatch.setattr(retention, "_DEFAULT_STRICT_CHUNK_TARGET_BYTES", 256)
    capacity = 7 if ring else 37
    size = frame_record_bytes(2, retain_velocities=velocities, store_cells=True)
    policy = RetentionPolicy.ring if ring else RetentionPolicy.strict
    frames = BoundedFrameStore(
        n_atoms=2,
        policy=policy(max_bytes=capacity * size, retain_velocities=velocities),
        store_cells=True,
    )
    cell = Cell.cubic(10.0)
    other = Cell.triclinic([[10, 0, 0], [1, 10, 0], [0, 0, 10]])
    positions = np.arange(37 * 6, dtype=np.float32).reshape(37, 2, 3)
    steps = 2**31 + np.arange(37, dtype=np.int64)
    times = 1e6 + np.arange(37, dtype=np.float64) * 1e-6
    for i, pos in enumerate(positions):
        frames.append(
            positions=pos,
            velocities=-pos if velocities else None,
            cell=other if ring and i == 34 else cell,
            step=steps[i],
            time=times[i],
        )
    assert len(list(frames.iter_chunk_views())) >= 2

    def reject(*args, **kwargs):
        raise AssertionError("export must stream retained views without full staging")

    for name in ("positions", "velocities", "times", "steps", "cells"):
        monkeypatch.setattr(frames, name, reject)
    stream = io.BytesIO()
    result = sinks.export_npz(
        stream,
        frames,
        BoundedDiagnosticSummary(),
        symbols=("H", "Cl"),
        cell=cell,
        metadata={"tag": "deterministic"},
        max_bytes=100_000,
    )
    assert result["written_bytes"] == stream.tell()
    stream.seek(0)
    with np.load(stream, allow_pickle=False) as payload:
        assert ("cell_history" in payload.files) == ring
        assert "pressure" not in payload.files
    stream.seek(0)
    record = load_npz_trajectory(stream)
    assert record.symbols == ("H", "Cl")
    assert record.metadata["tag"] == "deterministic"
    assert record.metadata["retention"]["dropped_frames"] == 37 - capacity
    np.testing.assert_array_equal(record.sampled_positions, positions[-capacity:])
    np.testing.assert_array_equal(record.sampled_steps, steps[-capacity:])
    np.testing.assert_array_equal(record.sampled_time, times[-capacity:])
    if velocities:
        np.testing.assert_array_equal(record.sampled_velocities, -positions[-capacity:])
    else:
        assert record.sampled_velocities.shape == (0, 2, 3)
    expected = np.repeat(np.asarray(cell.matrix)[None, ...], capacity, axis=0)
    if ring:
        expected[-3] = np.asarray(other.matrix)
    np.testing.assert_array_equal(record.cell_history, expected)


def test_hard_cap_uses_exact_bytes_before_opening_destination(monkeypatch):
    """An exact cap must succeed even when the nominal uncompressed estimate is larger."""
    frames = BoundedFrameStore(
        n_atoms=2, policy=RetentionPolicy.strict(max_bytes=1024), store_cells=False
    )
    frames.append(positions=np.ones((2, 3), dtype=np.float32), step=1, time=0.125)
    diag = BoundedDiagnosticSummary(max_records=0)
    direct = io.BytesIO()
    info = sinks.export_npz(direct, frames, diag)
    actual = direct.tell()
    assert info["written_bytes"] == actual < info["estimated_bytes"]
    published = []

    @contextmanager
    def capture(path):
        published.append(io.BytesIO())
        yield published[-1]

    monkeypatch.setattr(npz, "_atomic_binary_writer", capture)
    path = Path("never-opened.npz")
    with pytest.raises(MemoryError, match="max_bytes"):
        sinks.export_npz(path, frames, diag, max_bytes=actual - 1)
    assert not published
    for invalid in (-1, True, 1.5):
        with pytest.raises(ValueError, match="max_bytes"):
            sinks.export_npz(path, frames, diag, max_bytes=invalid)
    assert not published
    saved = sinks.export_npz(path, frames, diag, max_bytes=actual)
    assert len(published) == 1 and published[0].tell() == actual == saved["written_bytes"]
    published[0].seek(0)
    assert load_npz_trajectory(published[0]).sampled_steps.tolist() == [1]


class _Pipe:
    """A write-only consumer that does not retain any compressed bytes."""

    def __init__(self):
        self.largest = 0
        self.size = 0

    def write(self, data):
        self.largest = max(self.largest, len(data))
        self.size += len(data)
        return len(data)


def test_large_single_view_uses_bounded_writes_and_no_archive_staging(monkeypatch):
    """Neither a large frame nor a large contiguous ring may become one zlib write."""
    monkeypatch.setattr(npz, "_BLOCK_BYTES", 32 * 1024)
    atoms = 16384
    frames = BoundedFrameStore(
        n_atoms=atoms, policy=RetentionPolicy.ring(max_bytes=1024 * 1024), store_cells=False
    )
    rng = np.random.default_rng(42)
    for i in range(4):
        frames.append(positions=rng.standard_normal((atoms, 3), dtype=np.float32), step=i, time=i)
    assert len(list(frames.iter_chunk_views())) == 1
    pipe = _Pipe()
    result = sinks.export_npz(pipe, frames, BoundedDiagnosticSummary(), max_bytes=1024 * 1024)
    assert pipe.size == result["written_bytes"] > 512 * 1024
    # zlib may batch the current input with a partial deflate block.
    assert 0 < pipe.largest <= 3 * npz._BLOCK_BYTES


def test_append_only_npz_handles_short_writes_and_stops_on_failure():
    """A short write must not truncate a valid archive or mask a terminal failure."""
    frames = BoundedFrameStore(
        n_atoms=2, policy=RetentionPolicy.strict(max_bytes=512), store_cells=False
    )
    coords = np.arange(6, dtype=np.float32).reshape(2, 3)
    frames.append(positions=coords, step=3, time=0.25)
    diag = BoundedDiagnosticSummary()

    class ShortWriter:
        def __init__(self, fail_at=None):
            self.data = io.BytesIO()
            self.fail_at = fail_at
            self.attempts = 0

        def write(self, data):
            self.attempts += 1
            if self.attempts == self.fail_at:
                raise OSError("simulated output failure")
            return self.data.write(data[:17])

    output = ShortWriter()
    info = sinks.export_npz(output, frames, diag)
    assert info["written_bytes"] == output.data.tell()
    output.data.seek(0)
    np.testing.assert_array_equal(load_npz_trajectory(output.data).sampled_positions, coords[None])

    failing = ShortWriter(fail_at=5)
    with pytest.raises(OSError, match="simulated output failure"):
        sinks.export_npz(failing, frames, diag)
    assert failing.attempts == 5


def test_prepared_npz_counts_compressed_metadata_before_opening_path(monkeypatch):
    """Metadata can push a small trajectory well past its preflight estimate."""
    from mlx_atomistic.prep import runner
    from mlx_atomistic.prep.io import synthetic_prepared_system

    published = []

    @contextmanager
    def capture(path):
        published.append(io.BytesIO())
        yield published[-1]

    monkeypatch.setattr(npz, "_atomic_binary_writer", capture)
    prepared = synthetic_prepared_system()
    label = np.random.default_rng(1).bytes(12000).hex()

    def export(limit):
        runner.run_mlx(
            prepared,
            out="in-memory.npz",
            steps=2,
            sample_interval=1,
            minimize_steps=0,
            equilibration_steps=0,
            temperature=1.0,
            max_trajectory_bytes=limit,
            metadata_overrides={"label": label},
        )

    with pytest.raises(MemoryError, match="max_bytes"):
        export(12000)
    assert not published
    export(32000)
    assert len(published) == 1
    stream = published[0]
    assert 12000 < stream.tell() <= 32000
    stream.seek(0)
    record = load_npz_trajectory(stream)
    assert record.metadata["label"] == label
    np.testing.assert_array_equal(record.sampled_steps, [0, 1, 2])


def test_staged_npz_reserves_dcd_bytes_from_shared_limit(monkeypatch):
    from mlx_atomistic.io import StreamingDCDReporter
    from mlx_atomistic.prep import cli
    from mlx_atomistic.prep.io import synthetic_prepared_system

    limit = 32000
    dcd_stream = io.BytesIO()
    npz_stream = io.BytesIO()
    budgets = []
    run = cli.run_mlx

    def capture_budget(*args, **kwargs):
        budgets.append(kwargs["max_trajectory_bytes"])
        return run(*args, **kwargs)

    @contextmanager
    def capture_npz(path):
        yield npz_stream

    def capture_dcd(path, **kwargs):
        return StreamingDCDReporter(dcd_stream, **kwargs)

    monkeypatch.setattr(cli, "run_mlx", capture_budget)
    monkeypatch.setattr(cli, "StreamingDCDReporter", capture_dcd)
    monkeypatch.setattr(npz, "_atomic_binary_writer", capture_npz)
    config = cli.StagedProtocolConfig(
        minimize_steps=0,
        heat_steps=0,
        equil_steps=0,
        production_steps=6,
        sample_interval=2,
        diagnostic_interval=1,
        temperature=1.0,
        require_production=False,
    )
    result = cli.run_staged_protocol(
        synthetic_prepared_system(),
        config=config,
        npz_out="in-memory.npz",
        dcd_out="in-memory.dcd",
        max_trajectory_bytes=limit,
    )
    dcd_size = dcd_stream.getbuffer().nbytes
    assert budgets == [limit - dcd_size]
    assert result.summary["stages"][-1]["dcd_frames"] == 4
    assert 0 < npz_stream.tell() <= limit - dcd_size


def test_checkpoint_accepts_exact_size_and_rejects_one_byte_less():
    from mlx_atomistic.io import load_simulation_checkpoint
    from mlx_atomistic.simulation import Simulation

    coords = np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]], dtype=np.float32)
    sim = Simulation(coords, np.zeros_like(coords))
    sim.run(2)
    full = io.BytesIO()
    size = sim.export(full, fmt="checkpoint")["written_bytes"]
    assert size == full.tell()
    stream = io.BytesIO()
    with pytest.raises(MemoryError, match="max_bytes"):
        sim.export(stream, fmt="checkpoint", max_bytes=size - 1)
    assert stream.tell() == 0
    sim.export(stream, fmt="checkpoint", max_bytes=size)
    assert stream.tell() == size
    stream.seek(0)
    loaded = load_simulation_checkpoint(stream)
    np.testing.assert_array_equal(loaded.prng_key, sim.checkpoint().prng_key)


def test_sparse_record_decompresses_each_array_once(monkeypatch):
    from collections import Counter

    from mlx_atomistic.io import save_npz_trajectory
    from mlx_atomistic.lj import LennardJonesPotential
    from mlx_atomistic.md import SimulationConfig, simulate_nve

    result = simulate_nve(
        np.array([[0, 0, 0], [1.25, 0, 0]], dtype=np.float32),
        np.zeros((2, 3), dtype=np.float32),
        force_terms=LennardJonesPotential(cutoff=None),
        config=SimulationConfig(steps=3, sample_interval=1, pressure_diagnostics=False),
    )
    stream = io.BytesIO()
    save_npz_trajectory(stream, result)
    stream.seek(0)
    reads = Counter()
    original = np.lib.npyio.NpzFile.__getitem__

    def get(self, key):
        reads[key] += 1
        return original(self, key)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", get)
    record = load_npz_trajectory(stream)
    assert not record.pressure_measured and not record.virial_measured
    assert reads["total_energy"] == 1 and max(reads.values()) == 1
