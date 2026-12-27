"""CPU and opt-in Metal checks of the real POSIX handoff, without trajectory files."""

from __future__ import annotations

import gc
import inspect
import json
import mmap
import os
import stat
import struct
import subprocess
import sys
import weakref
from dataclasses import replace
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.shared as shared
from mlx_atomistic.core import Cell
from mlx_atomistic.lj import LennardJonesPotential
from mlx_atomistic.md import LangevinThermostat, ReporterEvent, SimulationState
from mlx_atomistic.shared import SharedTrajectoryReader, SharedTrajectoryRing
from mlx_atomistic.simulation import Simulation

_BUDGET = 16 * mmap.PAGESIZE


def _guard(event, args):
    if (
        event == "open"
        and args[2] & (os.O_RDWR | os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        and (not isinstance(args[0], int) or not stat.S_ISFIFO(os.fstat(args[0]).st_mode))
    ):
        raise AssertionError(f"unexpected file write {args[0]}")
    if event in {"os.mkdir", "os.rename", "os.remove"}:
        raise AssertionError(f"unexpected {event}")


_GUARD = "import os, stat, sys\n" + inspect.getsource(_guard) + "sys.addaudithook(_guard)\n"


@pytest.fixture(scope="module", autouse=True)
def _no_files():
    active = True
    violations = []

    def hook(event, args):
        if active:
            try:
                _guard(event, args)
            except AssertionError as error:
                violations.append(str(error))
                raise

    sys.addaudithook(hook)
    try:
        yield
    finally:
        active = False
    assert violations == []


def _sample(step=0, *, cell=None):
    positions = mx.array([[0.0, 0.0, 0.0], [2.0 + step, 0.0, 0.0]])
    state = SimulationState(
        positions, -positions, mx.ones((2,)), mx.zeros_like(positions), step, step * 0.125
    )
    return ReporterEvent("nvt", "sample", step, state.time, state, cell=cell)


def _ring(**options):
    return SharedTrajectoryRing(2, max_bytes=_BUDGET, **{"slots": 1, **options})


def _reader(ring, *, timeout=5.0):
    with ring.reader_fds() as fds:
        return SharedTrajectoryReader(
            ring.descriptor, fds=tuple(map(os.dup, fds)), max_bytes=_BUDGET, timeout=timeout
        )


def _assert_closed(fds):
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)


def _assert_unlinked(ring):
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=json.loads(ring.descriptor)["name"], track=False)


def test_live_simulation_one_host_assignment_per_selected_field(monkeypatch):
    coords = np.array([[1, 1, 1], [3, 1, 1]], dtype=np.float32)
    cell = Cell([[10.0, 0.0, 0.0], [1.0, 9.0, 0.0], [2.0, 1.0, 8.0]])
    sim = Simulation(
        coords,
        np.zeros_like(coords),
        force_terms=LennardJonesPotential(cutoff=None),
        cell=cell,
        sample_interval=2,
        diagnostic_interval=1,
    )
    copies = []
    copyto = np.copyto

    def count_copy(dst, src, **kwargs):
        if isinstance(dst.base, mmap.mmap):
            assert kwargs == {"casting": "no"} and not src.flags.owndata
            copies.append((dst.shape, dst.ctypes.data, src.ctypes.data))
        return copyto(dst, src, **kwargs)

    monkeypatch.setattr(np, "copyto", count_copy)
    with (
        _ring(
            slots=2,
            velocities=True,
            readers=2,
            measurements={"sum_x": lambda event: mx.sum(event.state.positions[:, 0])},
        ) as ring,
        _reader(ring) as first,
        _reader(ring) as second,
    ):
        ring.wait_for_readers()
        sim.attach_sink(ring)
        sim.run(1)
        result = sim.run(1)
        sim.detach_sink(ring)
        assert result.retained_bytes == result.retained_frames == 0
        assert len(copies) == 6
        assert all(dst % mmap.PAGESIZE == 0 and dst != src for _, dst, src in copies)
        for reader in (first, second):
            for step in (0, 2):
                with reader.read() as frame:
                    assert frame.step == step and frame.time == step * sim.dt
                    assert not frame.positions.flags.writeable
                    with pytest.raises(ValueError, match="WRITEABLE"):
                        frame.positions.setflags(write=True)
                    assert frame.positions.dtype == np.float32
                    expected = coords if step == 0 else np.asarray(sim.state.positions)
                    speeds = (
                        np.zeros_like(coords) if step == 0 else np.asarray(sim.state.velocities)
                    )
                    np.testing.assert_array_equal(frame.positions, expected)
                    np.testing.assert_array_equal(frame.velocities, speeds)
                    np.testing.assert_array_equal(frame.cell, np.asarray(cell.matrix))
                    assert frame.scalars == {"sum_x": float(expected[:, 0].sum())}
        ring.finish()
        assert first.read() is None and second.read() is None
    _assert_unlinked(ring)


def test_one_slot_reuse_requires_both_acks_and_no_live_views():
    with _ring(readers=2) as ring, _reader(ring) as first, _reader(ring) as second:
        ring.wait_for_readers()
        ring(_sample())
        with first.read() as current:
            assert current.velocities is None and current.cell is None
            with pytest.raises(ValueError, match="unavailable"):
                current.mlx("velocities")
            address = current.positions.ctypes.data
        held = second.read()
        escaped = held.positions[1:]
        with pytest.raises(BufferError, match="still live"):
            held.release()
        with pytest.raises(RuntimeError, match="current frame"):
            second.read()
        assert escaped[0, 0] == 2
        del escaped
        held.release()
        held.release()
        with pytest.raises(RuntimeError, match="ended"):
            _ = held.positions
        ring(_sample(1))
        with first.read() as current, second.read() as other:
            assert current.positions.ctypes.data == address
            assert current.positions[1, 0] == other.positions[1, 0] == 3
        ring.finish()
        assert first.read() is second.read() is None


def test_lazy_graph_requires_evaluation_and_sync_before_ack(monkeypatch):
    with _ring() as ring, _reader(ring) as reader:
        ring.wait_for_readers()
        ring(_sample())
        frame = reader.read()
        try:
            x = frame.mlx()
        except NotImplementedError:
            if sys.platform == "linux":
                pytest.skip("This Linux MLX build cannot borrow a DLPack buffer")
            raise
        assert np.asarray(x).ctypes.data == frame.positions.ctypes.data
        lazy = mx.sum(x)
        del x
        with pytest.raises(BufferError, match="lazy MLX"):
            frame.release()
        order = []
        original_sync, original_ack = mx.synchronize, reader._ack

        def sync(stream):
            assert stream == mx.default_stream(mx.cpu)
            original_sync(stream)
            order.append("sync")

        def ack(sequence):
            order.append("ack")
            original_ack(sequence)

        monkeypatch.setattr(mx, "synchronize", sync)
        monkeypatch.setattr(reader, "_ack", ack)
        frame.release(lazy)
        assert order == ["sync", "ack"]
        ring(_sample(1))
        assert float(lazy) == 2.0
        reader.read().release()
        ring.finish()


def test_backpressure_timeout_aborts_without_overwriting_reader():
    with _ring(readers=2, timeout=0.1) as ring, _reader(ring) as fast, _reader(ring) as slow:
        ring.wait_for_readers()
        ring(_sample())
        fast.read().release()
        frame = slow.read()
        alias = frame.positions
        with pytest.raises(TimeoutError):
            ring(_sample(1))
        _assert_unlinked(ring)
        with pytest.raises(RuntimeError, match="closed"):
            ring(_sample(2))
        slow.close()
        del frame
        assert alias[1, 0] == 2
        with pytest.raises(ConnectionError):
            fast.read()


@pytest.mark.parametrize("cause", ["stalled", "exited"])
def test_reader_failure_locks_the_session_but_not_an_earlier_checkpoint(cause):
    term = LennardJonesPotential(cutoff=2.5)
    positions = np.array([[0.0, 0.0, 0.0], [1.3, 0.0, 0.0]], dtype=np.float32)

    def session():
        return Simulation(
            positions, np.zeros_like(positions), force_terms=term, dt=1e-3, sample_interval=1,
            thermostat=LangevinThermostat(temperature=1.0, friction=1.0, seed=11),
        )

    continuous, live = session(), session()
    continuous.run(8)
    live.run(3)
    saved = live.checkpoint()
    with _ring(timeout=0.1) as ring, _reader(ring) as reader:
        ring.wait_for_readers()
        live.attach_sink(ring)
        if cause == "exited":
            reader.close()
        with pytest.raises(TimeoutError if cause == "stalled" else ConnectionError):
            live.run(5)
        live.detach_sink(ring)
    # A free ring does not reopen the session. Only the earlier checkpoint continues.
    for blocked in (lambda: live.run(1), live.checkpoint, live.summary):
        with pytest.raises(RuntimeError, match="incomplete"):
            blocked()
    restored = Simulation.from_checkpoint(saved, force_terms=term)
    restored.run(5)
    np.testing.assert_array_equal(
        np.asarray(restored.state.positions), np.asarray(continuous.state.positions)
    )


def test_disconnect_and_invalid_ack_are_never_treated_as_release():
    for ack in (None, 2):
        with _ring() as ring, _reader(ring) as reader:
            ring.wait_for_readers()
            ring(_sample())
            held = reader.read()
            if ack is None:
                reader.close()
            else:
                os.write(reader._outgoing, struct.pack("!Q", ack))
            with pytest.raises(ConnectionError):
                ring.finish()
            assert held.positions[1, 0] == 2
            _assert_unlinked(ring)


def test_partial_join_is_bounded_and_publisher_generation_is_checked():
    for hello, error in [(b"0", TimeoutError), (b"?" * 32, ConnectionError)]:
        with _ring(timeout=0.1) as ring:
            with ring.reader_fds() as fds:
                outgoing = os.dup(fds[1])
            try:
                os.write(outgoing, hello)
                with pytest.raises(error):
                    ring.wait_for_readers()
                _assert_unlinked(ring)
            finally:
                os.close(outgoing)


def test_short_control_writes_complete_and_cleanup_closes_every_pipe(monkeypatch):
    with _ring() as ring, _reader(ring) as reader:
        ring.wait_for_readers()
        ack, notify = ring._peers[0]
        endpoints = (ack, notify, reader._incoming, reader._outgoing)
        assert not any(map(os.get_blocking, endpoints))
        original_write = os.write
        sizes = []

        def short_write(fd, data):
            if fd in endpoints:
                sizes.append(len(data))
                data = data[:3]
            return original_write(fd, data)

        monkeypatch.setattr(os, "write", short_write)
        ring(_sample())
        reader.read().release()
        ring.finish()
        assert reader.read() is None
        assert sizes == [8, 5, 2] * 3
        _assert_closed(endpoints)


def test_full_pipe_and_failed_launch_abort_and_release_descriptors():
    with _ring(timeout=0.05) as ring, _reader(ring) as reader:
        ring.wait_for_readers()
        ack, notify = ring._peers[0]
        assert not os.get_blocking(notify)
        block = bytes(65536)
        with pytest.raises(BlockingIOError):
            while os.write(notify, block):
                pass
        with pytest.raises(TimeoutError):
            ring(_sample())
        _assert_closed((ack, notify))
        reader.close()
        _assert_unlinked(ring)

    with _ring() as ring:
        with pytest.raises(OSError, match="launch failed"), ring.reader_fds() as fds:
            publisher_fds = ring._peers[0]
            raise OSError("launch failed")
        _assert_closed((*fds, *publisher_fds))
        _assert_unlinked(ring)


def test_reader_timeout_closes_without_fabricating_an_end_marker():
    with (
        _ring() as ring,
        _reader(ring, timeout=0.05) as reader,
    ):
        ring.wait_for_readers()
        with pytest.raises(TimeoutError):
            reader.read()
        with pytest.raises(RuntimeError, match="closed"):
            reader.read()


def test_rounded_budget_rejected_before_mapping(monkeypatch):
    page = mmap.PAGESIZE
    n_atoms = page // 12 + 1
    required = SharedTrajectoryRing.required_bytes(n_atoms, slots=2, velocities=True)
    assert required == page * (1 + 2 * (1 + 2 * 2))
    grants = []
    monkeypatch.setattr(
        shared._admission, "admit", lambda *, additional_bytes: grants.append(additional_bytes)
    )
    with SharedTrajectoryRing(n_atoms, slots=2, velocities=True, max_bytes=required) as ring:
        assert ring.allocated_bytes == required
        assert grants == [required]

        def forbidden(*args, **kwargs):
            pytest.fail("mapping attempted before budget validation")

        monkeypatch.setattr(shared, "SharedMemory", forbidden)
        monkeypatch.setattr(shared, "_Attachment", forbidden)
        with pytest.raises(MemoryError):
            SharedTrajectoryRing(n_atoms, slots=2, velocities=True, max_bytes=required - 1)
        assert grants == [required]
        with ring.reader_fds() as fds:
            inherited = tuple(map(os.dup, fds))
            with pytest.raises(MemoryError):
                SharedTrajectoryReader(ring.descriptor, fds=inherited, max_bytes=required - 1)
            _assert_closed(inherited)
        for invalid in (0, -1, True, float("inf"), 1.0):
            with pytest.raises(ValueError):
                SharedTrajectoryRing(1, slots=1, max_bytes=invalid)
            with pytest.raises(ValueError):
                SharedTrajectoryRing(invalid, slots=1, max_bytes=required)
        with pytest.raises(RuntimeError, match="POSIX"):
            monkeypatch.setattr(sys, "platform", "win32")
            _ring()


def test_layout_generation_and_size_are_bound_to_the_publisher():
    with _ring() as ring, ring.reader_fds() as fds:
        for change in (
            {"n_atoms": 3},
            {"slots": 2},
            {"velocities": True},
            {"dtype": "float16"},
            {"version": 0},
            {"generation": "a" * 32},
            {"scalar_names": ["stale"]},
        ):
            data = json.loads(ring.descriptor) | change
            wrong = json.dumps(data, sort_keys=True, separators=(",", ":"))
            inherited = tuple(map(os.dup, fds))
            with pytest.raises(ValueError):
                SharedTrajectoryReader(wrong, fds=inherited, max_bytes=_BUDGET)
            _assert_closed(inherited)
        with SharedTrajectoryReader(
            ring.descriptor, fds=tuple(map(os.dup, fds)), max_bytes=_BUDGET
        ) as reader:
            ring.wait_for_readers()
            ring.finish()
            assert reader.read() is None
    _assert_unlinked(ring)


def _record_shm_calls(monkeypatch):
    """Record the descriptors opened and the names unlinked, and keep the real effects."""
    # Imported here because the module does not exist on Windows.
    import _posixshmem

    opened, unlinked = [], []
    real_open, real_unlink = _posixshmem.shm_open, _posixshmem.shm_unlink

    def shm_open(*args, **kwargs):
        opened.append(real_open(*args, **kwargs))
        return opened[-1]

    def shm_unlink(name):
        unlinked.append(name)
        real_unlink(name)

    monkeypatch.setattr(_posixshmem, "shm_open", shm_open)
    monkeypatch.setattr(_posixshmem, "shm_unlink", shm_unlink)
    return opened, unlinked


@pytest.mark.parametrize("failing", ["fstat", "mmap"])
def test_failed_attach_leaves_the_publisher_usable_and_unlinked_once(monkeypatch, failing):
    # CPython 3.13 SharedMemory unlinks the name when an attach fails, even with track=False.
    real_fstat = os.fstat

    def fail_fstat(fd):
        if stat.S_ISFIFO(real_fstat(fd).st_mode):
            return real_fstat(fd)
        raise OSError("injected fstat failure")

    def fail_mmap(*args, **kwargs):
        raise OSError("injected mmap failure")

    with _ring() as ring:
        opened, unlinked = _record_shm_calls(monkeypatch)
        with ring.reader_fds() as fds:
            inherited = tuple(map(os.dup, fds))
            with monkeypatch.context() as patch:
                if failing == "fstat":
                    patch.setattr(os, "fstat", fail_fstat)
                else:
                    patch.setattr(mmap, "mmap", fail_mmap)
                with pytest.raises(OSError, match=f"injected {failing} failure"):
                    SharedTrajectoryReader(ring.descriptor, fds=inherited, max_bytes=_BUDGET)
            assert unlinked == [] and len(opened) == 1
            _assert_closed((*inherited, *opened))
            reader = SharedTrajectoryReader(
                ring.descriptor, fds=tuple(map(os.dup, fds)), max_bytes=_BUDGET
            )
        with reader:
            ring.wait_for_readers()
            ring(_sample())
            with reader.read() as frame:
                assert frame.positions[1, 0] == 2
            ring.finish()
            assert reader.read() is None
    ring.close()
    assert unlinked == ["/" + json.loads(ring.descriptor)["name"]]
    _assert_unlinked(ring)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"st_size": 2**40}, ValueError),
        ({"st_size": 0}, ValueError),
        ({"st_uid": os.geteuid() + 1}, PermissionError),
        ({"st_mode": 0o640}, PermissionError),
    ],
)
def test_unexpected_segment_is_rejected_before_mapping(monkeypatch, change, error):
    real_fstat = os.fstat

    def fstat(fd):
        info = real_fstat(fd)
        if stat.S_ISFIFO(info.st_mode):
            return info
        fields = {name: getattr(info, name) for name in ("st_size", "st_uid", "st_mode")}
        return SimpleNamespace(**{**fields, **change})

    with _ring() as ring, ring.reader_fds() as fds:
        opened, unlinked = _record_shm_calls(monkeypatch)
        inherited = tuple(map(os.dup, fds))
        with monkeypatch.context() as patch:
            patch.setattr(os, "fstat", fstat)
            patch.setattr(mmap, "mmap", lambda *_, **__: pytest.fail("segment was mapped"))
            with pytest.raises(error):
                SharedTrajectoryReader(ring.descriptor, fds=inherited, max_bytes=_BUDGET)
        assert unlinked == [] and len(opened) == 1
        _assert_closed((*inherited, *opened))


def test_bad_fields_abort_and_dlpack_copies_are_rejected(monkeypatch):
    sample = _sample()
    for bad in (mx.zeros((2, 2)), mx.zeros((2, 3), dtype=mx.float16)):
        with _ring() as ring, _reader(ring) as reader:
            ring.wait_for_readers()
            with pytest.raises(ValueError, match="float32 positions"):
                ring(replace(sample, state=replace(sample.state, positions=bad)))
            with pytest.raises(ConnectionError):
                reader.read()

    def copying(array, *, copy):
        assert copy is False
        return mx.array(array.copy())

    with _ring() as ring, _reader(ring) as reader:
        ring.wait_for_readers()
        ring(sample)
        monkeypatch.setattr(mx, "from_dlpack", copying, raising=False)
        with reader.read() as frame, pytest.raises(RuntimeError, match="shared storage"):
            frame.mlx()
        ring.finish()


def test_numpy_survives_unsupported_mlx_without_copy_fallback(monkeypatch):
    def unsupported(array, *, copy):
        assert copy is False
        raise BufferError("no alias support")

    monkeypatch.setattr(mx, "from_dlpack", unsupported, raising=False)
    with _ring() as ring, _reader(ring) as reader:
        ring.wait_for_readers()
        ring(_sample())
        with reader.read() as frame:
            with pytest.raises(NotImplementedError, match="DLPack"):
                frame.mlx()
            assert frame.positions[1, 0] == 2
        ring.finish()


def test_aborting_does_not_unmap_exported_views():
    with _ring() as ring, _reader(ring) as reader:
        ring.wait_for_readers()
        ring(_sample())
        frame = reader.read()
        retained = np.frombuffer(frame.positions, dtype=np.float32)
        with pytest.raises(BufferError, match="still live"):
            frame.release()
        reader.close()
        ring.close()
        _assert_unlinked(ring)
        del frame
        assert retained[3] == 2.0
        with pytest.raises(ValueError, match="WRITEABLE"):
            retained.setflags(write=True)


def test_join_must_complete_before_publish_or_finish():
    with _ring() as ring:
        with pytest.raises(RuntimeError, match="wait_for_readers"):
            ring(_sample())
        with pytest.raises(RuntimeError, match="before all readers"):
            ring.finish()
        _assert_unlinked(ring)


_CHILD = (
    _GUARD
    + """
import mlx.core as mx
import numpy as np
from mlx_atomistic.shared import SharedTrajectoryReader
from mlx_atomistic.lj import LennardJonesPotential

device = mx.gpu if sys.argv[1] == "gpu" else mx.cpu
mx.set_default_device(mx.Device(device, 0))
assert mx.default_stream(mx.default_device()).device == device
fds = tuple(map(int, sys.argv[2:]))
with SharedTrajectoryReader(
    sys.stdin.readline().strip(), fds=fds, max_bytes=2**20, timeout=10
) as reader:
    assert not any(map(os.get_inheritable, fds))
    for step in (0, 1):
        with reader.read() as frame:
            if sys.argv[1] == "crash":
                os._exit(7)
            assert frame.step == step and frame.time == step * 0.125
            assert frame.scalars == {"sum_x": step + 2}
            assert frame.positions[1, 0] == step + 2
            assert frame.velocities[1, 0] == -step - 2
            assert np.array_equal(frame.cell, np.eye(3) * 12)
            try:
                for field in ("positions", "velocities", "cell"):
                    alias = frame.mlx(field)
                    assert np.asarray(alias).ctypes.data == getattr(frame, field).ctypes.data
                    del alias
            except NotImplementedError:
                if sys.platform == "linux" and device == mx.cpu:
                    continue
                raise
            if device == mx.gpu:
                from mlx_atomistic.metal_kernels import fused_lj_forces
                assert mx.metal.is_available()
                energy, forces = fused_lj_forces(
                    frame.mlx(), mx.array([[0, 1]]), mx.diag(frame.mlx("cell")),
                    epsilon=1.0, sigma=1.0, cutoff=5.0, shift=False,
                )
            else:
                energy, forces = LennardJonesPotential(cutoff=None).energy_forces(frame.mlx())
            frame.release(energy, forces)
            r = float(2 + step)
            np.testing.assert_allclose(float(energy), 4 * (r**-12 - r**-6), rtol=3e-6)
            fx = 24 * (r**-7 - 2 * r**-13)
            np.testing.assert_allclose(np.asarray(forces), [[fx, 0, 0], [-fx, 0, 0]], rtol=3e-6)
    assert reader.read() is None
for fd in fds:
    try:
        os.fstat(fd)
    except OSError:
        continue
    raise AssertionError("reader left a pipe open")
"""
)


@pytest.mark.parametrize("device", ["cpu", "crash", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_independent_reader(device):
    if device == "gpu" and not mx.metal.is_available():
        pytest.skip("requires Metal")
    with _ring(
        velocities=True,
        measurements={"sum_x": lambda event: event.state.positions[1, 0]},
        timeout=10,
    ) as ring:
        with ring.reader_fds() as fds:
            assert not any(map(os.get_inheritable, fds))
            child = subprocess.Popen(
                [sys.executable, "-B", "-c", _CHILD, device, *map(str, fds)],
                pass_fds=fds,
                env={**os.environ, "MLX_ATOMISTIC_DEVICE": "gpu" if device == "gpu" else "cpu"},
                stdin=subprocess.PIPE,
                text=True,
            )
        try:
            _assert_closed(fds)
            child.stdin.write(ring.descriptor + "\n")
            child.stdin.close()
            ring.wait_for_readers()
            ring(_sample(cell=Cell.cubic(12.0)))
            if device == "crash":
                assert child.wait(timeout=10) == 7
                # An independently exiting reader must never unlink the producer's name.
                attached = SharedMemory(name=json.loads(ring.descriptor)["name"], track=False)
                attached.close()
                with pytest.raises(ConnectionError):
                    ring(_sample(1))
            else:
                ring(_sample(1, cell=Cell.cubic(12.0)))
                ring.finish()
                assert child.wait(timeout=10) == 0
            _assert_unlinked(ring)
        finally:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=10)
            child.stdin.close()


def test_ring_gc_cleans_up_pipes_and_shm_without_close():
    ring = _ring()
    with ring.reader_fds():
        pass
    peer_fds = ring._peers[0]
    shm_fd = ring._segment._fd
    shm_name = json.loads(ring.descriptor)["name"]
    ring_ref = weakref.ref(ring)

    del ring
    gc.collect()

    assert ring_ref() is None
    _assert_closed((*peer_fds, shm_fd))
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=shm_name, track=False)


def test_idle_reader_gc_cleans_up_pipes_and_mapping_without_close():
    with _ring() as ring:
        reader = _reader(ring)
        ring.wait_for_readers()
        ring(_sample())
        reader.read().release()
        pipe_fds = (reader._incoming, reader._outgoing)
        mapping = reader._state.segment.buf
        reader_ref = weakref.ref(reader)

        del reader
        gc.collect()

        assert reader_ref() is None
        assert mapping.closed
        _assert_closed(pipe_fds)
        with pytest.raises(ConnectionError):
            ring.finish()


def test_busy_reader_gc_closes_pipes_while_preserving_multi_field_live_aliases():
    with _ring(velocities=True) as ring:
        reader = _reader(ring)
        ring.wait_for_readers()
        ring(_sample())
        frame = reader.read()
        pipe_fds = (reader._incoming, reader._outgoing)
        mapping_ref = weakref.ref(reader._state.segment.buf)
        reader_ref = weakref.ref(reader)
        frame_ref = weakref.ref(frame)
        pos = frame.positions
        vel = frame.velocities
        assert vel is not None

        del frame, reader
        gc.collect()

        assert frame_ref() is None
        assert reader_ref() is None
        _assert_closed(pipe_fds)
        with pytest.raises(ConnectionError):
            ring.finish()

        # Both escaped aliases remain safely mapped after reader GC.
        assert not mapping_ref().closed
        assert pos[1, 0] == 2.0
        assert vel[1, 0] == -2.0

        # Dropping the first alias must not unmap storage needed by the second.
        del pos
        gc.collect()
        assert not mapping_ref().closed
        assert vel[1, 0] == -2.0

        # Dropping the final alias closes the reader mapping cleanly.
        del vel
        gc.collect()
        assert mapping_ref() is None


def test_busy_reader_gc_preserves_live_mlx_dlpack_alias():
    with _ring() as ring:
        reader = _reader(ring)
        ring.wait_for_readers()
        ring(_sample())
        frame = reader.read()
        try:
            mx_pos = frame.mlx()
        except NotImplementedError:
            reader.close()
            if sys.platform == "linux":
                pytest.skip("This Linux MLX build cannot borrow a DLPack buffer")
            raise
        lazy = mx.sum(mx_pos)
        pipe_fds = (reader._incoming, reader._outgoing)
        mapping_ref = weakref.ref(reader._state.segment.buf)
        reader_ref = weakref.ref(reader)

        del mx_pos, frame, reader
        gc.collect()

        assert reader_ref() is None
        _assert_closed(pipe_fds)
        mx.eval(lazy)
        assert float(lazy) == 2.0

        del lazy
        gc.collect()
        assert mapping_ref() is None


def test_read_frame_init_failure_closes_segment_immediately():
    with _ring() as ring, _reader(ring) as reader:
        ring.wait_for_readers()
        ring(_sample())
        # Corrupt the slot sequence header so SharedFrame.__init__ raises.
        header_offset = ring._layout._offset(1) + 40
        struct.pack_into("<Q", ring._segment.buf, header_offset, 999)
        seg = reader._state.segment
        assert seg is not None
        pipe_fds = (reader._incoming, reader._outgoing)

        with pytest.raises(RuntimeError, match="sequence mismatch"):
            reader.read()

        assert reader._state.segment is None
        assert not reader._state.busy
        assert seg.buf.closed
        _assert_closed(pipe_fds)


def test_reader_fds_pre_yield_failure_and_double_close_idempotency(monkeypatch):
    # Pre-yield failure on second pipe creation closes all partial resources.
    created_fds: list[int] = []
    real_pipe = os.pipe

    def fail_second_pipe():
        if created_fds:
            raise OSError("simulated EMFILE")
        pair = real_pipe()
        created_fds.extend(pair)
        return pair

    ring = _ring()
    shm_fd = ring._segment._fd
    monkeypatch.setattr(os, "pipe", fail_second_pipe)
    with pytest.raises(OSError, match="EMFILE"), ring.reader_fds():
        pytest.fail("reader_fds must not yield after pipe creation failure")
    monkeypatch.setattr(os, "pipe", real_pipe)
    _assert_closed((*created_fds, shm_fd))
    _assert_unlinked(ring)

    # Double close is idempotent on both publisher and reader.
    ring2 = _ring()
    reader2 = _reader(ring2)
    ring2.wait_for_readers()
    pipe_fds = (*ring2._peers[0], reader2._incoming, reader2._outgoing)
    mapping = reader2._state.segment.buf
    ring_shm_fd = ring2._segment._fd
    reader2.close()
    reader2.close()
    ring2.close()
    ring2.close()
    assert mapping.closed
    _assert_closed((*pipe_fds, ring_shm_fd))
    _assert_unlinked(ring2)

    # Reader __init__ failure after attaching closes both pipes and mapping.
    attached = []
    real_attachment = shared._Attachment

    def track_attachment(*args):
        attached.append(real_attachment(*args))
        return attached[-1]

    with _ring() as ring3, ring3.reader_fds() as fds:
        inherited = tuple(map(os.dup, fds))
        monkeypatch.setattr(shared, "_Attachment", track_attachment)
        monkeypatch.setattr(
            shared,
            "_send",
            lambda *args, **kwargs: (_ for _ in ()).throw(TimeoutError("join timeout")),
        )
        with pytest.raises(TimeoutError, match="join timeout"):
            SharedTrajectoryReader(ring3.descriptor, fds=inherited, max_bytes=_BUDGET)
        assert len(attached) == 1
        assert attached[0].buf.closed
        _assert_closed(inherited)


def test_frame_release_buffer_error_and_context_abort_keep_alias_safe():
    with _ring() as ring:
        with _reader(ring) as reader:
            ring.wait_for_readers()
            ring(_sample())
            mapping_ref = weakref.ref(reader._state.segment.buf)
            pipe_fds = (reader._incoming, reader._outgoing)
            with pytest.raises(BufferError, match="still live"), reader.read() as frame:
                escaped = frame.positions
            del frame
        # Reader context exited and closed pipes while escaped view stays mapped.
        _assert_closed(pipe_fds)
        assert not mapping_ref().closed
        assert escaped[1, 0] == 2.0

        del escaped
        gc.collect()
        assert mapping_ref() is None


def test_frame_release_ack_failure_closes_pipes_and_segment():
    with _ring() as ring, _reader(ring) as reader:
        ring.wait_for_readers()
        ring(_sample())
        frame = reader.read()
        seg = reader._state.segment
        assert seg is not None
        pipe_fds = (reader._incoming, reader._outgoing)
        # Close the publisher so sending the release ACK fails with BrokenPipeError.
        ring.close()

        with pytest.raises(BrokenPipeError):
            frame.release()

        assert reader._state.segment is None
        assert not reader._state.busy
        assert seg.buf.closed
        _assert_closed(pipe_fds)
