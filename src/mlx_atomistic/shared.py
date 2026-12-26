"""Bounded trajectory handoff between trusted local Python interpreters.

The publisher copies each selected sample field once. Readers borrow the same
storage until they acknowledge the frame. Only control records cross anonymous pipes.
"""

from __future__ import annotations

import math
import mmap
import os
import secrets
import select
import stat
import struct
import weakref
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from multiprocessing.shared_memory import SharedMemory
from time import monotonic
from typing import TYPE_CHECKING, Self

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._shared_layout import _admit, _Layout, _mlx_alias, _positive, _required_bytes

if TYPE_CHECKING:
    from mlx_atomistic.md import ReporterEvent

_SEQUENCE = struct.Struct("!Q")
_END = _SEQUENCE.pack(0)


def _duration(timeout: float) -> float:
    if type(timeout) not in (float, int) or not 0 < timeout < math.inf:
        raise ValueError("timeout must be a positive finite number of seconds")
    return float(timeout)


def _remaining(deadline: float) -> float:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("trajectory control deadline expired")
    return remaining


def _wait(fd: int, event: int, deadline: float) -> None:
    poll = select.poll()
    poll.register(fd, event)
    if not poll.poll(math.ceil(_remaining(deadline) * 1000)):
        raise TimeoutError("trajectory control deadline expired")


def _receive(fd: int, size: int, deadline: float) -> bytes:
    result = bytearray()
    while len(result) < size:
        _remaining(deadline)
        try:
            chunk = os.read(fd, size - len(result))
        except BlockingIOError:
            _wait(fd, select.POLLIN, deadline)
            continue
        if not chunk:
            raise ConnectionError("trajectory peer disconnected before completing the protocol")
        result.extend(chunk)
    return bytes(result)


def _send(fd: int, data: bytes, deadline: float) -> None:
    while data:
        _remaining(deadline)
        try:
            sent = os.write(fd, data)
        except BlockingIOError:
            _wait(fd, select.POLLOUT, deadline)
            continue
        if sent == 0:
            raise ConnectionError("trajectory control pipe stopped accepting data")
        data = data[sent:]


def _pipe(read_owner: ExitStack, write_owner: ExitStack) -> tuple[int, int]:
    read_fd, write_fd = os.pipe()
    registered_read = False
    registered_write = False
    try:
        read_owner.callback(os.close, read_fd)
        registered_read = True
        write_owner.callback(os.close, write_fd)
        registered_write = True
    except BaseException:
        if not registered_read:
            os.close(read_fd)
        if not registered_write:
            os.close(write_fd)
        raise
    os.set_blocking(read_fd, False)
    os.set_blocking(write_fd, False)
    return read_fd, write_fd


class _Attachment:
    """A reader's mapping of a publisher's segment, with no way to unlink its name.

    CPython 3.13 SharedMemory unlinks the name if an attach fails, even with track=False.
    Check the owner and the size first, so that an unexpected segment is never mapped.
    """

    __slots__ = ("buf",)

    def __init__(self, name: str, size: int) -> None:
        import _posixshmem

        fd = _posixshmem.shm_open("/" + name, os.O_RDWR, mode=0o600)
        try:
            info = os.fstat(fd)
            if info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise PermissionError("trajectory segment must be private to the current user")
            if info.st_size != size:
                raise ValueError("segment does not match publisher layout and generation")
            self.buf = mmap.mmap(fd, size)
        finally:
            os.close(fd)

    def close(self) -> None:
        self.buf.close()


class _ReaderState:
    __slots__ = ("busy", "segment")

    def __init__(self) -> None:
        self.segment: _Attachment | None = None
        self.busy = False


def _close_reader_resources(control: ExitStack, state: _ReaderState) -> None:
    try:
        control.close()
    finally:
        segment = state.segment
        state.segment = None
        if segment is not None and not state.busy:
            segment.close()


class SharedTrajectoryRing:
    """Publish samples from one Simulation to a fixed group of local readers.

    Use one thread per endpoint. Pass each reader its own anonymous pipes
    and the opaque descriptor, then call wait_for_readers before advancing. Call
    finish to drain acknowledgments and signal success before leaving
    the context. Plain close aborts without reusing outstanding slots.

    Args:
        n_atoms: Positive atom count in every sampled frame.
        slots: Maximum number of outstanding samples.
        max_bytes: Hard limit on the whole page-rounded shared segment.
        readers: Number of independent readers that must join before sampling.
        velocities: Include one float32 velocity triple per atom.
        measurements: Named scalar callbacks evaluated on each sample event.
        timeout: Maximum seconds for each control operation across all readers.
    """

    _needs_energy_by_term = False

    def __init__(
        self,
        n_atoms: int,
        *,
        slots: int,
        max_bytes: int,
        readers: int = 1,
        velocities: bool = False,
        measurements: Mapping[str, Callable[[ReporterEvent], float | mx.array]] | None = None,
        timeout: float = 5.0,
    ) -> None:
        size = self.required_bytes(n_atoms, slots=slots, velocities=velocities)
        _admit(size, max_bytes)
        _positive(readers, "readers")
        self._timeout = _duration(timeout)
        self._readers = readers
        self._measurements = dict(measurements or {})
        self._peers: list[tuple[int, int]] = []
        self._joined = False
        self._published = self._confirmed = 0
        self._closed = False
        # Charge the page-rounded allocation to its creator. Readers map the
        # same pages and must not request another copy of the storage.
        _admission.admit(additional_bytes=size)
        with ExitStack() as resources:
            self._handoffs = resources.enter_context(ExitStack())
            segment = SharedMemory(create=True, size=size)
            resources.callback(segment.close)
            resources.callback(segment.unlink)
            self._segment = segment
            self._layout = _Layout(
                segment.name,
                secrets.token_hex(16),
                n_atoms,
                slots,
                velocities,
                list(self._measurements),
            )
            header = self._layout._header()
            segment.buf[: len(header)] = header
            self._resources = resources.pop_all()
        # ExitStack has no __del__, so bind GC cleanup without referencing self.
        self._finalizer = weakref.finalize(self, self._resources.close)

    @staticmethod
    def required_bytes(n_atoms: int, *, slots: int, velocities: bool = False) -> int:
        """Return total shared bytes, including headers and alignment.

        Args:
            n_atoms: Positive atom count.
            slots: Positive slot count.
            velocities: Whether each slot also stores velocities.
        """
        return _required_bytes(n_atoms, slots, velocities)

    @property
    def descriptor(self) -> str:
        """Opaque, generation-specific invitation for trusted local readers."""
        return self._layout._encode()

    @property
    def allocated_bytes(self) -> int:
        """Total page-rounded shared segment size."""
        return self._segment.size

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("trajectory publisher is closed")

    @contextmanager
    def reader_fds(self) -> Iterator[tuple[int, int]]:
        """Lend one reader's pipe ends for a single subprocess launch.

        Pass the tuple to Popen as pass_fds and tell the child both numbers
        in order. Exit this context immediately after launching the child.
        The publisher closes its copies even when launch fails.

        Yields:
            The child's notification read end and acknowledgment write end.
        """
        self._check_open()
        if len(self._peers) == self._readers:
            raise RuntimeError("all reader endpoints have been allocated")
        try:
            with ExitStack() as handoff:
                self._handoffs.callback(handoff.close)
                incoming, notify = _pipe(handoff, self._resources)
                ack, outgoing = _pipe(self._resources, handoff)
                self._peers.append((ack, notify))
                yield incoming, outgoing
        except BaseException:
            self.close()
            raise

    def wait_for_readers(self) -> None:
        """Wait for every reader to map and validate this publisher's generation."""
        self._check_open()
        if self._joined:
            return
        if len(self._peers) != self._readers:
            raise RuntimeError("allocate one reader_fds() pair for every reader")
        deadline = monotonic() + self._timeout
        try:
            self._handoffs.close()
            for ack, _ in self._peers:
                if _receive(ack, 32, deadline) != self._layout.generation.encode("ascii"):
                    raise ConnectionError("reader joined the wrong publisher generation")
            self._joined = True
        except BaseException:
            self.close()
            raise

    def _drain(self, through: int, deadline: float) -> None:
        while self._confirmed < through:
            expected = _SEQUENCE.pack(self._confirmed + 1)
            for ack, _ in self._peers:
                if _receive(ack, _SEQUENCE.size, deadline) != expected:
                    raise ConnectionError("out-of-order trajectory acknowledgment")
            self._confirmed += 1

    def _write(self, event: ReporterEvent, sequence: int) -> None:
        views = self._layout._views(self._segment, sequence, event.cell is not None)
        fields = {"positions": event.state.positions}
        if self._layout.velocities:
            fields["velocities"] = event.state.velocities
        if event.cell is not None:
            fields["cell"] = event.cell.matrix
        for key, value in fields.items():
            if (
                not isinstance(value, mx.array)
                or value.dtype != mx.float32
                or value.shape != views[key].shape
            ):
                raise ValueError(f"expected MLX float32 {key} with shape {views[key].shape}")
        values = [measure(event) for measure in self._measurements.values()]
        arrays = [value for value in values if isinstance(value, mx.array)]
        if any(value.ndim != 0 for value in arrays):
            raise ValueError("measurements must return scalars")
        mx.eval(*fields.values(), *arrays)
        scalars = [float(value) for value in values]
        for key, value in fields.items():
            np.copyto(views[key], np.asarray(value, copy=False), casting="no")
        self._layout._write_header(
            self._segment, sequence, event.step, event.time, event.cell is not None, scalars
        )

    def __call__(self, event: ReporterEvent) -> None:
        """Publish one sample to every reader and ignore other reporter events."""
        if event.event_type != "sample":
            return
        self._check_open()
        if not self._joined:
            raise RuntimeError("call wait_for_readers() before publishing samples")
        try:
            sequence = self._published + 1
            # Keep both directions below the portable pipe capacity even for
            # large rings, so full ACK and notification pipes cannot deadlock.
            window = min(self._layout.slots, select.PIPE_BUF // _SEQUENCE.size)
            self._drain(sequence - window, monotonic() + self._timeout)
            self._write(event, sequence)
            record = _SEQUENCE.pack(sequence)
            deadline = monotonic() + self._timeout
            for _, notify in self._peers:
                _send(notify, record, deadline)
            self._published = sequence
        except BaseException:
            self.close()
            raise

    def finish(self) -> None:
        """Wait for all outstanding leases, send the end marker and close."""
        self._check_open()
        try:
            if not self._joined:
                raise RuntimeError("cannot finish before all readers join")
            deadline = monotonic() + self._timeout
            self._drain(self._published, deadline)
            for _, notify in self._peers:
                _send(notify, _END, deadline)
        finally:
            self.close()

    def close(self) -> None:
        """Stop publishing and unlink once, without declaring a successful drain."""
        self._closed = True
        self._finalizer()


class SharedTrajectoryReader:
    """Map a trusted publisher's trajectory and take one lease at a time.

    Args:
        descriptor: Exact string from SharedTrajectoryRing.descriptor.
        fds: Inherited reader_fds pair. The reader takes ownership, including
            when validation of the descriptor or budget fails.
        max_bytes: Maximum page-rounded shared segment size to accept.
        timeout: Seconds allowed for a join, read or acknowledgment.
    """

    def __init__(
        self,
        descriptor: str,
        *,
        fds: tuple[int, int],
        max_bytes: int,
        timeout: float = 5.0,
    ) -> None:
        if (
            len(fds) != 2
            or fds[0] == fds[1]
            or any(
                type(fd) is not int or fd < 3 or not stat.S_ISFIFO(os.fstat(fd).st_mode)
                for fd in fds
            )
        ):
            raise ValueError("expected a pair of inherited pipe descriptors")
        self._incoming, self._outgoing = fds
        self._control = ExitStack()
        for fd in fds:
            self._control.callback(os.close, fd)
        self._state = _ReaderState()
        # Bind GC cleanup to detached state so self stays collectible and live
        # frame aliases keep the shared mapping pinned on busy abort.
        self._finalizer = weakref.finalize(
            self, _close_reader_resources, self._control, self._state
        )
        self._sequence = 1
        self._ended = False
        try:
            for fd in fds:
                os.set_inheritable(fd, False)
                os.set_blocking(fd, False)
            layout = _Layout._parse(descriptor)
            size = layout._size()
            _admit(size, max_bytes)
            self._timeout = _duration(timeout)
            self._layout = layout
            self._state.segment = _Attachment(layout.name, size)
            header = layout._header()
            if self._state.segment.buf[: len(header)] != header:
                raise ValueError("segment does not match publisher layout and generation")
            deadline = monotonic() + self._timeout
            _send(self._outgoing, layout.generation.encode("ascii"), deadline)
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def read(self) -> SharedFrame | None:
        """Wait for the next lease or return None after a successful drain."""
        if self._ended:
            return None
        segment = self._state.segment
        if segment is None:
            raise RuntimeError("trajectory reader is closed")
        if self._state.busy:
            raise RuntimeError("release the current frame before reading another")
        try:
            data = _receive(self._incoming, _SEQUENCE.size, monotonic() + self._timeout)
            if data == _END:
                self._ended = True
                self.close()
                return None
            if data != _SEQUENCE.pack(self._sequence):
                raise ConnectionError("out-of-order trajectory sample")
            frame = SharedFrame(self, segment, self._sequence)
            self._state.busy = True
            return frame
        except BaseException:
            self.close()
            raise

    def _ack(self, sequence: int) -> None:
        if self._state.segment is None:
            raise RuntimeError("trajectory reader is closed")
        self._state.busy = False
        try:
            _send(self._outgoing, _SEQUENCE.pack(sequence), monotonic() + self._timeout)
        except BaseException:
            self.close()
            raise
        self._sequence += 1

    def close(self) -> None:
        """Disconnect without acknowledging any outstanding lease."""
        self._finalizer()


class SharedFrame:
    """A borrowed sample returned by SharedTrajectoryReader.read.

    Only read the arrays during the lease. Drop all NumPy and MLX aliases before
    release. Step, time and scalars are independent Python values.
    """

    def __init__(self, reader: SharedTrajectoryReader, segment: _Attachment, sequence: int):
        self._reader = reader
        self._sequence = sequence
        self._stream: mx.Stream | None = None
        self.step, self.time, has_cell, self.scalars = reader._layout._read_header(
            segment, sequence
        )
        self._arrays = reader._layout._views(segment, sequence, has_cell)
        self._roots = [weakref.ref(array) for array in self._arrays.values()]
        # np.ndarray(buffer=...) holds no buffer export, so closing the mapping
        # would unmap an escaped view. Pin the mapping to each root on abort.
        for array in self._arrays.values():
            weakref.finalize(array, _keep_mapping, segment).atexit = False
        self._released = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, *rest: object) -> None:
        if exc_type is None:
            self.release()
        else:
            self._reader.close()

    def _field(self, name: str) -> np.ndarray | None:
        if not self._arrays:
            raise RuntimeError("frame access ended at release")
        return self._arrays.get(name)

    def _numpy(self, name: str) -> np.ndarray | None:
        root = self._field(name)
        if root is None:
            return None
        return np.asarray(memoryview(root).toreadonly(), copy=False)

    @property
    def positions(self) -> np.ndarray:
        """Read-only float32 position triples in simulation units."""
        return self._numpy("positions")

    @property
    def velocities(self) -> np.ndarray | None:
        """Read-only velocity triples, or None if omitted by the publisher."""
        return self._numpy("velocities")

    @property
    def cell(self) -> np.ndarray | None:
        """Read-only row-vector cell matrix, or None for a nonperiodic sample."""
        return self._numpy("cell")

    def mlx(self, field: str = "positions") -> mx.array:
        """Import an alias through DLPack and reject any copy or layout change.

        Args:
            field: One of positions, velocities or cell if present.
        """
        root = self._field(field)
        if root is None:
            raise ValueError(f"field {field!r} is unavailable")
        stream = mx.default_stream(mx.default_device())
        if self._stream is not None and self._stream != stream:
            raise RuntimeError("use one MLX stream per lease")
        self._stream = stream
        return _mlx_alias(root)

    def release(self, *outputs: mx.array) -> None:
        """Finish lazy results and acknowledge only after all aliases expire.

        Args:
            *outputs: Pending MLX outputs to evaluate on the lease's stream.

        Raises:
            BufferError: A shared view or lazy graph still borrows the slot.
                Drop the views or evaluate pending results and retry release.
        """
        if self._released:
            return
        if outputs:
            mx.eval(*outputs)
        if self._stream is not None:
            mx.synchronize(self._stream)
        self._arrays.clear()
        if any(ref() is not None for ref in self._roots):
            raise BufferError("shared views or lazy MLX inputs are still live")
        self._reader._ack(self._sequence)
        self._released = True


def _keep_mapping(segment: _Attachment) -> None:
    """Hold the mapping until the last borrowed array disappears, even on abort."""
