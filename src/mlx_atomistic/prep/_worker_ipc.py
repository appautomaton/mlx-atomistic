"""One local MD owner and a bounded, disposable mailbox per request.

Both endpoints use owner-only POSIX shared memory. A creator alone unlinks its
name. A client disconnect can remove its mailbox but cannot free the worker's
mapping or cause a late reply to appear in a new client's mapping. The owner
sleeps on a named semaphore when idle. No listener, directory or lock file.
"""

from __future__ import annotations

import binascii
import json
import math
import mmap
import os
import struct
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from multiprocessing import get_context
from multiprocessing.shared_memory import SharedMemory
from time import monotonic, sleep
from typing import Any

_VERSION = 1
_MAX = 64 * 1024
_HEADER = struct.Struct("!II")
_OWNER, _REQUEST, _REPLY = 1, 2, 3
Mailbox = dict[str, Any]


class SessionLostError(ConnectionError):
    """The requested worker no longer owns the session."""


class WorkerBusyError(RuntimeError):
    """This user already has a live worker or an outstanding request."""


def endpoint() -> str:
    return f"mxa_md_{os.geteuid()}"


def _box(generation: str) -> str:
    # Darwin POSIX names including their leading slash fit in 31 bytes.
    if len(generation) != 24 or not generation.isalnum() or not generation.isascii():
        raise ValueError("invalid MD session ID")
    return f"mxa_r_{generation}"


@contextmanager
def _create(name: str) -> Iterator[SharedMemory]:
    from multiprocessing import resource_tracker

    resource_tracker.ensure_running()
    try:
        owner = SharedMemory(name=name, create=True, size=_MAX)
    except FileExistsError as exc:
        raise WorkerBusyError("local MD worker or request already active") from exc
    try:
        yield owner
    finally:
        import _posixshmem

        owner.close()
        # A late tracker unlink must never target a subsequent generation.
        # Fail closed on a stranded name, never unlink a peer after a timeout.
        resource_tracker.unregister("/" + name, "shared_memory")
        _posixshmem.shm_unlink("/" + name)


@contextmanager
def _open(name: str) -> Iterator[mmap.mmap]:
    # CPython SharedMemory can unlink on a failed attach even with track=False.
    # Check size and owner before mapping. Never unlink a peer's segment.
    import _posixshmem

    fd = _posixshmem.shm_open("/" + name, os.O_RDWR, mode=0o600)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise PermissionError("MD mailbox must be private to the current user")
        if not info.st_size:
            raise WorkerBusyError("MD mailbox is still starting")
        if info.st_size != _MAX:
            raise ValueError("unexpected MD mailbox size")
        mapping = mmap.mmap(fd, _MAX)
    finally:
        os.close(fd)
    with mapping:
        yield mapping


def _semaphore(name: str):
    # CPython 3.13's POSIX semaphore attachment, isolated from the session code.
    from _multiprocessing import SemLock

    if (
        not isinstance(name, str)
        or not name.startswith("/mp-")
        or not 4 < len(name) <= 31
        or "/" in name[1:]
        or "\x00" in name
    ):
        raise ValueError("invalid worker semaphore")
    return SemLock._rebuild(0, 1, SemLock.SEM_VALUE_MAX, name)


def _put(buf, kind: int, message: Mailbox) -> None:
    data = json.dumps(message, allow_nan=False, separators=(",", ":")).encode()
    offset = 1 + _HEADER.size
    if len(data) > _MAX - offset:
        raise ValueError("MD control message exceeds 64 KiB")
    buf[0] = 0
    buf[offset : offset + len(data)] = data
    _HEADER.pack_into(buf, 1, len(data), binascii.crc32(data))
    buf[0] = kind


def _get(buf, kind: int) -> Mailbox:
    if buf[0] != kind:
        raise WorkerBusyError("MD mailbox has no committed message")
    length, checksum = _HEADER.unpack_from(buf, 1)
    offset = 1 + _HEADER.size
    if not 0 < length <= _MAX - offset:
        raise ValueError("invalid MD control message length")
    data = bytes(buf[offset : offset + length])
    if binascii.crc32(data) != checksum:
        raise ValueError("incomplete MD control message")
    result = json.loads(data)
    if not isinstance(result, dict):
        raise ValueError("expected a JSON object")
    return result


def discover(address: str, generation: str | None = None) -> Mailbox:
    try:
        with _open(address) as view:
            meta = _get(view, _OWNER)
    except FileNotFoundError as exc:
        raise SessionLostError("no live MD worker for this user") from exc
    if meta.get("protocol") != _VERSION:
        raise ValueError("incompatible MD worker protocol")
    if generation is not None and meta["session_id"] != generation:
        raise SessionLostError("MD session has been replaced")
    return meta


def exchange(address: str, generation: str, command: Mailbox, timeout: float) -> Mailbox:
    if type(timeout) not in (int, float) or not 0 < timeout < math.inf:
        raise ValueError("timeout must be positive and finite")
    meta = discover(address, generation)
    reply = get_context("spawn").Semaphore(0)
    with _create(_box(generation)) as box:
        request = {"reply": reply._semlock.name, "session_id": generation, "command": command}
        _put(box.buf, _REQUEST, request)
        try:
            _semaphore(meta["wake"]).release()
        except FileNotFoundError as exc:
            raise SessionLostError("MD worker exited before submission") from exc
        deadline = monotonic() + timeout
        while not reply.acquire(timeout=min(0.5, max(0.0, deadline - monotonic()))):
            if monotonic() >= deadline:
                raise TimeoutError("MD reply timed out. Inspect status before retrying.")
            discover(address, generation)
        return _get(box.buf, _REPLY)


@contextmanager
def listen(address: str, generation: str) -> Iterator[Callable]:
    """Reserve a single owner before loading any prepared arrays or MLX state."""
    name = _box(generation)
    with _create(address) as owner:
        wake = get_context("spawn").Semaphore(0)

        def serve(dispatch: Callable, ready: Callable) -> None:
            _put(
                owner.buf,
                _OWNER,
                {
                    "protocol": _VERSION,
                    "session_id": generation,
                    "wake": wake._semlock.name,
                },
            )
            ready()
            while True:
                wake.acquire()
                try:
                    with _open(name) as view:
                        try:
                            request = _get(view, _REQUEST)
                            command = request.get("command")
                            if request.get("session_id") != generation or not isinstance(
                                command, dict
                            ):
                                continue
                            reply = _semaphore(request.get("reply"))
                        except (ValueError, OSError, RecursionError, WorkerBusyError):
                            # A client may disconnect or be midway through publication
                            # when a stale wakeup from an earlier request arrives.
                            continue
                        view[0] = 0
                        response, done = dispatch(command)
                        try:
                            _put(view, _REPLY, response)
                        except (TypeError, ValueError):
                            _put(view, _REPLY, {"error": "invalid receipt. Refresh status."})
                        with suppress(OSError):
                            reply.release()
                        if done:
                            return
                except (FileNotFoundError, WorkerBusyError):
                    continue

        yield serve


def wait_for_release(address: str, generation: str, timeout: float) -> None:
    deadline = monotonic() + timeout
    while True:
        try:
            discover(address, generation)
        except (SessionLostError, WorkerBusyError):
            return
        if monotonic() >= deadline:
            raise TimeoutError("worker did not release its session")
        sleep(0.01)
