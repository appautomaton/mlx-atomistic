"""One crash-released mutex and one bounded, in-memory process table per user.

The name is independent of Git refs, Python environments and protocol revisions.
This module has no dependency on a solver. Only cooperative local processes of
the same OS user participate. No files, listening sockets or polling daemon.
"""

from __future__ import annotations

import ctypes
import errno
import mmap
import os
import struct
import time
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager

# Darwin does not support flock on a POSIX shared-memory descriptor. System V
# semop waits for zero and increments atomically. SEM_UNDO also covers SIGKILL.
_IPC_CREAT = 0o1000
_IPC_NOWAIT = 0o4000
_SEM_UNDO = 0o10000
_LIBC = ctypes.CDLL(None, use_errno=True)
_LIBC.semget.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int)
_LIBC.semget.restype = ctypes.c_int
_LIBC.semop.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t)
_LIBC.semop.restype = ctypes.c_int
_TAKE = (ctypes.c_short * 6)(0, 0, _IPC_NOWAIT, 0, 1, _SEM_UNDO)
_GIVE = (ctypes.c_short * 3)(0, -1, _SEM_UNDO | _IPC_NOWAIT)


@contextmanager
def _exclusive(name: str) -> Iterator[None]:
    # Keep the same kernel semaphore across jobs. Removing a semaphore while
    # another process is arriving would allow two simultaneous writers.
    key = (zlib.crc32(name.encode()) & 0x7FFFFFFF) or 1
    sem = _LIBC.semget(key, 1, _IPC_CREAT | 0o600)
    if sem == -1:
        raise OSError(ctypes.get_errno(), "cannot open the compute admission semaphore")
    deadline = time.monotonic() + 2.0
    while _LIBC.semop(sem, _TAKE, 2) != 0:
        err = ctypes.get_errno()
        if err not in (errno.EINTR, errno.EAGAIN):
            raise OSError(err, "cannot acquire the compute admission semaphore")
        if time.monotonic() >= deadline:
            raise TimeoutError("compute admission is busy, retry after the current decision")
        time.sleep(0.002)
    try:
        yield
    finally:
        if _LIBC.semop(sem, _GIVE, 1) != 0:
            raise OSError(ctypes.get_errno(), "cannot release the compute admission semaphore")


# The first byte selects the committed bank. A killed writer can leave a
# partially written *inactive* bank. A corrupt committed bank is never reset.
# The final spare byte marks an uncommitted first write on an all-zero table
# and is cleared once bank 1 is published.
_SIZE = 32 << 10
_BANK = (_SIZE - 1) // 2
_BANK2 = 1 + _BANK
_INIT_MARKER = _BANK2 + _BANK
_INIT_PENDING = 0xA5
_ZERO_REST = bytes(_SIZE - 1)
_ZERO_BANK2 = bytes(_BANK)
_HEADER = struct.Struct("<4sII")
_VERSION = b"MXA1"
_ENTRY = struct.Struct("<IQQ")  # PID, kernel birth identity, absolute reservation
_Rows = dict[int, tuple[int, int]]


def _is_uncommitted_init(buf: mmap.mmap) -> bool:
    if len(buf) != _SIZE:
        return False
    marker = buf[_INIT_MARKER]
    if marker == 0:
        return buf[1:] == _ZERO_REST
    if marker == _INIT_PENDING:
        return buf[_BANK2:_INIT_MARKER] == _ZERO_BANK2
    return False


def _load(buf: mmap.mmap) -> _Rows:
    active = buf[0]
    if active == 0:
        if _is_uncommitted_init(buf):
            return {}
        raise RuntimeError("missing compute admission commit marker")
    if active not in (1, 2):
        raise RuntimeError("invalid compute admission commit marker")
    start = 1 + (active - 1) * _BANK
    version, count, checksum = _HEADER.unpack(buf[start : start + _HEADER.size])
    if version != _VERSION:
        raise RuntimeError("incompatible compute admission protocol")
    size = count * _ENTRY.size
    if _HEADER.size + size > _BANK:
        raise RuntimeError("invalid compute admission table length")
    pos = start + _HEADER.size
    data = buf[pos : pos + size]
    if zlib.crc32(data) != checksum:
        raise RuntimeError("invalid compute admission table checksum")
    rows = {}
    for pid, birth, grant in _ENTRY.iter_unpack(data):
        if pid in rows or not 0 < pid < 2**31 or grant == 0:
            raise RuntimeError("invalid compute admission entry")
        rows[pid] = (birth, grant)
    return rows


def _commit(buf: mmap.mmap, rows: _Rows) -> None:
    if _HEADER.size + len(rows) * _ENTRY.size > _BANK:
        raise MemoryError("compute admission table is full")
    data = b"".join(_ENTRY.pack(pid, birth, grant) for pid, (birth, grant) in rows.items())
    active = buf[0]
    if active == 0:
        if not _is_uncommitted_init(buf):
            raise RuntimeError("missing compute admission commit marker")
        buf[_INIT_MARKER] = _INIT_PENDING
        new = 1
    elif active in (1, 2):
        if buf[_INIT_MARKER] == _INIT_PENDING:
            buf[_INIT_MARKER] = 0
        new = 2 if active == 1 else 1
    else:
        raise RuntimeError("invalid compute admission commit marker")
    start = 1 + (new - 1) * _BANK
    block = _HEADER.pack(_VERSION, len(rows), zlib.crc32(data)) + data
    buf[start : start + len(block)] = block
    buf[0] = new
    if active == 0:
        buf[_INIT_MARKER] = 0


def transact(name: str, decide: Callable[[_Rows], dict]) -> dict:
    """Read, decide and publish under one kernel lock. Commit only on success.

    Args:
        name: Stable POSIX name for the cooperative local user.
        decide: Update the table in place and return a small receipt.
    """
    # SharedMemory's resource tracker can unlink a name on process exit.
    # Python 3.13 exposes the raw primitives also used by the MD mailbox.
    import _posixshmem

    with _exclusive(name):
        fd = _posixshmem.shm_open(name, os.O_RDWR | os.O_CREAT, mode=0o600)
        try:
            info = os.fstat(fd)
            if info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise PermissionError("compute admission table is not private to this user")
            if info.st_size == 0:
                os.ftruncate(fd, _SIZE)
            elif info.st_size != _SIZE:
                raise RuntimeError("incompatible compute admission table size")
            view = mmap.mmap(fd, _SIZE)
        finally:
            os.close(fd)
        with view:
            old = _load(view)
            if view[0] in (1, 2) and view[_INIT_MARKER] == _INIT_PENDING:
                view[_INIT_MARKER] = 0
            rows = old.copy()
            result = decide(rows)
            if rows != old:
                _commit(view, rows)
        return result
