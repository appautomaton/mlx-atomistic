"""Read host memory and process identity before importing the scientific runtime."""

from __future__ import annotations

import ctypes
import errno
import os
import re
import sys
from functools import cache
from pathlib import Path
from typing import NamedTuple

_HOST_VM_INFO64 = 4
_RUSAGE_INFO_V0 = 0
_PROC_PIDT_SHORTBSDINFO = 13
_DISPATCH_MEMORYPRESSURE_NORMAL = 1


class HostMemory(NamedTuple):
    """Host counters captured together before a reservation decision."""

    total: int
    available: int
    pressure: bool
    swapouts: int | None = None
    cache_hint: int = 0
    vm: _VMStatistics64Rev1 | None = None
    page_size: int | None = None

    def breakdown(self) -> dict[str, int]:
        """Partition one Mach snapshot without adding overlapping process counters."""
        if self.vm is None:
            return {}
        stats = self.vm
        page_size = self.page_size or os.sysconf("SC_PAGE_SIZE")
        # Speculative file pages are already in free_count. Internal pages
        # include reusable allocations. Neither category should be added twice.
        parts = {
            "free_including_speculative": stats.free_count * page_size,
            "file_backed_excluding_speculative": stats.non_speculative_files * page_size,
            "anonymous_including_reusable": stats.internal_page_count * page_size,
            "wired": stats.wire_count * page_size,
            "compressor": stats.compressor_page_count * page_size,
        }
        # Some kernels expose boot reservations separately from the VM queues.
        if sys.platform == "darwin":
            try:
                boot_pages = _sysctl_int(b"vm.page_booter_count", ctypes.c_uint64())
            except OSError:
                pass
            else:
                parts["boot_reserved"] = boot_pages * page_size
        # Leave any discrepancy visible. Never use it to increase a grant.
        parts["unclassified"] = self.total - sum(parts.values())
        return parts

    def overlapping(self) -> dict[str, int]:
        """Show additional views of the same pages, outside the physical breakdown."""
        if self.vm is None:
            return {}
        page = self.page_size or os.sysconf("SC_PAGE_SIZE")
        views = {
            "speculative": self.vm.speculative_count * page,
            "purgeable": self.vm.purgeable_count * page,
            "inactive": self.vm.inactive_count * page,
        }
        # These optional queues are sampled only for inspection. They need
        # not be synchronized with the Mach snapshot and confer no credit.
        if sys.platform == "darwin":
            for name in ("reusable", "cleaned"):
                try:
                    count = _sysctl_int(f"vm.page_{name}_count".encode(), ctypes.c_uint32())
                except OSError:
                    continue
                views[name] = count * page
        return views


class _VMStatistics64Rev1(ctypes.Structure):
    # HOST_VM_INFO64_REV1_COUNT ends before swapped_count in <mach/vm_statistics.h>.
    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("_event_counts", ctypes.c_uint64 * 9),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]

    @property
    def non_speculative_files(self) -> int:
        """Return the file-backed count outside the speculative queue."""
        return max(0, self.external_page_count - self.speculative_count)


class _RUsageInfoV0(ctypes.Structure):
    # rusage_info_v0 in <sys/resource.h>.
    _fields_ = [
        ("_uuid", ctypes.c_uint8 * 16),
        ("_time_wakeups_pageins_wired_resident", ctypes.c_uint64 * 7),
        ("physical_footprint", ctypes.c_uint64),
        ("start_abstime", ctypes.c_uint64),
        ("exit_abstime", ctypes.c_uint64),
    ]


@cache
def _darwin_system() -> ctypes.CDLL:
    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    lib.sysctlbyname.argtypes = (
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_size_t,
    )
    lib.sysctlbyname.restype = ctypes.c_int
    lib.mach_host_self.argtypes = ()
    lib.mach_host_self.restype = ctypes.c_uint32
    lib.host_statistics64.argtypes = (
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.POINTER(_VMStatistics64Rev1),
        ctypes.POINTER(ctypes.c_uint32),
    )
    lib.host_statistics64.restype = ctypes.c_int
    lib.mach_port_deallocate.argtypes = (ctypes.c_uint32, ctypes.c_uint32)
    lib.mach_port_deallocate.restype = ctypes.c_int
    return lib


@cache
def _darwin_libproc() -> ctypes.CDLL:
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    lib.proc_pid_rusage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.POINTER(_RUsageInfoV0))
    lib.proc_pid_rusage.restype = ctypes.c_int
    lib.proc_pidinfo.argtypes = (
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_int,
    )
    lib.proc_pidinfo.restype = ctypes.c_int
    return lib


def _sysctl_int(name: bytes, value: ctypes.c_uint64 | ctypes.c_uint32) -> int:
    size = ctypes.c_size_t(ctypes.sizeof(value))
    if _darwin_system().sysctlbyname(name, ctypes.byref(value), ctypes.byref(size), None, 0):
        error = ctypes.get_errno()
        raise OSError(error, f"{os.fsdecode(name)}: {os.strerror(error)}")
    if size.value != ctypes.sizeof(value):
        raise OSError(f"{os.fsdecode(name)}: unexpected sysctl result size")
    return value.value


def _darwin_vm_stats() -> _VMStatistics64Rev1:
    lib = _darwin_system()
    task = ctypes.c_uint32.in_dll(lib, "mach_task_self_").value
    host = lib.mach_host_self()
    stats = _VMStatistics64Rev1()
    count = ctypes.sizeof(stats) // ctypes.sizeof(ctypes.c_int)
    received = ctypes.c_uint32(count)
    try:
        result = lib.host_statistics64(
            host, _HOST_VM_INFO64, ctypes.byref(stats), ctypes.byref(received)
        )
        if result != 0 or received.value != count:
            raise OSError(f"HOST_VM_INFO64 failed: Mach status {result}, count {received.value}")
    finally:
        cleanup_result = lib.mach_port_deallocate(task, host)
    if cleanup_result != 0:
        raise OSError(f"mach_port_deallocate failed: Mach status {cleanup_result}")
    return stats


def _darwin_host_memory() -> HostMemory:
    total = _sysctl_int(b"hw.memsize", ctypes.c_uint64())
    stats = _darwin_vm_stats()
    # XNU includes speculative pages. Never add overlapping cache estimates.
    page_size = os.sysconf("SC_PAGE_SIZE")
    # XNU may serve a cached host_statistics64 snapshot during rapid requests.
    # Bound new commitments by the smaller reading. The sysctl free counter
    # excludes the speculative queue. Keep the original Mach snapshot intact.
    free_pages = stats.free_count
    try:
        direct_free = _sysctl_int(b"vm.page_free_count", ctypes.c_uint32())
        speculative = _sysctl_int(b"vm.page_speculative_count", ctypes.c_uint32())
    except OSError:
        pass  # The optional sysctls are absent on some Darwin versions.
    else:
        free_pages = min(free_pages, direct_free + speculative)
    available = free_pages * page_size
    pressure = _sysctl_int(b"kern.memorystatus_vm_pressure_level", ctypes.c_uint32())
    if total <= 0 or page_size <= 0 or available < 0:
        raise OSError("invalid macOS memory counters")
    # External pages can be dirty. Use the larger signal only to scale a
    # small-job buffer, never as extra bytes that a caller can allocate.
    cache_pages = max(stats.purgeable_count, stats.non_speculative_files)
    return HostMemory(
        total, min(total, available), pressure != _DISPATCH_MEMORYPRESSURE_NORMAL,
        stats.swapouts, min(total, cache_pages * page_size), stats, page_size,
    )


def _darwin_live_pid_absent(lib: ctypes.CDLL, pid: int) -> bool:
    # PROC_PIDT_SHORTBSDINFO with arg=0 searches only live processes before
    # proc_security_policy runs, returning ESRCH for reaped or zombie PIDs.
    info = (ctypes.c_uint32 * 16)()
    ctypes.set_errno(0)
    result = lib.proc_pidinfo(
        pid, _PROC_PIDT_SHORTBSDINFO, 0, ctypes.byref(info), ctypes.sizeof(info)
    )
    return result == 0 and ctypes.get_errno() == errno.ESRCH


def _darwin_process_usage(pid: int) -> tuple[int, int] | None:
    lib = _darwin_libproc()
    usage = _RUsageInfoV0()
    ctypes.set_errno(0)
    if lib.proc_pid_rusage(pid, _RUSAGE_INFO_V0, ctypes.byref(usage)):
        error = ctypes.get_errno()
        if error == errno.ESRCH:
            return None
        # Permission denied alone never proves death. Only a follow-up ESRCH
        # from the live-process table proves the PID has exited or is a zombie.
        if error == errno.EPERM and _darwin_live_pid_absent(lib, pid):
            return None
        raise OSError(error, f"proc_pid_rusage({pid}): {os.strerror(error)}")
    if usage.exit_abstime:
        # XNU caches exit rusage before removing the process from its live list.
        if _darwin_live_pid_absent(lib, pid):
            return None
        raise OSError(f"could not confirm exit of process {pid}")
    if not usage.start_abstime:
        raise OSError(f"proc_pid_rusage({pid}) returned no birth time")
    return usage.start_abstime, usage.physical_footprint


def _mount_path(field: str) -> Path:
    return Path(re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), field))


def _linux_cgroup_mount() -> tuple[Path, Path] | None:
    try:
        membership = Path("/proc/self/cgroup").read_text(errors="surrogateescape")
    except FileNotFoundError:
        return None
    group = next(
        (Path(line[3:]) for line in membership.splitlines() if line.startswith("0::")), None
    )
    if group is None:
        return None

    mounts = Path("/proc/self/mountinfo").read_text(errors="surrogateescape")
    roots = []
    for line in mounts.splitlines():
        mount, _, filesystem = line.partition(" - ")
        if filesystem.startswith("cgroup2 "):
            _, _, _, root, directory, *_ = mount.split()
            roots.append((_mount_path(root), _mount_path(directory)))
    if not roots:
        return None
    visible = [(root, mount) for root, mount in roots if group.is_relative_to(root)]
    if not visible or ".." in group.parts:
        raise OSError(f"cgroup v2 membership {group} is outside visible mounts")
    root, mount = min(visible, key=lambda item: len(item[0].parts))
    return mount / group.relative_to(root), mount


def _linux_memory_limits(total: int, available: int) -> tuple[int, int]:
    cgroup = _linux_cgroup_mount()
    if cgroup is None:
        return total, available
    directory, mount = cgroup
    while True:
        try:
            limit = (directory / "memory.max").read_text(encoding="ascii").strip()
        except FileNotFoundError:
            # The root cgroup and subgroups without the memory controller have no limit file.
            if not directory.is_dir():
                raise
            limit = "max"
        if limit != "max":
            cap = int(limit)
            current = int((directory / "memory.current").read_text(encoding="ascii"))
            if cap < 0 or current < 0:
                raise OSError(f"invalid cgroup memory counters in {directory}")
            total = min(total, cap)
            available = min(available, max(0, cap - current))
        if directory == mount:
            return total, available
        directory = directory.parent


def _linux_host_memory() -> tuple[int, int, bool]:
    values: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
        name, _, value = line.partition(":")
        if name in ("MemTotal", "MemAvailable"):
            amount, unit = value.split()
            if unit != "kB":
                raise OSError(f"unexpected /proc/meminfo unit for {name}: {unit}")
            values[name] = int(amount) * 1024
    total = values.get("MemTotal", 0)
    available = values.get("MemAvailable", -1)
    if total <= 0 or not 0 <= available <= total:
        raise OSError("missing or invalid /proc/meminfo memory counters")
    total, available = _linux_memory_limits(total, available)
    return total, available, False


def _linux_process_usage(pid: int) -> tuple[int, int] | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        # A hidepid mount can hide a live process from /proc.
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return None
        raise
    name, closing, suffix = stat.rpartition(b") ")
    fields = suffix.split()
    if not closing or not name.startswith(f"{pid} (".encode()) or len(fields) < 22:
        raise OSError(f"invalid /proc/{pid}/stat")
    # The suffix starts with field 3 (state). Fields 22 and 24 are starttime and RSS.
    if fields[0] in (b"Z", b"X"):
        return None
    try:
        start_ticks, resident_pages = int(fields[19]), int(fields[21])
    except ValueError as error:
        raise OSError(f"invalid process memory counters in /proc/{pid}/stat") from error
    if start_ticks < 0 or resident_pages < 0:
        raise OSError(f"invalid process memory counters in /proc/{pid}/stat")
    return start_ticks, resident_pages * os.sysconf("SC_PAGE_SIZE")


def host_memory() -> HostMemory:
    """Read capacity, available bytes, elevated pressure and cumulative swap-outs.

    Linux uses MemAvailable and the effective physical limit from visible
    cgroup v2 counters. Pressure and swap-out telemetry are macOS-only.
    """
    if sys.platform == "darwin":
        return _darwin_host_memory()
    if sys.platform == "linux":
        try:
            return HostMemory(*_linux_host_memory())
        except ValueError as error:
            raise OSError("invalid Linux host memory telemetry") from error
    raise OSError(errno.ENOTSUP, f"host memory telemetry is unavailable on {sys.platform}")


def process_usage(pid: int) -> tuple[int, int] | None:
    """Read the process birth ticks and current physical footprint.

    Args:
        pid: A positive process ID.

    Returns:
        Birth ticks and physical footprint bytes (RSS on Linux), or None for a
        process that has been reaped or is a zombie.

    Raises:
        OSError: Process telemetry could not establish its state or usage.
        ValueError: The PID is outside the positive PID range.
    """
    if not 0 < pid < 2**31:
        raise ValueError("expected a positive process ID")
    if sys.platform == "darwin":
        return _darwin_process_usage(pid)
    if sys.platform == "linux":
        return _linux_process_usage(pid)
    raise OSError(errno.ENOTSUP, f"process memory telemetry is unavailable on {sys.platform}")
