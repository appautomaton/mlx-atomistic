"""Zero-disk structural tests for header-only DCD and NPZ CLI inspection."""

from __future__ import annotations

import io
import json
import os
import stat
import struct
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.core import Cell
from mlx_atomistic.io import (
    StreamingDCDReporter,
    load_npz_trajectory,
    load_simulation_checkpoint,
    read_dcd_frames,
    save_npz_trajectory,
    save_simulation_checkpoint,
)
from mlx_atomistic.md import SimulationState
from mlx_atomistic.prep._inspect import (
    _MAX_FORCE_TERMS,
    _MAX_INLINE_STEPS,
    _SKIP_CHUNK_BYTES,
    _STEP_PREVIEW_EDGE,
    inspect_dcd,
    inspect_npz,
)
from mlx_atomistic.prep.cli import main


def _guard(event, args):
    if (
        event == "open"
        and args[2] & (os.O_RDWR | os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        and (not isinstance(args[0], int) or not stat.S_ISFIFO(os.fstat(args[0]).st_mode))
    ):
        raise AssertionError(f"unexpected file write {args[0]}")
    if event in {"os.mkdir", "os.rename", "os.remove"}:
        raise AssertionError(f"unexpected {event}")


@pytest.fixture(scope="module", autouse=True)
def _no_files():
    active = True
    violations: list[str] = []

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


class _GuardedStream:
    """Wrap a BytesIO and fail if any byte beyond max_read_offset is read."""

    def __init__(self, data: bytes, *, max_read_offset: int, seekable: bool = True) -> None:
        self._buf = io.BytesIO(data)
        self._max_read_offset = max_read_offset
        self._seekable = seekable
        self.bytes_read = 0

    def seekable(self) -> bool:
        return self._seekable

    def tell(self) -> int:
        return self._buf.tell()

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if not self._seekable:
            raise OSError("stream is not seekable")
        return self._buf.seek(offset, whence)

    def read(self, size: int = -1) -> bytes:
        start = self._buf.tell()
        chunk = self._buf.read(size)
        end = start + len(chunk)
        if end > self._max_read_offset:
            raise AssertionError(
                f"coordinate bytes must not be read "
                f"(read up to {end}, limit {self._max_read_offset})"
            )
        self.bytes_read += len(chunk)
        return chunk


class _TrackingZipFile(zipfile.ZipFile):
    """ZipFile subclass tracking opened members, total bytes read, and max read chunk."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.opened_members: list[str] = []
        self.bytes_read_by_member: dict[str, int] = {}
        self.max_single_read_by_member: dict[str, int] = {}

    def open(self, name, mode="r", pwd=None, *, force_zip64=False):
        member_name = name.filename if isinstance(name, zipfile.ZipInfo) else str(name)
        self.opened_members.append(member_name)
        raw = super().open(name, mode=mode, pwd=pwd, force_zip64=force_zip64)
        counts = self.bytes_read_by_member
        max_reads = self.max_single_read_by_member

        class _CountingExtFile:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                raw.close()

            def read(self, size=-1):
                chunk = raw.read(size)
                counts[member_name] = counts.get(member_name, 0) + len(chunk)
                max_reads[member_name] = max(max_reads.get(member_name, 0), len(chunk))
                return chunk

            def readline(self, limit=-1):
                chunk = raw.readline(limit)
                counts[member_name] = counts.get(member_name, 0) + len(chunk)
                max_reads[member_name] = max(max_reads.get(member_name, 0), len(chunk))
                return chunk

            def close(self):
                raw.close()

        return _CountingExtFile()


def _npy_bytes(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, array, allow_pickle=False)
    return buf.getvalue()


def _raw_npy_entry(
    *,
    version: tuple[int, int],
    descr: str,
    shape: tuple[int, ...],
    payload: bytes,
    fortran_order: bool = False,
    header_len_override: int | None = None,
) -> bytes:
    encoding = "utf-8" if version == (3, 0) else "latin1"
    header_text = (
        f"{{'descr': {descr!r}, 'fortran_order': {fortran_order!r}, 'shape': {shape!r}, }}\n"
    )
    header_bytes = header_text.encode(encoding)
    header_len = len(header_bytes) if header_len_override is None else header_len_override
    len_bytes = (
        struct.pack("<H", header_len) if version == (1, 0) else struct.pack("<I", header_len)
    )
    return b"\x93NUMPY" + bytes(version) + len_bytes + header_bytes + payload


def _zip_from_members(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _make_dcd_bytes(
    *,
    n_frames: int,
    n_atoms: int,
    periodic: bool,
    dt: float = 0.002,
    istart: int = 10,
    nsavc: int = 5,
    zero_nset_header: bool = False,
) -> bytes:
    if n_frames == 0:
        header = struct.pack(
            "<i4s9if10ii",
            84,
            b"CORD",
            0,
            istart,
            nsavc,
            istart,
            0,
            0,
            0,
            0,
            0,
            dt,
            1 if periodic else 0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            24,
            84,
        )
        title_line = b"Empty test DCD".ljust(80, b" ")
        title = struct.pack("<ii", 84, 1) + title_line + struct.pack("<i", 84)
        natom = struct.pack("<iii", 4, n_atoms, 4)
        return header + title + natom

    buf = io.BytesIO()
    cell = Cell([[24.0, 0.0, 0.0], [0.0, 25.5, 0.0], [0.0, 0.0, 27.25]]) if periodic else None
    with StreamingDCDReporter(
        buf,
        dt=dt,
        cell=cell,
        istart=istart,
        nsavc=nsavc,
        has_unit_cell=periodic,
    ) as writer:
        base = np.arange(n_atoms * 3, dtype=np.float32).reshape(n_atoms, 3)
        for idx in range(n_frames):
            frame_cell = (
                Cell([[24.0 + idx, 0.0, 0.0], [0.0, 25.5, 0.0], [0.0, 0.0, 27.25]])
                if periodic
                else None
            )
            writer.write_frame(base + float(idx), cell=frame_cell, step=istart + idx * nsavc)
    raw = bytearray(buf.getvalue())
    if zero_nset_header:
        struct.pack_into("<i", raw, 8, 0)
    return bytes(raw)


def _make_trajectory_npz_bytes(
    *,
    n_frames: int = 120,
    n_atoms: int = 80,
    empty_energy: bool = False,
) -> bytes:
    positions = np.arange(n_frames * n_atoms * 3, dtype=np.float32).reshape(n_frames, n_atoms, 3)
    velocities = -positions
    steps = np.arange(n_frames, dtype=np.int32) * 5
    times = steps.astype(np.float32) * 0.002
    diag_count = 0 if empty_energy else max(n_frames, 1)
    pot = np.linspace(-10.0, -42.5, diag_count, dtype=np.float32)
    kin = np.full(diag_count, 5.0, dtype=np.float32)
    result = SimpleNamespace(
        sampled_positions=positions,
        sampled_velocities=velocities,
        sampled_steps=steps,
        sampled_time=times,
        potential_energy=pot,
        kinetic_energy=kin,
        total_energy=pot + kin,
        temperature=np.full(diag_count, 300.0, dtype=np.float32),
        pair_count=np.ones(diag_count, dtype=np.int32),
        rebuild_count=np.zeros(diag_count, dtype=np.int32),
        potential_energy_by_term={"lj": pot},
        cell_history=np.broadcast_to(np.eye(3, dtype=np.float32) * 20.0, (n_frames, 3, 3)).copy(),
    )
    buf = io.BytesIO()
    save_npz_trajectory(buf, result, symbols=["Ar"] * n_atoms, cell=Cell.cubic(20.0))
    return buf.getvalue()


def _make_checkpoint_npz_bytes(*, n_atoms: int = 4000) -> bytes:
    positions = mx.zeros((n_atoms, 3), dtype=mx.float32)
    velocities = mx.ones((n_atoms, 3), dtype=mx.float32)
    masses = mx.full((n_atoms,), 39.948, dtype=mx.float32)
    forces = mx.zeros((n_atoms, 3), dtype=mx.float32)
    state = SimulationState(
        positions=positions,
        velocities=velocities,
        masses=masses,
        forces=forces,
        step=250,
        time=0.5,
    )
    buf = io.BytesIO()
    save_simulation_checkpoint(
        buf,
        state,
        cell=Cell.cubic(30.0),
        force_terms=("bonded", "lj", "pme"),
        neighbor_reference_positions=np.zeros((n_atoms, 3), dtype=np.float32),
    )
    return buf.getvalue()


@pytest.mark.parametrize("periodic", [True, False])
def test_inspect_dcd_header_only_reads_zero_coordinate_bytes_and_matches_full_reader(
    periodic: bool,
):
    raw = _make_dcd_bytes(n_frames=20, n_atoms=64, periodic=periodic)
    # Header (92) + 1-line title (92) + natom (12) + optional first cell (56).
    header_limit = 92 + 92 + 12 + (56 if periodic else 0)
    assert len(raw) > header_limit + 15_000

    guarded = _GuardedStream(raw, max_read_offset=header_limit)
    summary = inspect_dcd(guarded, path="traj.dcd")
    full = read_dcd_frames(io.BytesIO(raw))

    assert guarded.bytes_read == header_limit
    assert summary == {
        "kind": "dcd_trajectory",
        "path": "traj.dcd",
        "n_frames": full.n_frames,
        "n_atoms": full.n_atoms,
        "dt": full.dt,
        "istart": full.istart,
        "nsavc": full.nsavc,
        "has_unit_cell": full.unit_cell_lengths is not None,
        "first_cell": (
            None if full.unit_cell_lengths is None else full.unit_cell_lengths[0].tolist()
        ),
    }


@pytest.mark.parametrize("periodic", [True, False])
def test_inspect_dcd_zero_frame_periodic_and_nonperiodic_no_index_error(periodic: bool):
    raw = _make_dcd_bytes(n_frames=0, n_atoms=12, periodic=periodic, dt=0.002, istart=0, nsavc=1)
    summary = inspect_dcd(io.BytesIO(raw), path="empty.dcd")

    assert summary["kind"] == "dcd_trajectory"
    assert summary["path"] == "empty.dcd"
    assert summary["n_frames"] == 0
    assert summary["n_atoms"] == 12
    assert summary["dt"] == pytest.approx(0.002, rel=1e-6)
    assert summary["istart"] == 0
    assert summary["nsavc"] == 1
    assert summary["has_unit_cell"] is periodic
    assert summary["first_cell"] is None


def test_inspect_dcd_zero_nset_and_nonseekable_and_truncation():
    raw_zero_nset = _make_dcd_bytes(
        n_frames=3, n_atoms=8, periodic=True, zero_nset_header=True
    )
    # Seekable stream computes frame count from file length without reading coordinates.
    header_limit = 92 + 92 + 12 + 56
    guarded = _GuardedStream(raw_zero_nset, max_read_offset=header_limit, seekable=True)
    seek_summary = inspect_dcd(guarded, path="unfinalized.dcd")
    assert seek_summary["n_frames"] == 3
    assert seek_summary["first_cell"] == [24.0, 25.5, 27.25]
    assert guarded.bytes_read == header_limit

    # Non-seekable stream with nset == 0 counts frames via bounded skipping.
    nonseek_zero = _GuardedStream(
        raw_zero_nset, max_read_offset=len(raw_zero_nset), seekable=False
    )
    stream_summary = inspect_dcd(nonseek_zero, path="pipe.dcd")
    assert stream_summary["n_frames"] == 3
    assert stream_summary["first_cell"] == [24.0, 25.5, 27.25]

    # Non-seekable stream with nset > 0 stops right after the first unit cell.
    raw_declared = _make_dcd_bytes(n_frames=5, n_atoms=16, periodic=True)
    nonseek_declared = _GuardedStream(
        raw_declared, max_read_offset=header_limit, seekable=False
    )
    declared_summary = inspect_dcd(nonseek_declared, path="pipe_declared.dcd")
    assert declared_summary["n_frames"] == 5
    assert declared_summary["first_cell"] == [24.0, 25.5, 27.25]
    assert nonseek_declared.bytes_read == header_limit

    # Truncated DCD frame raises ValueError.
    with pytest.raises(ValueError, match="truncated or mismatched"):
        inspect_dcd(io.BytesIO(raw_declared[:-12]), path="truncated.dcd")

    # Header declaring more frames than present raises ValueError.
    one_frame_bytes = 56 + 3 * (8 + 16 * 4)
    with pytest.raises(ValueError, match="declares 5 frames"):
        inspect_dcd(io.BytesIO(raw_declared[:-one_frame_bytes]), path="short.dcd")


def test_inspect_npz_trajectory_does_not_decompress_coordinates_or_velocities():
    raw = _make_trajectory_npz_bytes(n_frames=120, n_atoms=80)
    with _TrackingZipFile(io.BytesIO(raw), "r") as archive:
        summary = inspect_npz(archive, path="prod.npz")
        opened = set(archive.opened_members)
        pos_bytes_read = archive.bytes_read_by_member["sampled_positions.npy"]

    full = load_npz_trajectory(io.BytesIO(raw))
    assert summary == {
        "kind": "npz_trajectory",
        "path": "prod.npz",
        "n_frames": int(full.sampled_positions.shape[0]),
        "n_atoms": int(full.sampled_positions.shape[1]),
        "steps": full.sampled_steps.tolist(),
        "final_potential_energy": float(full.potential_energy[-1]),
    }
    assert opened == {"sampled_positions.npy", "sampled_steps.npy", "potential_energy.npy"}
    assert "sampled_velocities.npy" not in opened
    assert "cell_history.npy" not in opened
    # Only the .npy header (~128 bytes) was read from sampled_positions.npy.
    assert pos_bytes_read <= 256

    # Empty potential energy and zero frames preserve schema cleanly.
    empty_raw = _make_trajectory_npz_bytes(n_frames=0, n_atoms=5, empty_energy=True)
    empty_summary = inspect_npz(io.BytesIO(empty_raw), path="empty.npz")
    assert empty_summary == {
        "kind": "npz_trajectory",
        "path": "empty.npz",
        "n_frames": 0,
        "n_atoms": 5,
        "steps": [],
        "final_potential_energy": None,
    }


def test_inspect_npz_checkpoint_does_not_decompress_state_arrays():
    raw = _make_checkpoint_npz_bytes(n_atoms=4000)
    with _TrackingZipFile(io.BytesIO(raw), "r") as archive:
        summary = inspect_npz(archive, path="prod.ckpt.npz")
        opened = set(archive.opened_members)
        pos_bytes_read = archive.bytes_read_by_member["positions.npy"]

    full = load_simulation_checkpoint(io.BytesIO(raw))
    assert summary == {
        "kind": "simulation_checkpoint",
        "path": "prod.ckpt.npz",
        "n_atoms": int(full.positions.shape[0]),
        "step": int(full.step),
        "time_ps": float(full.time),
        "force_terms": list(full.force_terms),
    }
    assert opened == {"positions.npy", "step.npy", "time.npy", "force_terms.npy"}
    assert "velocities.npy" not in opened
    assert "forces.npy" not in opened
    assert "masses.npy" not in opened
    assert "neighbor_reference_positions.npy" not in opened
    assert pos_bytes_read <= 256

    # Byte-string (|S) force_terms and empty force_terms decode cleanly.
    bytes_ckpt = _zip_from_members(
        {
            "positions.npy": _npy_bytes(np.zeros((3, 3), dtype=np.float32)),
            "step.npy": _npy_bytes(np.array([42], dtype=np.int64)),
            "time.npy": _npy_bytes(np.array([1.25], dtype=np.float64)),
            "force_terms.npy": _npy_bytes(np.array([b"lj", b"pme"], dtype="|S4")),
        }
    )
    assert inspect_npz(io.BytesIO(bytes_ckpt), path="bytes.ckpt.npz")["force_terms"] == [
        "lj",
        "pme",
    ]


@pytest.mark.parametrize("version", [(1, 0), (2, 0), (3, 0)])
def test_inspect_npz_npy_versions_valid_payload_and_truncated_and_oversized_headers(
    version: tuple[int, int],
):
    # Valid v1.0, v2.0, and v3.0 headers with full 7 * 11 * 3 * 4 = 924-byte payload.
    valid_payload = np.zeros((7, 11, 3), dtype="<f4").tobytes()
    assert len(valid_payload) == 924
    valid_archive = _zip_from_members(
        {
            "sampled_positions.npy": _raw_npy_entry(
                version=version, descr="<f4", shape=(7, 11, 3), payload=valid_payload
            ),
            "sampled_steps.npy": _npy_bytes(np.arange(7, dtype=np.int32)),
            "potential_energy.npy": _npy_bytes(np.array([-1.25], dtype=np.float32)),
        }
    )
    with _TrackingZipFile(io.BytesIO(valid_archive), "r") as archive:
        summary = inspect_npz(archive, path=f"v{version[0]}.npz")
        assert archive.bytes_read_by_member["sampled_positions.npy"] <= 128
    assert summary["n_frames"] == 7
    assert summary["n_atoms"] == 11
    assert summary["final_potential_energy"] == pytest.approx(-1.25)

    # Truncated payloads (0 bytes and partial 500 bytes < 924 bytes) are rejected.
    for truncated_payload in (b"", valid_payload[:500]):
        bad_archive = _zip_from_members(
            {
                "sampled_positions.npy": _raw_npy_entry(
                    version=version, descr="<f4", shape=(7, 11, 3), payload=truncated_payload
                ),
                "sampled_steps.npy": _npy_bytes(np.arange(7, dtype=np.int32)),
                "potential_energy.npy": _npy_bytes(np.array([-1.25], dtype=np.float32)),
            }
        )
        with pytest.raises(ValueError, match="declares .* bytes from header"):
            inspect_npz(io.BytesIO(bad_archive), path="truncated.npz")

    # Oversized header length is rejected before reading header body.
    oversized_len = 50_000 if version == (1, 0) else 500_000_000
    expected_prefix_read = 10 if version == (1, 0) else 12
    oversized_entry = _raw_npy_entry(
        version=version,
        descr="<f4",
        shape=(1, 1, 3),
        payload=b"x" * 2048,
        header_len_override=oversized_len,
    )
    oversized_archive = _zip_from_members(
        {
            "sampled_positions.npy": oversized_entry,
            "sampled_steps.npy": _npy_bytes(np.arange(1, dtype=np.int32)),
            "potential_energy.npy": _npy_bytes(np.array([-1.0], dtype=np.float32)),
        }
    )
    with _TrackingZipFile(io.BytesIO(oversized_archive), "r") as archive:
        with pytest.raises(ValueError, match="oversized or empty .npy header"):
            inspect_npz(archive, path=f"oversized_v{version[0]}.npz")
        assert archive.bytes_read_by_member["sampled_positions.npy"] == expected_prefix_read


def test_inspect_npz_forged_shapes_and_invalid_dtypes_and_ranks_rejected_before_allocation():
    base_traj = {
        "sampled_positions.npy": _npy_bytes(np.zeros((2, 3, 3), dtype=np.float32)),
        "sampled_steps.npy": _npy_bytes(np.array([0, 1], dtype=np.int32)),
        "potential_energy.npy": _npy_bytes(np.array([-1.0, -2.0], dtype=np.float32)),
    }
    base_ckpt = {
        "positions.npy": _npy_bytes(np.zeros((3, 3), dtype=np.float32)),
        "step.npy": _npy_bytes(np.array([10], dtype=np.int64)),
        "time.npy": _npy_bytes(np.array([0.2], dtype=np.float64)),
        "force_terms.npy": _npy_bytes(np.array(["lj"], dtype="<U2")),
    }

    # Forged huge shapes in every inspected member are rejected via ZipInfo.file_size.
    forged_cases = [
        (base_traj, "sampled_positions.npy", "<f4", (1_000_000_000, 100, 3)),
        (base_traj, "sampled_steps.npy", "<i8", (1_000_000_000,)),
        (base_traj, "potential_energy.npy", "<f8", (1_000_000_000,)),
        (base_ckpt, "positions.npy", "<f4", (1_000_000_000, 3)),
        (base_ckpt, "step.npy", "<i8", (1_000_000_000,)),
        (base_ckpt, "time.npy", "<f8", (1_000_000_000,)),
        (base_ckpt, "force_terms.npy", "<U4", (1_000_000_000,)),
    ]
    for template, member, descr, huge_shape in forged_cases:
        members = dict(template)
        members[member] = _raw_npy_entry(
            version=(1, 0), descr=descr, shape=huge_shape, payload=b"\x00" * 16
        )
        with pytest.raises(ValueError, match="declares .* bytes from header"):
            inspect_npz(io.BytesIO(_zip_from_members(members)), path="forged.npz")

    # Object dtype is rejected in header parsing.
    obj_members = dict(base_traj)
    obj_members["sampled_positions.npy"] = _raw_npy_entry(
        version=(1, 0), descr="|O", shape=(1, 1, 3), payload=b"\x00" * 24
    )
    with pytest.raises(ValueError, match="object dtype"):
        inspect_npz(io.BytesIO(_zip_from_members(obj_members)), path="obj.npz")

    # Wrong rank or dtype on each member is rejected cleanly.
    invalid_member_arrays = [
        (base_traj, "sampled_positions.npy", np.zeros((2, 3, 2), dtype=np.float32)),
        (base_traj, "sampled_positions.npy", np.zeros((2, 3), dtype=np.float32)),
        (base_traj, "sampled_steps.npy", np.array([1], dtype=np.int32)),
        (base_ckpt, "positions.npy", np.zeros((3, 4), dtype=np.float32)),
        (base_traj, "sampled_positions.npy", np.zeros((4,), dtype=np.float32)),
        (base_traj, "sampled_positions.npy", np.zeros((2, 3, 3), dtype=np.int32)),
        (base_traj, "sampled_steps.npy", np.zeros((2, 1), dtype=np.int32)),
        (base_traj, "sampled_steps.npy", np.zeros((2,), dtype=np.float32)),
        (base_traj, "potential_energy.npy", np.zeros((2, 1), dtype=np.float32)),
        (base_traj, "potential_energy.npy", np.zeros((2,), dtype=np.int32)),
        (base_ckpt, "positions.npy", np.array(1.0, dtype=np.float32)),
        (base_ckpt, "positions.npy", np.zeros((3, 3), dtype=np.int32)),
        (base_ckpt, "step.npy", np.array([1, 2], dtype=np.int64)),
        (base_ckpt, "step.npy", np.array([1.5], dtype=np.float64)),
        (base_ckpt, "time.npy", np.array([0.1, 0.2], dtype=np.float64)),
        (base_ckpt, "time.npy", np.array([1], dtype=np.int64)),
        (base_ckpt, "force_terms.npy", np.array([["lj"]], dtype="<U2")),
        (base_ckpt, "force_terms.npy", np.array([1, 2], dtype=np.int32)),
    ]
    for template, member, bad_array in invalid_member_arrays:
        members = dict(template)
        members[member] = _npy_bytes(bad_array)
        with pytest.raises(ValueError):
            inspect_npz(io.BytesIO(_zip_from_members(members)), path="bad_schema.npz")


def test_inspect_npz_oversized_force_terms_rejected_by_caps():
    base_ckpt = {
        "positions.npy": _npy_bytes(np.zeros((2, 3), dtype=np.float32)),
        "step.npy": _npy_bytes(np.array([1], dtype=np.int64)),
        "time.npy": _npy_bytes(np.array([0.001], dtype=np.float64)),
    }

    # Too many elements (> _MAX_FORCE_TERMS) with small byte size.
    many_terms = dict(base_ckpt)
    many_terms["force_terms.npy"] = _npy_bytes(
        np.full((_MAX_FORCE_TERMS + 1,), b"a", dtype="|S1")
    )
    with pytest.raises(ValueError, match="too many force terms"):
        inspect_npz(io.BytesIO(_zip_from_members(many_terms)), path="many_terms.npz")

    # Byte payload exceeding _MAX_FORCE_TERMS_BYTES is rejected before opening the member.
    huge_terms = dict(base_ckpt)
    huge_terms["force_terms.npy"] = _npy_bytes(np.full((1024,), b"a" * 1025, dtype="|S1025"))
    raw_huge = _zip_from_members(huge_terms)
    with _TrackingZipFile(io.BytesIO(raw_huge), "r") as archive:
        with pytest.raises(ValueError, match="oversized force_terms.npy"):
            inspect_npz(archive, path="huge_terms.npz")
        assert "force_terms.npy" not in archive.opened_members


def test_inspect_npz_long_trajectory_streams_steps_and_energy_with_bounded_chunks():
    # Exact boundary _MAX_INLINE_STEPS returns the full inline steps list.
    boundary_raw = _zip_from_members(
        {
            "sampled_positions.npy": _npy_bytes(
                np.zeros((_MAX_INLINE_STEPS, 2, 3), dtype=np.float32)
            ),
            "sampled_steps.npy": _npy_bytes(np.arange(_MAX_INLINE_STEPS, dtype=np.int64) * 2),
            "potential_energy.npy": _npy_bytes(
                np.linspace(0.0, -9.5, _MAX_INLINE_STEPS, dtype=np.float64)
            ),
        }
    )
    boundary = inspect_npz(io.BytesIO(boundary_raw), path="boundary.npz")
    assert "steps_truncated" not in boundary
    assert len(boundary["steps"]) == _MAX_INLINE_STEPS
    assert boundary["steps"][0] == 0
    assert boundary["steps"][-1] == (_MAX_INLINE_STEPS - 1) * 2
    assert boundary["final_potential_energy"] == pytest.approx(-9.5)

    # Long trajectory (> _MAX_INLINE_STEPS, > 64 KiB for both steps and energies)
    # streams in fixed chunks without allocating full 1D arrays.
    n_frames = 25_000
    steps = np.arange(n_frames, dtype=np.int64) * 10
    energies = np.full(n_frames, -100.0, dtype=np.float64)
    energies[-1] = -1234.5
    long_raw = _zip_from_members(
        {
            "sampled_positions.npy": _npy_bytes(np.zeros((n_frames, 1, 3), dtype=np.float32)),
            "sampled_steps.npy": _npy_bytes(steps),
            "potential_energy.npy": _npy_bytes(energies),
        }
    )
    with _TrackingZipFile(io.BytesIO(long_raw), "r") as archive:
        summary = inspect_npz(archive, path="long.npz")
        assert archive.bytes_read_by_member["sampled_positions.npy"] <= 256
        assert archive.max_single_read_by_member["sampled_steps.npy"] <= _SKIP_CHUNK_BYTES
        assert archive.max_single_read_by_member["potential_energy.npy"] <= _SKIP_CHUNK_BYTES

    assert summary == {
        "kind": "npz_trajectory",
        "path": "long.npz",
        "n_frames": n_frames,
        "n_atoms": 1,
        "steps": [
            *steps[:_STEP_PREVIEW_EDGE].tolist(),
            *steps[-_STEP_PREVIEW_EDGE:].tolist(),
        ],
        "steps_truncated": True,
        "step_count": n_frames,
        "step_range": [0, (n_frames - 1) * 10],
        "final_potential_energy": -1234.5,
    }


def test_inspect_npz_unknown_archive_and_memory_error_propagation():
    # Unknown NPZ raises ValueError cleanly.
    unknown = io.BytesIO()
    np.savez_compressed(unknown, foo=np.arange(4, dtype=np.int32))
    with pytest.raises(ValueError, match="unsupported .npz archive"):
        inspect_npz(io.BytesIO(unknown.getvalue()), path="unknown.npz")

    # Prepared-system-like NPZ (has positions.npy without checkpoint keys) raises ValueError.
    prep_like = io.BytesIO()
    np.savez_compressed(prep_like, positions=np.zeros((3, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="unsupported .npz archive"):
        inspect_npz(io.BytesIO(prep_like.getvalue()), path="prepared_system.npz")

    # MemoryError during trajectory inspection propagates without fallback masking.
    traj_raw = _make_trajectory_npz_bytes(n_frames=4, n_atoms=3)

    class _OOMZipFile(zipfile.ZipFile):
        def open(self, name, mode="r", pwd=None, *, force_zip64=False):
            member_name = name.filename if isinstance(name, zipfile.ZipInfo) else str(name)
            if member_name == "sampled_steps.npy":
                raise MemoryError("simulated OOM")
            return super().open(name, mode=mode, pwd=pwd, force_zip64=force_zip64)

    with (
        _OOMZipFile(io.BytesIO(traj_raw), "r") as archive,
        pytest.raises(MemoryError, match="simulated OOM"),
    ):
        inspect_npz(archive, path="oom.npz")


def test_cli_cmd_inspect_end_to_end_zero_disk(monkeypatch, capsys):
    virtual_files = {
        "virtual_run.dcd": _make_dcd_bytes(n_frames=6, n_atoms=10, periodic=True),
        "virtual_empty.dcd": _make_dcd_bytes(n_frames=0, n_atoms=10, periodic=True),
        "virtual_traj.npz": _make_trajectory_npz_bytes(n_frames=5, n_atoms=4),
        "virtual_ckpt.npz": _make_checkpoint_npz_bytes(n_atoms=16),
    }
    real_open = Path.open

    def fake_open(self, mode="r", *args, **kwargs):
        if self.name in virtual_files:
            assert mode == "rb"
            return io.BytesIO(virtual_files[self.name])
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fake_open)

    rc = main(["--json", "inspect", "virtual_run.dcd"])
    assert rc == 0
    dcd_info = json.loads(capsys.readouterr().out)
    assert dcd_info["kind"] == "dcd_trajectory"
    assert dcd_info["n_frames"] == 6
    assert dcd_info["n_atoms"] == 10
    assert dcd_info["has_unit_cell"] is True
    assert dcd_info["first_cell"] == [24.0, 25.5, 27.25]

    rc = main(["--json", "inspect", "virtual_empty.dcd"])
    assert rc == 0
    empty_dcd = json.loads(capsys.readouterr().out)
    assert empty_dcd["kind"] == "dcd_trajectory"
    assert empty_dcd["n_frames"] == 0
    assert empty_dcd["has_unit_cell"] is True
    assert empty_dcd["first_cell"] is None

    rc = main(["--json", "inspect", "virtual_traj.npz"])
    assert rc == 0
    traj_info = json.loads(capsys.readouterr().out)
    assert traj_info["kind"] == "npz_trajectory"
    assert traj_info["n_frames"] == 5
    assert traj_info["n_atoms"] == 4
    assert traj_info["steps"] == [0, 5, 10, 15, 20]
    assert traj_info["final_potential_energy"] == pytest.approx(-42.5)

    rc = main(["--json", "inspect", "virtual_ckpt.npz"])
    assert rc == 0
    ckpt_info = json.loads(capsys.readouterr().out)
    assert ckpt_info["kind"] == "simulation_checkpoint"
    assert ckpt_info["n_atoms"] == 16
    assert ckpt_info["step"] == 250
    assert ckpt_info["time_ps"] == pytest.approx(0.5)
    assert ckpt_info["force_terms"] == ["bonded", "lj", "pme"]
