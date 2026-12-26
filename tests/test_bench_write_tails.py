"""Focused zero-GPU unit tests for PME --no-out, LAMMPS staging, and replica prep dedup."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mlx_atomistic.benchmarks import pme_performance
from mlx_atomistic.prep import replicas as replicas_mod
from mlx_atomistic.prep import solvated_example

ROOT = Path(__file__).resolve().parents[1]


def _load_m5max_reference():
    name = "benchmark_m5max_reference_under_test"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    path = ROOT / "scripts" / "benchmark_m5max_reference.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _stub_pme_payload() -> dict[str, object]:
    return {
        "benchmark_name": "pme_performance",
        "status": "ok",
        "finite": True,
        "parity": {"fixture": "amber-small", "status": "ok", "passed": True},
        "diagnostics": {"atom_count": 12, "mesh_shape": [8, 8, 8]},
        "timings": [{"name": "total", "median_s": 0.001, "category": "end_to_end"}],
        "raw_output_path": "placeholder",
    }


def test_pme_performance_no_out_skips_disk_writes_and_rejects_conflict(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(pme_performance, "build_payload", lambda **_kw: _stub_pme_payload())

    def _forbidden_write(*_args, **_kwargs):
        raise AssertionError("_write_payload must not run when --no-out is set")

    monkeypatch.setattr(pme_performance, "_write_payload", _forbidden_write)

    pme_performance.main(["--no-out", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["raw_output_path"] is None

    with pytest.raises(SystemExit) as exc:
        pme_performance.main(["--no-out", "--out-dir", str(tmp_path)])
    assert exc.value.code == 2
    capsys.readouterr()


def test_pme_performance_out_dir_preserves_json_persistence(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(pme_performance, "build_payload", lambda **_kw: _stub_pme_payload())
    pme_performance.main(["--out-dir", str(tmp_path), "--json"])
    out_file = tmp_path / "pme-profile.json"
    assert out_file.is_file()
    printed = json.loads(capsys.readouterr().out)
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert printed["raw_output_path"] == str(out_file)
    assert saved["raw_output_path"] == str(out_file)


def test_m5max_reference_lammps_staging_skips_identical_copies_and_unlinks_symlinks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    m5 = _load_m5max_reference()
    src_dir = tmp_path / "inputs"
    src_dir.mkdir()
    in_script = src_dir / "in.lj"
    data_dep = src_dir / "data.lj"
    in_script.write_text("units real\n", encoding="utf-8")
    data_dep.write_text("LAMMPS data\n", encoding="utf-8")

    dest = tmp_path / "staged.lj"
    assert m5._stage_file_if_changed(in_script, dest) is True
    assert dest.read_text(encoding="utf-8") == "units real\n"

    copy_calls: list[tuple[Path, Path]] = []
    real_copy2 = shutil.copy2

    def _spy_copy2(src, dst, *args, **kwargs):
        copy_calls.append((Path(src), Path(dst)))
        return real_copy2(src, dst, *args, **kwargs)

    monkeypatch.setattr(m5.shutil, "copy2", _spy_copy2)
    assert m5._stage_file_if_changed(in_script, dest) is False
    assert copy_calls == []
    assert m5._stage_file_if_changed(in_script, in_script) is False
    assert copy_calls == []

    in_script.write_text("units metal\n", encoding="utf-8")
    assert m5._stage_file_if_changed(in_script, dest) is True
    assert len(copy_calls) == 1
    assert dest.read_text(encoding="utf-8") == "units metal\n"

    outside = tmp_path / "outside.txt"
    outside.write_text("protected outside payload\n", encoding="utf-8")
    link_dest = tmp_path / "symlink.lj"
    link_dest.symlink_to(outside)
    copy_calls.clear()
    assert m5._stage_file_if_changed(in_script, link_dest) is True
    assert not link_dest.is_symlink()
    assert link_dest.read_text(encoding="utf-8") == "units metal\n"
    assert outside.read_text(encoding="utf-8") == "protected outside payload\n"

    # End-to-end _execute_lammps_case stages on first run and skips identical copies on second.
    monkeypatch.setattr(m5, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(m5, "_probe_lammps", lambda: {"packaged_executable": "/bin/echo"})

    def _fake_run(args, *, cwd, **_kwargs):
        (Path(cwd) / "log.lammps").write_text(
            "Loop time of 0.01 on 1 procs for 10 steps with 32 atoms\n",
            encoding="utf-8",
        )
        (Path(cwd) / "screen.txt").write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(m5.subprocess, "run", _fake_run)
    base_record = {
        "work_dir": "work/lammps",
        "raw_output_path": "work/raw.json",
        "input_script": "inputs/in.lj",
        "dependencies": ["inputs/data.lj"],
        "acceleration_classification": "full_gpu_opencl",
        "steps": 10,
        "dt_ps": 0.002,
    }
    copy_calls.clear()
    first = m5._execute_lammps_case(dict(base_record))
    assert first["status"] == "ok"
    assert len(copy_calls) == 2

    copy_calls.clear()
    second = m5._execute_lammps_case(dict(base_record))
    assert second["status"] == "ok"
    assert copy_calls == []


def test_replica_profile_refreshes_prepared_once_per_row_under_force(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ensure_calls: list[tuple[Path, bool]] = []
    save_calls: list[Path] = []
    real_save = solvated_example.save_prepared_system
    real_ensure = replicas_mod.ensure_solvated_ligand_receptor_prepared

    def _spy_save(prepared, out_dir):
        save_calls.append(Path(out_dir))
        return real_save(prepared, out_dir)

    def _spy_ensure(out_dir, *, water_count=48, force=False):
        ensure_calls.append((Path(out_dir), bool(force)))
        return real_ensure(out_dir, water_count=water_count, force=force)

    monkeypatch.setattr(solvated_example, "save_prepared_system", _spy_save)
    monkeypatch.setattr(replicas_mod, "ensure_solvated_ligand_receptor_prepared", _spy_ensure)

    def _fast_profile_components(
        prepared_dir,
        *,
        replicas=4,
        water_count=48,
        restraint_k=10.0,
        constraint_max_iterations=40,
        force=False,
        repeats=1,
    ):
        del restraint_k, constraint_max_iterations, repeats
        status = replicas_mod.ensure_solvated_ligand_receptor_prepared(
            prepared_dir,
            water_count=water_count,
            force=force,
        )
        n_atoms = int(status["prepared"].atom_count)
        return {
            "force_total_ms": 0.1,
            "constraint_position_ms": 0.05,
            "constraint_velocity_ms": 0.05,
            "diagnostic_by_term_ms": 0.02,
            "component_profile_repeats": 1,
            "atoms_per_replica": n_atoms,
            "gpu_visible_atoms": n_atoms * replicas,
            "gpu_visible_dense_pair_slots": replicas * n_atoms * n_atoms,
        }

    def _stub_batched_nvt(positions_batch, velocities, *, masses, steps, **_kwargs):
        pos = replicas_mod.as_mx_array(np.asarray(positions_batch, dtype=np.float32))
        vel = replicas_mod.as_mx_array(np.asarray(velocities, dtype=np.float32))
        masses_mx = replicas_mod.as_mx_array(np.asarray(masses, dtype=np.float32))
        forces = replicas_mod.mx.zeros_like(pos)
        zeros = replicas_mod.as_mx_array(np.zeros((2, pos.shape[0]), dtype=np.float32))
        steps_arr = replicas_mod.as_mx_array(np.array([0, steps], dtype=np.int32))
        time_arr = replicas_mod.as_mx_array(
            np.array([0.0, float(steps) * 0.001], dtype=np.float32)
        )
        return replicas_mod._BatchedNVTResult(
            sampled_positions=replicas_mod.mx.stack([pos, pos]),
            sampled_velocities=replicas_mod.mx.stack([vel, vel]),
            sampled_steps=steps_arr,
            sampled_time=time_arr,
            diagnostic_steps=steps_arr,
            diagnostic_time=time_arr,
            potential_energy=zeros,
            kinetic_energy=zeros,
            total_energy=zeros,
            temperature=zeros,
            pair_count=replicas_mod.as_mx_array(np.zeros((2, pos.shape[0]), dtype=np.int32)),
            rebuild_count=replicas_mod.as_mx_array(np.zeros((2, pos.shape[0]), dtype=np.int32)),
            constraint_max_error=zeros,
            selected_potential_energy_by_term={},
            final_state=SimpleNamespace(
                positions=pos,
                velocities=vel,
                masses=masses_mx,
                forces=forces,
                step=int(steps),
                time=float(steps) * 0.001,
            ),
            target_temperature=300.0,
        )

    monkeypatch.setattr(replicas_mod, "profile_batched_components", _fast_profile_components)
    monkeypatch.setattr(replicas_mod, "_simulate_batched_nvt", _stub_batched_nvt)

    profile_dir = tmp_path / "profile"
    rows = replicas_mod.profile_ligand_receptor_performance(
        profile_dir,
        durations_ps=[0.001],
        replica_counts=[1, 2],
        dt=0.001,
        sample_interval=1,
        water_count=4,
        minimize_steps=0,
        equilibration_steps=0,
        force=True,
    )
    assert len(rows) == 2
    row_r1 = profile_dir / "0.001ps-r1"
    row_r2 = profile_dir / "0.001ps-r2"
    assert ensure_calls == [
        (row_r1, True),
        (row_r1, False),
        (row_r2, True),
        (row_r2, False),
    ]
    assert save_calls == [row_r1, row_r2]

    # Direct run_ligand_receptor_replicas(..., prepared_out=..., force=True) refreshes prepared.
    ensure_calls.clear()
    save_calls.clear()
    direct_dir = tmp_path / "direct"
    summary = replicas_mod.run_ligand_receptor_replicas(
        out=direct_dir / "trajectory.npz",
        prepared_out=direct_dir,
        replicas=1,
        steps=1,
        dt=0.001,
        sample_interval=1,
        water_count=4,
        minimize_steps=0,
        equilibration_steps=0,
        force=True,
    )
    assert summary.generated_artifact is True
    assert summary.generated_trajectory is True
    assert ensure_calls == [(direct_dir, True)]
    assert save_calls == [direct_dir]
