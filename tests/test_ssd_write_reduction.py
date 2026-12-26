"""Micro-fixture regression tests for Phase 1 SSD write-reduction changes."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from mlx_atomistic.benchmarks import dhfr_npt, dhfr_npt_runtime, md_performance
from mlx_atomistic.enhanced_sampling import bundles
from mlx_atomistic.io import ScalarLogReporter, StreamingDCDReporter, read_dcd_frames
from mlx_atomistic.md import ReporterEvent
from mlx_atomistic.prep.cli import main as cli_main
from mlx_atomistic.prep.io import save_prepared_system, synthetic_prepared_system
from mlx_atomistic.prep.runner import _artifact_from_prepared_system, run_mlx


def _load_sync_site_docs():
    """Load scripts/sync_site_docs.py without requiring scripts/ on sys.path."""

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "sync_site_docs.py"
    spec = importlib.util.spec_from_file_location("_sync_site_docs_under_test", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_gen_api_docs(monkeypatch: pytest.MonkeyPatch):
    """Load scripts/gen_api_docs.py without requiring optional griffe in test env."""

    if "griffe" not in sys.modules:
        fake_griffe = types.SimpleNamespace(
            DocstringSectionKind=types.SimpleNamespace(
                text="text",
                parameters="parameters",
                returns="returns",
                raises="raises",
                examples="examples",
                attributes="attributes",
            ),
            ParameterKind=types.SimpleNamespace(
                positional_only="pos_only",
                positional_or_keyword="pos_kw",
                var_positional="var_pos",
                keyword_only="kw_only",
                var_keyword="var_kw",
            ),
            Parser=types.SimpleNamespace(google="google"),
        )
        monkeypatch.setitem(sys.modules, "griffe", fake_griffe)
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "gen_api_docs.py"
    spec = importlib.util.spec_from_file_location("_gen_api_docs_under_test", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sample_diag_event(step: int) -> ReporterEvent:
    from types import SimpleNamespace

    state = SimpleNamespace(
        positions=np.zeros((2, 3), dtype=np.float32),
        velocities=np.zeros((2, 3), dtype=np.float32),
        masses=np.ones((2,), dtype=np.float32),
        forces=np.zeros((2, 3), dtype=np.float32),
        step=step,
        time=0.001 * step,
    )
    return ReporterEvent(
        event_type="diagnostic",
        step=step,
        time=0.001 * step,
        state=state,  # type: ignore[arg-type]
        ensemble="NVT",
        potential_energy=-1.0,
        kinetic_energy=0.5,
        total_energy=-0.5,
        temperature=300.0,
        pressure=None,
        cell=None,
        pair_count=1,
        rebuild_count=1,
        constraint_max_error=0.0,
    )


def test_sync_site_docs_idempotent_zero_mtime_and_orphan_pruning(tmp_path: Path) -> None:
    """Second run writes zero bytes, preserves non-.md files, and rejects symlinks."""

    sync_site_docs = _load_sync_site_docs()
    unrelated = tmp_path / "custom" / "keep.md"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_text("keep me\n", encoding="utf-8")
    unrelated_mtime = unrelated.stat().st_mtime_ns

    expected = {
        tmp_path / "overview.md": "# Overview\n",
        tmp_path / "mm" / "page.md": "# Page\n",
        tmp_path / "benchmarks" / "index.md": "# Benchmarks\n",
    }
    updated1, pruned1 = sync_site_docs._write_pages(expected, out_dir=tmp_path)
    assert updated1 == 3
    assert pruned1 == 0

    mtimes1 = {path: path.stat().st_mtime_ns for path in expected}
    orphan = tmp_path / "mm" / "stale" / "orphan.md"
    orphan.parent.mkdir(parents=True)
    orphan.write_text("stale\n", encoding="utf-8")
    notes = tmp_path / "mm" / "notes.txt"
    notes.write_text("keep notes\n", encoding="utf-8")

    updated2, pruned2 = sync_site_docs._write_pages(expected, out_dir=tmp_path)
    assert updated2 == 0
    assert pruned2 == 1
    assert not orphan.exists()
    assert not orphan.parent.exists()
    assert notes.read_text(encoding="utf-8") == "keep notes\n"
    assert unrelated.exists()
    assert unrelated.stat().st_mtime_ns == unrelated_mtime
    assert {path: path.stat().st_mtime_ns for path in expected} == mtimes1

    outside = tmp_path / "outside_real.md"
    outside.write_text("keep outside\n", encoding="utf-8")
    sym = tmp_path / "mm" / "orphan.md"
    sym.symlink_to(outside)
    with pytest.raises(RuntimeError, match="symlink"):
        sync_site_docs._write_pages(expected, out_dir=tmp_path)
    assert outside.read_text(encoding="utf-8") == "keep outside\n"
    sym.unlink()


def test_gen_api_docs_idempotent_zero_mtime_and_orphan_pruning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Second run writes zero bytes, preserves non-.md files, and rejects symlinks."""

    gen_api_docs = _load_gen_api_docs(monkeypatch)
    out_dir = tmp_path / "api"
    expected = {
        out_dir / "index.md": "# API\n",
        out_dir / "core.md": "# Core\n",
    }
    updated1, pruned1 = gen_api_docs._sync_generated_tree(out_dir, expected)
    assert updated1 == 2
    assert pruned1 == 0

    mtimes1 = {path: path.stat().st_mtime_ns for path in expected}
    orphan = out_dir / "old" / "removed.md"
    orphan.parent.mkdir(parents=True)
    orphan.write_text("old\n", encoding="utf-8")
    notes = out_dir / "notes.txt"
    notes.write_text("keep notes\n", encoding="utf-8")

    updated2, pruned2 = gen_api_docs._sync_generated_tree(out_dir, expected)
    assert updated2 == 0
    assert pruned2 == 1
    assert not orphan.exists()
    assert not orphan.parent.exists()
    assert notes.read_text(encoding="utf-8") == "keep notes\n"
    assert {path: path.stat().st_mtime_ns for path in expected} == mtimes1

    outside = tmp_path / "outside_api.md"
    outside.write_text("keep outside\n", encoding="utf-8")
    sym = out_dir / "orphan.md"
    sym.symlink_to(outside)
    with pytest.raises(RuntimeError, match="symlink"):
        gen_api_docs._sync_generated_tree(out_dir, expected)
    assert outside.read_text(encoding="utf-8") == "keep outside\n"
    sym.unlink()


def test_md_performance_run_atp_case_pure_ram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_atp_case runs strictly in memory with zero TemporaryDirectory or NPZ writes."""

    import tempfile

    import mlx_atomistic.prep.runner as runner_mod

    prepared = synthetic_prepared_system()

    def _forbid_tmpdir(*args, **kwargs):
        raise AssertionError("run_atp_case must not create a TemporaryDirectory")

    save_calls: list[Path] = []
    orig_save = runner_mod.save_npz_trajectory

    def _spy_save(path, *args, **kwargs):
        save_calls.append(Path(path))
        return orig_save(path, *args, **kwargs)

    monkeypatch.setattr(tempfile, "TemporaryDirectory", _forbid_tmpdir)
    monkeypatch.setattr(runner_mod, "save_npz_trajectory", _spy_save)

    res = md_performance.run_atp_case(
        prepared=prepared,
        steps=2,
        dt=0.001,
        sample_interval=1,
        diagnostic_interval=1,
        constraint_max_iterations=4,
        require_production=False,
    )
    assert save_calls == []
    assert res.finite is True
    assert res.frames == 3
    assert res.timing_boundary == "pure_compute_in_memory"
    assert res.timing_schema_version == "v2"
    assert not hasattr(res, "persisted_io_wall_s")

    from dataclasses import replace

    # _artifact_from_prepared_system must validate and normalize compatibility_report.
    art = _artifact_from_prepared_system(prepared, require_production=False)
    assert "compatibility_report" in art.metadata
    bad = replace(prepared, symbols=np.array(["H"], dtype=object))
    with pytest.raises(ValueError, match="symbols"):
        _artifact_from_prepared_system(bad, require_production=False)


def test_run_mlx_zero_write_default_read_only_input_and_alias_rejection(tmp_path: Path) -> None:
    """run_mlx writes nothing by default, respects read-only inputs, and rejects aliased outputs."""

    prepared = synthetic_prepared_system()
    ro_dir = tmp_path / "ro_prep"
    save_prepared_system(prepared, ro_dir)
    os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR)
    out_dir = tmp_path / "stream_out"
    dcd_path = out_dir / "traj.dcd"
    try:
        # Pure in-memory default writes zero files anywhere, even on read-only input.
        default_res = run_mlx(
            ro_dir,
            steps=2,
            sample_interval=1,
            temperature=0.0,
            minimize_steps=0,
            equilibration_steps=0,
        )
        assert default_res.final_state.step == 2
        assert default_res.sampled_positions.shape[0] == 0

        # Explicit dcd_out writes only DCD without hidden view.pdb or trajectory.npz.
        run_mlx(
            ro_dir,
            dcd_out=dcd_path,
            steps=2,
            sample_interval=1,
            temperature=0.0,
            minimize_steps=0,
            equilibration_steps=0,
        )
    finally:
        os.chmod(ro_dir, stat.S_IRWXU)

    assert not (ro_dir / "trajectory.npz").exists()
    assert not (ro_dir / "view.pdb").exists()
    assert not (out_dir / "view.pdb").exists()
    dcd = read_dcd_frames(dcd_path)
    assert dcd.n_frames == 3

    # Aliased outputs must fail closed before truncating an existing file.
    conflict = tmp_path / "existing.bin"
    conflict.write_bytes(b"keep")
    with pytest.raises(ValueError, match="conflicts with"):
        run_mlx(
            ro_dir,
            out=conflict,
            dcd_out=conflict,
            steps=1,
            sample_interval=1,
            temperature=0.0,
            minimize_steps=0,
            equilibration_steps=0,
        )
    assert conflict.read_bytes() == b"keep"

    with pytest.raises(ValueError, match="retain_sampled_frames=True"):
        run_mlx(
            ro_dir,
            out=tmp_path / "nope.npz",
            retain_sampled_frames=False,
            steps=1,
        )

    # out=resume_checkpoint and topology_out=resume_checkpoint must fail before mutation.
    ckpt_guard = tmp_path / "resume_guard.npz"
    ckpt_guard.write_bytes(b"preserve-checkpoint")
    for kwargs in (
        {"out": ckpt_guard, "resume_checkpoint": ckpt_guard},
        {"topology_out": ckpt_guard, "resume_checkpoint": ckpt_guard},
    ):
        with pytest.raises(ValueError, match="resume_checkpoint"):
            run_mlx(
                ro_dir,
                steps=1,
                sample_interval=1,
                temperature=0.0,
                minimize_steps=0,
                equilibration_steps=0,
                **kwargs,
            )
    assert ckpt_guard.read_bytes() == b"preserve-checkpoint"

    # Direct CLI run must not overwrite input prepared_system.json.
    prep_json = ro_dir / "prepared_system.json"
    orig_json_bytes = prep_json.read_bytes()
    with pytest.raises(ValueError, match="protected input"):
        cli_main(
            [
                "run",
                str(ro_dir),
                "--allow-nonproduction",
                "--dcd-out",
                str(prep_json),
                "--steps",
                "1",
            ]
        )
    assert prep_json.read_bytes() == orig_json_bytes

    # Staged dcd_out must not collide with equilibrated_out/prepared_system.npz.
    staged_collide = tmp_path / "staged_collide"
    eq_collide = staged_collide / "equilibrated_prepared"
    with pytest.raises(ValueError, match="equilibrated_prepared_npz"):
        cli_main(
            [
                "run",
                str(ro_dir),
                "--staged",
                "--allow-nonproduction",
                "--equilibrated-out",
                str(eq_collide),
                "--dcd-out",
                str(eq_collide / "prepared_system.npz"),
                "--minimize-steps",
                "0",
                "--heat-steps",
                "0",
                "--equil-steps",
                "1",
                "--steps",
                "1",
            ]
        )
    assert not staged_collide.exists()


def test_cli_zero_write_defaults_and_explicit_streaming_sinks(tmp_path: Path, capsys) -> None:
    """CLI direct and staged runs emit zero files unless explicit sink paths are passed."""

    prep_dir = tmp_path / "prep"
    save_prepared_system(synthetic_prepared_system(), prep_dir)
    before_files = set(prep_dir.iterdir())

    # Direct run with no output paths writes nothing to disk.
    rc = cli_main(
        [
            "--json",
            "run",
            str(prep_dir),
            "--allow-nonproduction",
            "--steps",
            "2",
            "--sample-interval",
            "1",
            "--temperature",
            "0.0",
        ]
    )
    assert rc == 0
    zero_direct = json.loads(capsys.readouterr().out)
    assert zero_direct["out"] is None
    assert zero_direct["dcd_out"] is None
    assert set(prep_dir.iterdir()) == before_files

    direct_out = tmp_path / "direct_stream"
    dcd_direct = direct_out / "stream.dcd"
    log_direct = direct_out / "thermo.csv"
    rc = cli_main(
        [
            "--json",
            "run",
            str(prep_dir),
            "--allow-nonproduction",
            "--dcd-out",
            str(dcd_direct),
            "--thermo-log-out",
            str(log_direct),
            "--dcd-flush-interval",
            "4",
            "--log-flush-interval",
            "4",
            "--steps",
            "2",
            "--sample-interval",
            "1",
            "--diagnostic-interval",
            "1",
            "--temperature",
            "0.0",
        ]
    )
    assert rc == 0
    direct_info = json.loads(capsys.readouterr().out)
    assert direct_info["out"] is None
    assert not (direct_out / "trajectory.npz").exists()
    assert not (direct_out / "view.pdb").exists()
    assert read_dcd_frames(dcd_direct).n_frames == 3
    assert log_direct.exists()

    # Staged run with no output paths writes nothing to disk.
    rc = cli_main(
        [
            "--json",
            "run",
            str(prep_dir),
            "--staged",
            "--allow-nonproduction",
            "--minimize-steps",
            "0",
            "--heat-steps",
            "0",
            "--equil-steps",
            "2",
            "--steps",
            "4",
            "--sample-interval",
            "2",
            "--diagnostic-interval",
            "2",
            "--temperature",
            "0.0",
        ]
    )
    assert rc == 0
    zero_staged = json.loads(capsys.readouterr().out)
    assert zero_staged["npz_out"] is None
    assert zero_staged["dcd_out"] is None
    assert zero_staged["equilibrated_out"] is None
    assert set(prep_dir.iterdir()) == before_files

    staged_out = tmp_path / "staged_stream"
    staged_dcd = staged_out / "production.dcd"
    staged_log = staged_out / "thermo.csv"
    rc = cli_main(
        [
            "--json",
            "run",
            str(prep_dir),
            "--staged",
            "--allow-nonproduction",
            "--dcd-out",
            str(staged_dcd),
            "--thermo-log-out",
            str(staged_log),
            "--dcd-flush-interval",
            "4",
            "--log-flush-interval",
            "4",
            "--minimize-steps",
            "0",
            "--heat-steps",
            "0",
            "--equil-steps",
            "2",
            "--steps",
            "4",
            "--sample-interval",
            "2",
            "--diagnostic-interval",
            "2",
            "--temperature",
            "0.0",
        ]
    )
    assert rc == 0
    staged_info = json.loads(capsys.readouterr().out)
    assert staged_info["npz_out"] is None
    assert staged_info["equilibrated_out"] is None
    assert staged_info["topology_out"] is None
    assert staged_info["summary_out"] is None
    assert not (staged_out / "production.npz").exists()
    assert not (staged_out / "equilibrated_prepared").exists()
    assert not (staged_out / "view.pdb").exists()
    assert read_dcd_frames(staged_dcd).n_frames == 3
    assert staged_log.exists()


def test_library_fsync_routes_through_fsync_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All three library atomic writers route fsync through _fsync_descriptor."""

    calls: list[str] = []

    monkeypatch.setattr(
        bundles,
        "_fsync_descriptor",
        lambda fd: calls.append("bundles"),
    )
    monkeypatch.setattr(
        dhfr_npt,
        "_fsync_descriptor",
        lambda fd: calls.append("dhfr_npt"),
    )
    monkeypatch.setattr(
        dhfr_npt_runtime,
        "_fsync_descriptor",
        lambda fd: calls.append("dhfr_npt_runtime"),
    )
    monkeypatch.setattr(dhfr_npt, "validate_stage_report", lambda report: None)

    bundles._atomic_write_json(tmp_path / "b.json", {"ok": True})
    dhfr_npt.write_stage_report_atomic(tmp_path / "s.json", {"ok": True})
    dhfr_npt_runtime.atomic_write_json(tmp_path / "r.json", {"ok": True})
    assert calls == ["bundles", "dhfr_npt", "dhfr_npt_runtime"]


def test_streaming_reporters_batch_writes_and_sync_headers(tmp_path: Path) -> None:
    """StreamingDCDReporter packs each frame into one write and keeps NSET exact."""

    dcd_path = tmp_path / "batched.dcd"
    write_sizes: list[int] = []

    class _CountingHandle:
        def __init__(self, inner) -> None:
            self._inner = inner

        def write(self, data):
            write_sizes.append(len(data))
            return self._inner.write(data)

        def seek(self, *args, **kwargs):
            return self._inner.seek(*args, **kwargs)

        def flush(self):
            return self._inner.flush()

        def close(self):
            return self._inner.close()

    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    with (
        pytest.raises(RuntimeError, match="boom"),
        StreamingDCDReporter(dcd_path, dt=0.001, flush_interval=8) as reporter,
    ):
        reporter.write_frame(coords, step=0)
        assert reporter._handle is not None
        reporter._handle = _CountingHandle(reporter._handle)  # type: ignore[assignment]
        write_sizes.clear()
        reporter.write_frame(coords + 0.1, step=1)
        # Single packed write for all 3 axis Fortran records (no header seek-back).
        assert len(write_sizes) == 1
        reporter.write_frame(coords + 0.2, step=2)
        assert len(write_sizes) == 2
        reporter.flush()
        assert read_dcd_frames(dcd_path).n_frames == 3
        reporter.write_frame(coords + 0.3, step=3)
        raise RuntimeError("boom")

    assert read_dcd_frames(dcd_path).n_frames == 4

    csv_path = tmp_path / "batched.csv"
    with ScalarLogReporter(csv_path, flush_interval=4) as log_rep:
        log_rep(_sample_diag_event(0))
        log_rep(_sample_diag_event(1))
        assert log_rep.record_count == 2
        log_rep.flush()
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3


def test_custom_prepared_json_is_protected_from_overwrite(tmp_path: Path) -> None:
    """Custom-named prepared JSON inputs and their NPZ arrays stay protected."""

    custom_dir = tmp_path / "custom_prep"
    save_prepared_system(synthetic_prepared_system(), custom_dir)
    custom_json = custom_dir / "custom-metadata.json"
    (custom_dir / "prepared_system.json").rename(custom_json)
    prep_npz = custom_dir / "prepared_system.npz"
    orig_json_bytes = custom_json.read_bytes()
    orig_npz_bytes = prep_npz.read_bytes()

    with pytest.raises(ValueError, match="protected input"):
        run_mlx(
            custom_json,
            dcd_out=custom_json,
            steps=1,
            sample_interval=1,
            diagnostic_interval=1,
            minimize_steps=0,
            equilibration_steps=0,
            temperature=0.0,
            require_production=False,
        )
    assert custom_json.read_bytes() == orig_json_bytes

    with pytest.raises(ValueError, match="protected input"):
        run_mlx(
            custom_json,
            dcd_out=prep_npz,
            steps=1,
            sample_interval=1,
            diagnostic_interval=1,
            minimize_steps=0,
            equilibration_steps=0,
            temperature=0.0,
            require_production=False,
        )
    assert prep_npz.read_bytes() == orig_npz_bytes

    staged_custom = tmp_path / "staged_custom"
    with pytest.raises(ValueError, match="protected input"):
        cli_main(
            [
                "run",
                str(custom_json),
                "--out",
                str(staged_custom / "production.npz"),
                "--staged",
                "--allow-nonproduction",
                "--dcd-out",
                str(custom_json),
                "--minimize-steps",
                "0",
                "--heat-steps",
                "0",
                "--equil-steps",
                "1",
                "--steps",
                "1",
            ]
        )
    assert custom_json.read_bytes() == orig_json_bytes
    assert not staged_custom.exists()


def test_atomic_savez_compressed_uses_unique_temp_name(tmp_path: Path) -> None:
    """Saving trajectory.npz must not clobber a DCD named .trajectory.npz.tmp."""

    prep_dir = tmp_path / "prep_atomic"
    save_prepared_system(synthetic_prepared_system(), prep_dir)
    out_dir = tmp_path / "out_atomic"
    npz_out = out_dir / "trajectory.npz"
    dcd_out = out_dir / ".trajectory.npz.tmp"

    run_mlx(
        prep_dir,
        out=npz_out,
        dcd_out=dcd_out,
        steps=2,
        sample_interval=1,
        diagnostic_interval=1,
        minimize_steps=0,
        equilibration_steps=0,
        temperature=0.0,
        require_production=False,
    )
    assert npz_out.exists()
    assert dcd_out.exists()
    assert read_dcd_frames(dcd_out).n_frames == 3


def test_replicas_uint8_npz_cache_hit_and_atomic_all_replicas_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replicas decode uint8 metadata, reuse fresh cache on force=False, and save atomically."""

    import mlx.core as mx

    import mlx_atomistic.prep.replicas as replicas_mod
    from mlx_atomistic.io import save_npz_trajectory

    prepared = synthetic_prepared_system()
    metadata = replicas_mod._replica_metadata(
        prepared,
        replicas=2,
        selected_replica=0,
        steps=4,
        dt=0.001,
        sample_interval=2,
        temperature=300.0,
        friction=1.0,
        seed=7,
        water_count=4,
        minimize_steps=0,
        equilibration_steps=0,
        restraint_k=10.0,
        constraint_max_iterations=40,
        diagnostic_interval=2,
        elapsed_wall_seconds=0.5,
        max_constraint_error_a=1.25e-5,
    )
    n_atoms = prepared.atom_count
    batched_result = replicas_mod._BatchedNVTResult(
        sampled_positions=mx.zeros((3, 2, n_atoms, 3), dtype=mx.float32),
        sampled_velocities=mx.zeros((3, 2, n_atoms, 3), dtype=mx.float32),
        sampled_steps=mx.array([0, 2, 4], dtype=mx.int32),
        sampled_time=mx.array([0.0, 0.002, 0.004], dtype=mx.float32),
        diagnostic_steps=mx.array([0, 2, 4], dtype=mx.int32),
        diagnostic_time=mx.array([0.0, 0.002, 0.004], dtype=mx.float32),
        potential_energy=mx.zeros((3, 2), dtype=mx.float32),
        kinetic_energy=mx.zeros((3, 2), dtype=mx.float32),
        total_energy=mx.zeros((3, 2), dtype=mx.float32),
        temperature=mx.full((3, 2), 300.0, dtype=mx.float32),
        pair_count=mx.zeros((3, 2), dtype=mx.int32),
        rebuild_count=mx.zeros((3, 2), dtype=mx.int32),
        constraint_max_error=mx.full((3, 2), 1.25e-5, dtype=mx.float32),
        selected_potential_energy_by_term={"bond": mx.zeros((3,), dtype=mx.float32)},
        final_state=types.SimpleNamespace(
            positions=mx.zeros((2, n_atoms, 3), dtype=mx.float32),
            velocities=mx.zeros((2, n_atoms, 3), dtype=mx.float32),
            masses=mx.ones((n_atoms,), dtype=mx.float32),
            forces=mx.zeros((2, n_atoms, 3), dtype=mx.float32),
            step=4,
            time=0.004,
        ),  # type: ignore[arg-type]
        target_temperature=300.0,
    )
    selected_result = replicas_mod._select_replica_result(batched_result, 0)
    out_dir = tmp_path / "replicas_cache"
    out_dir.mkdir(parents=True)
    traj_path = out_dir / "trajectory.npz"
    symbols = tuple(str(item) for item in prepared.symbols.tolist())
    save_npz_trajectory(
        traj_path,
        selected_result,
        symbols=symbols,
        cell=None,
        metadata=metadata,
    )

    with np.load(traj_path, allow_pickle=False) as raw:
        assert np.asarray(raw["metadata_json"]).dtype == np.uint8

    decoded = replicas_mod._load_trajectory_metadata(traj_path)
    assert decoded["workflow"] == replicas_mod.REPLICA_WORKFLOW
    assert decoded["max_constraint_error_A"] == pytest.approx(1.25e-5)
    assert replicas_mod._matching_replica_metadata(
        traj_path,
        replicas=2,
        selected_replica=0,
        atoms_per_replica=n_atoms,
        steps=4,
        dt=0.001,
        sample_interval=2,
        water_count=4,
        minimize_steps=0,
        equilibration_steps=0,
        restraint_k=10.0,
        constraint_max_iterations=40,
        diagnostic_interval=2,
        temperature=300.0,
        friction=1.0,
        seed=7,
        prepared_fingerprint=metadata["prepared_fingerprint"],
        expected_frames=3,
        expected_diagnostic_points=3,
        all_replicas=False,
    )

    # Legacy string-scalar metadata_json remains decodable.
    legacy_path = tmp_path / "legacy_scalar_meta.npz"
    np.savez_compressed(legacy_path, metadata_json=np.asarray(json.dumps({"legacy": True})))
    assert replicas_mod._load_trajectory_metadata(legacy_path) == {"legacy": True}

    # _save_all_replicas_trajectory uses atomic uint8 encoding.
    atomic_calls: list[Path] = []
    orig_atomic = replicas_mod._atomic_savez_compressed

    def _spy_atomic(path: Path, payload: dict[str, object]) -> None:
        atomic_calls.append(Path(path))
        assert np.asarray(payload["metadata_json"]).dtype == np.uint8
        orig_atomic(path, payload)

    monkeypatch.setattr(replicas_mod, "_atomic_savez_compressed", _spy_atomic)
    all_path = out_dir / replicas_mod.ALL_REPLICAS_TRAJECTORY_NAME
    replicas_mod._save_all_replicas_trajectory(
        all_path,
        batched_result,
        symbols=symbols,
        cell=None,
        metadata=metadata,
    )
    assert atomic_calls == [all_path]
    assert replicas_mod._load_trajectory_metadata(all_path)["replicas"] == 2

    # Cache hit on force=False avoids simulating and avoids rewriting trajectory.npz.
    orig_mtime = traj_path.stat().st_mtime_ns
    monkeypatch.setattr(
        replicas_mod,
        "ensure_solvated_ligand_receptor_prepared",
        lambda *_a, **_kw: {"prepared": prepared, "generated_artifact": False},
    )
    monkeypatch.setattr(
        replicas_mod,
        "validate_complete_solvated_ligand_receptor_system",
        lambda _prepared: None,
    )

    def _forbid_simulate(*_args, **_kwargs):
        raise AssertionError("_simulate_batched_nvt must not run on a fresh cache hit")

    monkeypatch.setattr(replicas_mod, "_simulate_batched_nvt", _forbid_simulate)
    summary = replicas_mod.run_ligand_receptor_replicas(
        out=traj_path,
        prepared_out=out_dir,
        replicas=2,
        selected_replica=0,
        steps=4,
        dt=0.001,
        sample_interval=2,
        water_count=4,
        minimize_steps=0,
        equilibration_steps=0,
        restraint_k=10.0,
        constraint_max_iterations=40,
        diagnostic_interval=2,
        force=False,
    )
    assert summary.generated_trajectory is False
    assert traj_path.stat().st_mtime_ns == orig_mtime

    # profile_ligand_receptor_performance reuses in-memory max_constraint_error_A without disk read.
    monkeypatch.setattr(
        replicas_mod,
        "profile_batched_components",
        lambda *_a, **_kw: {"force_total_ms": 1.0},
    )
    monkeypatch.setattr(
        replicas_mod,
        "run_ligand_receptor_replicas",
        lambda *_a, **_kw: summary,
    )

    def _forbid_disk_error(_path):
        raise AssertionError("_max_constraint_error must not re-read trajectory.npz from disk")

    monkeypatch.setattr(replicas_mod, "_max_constraint_error", _forbid_disk_error)
    rows = replicas_mod.profile_ligand_receptor_performance(
        durations_ps=(0.004,),
        replica_counts=(2,),
        dt=0.001,
        sample_interval=2,
    )
    assert len(rows) == 1
    assert rows[0]["max_constraint_error_A"] == pytest.approx(1.25e-5)


def test_streaming_reporter_defaults_and_runner_single_read_and_resume_view_pdb(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reporters default to flush_interval=32, runners decompress NPZ once, resume skips PDB."""

    import inspect

    import mlx_atomistic.prep.runner as runner_mod
    from mlx_atomistic.prep.runner import run_steered_mlx

    dcd_sig = inspect.signature(StreamingDCDReporter.__init__)
    log_sig = inspect.signature(ScalarLogReporter.__init__)
    run_sig = inspect.signature(run_mlx)
    assert dcd_sig.parameters["flush_interval"].default == 32
    assert log_sig.parameters["flush_interval"].default == 32
    assert run_sig.parameters["dcd_flush_interval"].default == 32
    assert run_sig.parameters["thermo_log_flush_interval"].default == 32

    prepared = synthetic_prepared_system()
    prep_dir = tmp_path / "prep_single_read"
    save_prepared_system(prepared, prep_dir)

    npz_loads: list[Path] = []
    orig_np_load = np.load

    def _spy_np_load(file, *args, **kwargs):
        path = Path(file) if isinstance(file, (str, os.PathLike)) else None
        if path is not None and path.name == "prepared_system.npz":
            npz_loads.append(path)
        return orig_np_load(file, *args, **kwargs)

    monkeypatch.setattr(np, "load", _spy_np_load)

    # 1. run_mlx reads and decompresses prepared_system.npz once and writes no hidden view.pdb.
    out_stream = tmp_path / "stream_out"
    ckpt_path = out_stream / "seg1.ckpt.npz"
    run_mlx(
        prep_dir,
        retain_sampled_frames=False,
        dcd_out=out_stream / "seg1.dcd",
        checkpoint_out=ckpt_path,
        steps=2,
        sample_interval=1,
        diagnostic_interval=1,
        temperature=0.0,
        minimize_steps=0,
        equilibration_steps=0,
        require_production=False,
    )
    assert len(npz_loads) == 1
    assert not (prep_dir / "view.pdb").exists()
    assert not (out_stream / "view.pdb").exists()

    # 2. Resume with topology_out=None never invokes write_view_pdb.
    pdb_writes: list[Path] = []
    orig_write_pdb = runner_mod.write_view_pdb

    def _spy_write_pdb(path, prep):
        pdb_writes.append(Path(path))
        return orig_write_pdb(path, prep)

    monkeypatch.setattr(runner_mod, "write_view_pdb", _spy_write_pdb)
    npz_loads.clear()
    run_mlx(
        prep_dir,
        retain_sampled_frames=False,
        dcd_out=out_stream / "seg2.dcd",
        resume_checkpoint=ckpt_path,
        steps=2,
        sample_interval=1,
        diagnostic_interval=1,
        temperature=0.0,
        minimize_steps=0,
        equilibration_steps=0,
        require_production=False,
    )
    assert len(npz_loads) == 1
    assert pdb_writes == []

    # 3. Explicit topology_out writes view.pdb only to that requested path.
    explicit_pdb = tmp_path / "explicit_top" / "view.pdb"
    run_mlx(
        prep_dir,
        dcd_out=tmp_path / "explicit_top" / "traj.dcd",
        topology_out=explicit_pdb,
        steps=1,
        sample_interval=1,
        diagnostic_interval=1,
        temperature=0.0,
        minimize_steps=0,
        equilibration_steps=0,
        require_production=False,
    )
    assert not (prep_dir / "view.pdb").exists()
    assert explicit_pdb.exists()
    assert pdb_writes == [explicit_pdb]

    # 4. run_steered_mlx reads and decompresses prepared_system.npz exactly once.
    from dataclasses import replace

    steered_prep_dir = tmp_path / "prep_steered_single_read"
    steered_prepared = replace(
        prepared,
        metadata=replace(
            prepared.metadata,
            units={
                "coordinates": "angstrom",
                "mass": "dalton",
                "charge": "elementary_charge",
                "energy": "kilojoule_per_mole",
                "time": "picosecond",
                "temperature": "kelvin",
            },
        ),
    )
    save_prepared_system(steered_prepared, steered_prep_dir)
    npz_loads.clear()
    steered_out = tmp_path / "steered.npz"
    run_steered_mlx(
        steered_prep_dir,
        out=steered_out,
        steps=2,
        sample_interval=1,
        diagnostic_interval=1,
        temperature=0.0,
        minimize_steps=0,
        equilibration_steps=0,
    )
    assert len(npz_loads) == 1
    assert steered_out.exists()
