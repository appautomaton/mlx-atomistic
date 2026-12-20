"""Tests for scripts/worktree.py using tiny temporary Git repositories."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "worktree.py"


def _load_worktree_module():
    spec = importlib.util.spec_from_file_location("worktree_cli", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


wt = _load_worktree_module()


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        text=True,
        capture_output=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(
    tmp_path: Path,
    *,
    with_vendors: bool = True,
    with_models: bool = True,
    gitignore_root_results: bool = True,
) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")

    ignore_lines = [
        ".agent/",
        ".venv/",
        "__pycache__/",
        "*.pyc",
        ".pytest_cache/",
        ".ruff_cache/",
        ".DS_Store",
        "outputs/",
        "scratch/",
        "*.npz",
        "*.npy",
        ".env",
        ".env.*",
        "vendors",
        "results/",
    ]
    if gitignore_root_results:
        ignore_lines.append("/results")

    (repo / ".gitignore").write_text("\n".join(ignore_lines) + "\n", encoding="utf-8")
    (repo / "README.md").write_text("demo\n", encoding="utf-8")
    (repo / "pkg").mkdir()
    (repo / "pkg" / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git(repo, "add", ".gitignore", "README.md", "pkg/mod.py")
    _git(repo, "commit", "-m", "initial")

    if with_vendors:
        (repo / "vendors" / "openmm").mkdir(parents=True)
        (repo / "vendors" / "openmm" / "README.txt").write_text("ref\n", encoding="utf-8")
    if with_models:
        (repo / "results" / "models" / "aceff").mkdir(parents=True)
        (repo / "results" / "models" / "aceff" / "weights.bin").write_text("w\n", encoding="utf-8")

    return repo.resolve()


def _make_stub_uv(tmp_path: Path, *, mode: str = "ok") -> tuple[Path, Path]:
    log_path = tmp_path / "uv_stub_log.json"
    stub = tmp_path / f"uv-stub-{mode}.py"
    code = f"""#!{sys.executable}
import json, os, pathlib, sys

log_path = pathlib.Path({str(log_path)!r})
cwd = pathlib.Path.cwd()
payload = {{
    "argv": sys.argv[1:],
    "cwd": str(cwd.resolve()),
    "env_present": {{
        k: os.environ.get(k)
        for k in [
            "UV_PROJECT_ENVIRONMENT",
            "VIRTUAL_ENV",
            "VIRTUAL_ENV_PROMPT",
            "UV_ACTIVE",
            "CONDA_PREFIX",
            "PYTHONHOME",
            "UV_CACHE_DIR",
        ]
    }},
}}
log_path.write_text(json.dumps(payload), encoding="utf-8")
mode = {mode!r}
if mode == "fail":
    sys.stderr.write("simulated uv sync failure\\n")
    sys.exit(2)
if mode == "fail_dirty":
    (cwd / "notes.txt").write_text("user notes\\n", encoding="utf-8")
    (cwd / ".env").write_text("SECRET=1\\n", encoding="utf-8")
    sys.stderr.write("simulated uv sync failure after writes\\n")
    sys.exit(42)
if mode == "fail_commit":
    import subprocess
    (cwd / "hook.txt").write_text("committed\\n", encoding="utf-8")
    subprocess.run(["git", "add", "hook.txt"], cwd=cwd, check=True)
    subprocess.run(["git", "commit", "-m", "hook commit"], cwd=cwd, check=True)
    sys.exit(42)
if mode == "ok":
    venv_bin = cwd / ".venv" / "bin"
    venv_bin.mkdir(parents=True, exist_ok=True)
    (venv_bin / "python").write_text("#!/bin/sh\\n", encoding="utf-8")
sys.exit(0)
"""
    stub.write_text(code, encoding="utf-8")
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    return stub, log_path


def test_create_list_remove_from_primary_and_linked_worktree(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    primary_head = _git(repo, "rev-parse", "HEAD")

    # Dirty primary checkout should stay untouched and never leak into the new worktree.
    (repo / "README.md").write_text("dirty edit\n", encoding="utf-8")
    (repo / "untracked.txt").write_text("local note\n", encoding="utf-8")

    created_a = wt.create_worktree("alpha", repo_dir=repo, sync=False)
    wt_a = Path(created_a["path"])
    assert wt_a == repo / ".agent" / "worktrees" / "alpha"
    assert created_a["branch"] == "feat/alpha"
    assert created_a["base_commit"] == primary_head
    assert created_a["results_symlink_ignored"] is True

    # New worktree must be clean and match committed base, not dirty edits.
    assert (wt_a / "README.md").read_text(encoding="utf-8") == "demo\n"
    assert not (wt_a / "untracked.txt").exists()
    assert _git(wt_a, "status", "--porcelain") == ""

    # Staging all files must never stage the results or vendors symlinks.
    _git(wt_a, "add", "-A")
    assert _git(wt_a, "diff", "--cached", "--name-only") == ""

    # Shared vendors and models links resolve properly, while results is isolated per worktree.
    assert (wt_a / "vendors").is_symlink()
    assert (wt_a / "vendors").resolve() == (repo / "vendors").resolve()
    assert (wt_a / "results").is_symlink()
    assert (wt_a / "results" / "models").is_symlink()
    assert (wt_a / "results" / "models").resolve() == (repo / "results" / "models").resolve()

    # Creating from a subdirectory inside linked worktree alpha still targets PRIMARY.
    created_b = wt.create_worktree("beta", repo_dir=wt_a / "pkg", sync=False)
    wt_b = Path(created_b["path"])
    assert wt_b == repo / ".agent" / "worktrees" / "beta"
    assert not (wt_a / ".agent").exists()
    assert created_b["results_dir"] != created_a["results_dir"]

    # Per-tree results stay separate.
    (wt_a / "results" / "out.txt").write_text("from alpha\n", encoding="utf-8")
    assert not (wt_b / "results" / "out.txt").exists()
    assert not (repo / "results" / "out.txt").exists()

    # Primary branch and dirty files stayed completely untouched.
    assert _git(repo, "branch", "--show-current") == "main"
    assert (repo / "README.md").read_text(encoding="utf-8") == "dirty edit\n"

    info = wt.list_worktrees(repo_dir=wt_a)
    assert info["primary"]["path"] == str(repo)
    managed_names = [m["name"] for m in info["managed"]]
    assert managed_names == ["alpha", "beta"]

    # Remove beta (empty results dir -> pruned cleanly).
    rm_b = wt.remove_worktree("beta", repo_dir=repo)
    assert rm_b["results_preserved"] is False
    assert not wt_b.exists()
    assert not Path(created_b["results_dir"]).exists()
    assert (repo / "vendors" / "openmm" / "README.txt").exists()
    assert (repo / "results" / "models" / "aceff" / "weights.bin").exists()

    # Remove alpha (has output -> durable results dir preserved intact, no copy).
    rm_a = wt.remove_worktree("alpha", repo_dir=repo)
    assert rm_a["results_preserved"] is True
    assert rm_a["saved_outputs"] == ["out.txt"]
    assert not wt_a.exists()
    preserved_out = Path(created_a["results_dir"]) / "out.txt"
    assert preserved_out.read_text(encoding="utf-8") == "from alpha\n"


def test_name_validation_traversal_and_symlink_guards(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)

    bad_names = [
        "",
        "../escape",
        "a/b",
        "a\\b",
        ".hidden",
        "-leading",
        "UpperCase",
        "a..b",
        "trail.",
        "ref.lock",
        "with space",
        "a" * 65,
    ]
    for bad in bad_names:
        with pytest.raises(wt.WorktreeError):
            wt.validate_name(bad)
        with pytest.raises(wt.WorktreeError):
            wt.create_worktree(bad, repo_dir=repo, sync=False)
        with pytest.raises(wt.WorktreeError):
            wt.remove_worktree(bad, repo_dir=repo)

    # Symlinked .agent directory is refused.
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, repo / ".agent")
    with pytest.raises(wt.WorktreeError, match="symlinked directory"):
        wt.create_worktree("safe", repo_dir=repo, sync=False)
    (repo / ".agent").unlink()

    # Symlinked .agent/worktrees is refused.
    (repo / ".agent").mkdir()
    os.symlink(outside, repo / ".agent" / "worktrees")
    with pytest.raises(wt.WorktreeError, match="symlinked directory"):
        wt.create_worktree("safe", repo_dir=repo, sync=False)
    (repo / ".agent" / "worktrees").unlink()

    # Symlinked target path under .agent/worktrees is refused on remove too.
    (repo / ".agent" / "worktrees").mkdir()
    os.symlink(outside, repo / ".agent" / "worktrees" / "evil")
    with pytest.raises(wt.WorktreeError, match="symlink"):
        wt.remove_worktree("evil", repo_dir=repo)


def test_preexisting_path_and_branch_never_destroyed(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)

    # Preexisting path at .agent/worktrees/existing.
    pre_dir = repo / ".agent" / "worktrees" / "existing"
    pre_dir.mkdir(parents=True)
    sentinel = pre_dir / "keep.txt"
    sentinel.write_text("do not delete\n", encoding="utf-8")

    with pytest.raises(wt.WorktreeError, match="already exists"):
        wt.create_worktree("existing", repo_dir=repo, sync=False)
    assert sentinel.read_text(encoding="utf-8") == "do not delete\n"

    # Case-insensitive sibling collision check.
    pre_upper = repo / ".agent" / "worktrees" / "CaseName"
    pre_upper.mkdir()
    with pytest.raises(wt.WorktreeError, match="already exists|collides"):
        wt.create_worktree("casename", repo_dir=repo, sync=False)
    assert pre_upper.is_dir()

    # Preexisting branch must never be overwritten or deleted on create failure.
    _git(repo, "branch", "feat/taken")
    taken_sha = _git(repo, "rev-parse", "refs/heads/feat/taken")
    with pytest.raises(wt.WorktreeError, match="Branch .* already exists"):
        wt.create_worktree("taken", repo_dir=repo, sync=False)
    assert _git(repo, "rev-parse", "refs/heads/feat/taken") == taken_sha
    assert not (repo / ".agent" / "worktrees" / "taken").exists()


def test_uv_sync_env_sanitization_and_failed_setup_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)

    # Inherited venv overrides must be stripped while cache dir stays preserved.
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/tmp/wrong-venv")
    monkeypatch.setenv("VIRTUAL_ENV", "/tmp/wrong-venv")
    monkeypatch.setenv("UV_ACTIVE", "1")
    monkeypatch.setenv("UV_CACHE_DIR", "/tmp/shared-uv-cache")

    ok_stub, ok_log = _make_stub_uv(tmp_path, mode="ok")
    created = wt.create_worktree("synced", repo_dir=repo, sync=True, uv_bin=str(ok_stub))
    wt_path = Path(created["path"])
    assert (wt_path / ".venv" / "bin" / "python").is_file()

    log_data = json.loads(ok_log.read_text(encoding="utf-8"))
    assert log_data["argv"] == ["sync", "--locked"]
    assert log_data["cwd"] == str(wt_path.resolve())
    assert log_data["env_present"]["UV_PROJECT_ENVIRONMENT"] is None
    assert log_data["env_present"]["VIRTUAL_ENV"] is None
    assert log_data["env_present"]["UV_ACTIVE"] is None
    assert log_data["env_present"]["UV_CACHE_DIR"] == "/tmp/shared-uv-cache"

    # Failed uv sync rolls back cleanly without leaving worktree, branch, meta, or empty results.
    fail_stub, _ = _make_stub_uv(tmp_path, mode="fail")
    with pytest.raises(wt.WorktreeError, match="Rollback completed cleanly"):
        wt.create_worktree("broken", repo_dir=repo, sync=True, uv_bin=str(fail_stub))
    assert not (repo / ".agent" / "worktrees" / "broken").exists()
    assert not (repo / ".agent" / "worktrees" / ".meta" / "broken.json").exists()
    assert _git(repo, "branch", "--list", "feat/broken") == ""

    # Stub exiting 0 without creating worktree/.venv (redirected env) also fails and rolls back.
    novenv_stub, _ = _make_stub_uv(tmp_path, mode="novenv")
    with pytest.raises(wt.WorktreeError, match="Expected per-worktree virtual environment"):
        wt.create_worktree("redirected", repo_dir=repo, sync=True, uv_bin=str(novenv_stub))
    assert not (repo / ".agent" / "worktrees" / "redirected").exists()
    assert _git(repo, "branch", "--list", "feat/redirected") == ""

    # Missing uv binary produces clean WorktreeError and rollback.
    with pytest.raises(wt.WorktreeError, match="uv executable not found"):
        wt.create_worktree("nouv", repo_dir=repo, sync=True, uv_bin=str(tmp_path / "missing-uv"))
    assert not (repo / ".agent" / "worktrees" / "nouv").exists()
    assert _git(repo, "branch", "--list", "feat/nouv") == ""


def test_remove_blocks_dirty_unexpected_ignored_unmanaged_and_unmerged(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    ok_stub, _ = _make_stub_uv(tmp_path, mode="ok")
    created = wt.create_worktree("guard", repo_dir=repo, sync=True, uv_bin=str(ok_stub))
    wt_path = Path(created["path"])

    # Ephemeral caches inside the tree are allowed on removal.
    (wt_path / ".pytest_cache").mkdir()
    (wt_path / ".pytest_cache" / "README.md").write_text("cache\n", encoding="utf-8")
    (wt_path / "pkg" / "__pycache__").mkdir()
    (wt_path / "pkg" / "__pycache__" / "mod.cpython-313.pyc").write_bytes(b"pyc")

    # 1. Tracked edit blocks removal.
    (wt_path / "README.md").write_text("edited\n", encoding="utf-8")
    with pytest.raises(wt.WorktreeError, match="dirty worktree"):
        wt.remove_worktree("guard", repo_dir=repo)
    (wt_path / "README.md").write_text("demo\n", encoding="utf-8")

    # 2. Untracked file blocks removal.
    (wt_path / "note.txt").write_text("wip\n", encoding="utf-8")
    with pytest.raises(wt.WorktreeError, match="dirty worktree"):
        wt.remove_worktree("guard", repo_dir=repo)
    (wt_path / "note.txt").unlink()

    # 3. Unexpected ignored directory/files block removal with actionable guidance.
    (wt_path / "outputs").mkdir()
    (wt_path / "outputs" / "traj.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(wt.WorktreeError, match="unexpected ignored data"):
        wt.remove_worktree("guard", repo_dir=repo)
    (wt_path / "outputs" / "traj.json").unlink()
    (wt_path / "outputs").rmdir()

    (wt_path / "pkg" / "dump.npz").write_bytes(b"npz")
    with pytest.raises(wt.WorktreeError, match="unexpected ignored data"):
        wt.remove_worktree("guard", repo_dir=repo)
    (wt_path / "pkg" / "dump.npz").unlink()

    # 4. Replacing results symlink with a real directory blocks removal.
    saved_target = os.readlink(wt_path / "results")
    (wt_path / "results").unlink()
    (wt_path / "results").mkdir()
    (wt_path / "results" / "manual.txt").write_text("keep me\n", encoding="utf-8")
    with pytest.raises(wt.WorktreeError, match="unexpected ignored data"):
        wt.remove_worktree("guard", repo_dir=repo)
    (wt_path / "results" / "manual.txt").unlink()
    (wt_path / "results").rmdir()
    os.symlink(saved_target, wt_path / "results")

    # 5. Removing from inside the worktree itself is refused.
    with pytest.raises(wt.WorktreeError, match="running from inside"):
        wt.remove_worktree("guard", repo_dir=wt_path)

    # 6. Unmanaged directory at .agent/worktrees/stray is refused.
    stray = repo / ".agent" / "worktrees" / "stray"
    stray.mkdir()
    (stray / "important.txt").write_text("keep\n", encoding="utf-8")
    with pytest.raises(wt.WorktreeError, match="not a registered Git linked worktree"):
        wt.remove_worktree("stray", repo_dir=repo)
    assert (stray / "important.txt").exists()

    # 7. Unmerged commit: --delete-branch must refuse BEFORE removing the worktree.
    (wt_path / "feature.txt").write_text("unmerged work\n", encoding="utf-8")
    _git(wt_path, "add", "feature.txt")
    _git(wt_path, "commit", "-m", "unmerged feature commit")
    unmerged_sha = _git(wt_path, "rev-parse", "HEAD")

    with pytest.raises(wt.WorktreeError, match="unmerged branch"):
        wt.remove_worktree("guard", repo_dir=repo, delete_branch=True)
    assert wt_path.exists()
    assert _git(repo, "rev-parse", "refs/heads/feat/guard") == unmerged_sha

    # 8. Default remove (without --delete-branch) removes clean tree and keeps unmerged branch.
    rm_res = wt.remove_worktree("guard", repo_dir=repo)
    assert rm_res["branch_merged"] is False
    assert rm_res["branch_deleted"] is False
    assert not wt_path.exists()
    assert _git(repo, "rev-parse", "refs/heads/feat/guard") == unmerged_sha


def test_remove_delete_branch_succeeds_only_when_merged(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    created = wt.create_worktree("merged-ok", repo_dir=repo, sync=False)
    wt_path = Path(created["path"])

    (wt_path / "done.txt").write_text("done\n", encoding="utf-8")
    _git(wt_path, "add", "done.txt")
    _git(wt_path, "commit", "-m", "feature done")
    _git(repo, "merge", "--ff-only", "feat/merged-ok")

    rm_res = wt.remove_worktree("merged-ok", repo_dir=repo, delete_branch=True)
    assert rm_res["branch_merged"] is True
    assert rm_res["branch_deleted"] is True
    assert _git(repo, "branch", "--list", "feat/merged-ok") == ""


def test_cli_subprocess_end_to_end(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)

    help_proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--help"],
        cwd=repo,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "create" in help_proc.stdout
    assert "remove" in help_proc.stdout

    create_proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "create", "cli-test", "--no-sync", "--json"],
        cwd=repo,
        text=True,
        capture_output=True,
        check=True,
    )
    created = json.loads(create_proc.stdout)
    assert created["name"] == "cli-test"
    assert created["branch"] == "feat/cli-test"

    list_proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "list", "--json"],
        cwd=Path(created["path"]),
        text=True,
        capture_output=True,
        check=True,
    )
    listed = json.loads(list_proc.stdout)
    assert listed["managed"][0]["name"] == "cli-test"

    rm_proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "remove", "cli-test", "--delete-branch", "--json"],
        cwd=repo,
        text=True,
        capture_output=True,
        check=True,
    )
    removed = json.loads(rm_proc.stdout)
    assert removed["branch_deleted"] is True
    assert not Path(created["path"]).exists()


def test_absent_vendors_models_and_recreate_unique_results_and_manual_guards(
    tmp_path: Path,
) -> None:
    repo = _init_repo(tmp_path, with_vendors=False, with_models=False)

    first = wt.create_worktree("reuse", repo_dir=repo, sync=False)
    assert first["vendors_target"] is None
    assert first["models_target"] is None
    first_wt = Path(first["path"])
    assert not (first_wt / "vendors").exists()
    (first_wt / "results" / "run1.json").write_text('{"ok": true}\n', encoding="utf-8")

    # Lock blocks removal and shows up in list.
    _git(repo, "worktree", "lock", str(first_wt))
    listed_locked = wt.list_worktrees(repo_dir=repo)
    assert listed_locked["managed"][0]["status"] == "locked"
    with pytest.raises(wt.WorktreeError, match="locked"):
        wt.remove_worktree("reuse", repo_dir=repo)
    _git(repo, "worktree", "unlock", str(first_wt))

    # Symlinked .venv is refused on removal (caught as untracked or unexpected ignored).
    outside_venv = tmp_path / "ext-venv"
    outside_venv.mkdir()
    os.symlink(outside_venv, first_wt / ".venv")
    with pytest.raises(wt.WorktreeError, match="dirty worktree|unexpected ignored data"):
        wt.remove_worktree("reuse", repo_dir=repo)
    assert outside_venv.is_dir()
    (first_wt / ".venv").unlink()

    rm_first = wt.remove_worktree("reuse", repo_dir=repo, delete_branch=True)
    assert rm_first["results_preserved"] is True
    assert Path(first["results_dir"], "run1.json").exists()

    # Recreating same worktree name uses a distinct durable results directory.
    second = wt.create_worktree("reuse", repo_dir=repo, sync=False)
    assert second["results_dir"] != first["results_dir"]
    assert Path(first["results_dir"], "run1.json").exists()
    wt.remove_worktree("reuse", repo_dir=repo, delete_branch=True)

    # Manually registered Git worktree without .meta file is refused by remove.
    manual_path = repo / ".agent" / "worktrees" / "manual"
    _git(repo, "worktree", "add", "-b", "feat/manual", str(manual_path), "HEAD")
    with pytest.raises(wt.WorktreeError, match="Missing managed metadata"):
        wt.remove_worktree("manual", repo_dir=repo)
    _git(repo, "worktree", "remove", str(manual_path))


def test_missing_root_results_ignore_flags_warning(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, gitignore_root_results=False)
    created = wt.create_worktree("legacy-base", repo_dir=repo, sync=False)
    assert created["results_symlink_ignored"] is False


def test_failed_sync_preserves_new_files_and_changed_head(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)

    # Stub writes untracked notes.txt + ignored .env then exits 42: must NOT force-delete!
    dirty_stub, _ = _make_stub_uv(tmp_path, mode="fail_dirty")
    with pytest.raises(wt.WorktreeError, match="Preserved failed worktree"):
        wt.create_worktree("dirty-fail", repo_dir=repo, sync=True, uv_bin=str(dirty_stub))

    wt_dirty = repo / ".agent" / "worktrees" / "dirty-fail"
    assert wt_dirty.is_dir()
    assert (wt_dirty / "notes.txt").read_text(encoding="utf-8") == "user notes\n"
    assert (wt_dirty / ".env").read_text(encoding="utf-8") == "SECRET=1\n"
    assert (wt_dirty / "results").is_symlink()
    assert (wt_dirty / "vendors").is_symlink()
    assert (repo / ".agent" / "worktrees" / ".meta" / "dirty-fail.json").is_file()
    assert _git(repo, "branch", "--list", "feat/dirty-fail") != ""

    # Stub creates a new commit then exits 42: must preserve changed HEAD and branch!
    commit_stub, _ = _make_stub_uv(tmp_path, mode="fail_commit")
    with pytest.raises(wt.WorktreeError, match="HEAD changed during setup"):
        wt.create_worktree("commit-fail", repo_dir=repo, sync=True, uv_bin=str(commit_stub))

    wt_commit = repo / ".agent" / "worktrees" / "commit-fail"
    assert wt_commit.is_dir()
    assert (wt_commit / "hook.txt").read_text(encoding="utf-8") == "committed\n"
    assert _git(repo, "branch", "--list", "feat/commit-fail") != ""


def test_remove_refuses_switched_unrelated_branch_and_metadata_mismatch(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)

    # Create an unrelated branch already merged into main.
    _git(repo, "branch", "private-unrelated", "main")

    created = wt.create_worktree("own", repo_dir=repo, sync=False)
    wt_own = Path(created["path"])

    # Switching to private-unrelated inside `own` must NOT let --delete-branch delete it.
    _git(wt_own, "switch", "private-unrelated")
    with pytest.raises(wt.WorktreeError, match="unrelated branch"):
        wt.remove_worktree("own", repo_dir=repo, delete_branch=True)
    assert wt_own.is_dir()
    assert _git(repo, "branch", "--list", "private-unrelated") != ""
    assert _git(repo, "branch", "--list", "feat/own") != ""

    # Detached HEAD must also refuse --delete-branch.
    _git(wt_own, "switch", "--detach", "HEAD")
    with pytest.raises(wt.WorktreeError, match="detached HEAD"):
        wt.remove_worktree("own", repo_dir=repo, delete_branch=True)
    assert wt_own.is_dir()

    # Switch back to managed branch, then test mismatched metadata guard.
    _git(wt_own, "switch", "feat/own")
    meta_file = repo / ".agent" / "worktrees" / ".meta" / "own.json"
    orig_meta = json.loads(meta_file.read_text(encoding="utf-8"))
    bad_meta = dict(orig_meta, name="different-name")
    meta_file.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(wt.WorktreeError, match="Metadata mismatch"):
        wt.remove_worktree("own", repo_dir=repo, delete_branch=True)
    assert wt_own.is_dir()

    # Restore valid metadata: now merged managed branch deletes cleanly.
    meta_file.write_text(json.dumps(orig_meta), encoding="utf-8")
    removed = wt.remove_worktree("own", repo_dir=repo, delete_branch=True)
    assert removed["branch_deleted"] is True
    assert _git(repo, "branch", "--list", "feat/own") == ""
    assert _git(repo, "branch", "--list", "private-unrelated") != ""


