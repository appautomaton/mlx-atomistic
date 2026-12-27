"""Focused tests for scripts/worktree.py using tiny temporary Git repos."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "worktree.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("worktree_cli", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


wt = _load_mod()


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, text=True, capture_output=True, check=True
    ).stdout.strip()


def _init_repo(
    tmp_path: Path,
    *,
    vendors: bool = True,
    models: bool = True,
    reference_inputs: bool = True,
) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    ignores = [
        ".agents/",
        ".venv",
        "__pycache__/",
        "*.pyc",
        ".pytest_cache/",
        ".ruff_cache/",
        ".DS_Store",
        "outputs/",
        "*.npz",
        ".env",
        "vendors",
        "results/",
    ]
    (repo / ".gitignore").write_text("\n".join(ignores) + "\n", encoding="utf-8")
    (repo / "README.md").write_text("demo\n", encoding="utf-8")
    (repo / "pkg").mkdir()
    (repo / "pkg" / "mod.py").write_text("X = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")
    if vendors:
        (repo / "vendors" / "openmm").mkdir(parents=True)
        (repo / "vendors" / "openmm" / "ref.txt").write_text("ref\n", encoding="utf-8")
    if models:
        (repo / "results" / "models" / "aceff").mkdir(parents=True)
        (repo / "results" / "models" / "aceff" / "w.bin").write_text("w\n", encoding="utf-8")
    if reference_inputs:
        (repo / "results" / "reference-inputs" / "openmm" / "8.5.1").mkdir(parents=True)
        (repo / "results" / "reference-inputs" / "openmm" / "8.5.1" / "ref.pdb").write_text(
            "ATOM\n", encoding="utf-8"
        )
    return repo.resolve()


def test_create_list_remove_primary_and_linked_isolation(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    base_sha = _git(repo, "rev-parse", "HEAD")

    # Dirty edits in primary must never leak into new worktrees or be modified.
    (repo / "README.md").write_text("dirty\n", encoding="utf-8")
    (repo / "untracked.txt").write_text("wip\n", encoding="utf-8")

    a = wt.create_worktree("alpha", repo=repo)
    wt_a = Path(a["path"])
    assert wt_a == repo / ".agents" / "worktrees" / "alpha"
    assert a["branch"] == "feat/alpha"
    assert a["base_commit"] == base_sha
    assert (wt_a / "README.md").read_text(encoding="utf-8") == "demo\n"
    assert (wt_a / ".venv").read_bytes() == wt.VENV_GUARD
    assert _git(wt_a, "status", "--porcelain") == ""

    # Real results/ dir keeps git check-ignore working inside worktrees, and git add -A stays empty.
    assert (wt_a / "results").is_dir() and not (wt_a / "results").is_symlink()
    assert _git(wt_a, "check-ignore", "results/run/out.json") == "results/run/out.json"
    _git(wt_a, "add", "-A")
    assert _git(wt_a, "diff", "--cached", "--name-only") == ""
    assert (wt_a / "vendors").resolve() == (repo / "vendors").resolve()
    assert (wt_a / "results" / "models").resolve() == (repo / "results" / "models").resolve()
    assert (wt_a / "results" / "reference-inputs").resolve() == (
        repo / "results" / "reference-inputs"
    ).resolve()

    # Creating from a subdirectory inside linked worktree alpha still targets PRIMARY.
    b = wt.create_worktree("beta", repo=wt_a / "pkg")
    wt_b = Path(b["path"])
    assert wt_b == repo / ".agents" / "worktrees" / "beta"
    assert not (wt_a / ".agents").exists()
    assert (wt_b / ".venv").read_bytes() == wt.VENV_GUARD
    assert not any(m["local_venv"] for m in wt.list_worktrees(repo=wt_b)["managed"])

    # Per-tree results stay isolated, and unarchived results block removal until moved/cleaned.
    (wt_a / "results" / "out.json").write_text('{"a": 1}\n', encoding="utf-8")
    assert not (wt_b / "results" / "out.json").exists()
    assert not (repo / "results" / "out.json").exists()
    assert [m["name"] for m in wt.list_worktrees(repo=wt_a)["managed"]] == ["alpha", "beta"]

    with pytest.raises(wt.WorktreeError, match="results/out.json"):
        wt.remove_worktree("alpha", repo=repo)
    assert (wt_a / "results" / "out.json").exists()

    # Same-volume rename to primary results/ unblocks removal while keeping branches intact.
    archived = repo / "results" / "alpha-out.json"
    os.replace(wt_a / "results" / "out.json", archived)
    wt.remove_worktree("alpha", repo=repo)
    wt.remove_worktree("beta", repo=repo)
    assert not wt_a.exists() and not wt_b.exists()
    assert archived.read_text(encoding="utf-8") == '{"a": 1}\n'
    assert (repo / "vendors" / "openmm" / "ref.txt").exists()
    assert (repo / "results" / "models" / "aceff" / "w.bin").exists()
    assert (repo / "results" / "reference-inputs" / "openmm" / "8.5.1" / "ref.pdb").exists()
    assert _git(repo, "branch", "--list", "feat/alpha") != ""
    assert _git(repo, "branch", "--show-current") == "main"


def test_remove_blocks_if_reference_inputs_symlink_is_replaced(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    created = wt.create_worktree("refguard", repo=repo)
    wt_path = Path(created["path"])
    ref_link = wt_path / "results" / "reference-inputs"
    ref_link.unlink()
    ref_link.mkdir(parents=True)
    (ref_link / "keep.txt").write_text("local\n", encoding="utf-8")

    with pytest.raises(wt.WorktreeError, match="results/reference-inputs"):
        wt.remove_worktree("refguard", repo=repo)
    assert (ref_link / "keep.txt").exists()


def test_default_base_refreshes_origin_main_even_from_linked_tree(tmp_path: Path) -> None:
    upstream = _init_repo(tmp_path)
    repo = tmp_path / "clone"
    _git(tmp_path, "clone", str(upstream), str(repo))
    original = _git(repo, "rev-parse", "HEAD")
    linked = Path(wt.create_worktree("first", repo=repo)["path"])
    _git(
        linked,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "--allow-empty",
        "-m",
        "private feature",
    )
    feature = _git(linked, "rev-parse", "HEAD")
    (repo / "README.md").write_text("local edits\n", encoding="utf-8")
    (upstream / "README.md").write_text("new main\n", encoding="utf-8")
    _git(upstream, "commit", "-am", "advance remote main")
    latest = _git(upstream, "rev-parse", "HEAD")
    assert _git(repo, "rev-parse", "origin/main") == original

    created = wt.create_worktree("next", repo=linked / "pkg")
    target = Path(created["path"])
    assert created["base_commit"] == _git(target, "rev-parse", "HEAD") == latest
    assert json.loads(wt._meta_path(repo, "next").read_text())["base_commit"] == latest
    assert _git(repo, "rev-parse", "origin/main") == latest
    assert _git(repo, "rev-parse", "HEAD") == original
    assert _git(linked, "rev-parse", "HEAD") == feature
    assert (target / "README.md").read_text() == "new main\n"
    assert (repo / "README.md").read_text() == "local edits\n"


def test_unreachable_origin_never_silently_uses_stale_main(tmp_path: Path, capsys) -> None:
    repo = _init_repo(tmp_path)
    _git(repo, "remote", "add", "origin", str(tmp_path / "missing"))
    with pytest.raises(wt.WorktreeError, match="origin/main"):
        wt.create_worktree("missing", repo=repo, offline=True)
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    cached = _git(repo, "rev-parse", "HEAD")
    _git(repo, "commit", "--allow-empty", "-m", "local only")
    local = _git(repo, "rev-parse", "HEAD")
    argv = ["--repo", str(repo), "create", "example"]
    assert wt.main(argv) == 1
    assert "origin/main" in capsys.readouterr().err
    assert not (repo / wt.WORKTREES_REL).exists()
    assert not _git(repo, "branch", "--list", "feat/example")

    assert wt.main([*argv, "--offline"]) == 0
    output = capsys.readouterr()
    assert "offline" in (output.out + output.err).lower()
    assert _git(repo, "rev-parse", "feat/example") == cached
    pinned = wt.create_worktree("pinned", repo=repo, base="HEAD")
    assert pinned["base_commit"] == local


def test_dotenv_symlink_is_linked_and_replacement_blocks_remove(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    primary_env = repo / ".env"
    primary_env.write_text("MLX_ATOMISTIC_REF_PYTHON=/tmp/ref-python\n", encoding="utf-8")

    created = wt.create_worktree("envlink", repo=repo)
    wt_path = Path(created["path"])
    wt_env = wt_path / ".env"
    assert wt_env.is_symlink()
    assert wt_env.resolve() == primary_env.resolve()
    assert created["env_target"] == str(primary_env)

    # Replacing the managed .env symlink with a local file must block removal.
    wt_env.unlink()
    wt_env.write_text("LOCAL_SECRET=1\n", encoding="utf-8")
    with pytest.raises(wt.WorktreeError, match=r"\.env"):
        wt.remove_worktree("envlink", repo=repo)
    assert wt_env.read_text(encoding="utf-8") == "LOCAL_SECRET=1\n"

    # Restoring the managed symlink allows clean removal without touching primary .env.
    wt_env.unlink()
    os.symlink(str(primary_env), wt_env)
    wt.remove_worktree("envlink", repo=repo)
    assert not wt_path.exists()
    assert primary_env.read_text(encoding="utf-8") == "MLX_ATOMISTIC_REF_PYTHON=/tmp/ref-python\n"


def test_name_traversal_symlink_and_preexisting_guards(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    for bad in ("", "../x", "a/b", ".dot", "-dash", "Upper", "a..b", "a.", "a.lock"):
        with pytest.raises(wt.WorktreeError):
            wt.create_worktree(bad, repo=repo)
        with pytest.raises(wt.WorktreeError):
            wt.remove_worktree(bad, repo=repo)

    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, repo / ".agents")
    with pytest.raises(wt.WorktreeError, match="symlinked directory"):
        wt.create_worktree("ok", repo=repo)
    (repo / ".agents").unlink()

    # Preexisting path and preexisting branch are never touched or destroyed.
    pre = repo / ".agents" / "worktrees" / "taken"
    pre.mkdir(parents=True)
    (pre / "keep.txt").write_text("safe\n", encoding="utf-8")
    with pytest.raises(wt.WorktreeError, match="already exists"):
        wt.create_worktree("taken", repo=repo)
    assert (pre / "keep.txt").read_text(encoding="utf-8") == "safe\n"

    _git(repo, "branch", "feat/used")
    used_sha = _git(repo, "rev-parse", "refs/heads/feat/used")
    with pytest.raises(wt.WorktreeError, match="Branch .* already exists"):
        wt.create_worktree("used", repo=repo)
    assert _git(repo, "rev-parse", "refs/heads/feat/used") == used_sha


def test_run_uses_primary_tools_with_local_code(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    package = repo / "src" / "mlx_atomistic"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("ORIGIN = 'primary'\n")
    (repo / ".python-version").write_text("3.13\n")
    (repo / "uv.lock").write_text("locked\n")
    _git(repo, "add", "src", "uv.lock", ".python-version")
    _git(repo, "commit", "-m", "seed project")
    local = Path(wt.create_worktree("feature", repo=repo)["path"])
    local_init = local / "src" / "mlx_atomistic" / "__init__.py"
    local_init.write_text("ORIGIN = 'feature'\n")

    # Use a lightweight stand-in for the primary interpreter. Never install anything.
    venv = repo / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").touch()
    (venv / "bin" / "python").symlink_to(sys.executable)
    probe = """
import json, os, pathlib, mlx_atomistic
print(json.dumps([
    str(pathlib.Path.cwd()), mlx_atomistic.ORIGIN, os.environ["VIRTUAL_ENV"],
    os.environ["UV_PROJECT_ENVIRONMENT"], os.environ["UV_NO_SYNC"],
    os.environ["PYTHONPATH"], os.environ["PATH"].split(os.pathsep)[0],
]))
"""
    # This deliberately old fixture has no in-process admission support. Run
    # the stable launcher and declare the job size before loading either copy.
    launcher = [sys.executable, str(SCRIPT_PATH), "run"]
    job = ["python", "-B", "-c", probe]
    proc = subprocess.run([*launcher, *job], cwd=local, text=True, capture_output=True)
    assert proc.returncode == 1 and "--memory-mib" in proc.stderr and not proc.stdout
    argv = [*launcher, "--memory-mib", "192", *job]
    env = dict(
        os.environ,
        UV_PROJECT_ENVIRONMENT="/wrong",
        VIRTUAL_ENV="/wrong",
        PYTHONPATH=str(repo / "src"),
    )
    for checkout, origin in ((local, "feature"), (repo, "primary")):
        proc = subprocess.run(
            argv, cwd=checkout / "pkg", env=env, text=True, capture_output=True, check=True
        )
        assert json.loads(proc.stdout) == [
            str(checkout),
            origin,
            str(venv),
            str(venv),
            "1",
            str(checkout / "src"),
            str(venv / "bin"),
        ]
    assert (local / ".venv").read_bytes() == wt.VENV_GUARD
    local_init.unlink()
    proc = subprocess.run(argv, cwd=local, text=True, capture_output=True)
    assert proc.returncode == 1 and "Missing local package" in proc.stderr
    (local / "uv.lock").write_text("other dependencies\n")
    proc = subprocess.run(argv, cwd=local, text=True, capture_output=True)
    assert proc.returncode == 1 and "uv.lock" in proc.stderr
    assert (repo / "uv.lock").read_text() == "locked\n"


def test_control_commands_remain_available_under_pressure():
    client = ["python", "-B", "-m", "mlx_atomistic.prep.service"]
    for managed in (False, True):
        assert wt._control_only([*client, "status"], managed=managed)
        assert wt._control_only([*client, "release", "id"], managed=managed)
        assert not wt._control_only([*client, "start", "path"], managed=managed)
        assert wt._control_only([*client, "run", "id"], managed=managed) is managed
        assert not wt._control_only(["python", "-c", "pass", *client], managed=managed)


def test_guard_blocks_local_uv_and_preserves_replaced_marker(tmp_path: Path) -> None:
    uv = shutil.which("uv")
    if not uv:
        pytest.skip("uv is required to exercise environment discovery")
    repo = _init_repo(tmp_path)
    local = Path(wt.create_worktree("guarded", repo=repo)["path"])
    marker = local / ".venv"
    (local / "pyproject.toml").write_text(
        '[project]\nname="probe"\nversion="0.1"\nrequires-python=">=3.13"\n'
    )
    env = {k: v for k, v in os.environ.items() if k not in wt.STRIP_ENV}
    env.pop("UV_NO_SYNC", None)
    for args in (["sync"], ["run", "python", "-c", "pass"]):
        result = subprocess.run(
            [uv, "--offline", "--no-python-downloads", *args],
            cwd=local,
            env=env,
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0
        assert ".venv" in result.stderr or "worktree.py" in result.stderr
        assert marker.read_bytes() == wt.VENV_GUARD
        assert not (local / "uv.lock").exists()
    (local / "pyproject.toml").unlink()
    marker.write_text("unrelated environment redirect\n")
    with pytest.raises(wt.WorktreeError, match="unarchived outputs or ignored data"):
        wt.remove_worktree("guarded", repo=repo)
    assert marker.read_text() == "unrelated environment redirect\n"


def test_run_refuses_missing_environment_or_external_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    missing = SCRIPT_PATH.parent / "missing-primary"
    monkeypatch.setattr(wt, "resolve_roots", lambda repo: (missing, missing, []))
    with pytest.raises(wt.WorktreeError, match="uv sync --locked"):
        wt.run_in_worktree(["python"])
    for command in ([], ["--"], ["--", "--", "python"], ["../other/python"], ["/usr/bin/python"]):
        with pytest.raises(wt.WorktreeError, match="tool name"):
            wt.run_in_worktree(command)


def test_run_strips_single_leading_posix_separator(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    package = repo / "src" / "mlx_atomistic"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("ORIGIN = 'primary'\n")
    (repo / ".python-version").write_text("3.13\n")
    (repo / "uv.lock").write_text("locked\n")
    _git(repo, "add", "src", "uv.lock", ".python-version")
    _git(repo, "commit", "-m", "seed project")
    venv = repo / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").touch()
    (venv / "bin" / "python").symlink_to(sys.executable)

    launcher = [sys.executable, str(SCRIPT_PATH), "run"]
    probe = "import json, sys\nprint(json.dumps(sys.argv[1:]))"

    # Bare separator and doubled separator fail closed before launching anything.
    for bad in (["--"], ["--memory-mib", "64", "--"], ["--", "--", "python", "-c", "pass"]):
        proc = subprocess.run([*launcher, *bad], cwd=repo, text=True, capture_output=True)
        assert proc.returncode == 1 and "tool name" in proc.stderr and not proc.stdout

    # Leading separator is stripped while downstream "--" arguments reach the tool.
    for prefix in (["--memory-mib", "64", "--"], ["--"]):
        proc = subprocess.run(
            [*launcher, *prefix, "python", "-B", "-c", probe, "--", "-k", "foo"],
            cwd=repo,
            text=True,
            capture_output=True,
        )
        if "--memory-mib" in prefix:
            assert proc.returncode == 0, proc.stderr
            assert json.loads(proc.stdout) == ["--", "-k", "foo"]
        else:
            # Reaches admission rather than failing to look up "--" in .venv/bin.
            assert proc.returncode == 1 and "--memory-mib" in proc.stderr

    # Managed checkout allows `run -- python ...` without --memory-mib.
    (package / "_admission.py").write_text(
        "def admit(n): return None\ndef status(): return {}\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [*launcher, "--", "python", "-B", "-c", probe, "--", "-k", "bar"],
        cwd=repo,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(proc.stdout) == ["--", "-k", "bar"]


def test_remove_guards_and_unconditional_branch_preservation(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    created = wt.create_worktree("guard", repo=repo)
    wt_path = Path(created["path"])

    # Ephemeral caches are allowed on clean removal.
    (wt_path / ".pytest_cache").mkdir()
    (wt_path / "pkg" / "__pycache__").mkdir()
    (wt_path / "pkg" / "__pycache__" / "mod.pyc").write_bytes(b"x")

    # Dirty tracked edit and unexpected ignored outputs block removal.
    (wt_path / "README.md").write_text("mod\n", encoding="utf-8")
    with pytest.raises(wt.WorktreeError, match="dirty worktree"):
        wt.remove_worktree("guard", repo=repo)
    (wt_path / "README.md").write_text("demo\n", encoding="utf-8")

    (wt_path / "outputs").mkdir()
    (wt_path / "outputs" / "x.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(wt.WorktreeError, match="unarchived outputs or ignored data"):
        wt.remove_worktree("guard", repo=repo)
    (wt_path / "outputs" / "x.json").unlink()
    (wt_path / "outputs").rmdir()

    # Running from inside target, locked tree, and unmanaged directories are refused.
    with pytest.raises(wt.WorktreeError, match="outside"):
        wt.remove_worktree("guard", repo=wt_path)
    _git(repo, "worktree", "lock", str(wt_path))
    with pytest.raises(wt.WorktreeError, match="locked"):
        wt.remove_worktree("guard", repo=repo)
    _git(repo, "worktree", "unlock", str(wt_path))

    stray = repo / ".agents" / "worktrees" / "stray"
    stray.mkdir()
    with pytest.raises(wt.WorktreeError, match="not a registered Git worktree"):
        wt.remove_worktree("stray", repo=repo)

    # Switching to an unrelated branch or holding unmerged commits never deletes any branch.
    _git(repo, "branch", "private-unrelated", "main")
    (wt_path / "feat.txt").write_text("work\n", encoding="utf-8")
    _git(wt_path, "add", "feat.txt")
    _git(wt_path, "commit", "-m", "unmerged")
    unmerged_sha = _git(wt_path, "rev-parse", "HEAD")
    _git(wt_path, "switch", "private-unrelated")

    wt.remove_worktree("guard", repo=repo)
    assert not wt_path.exists()
    assert _git(repo, "rev-parse", "refs/heads/feat/guard") == unmerged_sha
    assert _git(repo, "branch", "--list", "private-unrelated") != ""


def test_cli_subprocess_smoke(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, vendors=False, models=False, reference_inputs=False)
    for args in (
        ["--help"],
        ["create", "cli-ok"],
        ["list"],
        ["remove", "cli-ok"],
    ):
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), *args],
            cwd=repo,
            text=True,
            capture_output=True,
            check=True,
        )
        assert proc.returncode == 0
    assert not (repo / ".agents" / "worktrees" / "cli-ok").exists()
