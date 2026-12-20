#!/usr/bin/env python3
"""Manage lightweight linked Git worktrees inside PRIMARY/.agent/worktrees/.

Intended invocation from any checkout (primary or linked):

    uv run --no-project scripts/worktree.py create NAME
    uv run --no-project scripts/worktree.py list
    uv run --no-project scripts/worktree.py remove NAME

Design goals:
- Stdlib-only Python 3.13 script, zero third-party imports.
- Resolves the primary checkout via Git even when invoked from a linked worktree,
  so worktrees always live at PRIMARY/.agent/worktrees/<name> with no recursion.
- Branches strictly from the current checkout's committed HEAD (or --base REF),
  never copying uncommitted edits.
- Syncs a per-worktree .venv via `uv sync --locked` (default `test` group only),
  reusing the global uv cache and platform copy-on-write while stripping inherited
  UV_PROJECT_ENVIRONMENT / VIRTUAL_ENV overrides.
- Symlinks shared reference-only `vendors/` and `results/models` when available,
  while routing each worktree's `results` to its own durable directory under
  PRIMARY/results/worktrees/<run-id> so outputs stay isolated and survive removal.
- Fails closed on unmanaged trees, dirty/untracked files, unexpected ignored files,
  symlinks/traversal, preexisting branches/paths, and unmerged branch deletion.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import secrets
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
WORKTREES_REL = Path(".agent") / "worktrees"
META_DIR_NAME = ".meta"
RESULTS_WORKTREES_REL = Path("results") / "worktrees"
DEFAULT_BRANCH_PREFIX = "feat/"

NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")

STRIP_ENV_VARS = (
    "UV_PROJECT_ENVIRONMENT",
    "VIRTUAL_ENV",
    "VIRTUAL_ENV_PROMPT",
    "UV_ACTIVE",
    "CONDA_PREFIX",
    "CONDA_DEFAULT_ENV",
    "PYTHONHOME",
    "PYTHONPATH",
)

EPHEMERAL_CACHE_DIRS = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
    }
)


class WorktreeError(RuntimeError):
    """Actionable user-facing error for worktree management."""


@dataclass(frozen=True)
class GitWorktreeEntry:
    path: Path
    head: str | None = None
    branch: str | None = None
    detached: bool = False
    bare: bool = False
    locked: bool = False
    prunable: bool = False


@dataclass(frozen=True)
class RepoContext:
    primary_root: Path
    current_root: Path
    worktrees: tuple[GitWorktreeEntry, ...]


def _run_git(
    args: list[str],
    *,
    cwd: Path,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
    )
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise WorktreeError(f"git {' '.join(args)} failed: {detail}")
    return proc


def _run_git_bytes(
    args: list[str],
    *,
    cwd: Path,
    check: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        check=False,
    )
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).decode("utf-8", errors="replace").strip()
        raise WorktreeError(f"git {' '.join(args)} failed: {detail}")
    return proc


def parse_worktree_porcelain(output: str) -> list[GitWorktreeEntry]:
    entries: list[GitWorktreeEntry] = []
    block: dict[str, Any] = {}

    def flush() -> None:
        if "path" not in block:
            return
        raw_path = Path(block["path"])
        resolved = raw_path.resolve() if os.path.lexists(raw_path) else raw_path
        entries.append(
            GitWorktreeEntry(
                path=resolved,
                head=block.get("head"),
                branch=block.get("branch"),
                detached=bool(block.get("detached", False)),
                bare=bool(block.get("bare", False)),
                locked=bool(block.get("locked", False)),
                prunable=bool(block.get("prunable", False)),
            )
        )
        block.clear()

    for line in output.splitlines():
        if not line.strip():
            flush()
            continue
        if line.startswith("worktree "):
            flush()
            block["path"] = line[len("worktree ") :]
        elif line.startswith("HEAD "):
            block["head"] = line[len("HEAD ") :]
        elif line.startswith("branch "):
            ref = line[len("branch ") :]
            block["branch"] = ref.removeprefix("refs/heads/")
        elif line == "detached":
            block["detached"] = True
        elif line == "bare":
            block["bare"] = True
        elif line == "locked" or line.startswith("locked "):
            block["locked"] = True
        elif line == "prunable" or line.startswith("prunable "):
            block["prunable"] = True

    flush()
    return entries


def resolve_repo_context(start_dir: Path | None = None) -> RepoContext:
    cwd = (start_dir or Path.cwd()).resolve()
    if not cwd.exists():
        raise WorktreeError(f"Repository path does not exist: {cwd}")

    top_proc = _run_git(["rev-parse", "--show-toplevel"], cwd=cwd, check=False)
    if top_proc.returncode != 0:
        raise WorktreeError(f"Not inside a Git working tree: {cwd}")
    current_root = Path(top_proc.stdout.strip()).resolve()

    wt_proc = _run_git(["worktree", "list", "--porcelain"], cwd=current_root)
    entries = parse_worktree_porcelain(wt_proc.stdout)
    if not entries:
        raise WorktreeError("Unable to resolve primary Git worktree from `git worktree list`.")

    primary = entries[0]
    if primary.bare:
        raise WorktreeError(
            f"Primary repository at {primary.path} is bare. A normal primary checkout is required."
        )

    return RepoContext(
        primary_root=primary.path.resolve(),
        current_root=current_root,
        worktrees=tuple(entries),
    )


def validate_name(name: str) -> str:
    if not NAME_PATTERN.fullmatch(name):
        raise WorktreeError(
            f"Invalid worktree name {name!r}. Use 1-64 lowercase ASCII letters, digits, "
            "'.', '_', or '-', starting with a lowercase letter or digit."
        )
    if ".." in name or name.endswith(".") or name.endswith(".lock"):
        raise WorktreeError(
            f"Invalid worktree name {name!r}. "
            "Names must not contain '..' or end with '.' or '.lock'."
        )
    return name


def ensure_real_dir_chain(root: Path, rel: Path, *, create: bool) -> Path:
    """Verify every component from root through rel is a real directory, not a symlink."""
    cur = root
    if cur.is_symlink() or not cur.is_dir():
        raise WorktreeError(f"Repository root is not a real directory: {cur}")
    for part in rel.parts:
        cur = cur / part
        if os.path.lexists(cur):
            if cur.is_symlink():
                raise WorktreeError(f"Refusing to traverse symlinked directory: {cur}")
            if not cur.is_dir():
                raise WorktreeError(f"Expected directory, found non-directory: {cur}")
        elif create:
            cur.mkdir()
    return cur


def _assert_direct_child(parent: Path, child: Path) -> None:
    if child.parent.resolve() != parent.resolve():
        raise WorktreeError(f"Path {child} escapes managed directory {parent}.")


def _worktrees_root(primary_root: Path) -> Path:
    return primary_root / WORKTREES_REL


def _meta_root(primary_root: Path) -> Path:
    return _worktrees_root(primary_root) / META_DIR_NAME


def _meta_path(primary_root: Path, name: str) -> Path:
    return _meta_root(primary_root) / f"{name}.json"


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    data = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    try:
        tmp.write_text(data, encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if os.path.lexists(tmp):
            tmp.unlink()
        raise


def _read_meta(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WorktreeError(f"Failed to read worktree metadata at {path}: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("schema_version") != SCHEMA_VERSION:
        raise WorktreeError(f"Unsupported or corrupt worktree metadata at {path}.")
    return raw


def _validate_branch_name(primary_root: Path, branch: str) -> str:
    proc = _run_git(["check-ref-format", "--branch", branch], cwd=primary_root, check=False)
    if proc.returncode != 0:
        raise WorktreeError(f"Invalid Git branch name: {branch!r}")
    return proc.stdout.strip()


def _branch_exists_case_insensitive(primary_root: Path, branch: str) -> str | None:
    exact = _run_git(
        ["show-ref", "--verify", "--quiet", f"refs/heads/{branch}"],
        cwd=primary_root,
        check=False,
    )
    if exact.returncode == 0:
        return branch
    refs = _run_git(
        ["for-each-ref", "--format=%(refname:short)", "refs/heads"],
        cwd=primary_root,
    ).stdout.splitlines()
    lowered = branch.lower()
    for ref in refs:
        if ref.lower() == lowered:
            return ref
    return None


def _resolve_base_commit(current_root: Path, base: str | None) -> tuple[str, str]:
    ref = base or "HEAD"
    sha_proc = _run_git(
        ["rev-parse", "--verify", f"{ref}^{{commit}}"],
        cwd=current_root,
        check=False,
    )
    if sha_proc.returncode != 0:
        raise WorktreeError(
            f"Base reference {ref!r} does not resolve to a commit in {current_root}."
        )
    sha = sha_proc.stdout.strip()
    if base is None:
        sym = _run_git(
            ["symbolic-ref", "--quiet", "--short", "HEAD"],
            cwd=current_root,
            check=False,
        )
        label = sym.stdout.strip() if sym.returncode == 0 and sym.stdout.strip() else "HEAD"
    else:
        label = base
    return label, sha


def sanitized_uv_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return an environment for per-worktree uv sync without external venv overrides."""
    env = dict(os.environ if base_env is None else base_env)
    for key in STRIP_ENV_VARS:
        env.pop(key, None)
    return env


def _symlink_matches_target(link_path: Path, expected_target: str | None) -> bool:
    if not expected_target or not link_path.is_symlink():
        return False
    expected = Path(expected_target)
    try:
        raw_target = Path(os.readlink(link_path))
    except OSError:
        return False
    if raw_target == expected:
        return True
    try:
        return link_path.resolve() == expected.resolve()
    except OSError:
        return False


def _parse_porcelain_z(payload: bytes) -> list[tuple[str, str]]:
    """Parse `git status --porcelain=v1 -z` into (xy, path) records."""
    if not payload:
        return []
    tokens = payload.split(b"\x00")
    records: list[tuple[str, str]] = []
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        idx += 1
        if not token:
            continue
        if len(token) < 4 or token[2:3] != b" ":
            continue
        xy = token[:2].decode("utf-8", errors="replace")
        rel_path = token[3:].decode("utf-8", errors="surrogateescape")
        records.append((xy, rel_path))
        if xy[0] in ("R", "C") or xy[1] in ("R", "C"):
            idx += 1
    return records


def _is_ephemeral_cache_entry(rel_path: str, full_path: Path) -> bool:
    if full_path.is_symlink():
        return False
    parts = Path(rel_path).parts
    if not parts:
        return False
    leaf = parts[-1]
    if full_path.is_dir():
        return leaf in EPHEMERAL_CACHE_DIRS
    if leaf == ".DS_Store" or leaf == ".coverage" or leaf.startswith(".coverage."):
        return True
    if leaf.endswith((".pyc", ".pyo")):
        return True
    return any(part in EPHEMERAL_CACHE_DIRS for part in parts[:-1])


def inspect_worktree_state(
    worktree_path: Path,
    meta: dict[str, Any] | None,
) -> tuple[list[str], list[str]]:
    """Return (dirty_entries, unexpected_ignored_entries) inside worktree_path."""
    proc = _run_git_bytes(
        [
            "status",
            "--porcelain=v1",
            "-z",
            "--ignored=matching",
            "--untracked-files=all",
        ],
        cwd=worktree_path,
    )
    records = _parse_porcelain_z(proc.stdout)
    dirty: list[str] = []
    unexpected_ignored: list[str] = []

    vendors_target = meta.get("vendors_target") if meta else None
    results_dir = meta.get("results_dir") if meta else None

    for xy, raw_rel in records:
        if xy != "!!":
            dirty.append(f"{xy} {raw_rel}")
            continue
        rel = raw_rel.rstrip("/")
        full = worktree_path / rel
        if rel == ".venv":
            if full.is_dir() and not full.is_symlink():
                continue
            unexpected_ignored.append(raw_rel)
            continue
        if rel == "vendors":
            if _symlink_matches_target(full, vendors_target):
                continue
            unexpected_ignored.append(raw_rel)
            continue
        if rel == "results":
            if _symlink_matches_target(full, results_dir):
                continue
            unexpected_ignored.append(raw_rel)
            continue
        if _is_ephemeral_cache_entry(rel, full):
            continue
        unexpected_ignored.append(raw_rel)

    return dirty, unexpected_ignored


def _results_dir_user_entries(results_dir: Path, models_target: str | None) -> list[str]:
    """Return user/experiment entry names in durable results_dir (excluding our models link)."""
    if not results_dir.exists() or results_dir.is_symlink() or not results_dir.is_dir():
        return []
    found: list[str] = []
    for entry in sorted(results_dir.iterdir(), key=lambda p: p.name):
        if entry.name == ".DS_Store" and not entry.is_symlink() and entry.is_file():
            continue
        if entry.name == "models" and _symlink_matches_target(entry, models_target):
            continue
        found.append(entry.name)
    return found


def _prune_empty_results_dir(
    primary_root: Path,
    results_dir: Path,
    models_target: str | None,
) -> bool:
    """Remove durable results_dir ONLY if it has no user outputs. Returns True if pruned."""
    results_parent = primary_root / RESULTS_WORKTREES_REL
    if not os.path.lexists(results_dir):
        return False
    if results_dir.is_symlink() or not results_dir.is_dir():
        return False
    if results_dir.parent.resolve() != results_parent.resolve():
        return False
    if _results_dir_user_entries(results_dir, models_target):
        return False

    models_link = results_dir / "models"
    if models_link.is_symlink() and _symlink_matches_target(models_link, models_target):
        models_link.unlink()
    ds_store = results_dir / ".DS_Store"
    if ds_store.is_file() and not ds_store.is_symlink():
        ds_store.unlink()
    try:
        results_dir.rmdir()
    except OSError:
        return False
    with contextlib.suppress(OSError):
        results_parent.rmdir()
    return True


def _is_branch_merged(primary_root: Path, branch: str) -> bool:
    proc = _run_git(
        ["merge-base", "--is-ancestor", f"refs/heads/{branch}", "HEAD"],
        cwd=primary_root,
        check=False,
    )
    return proc.returncode == 0


def _path_is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def create_worktree(
    name: str,
    *,
    repo_dir: Path | None = None,
    base: str | None = None,
    branch: str | None = None,
    sync: bool = True,
    offline: bool = False,
    uv_bin: str = "uv",
) -> dict[str, Any]:
    validate_name(name)
    ctx = resolve_repo_context(repo_dir)
    primary = ctx.primary_root

    # Pre-flight validation before any filesystem or Git mutation.
    worktrees_root = ensure_real_dir_chain(primary, WORKTREES_REL, create=False)
    ensure_real_dir_chain(primary, WORKTREES_REL / META_DIR_NAME, create=False)
    ensure_real_dir_chain(primary, RESULTS_WORKTREES_REL, create=False)

    target_path = worktrees_root / name
    if os.path.lexists(target_path):
        raise WorktreeError(
            f"Worktree path already exists: {target_path}. "
            "Refusing to overwrite an existing path. Choose a different NAME."
        )
    if worktrees_root.is_dir():
        lowered = name.lower()
        for existing in worktrees_root.iterdir():
            if existing.name.lower() == lowered:
                raise WorktreeError(
                    f"Worktree name {name!r} collides case-insensitively with {existing.name!r} "
                    f"under {worktrees_root}."
                )

    for wt in ctx.worktrees:
        if wt.path == target_path.resolve() or str(wt.path).lower() == str(target_path).lower():
            raise WorktreeError(
                f"Git already tracks a worktree entry at {wt.path}. "
                "Inspect `git worktree list` or prune stale entries before reusing this name."
            )

    meta_file = _meta_path(primary, name)
    if os.path.lexists(meta_file):
        raise WorktreeError(
            f"Stale worktree metadata already exists at {meta_file}. "
            "Inspect it before reusing this name."
        )

    branch_name = _validate_branch_name(primary, branch or f"{DEFAULT_BRANCH_PREFIX}{name}")
    colliding_branch = _branch_exists_case_insensitive(primary, branch_name)
    if colliding_branch is not None:
        raise WorktreeError(
            f"Branch {colliding_branch!r} already exists. "
            "Refusing to overwrite an existing branch. Choose a different NAME or --branch."
        )

    base_label, base_sha = _resolve_base_commit(ctx.current_root, base)

    # Mutation phase with explicit rollback of ONLY resources created in this call.
    created_worktree = False
    created_branch = False
    created_results_dir: Path | None = None
    created_vendors_link = False
    created_results_link = False
    created_meta_file = False
    vendors_target_str: str | None = None
    models_target_str: str | None = None

    try:
        worktrees_root = ensure_real_dir_chain(primary, WORKTREES_REL, create=True)
        ensure_real_dir_chain(primary, WORKTREES_REL / META_DIR_NAME, create=True)
        results_parent = ensure_real_dir_chain(primary, RESULTS_WORKTREES_REL, create=True)
        _assert_direct_child(worktrees_root, target_path)

        _run_git(
            ["worktree", "add", "-b", branch_name, str(target_path), base_sha],
            cwd=primary,
        )
        created_worktree = True
        created_branch = True

        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{name}-{stamp}-{secrets.token_hex(2)}"
        durable_results = results_parent / run_id
        durable_results.mkdir(exist_ok=False)
        created_results_dir = durable_results

        primary_models = primary / "results" / "models"
        if primary_models.exists():
            models_target_str = str(primary_models)
            os.symlink(primary_models, durable_results / "models")

        wt_results = target_path / "results"
        if not os.path.lexists(wt_results):
            os.symlink(durable_results, wt_results)
            created_results_link = True

        primary_vendors = primary / "vendors"
        wt_vendors = target_path / "vendors"
        if primary_vendors.exists() and not os.path.lexists(wt_vendors):
            vendors_target_str = str(primary_vendors)
            os.symlink(primary_vendors, wt_vendors)
            created_vendors_link = True

        metadata: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "name": name,
            "path": str(target_path.resolve()),
            "branch": branch_name,
            "base_ref": base_label,
            "base_commit": base_sha,
            "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "results_dir": str(durable_results.resolve()),
            "vendors_target": vendors_target_str,
            "models_target": models_target_str,
            "synced": bool(sync),
        }
        _write_json_atomic(meta_file, metadata)
        created_meta_file = True

        if sync:
            cmd = [uv_bin, "sync", "--locked"]
            if offline:
                cmd.append("--offline")
            try:
                sync_proc = subprocess.run(
                    cmd,
                    cwd=target_path,
                    env=sanitized_uv_env(),
                    text=True,
                    capture_output=True,
                    check=False,
                )
            except FileNotFoundError as exc:
                raise WorktreeError(f"uv executable not found: {uv_bin!r}") from exc
            if sync_proc.returncode != 0:
                detail = (sync_proc.stderr or sync_proc.stdout).strip()
                raise WorktreeError(f"`{' '.join(cmd)}` failed in {target_path}:\n{detail}")
            venv_dir = target_path / ".venv"
            if not venv_dir.is_dir() or venv_dir.is_symlink():
                raise WorktreeError(
                    f"Expected per-worktree virtual environment at {venv_dir} "
                    "after `uv sync --locked`."
                )

        results_ignored = True
        if created_results_link:
            chk = _run_git(["check-ignore", "--quiet", "results"], cwd=target_path, check=False)
            results_ignored = chk.returncode == 0
        metadata["results_symlink_ignored"] = results_ignored
        return metadata

    except BaseException as exc:
        rollback_summary = _rollback_failed_create(
            primary=primary,
            target_path=target_path,
            branch_name=branch_name,
            base_sha=base_sha,
            meta_file=meta_file,
            created_worktree=created_worktree,
            created_branch=created_branch,
            created_results_dir=created_results_dir,
            created_vendors_link=created_vendors_link,
            created_results_link=created_results_link,
            created_meta_file=created_meta_file,
            vendors_target_str=vendors_target_str,
            models_target_str=models_target_str,
        )
        if isinstance(exc, WorktreeError):
            raise WorktreeError(f"{exc}\n{rollback_summary}") from exc
        raise


def _rollback_failed_create(
    *,
    primary: Path,
    target_path: Path,
    branch_name: str,
    base_sha: str,
    meta_file: Path,
    created_worktree: bool,
    created_branch: bool,
    created_results_dir: Path | None,
    created_vendors_link: bool,
    created_results_link: bool,
    created_meta_file: bool,
    vendors_target_str: str | None,
    models_target_str: str | None,
) -> str:
    """Safely roll back a failed create without ever force-deleting new data or branches."""
    if created_worktree and target_path.is_dir():
        head_proc = _run_git(["rev-parse", "HEAD"], cwd=target_path, check=False)
        branch_proc = _run_git(
            ["symbolic-ref", "--quiet", "--short", "HEAD"],
            cwd=target_path,
            check=False,
        )
        head_now = head_proc.stdout.strip() if head_proc.returncode == 0 else None
        branch_now = branch_proc.stdout.strip() if branch_proc.returncode == 0 else None
        check_meta = {
            "vendors_target": vendors_target_str,
            "results_dir": str(created_results_dir.resolve()) if created_results_dir else None,
        }
        try:
            dirty, unexpected_ignored = inspect_worktree_state(target_path, check_meta)
        except WorktreeError:
            dirty, unexpected_ignored = ["<unreadable status>"], []
        user_results = (
            _results_dir_user_entries(created_results_dir, models_target_str)
            if created_results_dir is not None
            else []
        )

        reasons: list[str] = []
        if head_now != base_sha:
            reasons.append("HEAD changed during setup")
        if branch_now != branch_name:
            reasons.append(f"checked-out branch changed to {branch_now!r}")
        if dirty:
            reasons.append(f"{len(dirty)} uncommitted/untracked path(s)")
        if unexpected_ignored:
            reasons.append(f"{len(unexpected_ignored)} unexpected ignored path(s)")
        if user_results:
            reasons.append(f"{len(user_results)} output(s) in durable results")

        if reasons:
            return (
                "Preserved failed worktree without force cleanup ("
                + ", ".join(reasons)
                + f"). Recoverable worktree: {target_path} (branch {branch_name})."
            )

    notes: list[str] = []
    unlinked_results: str | None = None
    unlinked_vendors: str | None = None
    wt_results = target_path / "results"
    wt_vendors = target_path / "vendors"

    if created_results_link and wt_results.is_symlink():
        unlinked_results = os.readlink(wt_results)
        wt_results.unlink()
    if created_vendors_link and wt_vendors.is_symlink():
        unlinked_vendors = os.readlink(wt_vendors)
        wt_vendors.unlink()

    worktree_removed = not created_worktree
    if created_worktree:
        rm_proc = _run_git(["worktree", "remove", str(target_path)], cwd=primary, check=False)
        if rm_proc.returncode == 0:
            worktree_removed = True
        else:
            if unlinked_results is not None and not os.path.lexists(wt_results):
                os.symlink(unlinked_results, wt_results)
            if unlinked_vendors is not None and not os.path.lexists(wt_vendors):
                os.symlink(unlinked_vendors, wt_vendors)
            detail = (rm_proc.stderr or rm_proc.stdout).strip()
            return (
                f"Preserved failed worktree at {target_path} (branch {branch_name}) because "
                f"safe `git worktree remove` declined: {detail}"
            )

    if worktree_removed and created_meta_file and os.path.lexists(meta_file):
        meta_file.unlink()
    if worktree_removed and created_results_dir is not None:
        _prune_empty_results_dir(primary, created_results_dir, models_target_str)

    if worktree_removed and created_branch:
        br_proc = _run_git(["branch", "-d", branch_name], cwd=primary, check=False)
        if br_proc.returncode != 0:
            notes.append(
                f"kept branch {branch_name!r} (safe `git branch -d` declined, no forced delete)"
            )

    if notes:
        return "Rollback cleaned worktree (" + ", ".join(notes) + ")."
    return "Rollback completed cleanly."


def list_worktrees(*, repo_dir: Path | None = None) -> dict[str, Any]:
    ctx = resolve_repo_context(repo_dir)
    primary = ctx.primary_root
    worktrees_root = _worktrees_root(primary)
    meta_root = _meta_root(primary)

    meta_by_path: dict[Path, dict[str, Any]] = {}
    orphaned_meta: list[str] = []
    if meta_root.is_dir() and not meta_root.is_symlink():
        for mf in sorted(meta_root.glob("*.json")):
            try:
                data = _read_meta(mf)
                meta_by_path[Path(data["path"]).resolve()] = data
            except WorktreeError:
                orphaned_meta.append(mf.name)

    primary_entry = ctx.worktrees[0]
    managed: list[dict[str, Any]] = []
    unmanaged: list[dict[str, Any]] = []
    seen_meta_paths: set[Path] = set()

    for entry in ctx.worktrees[1:]:
        is_under_managed = worktrees_root.is_dir() and _path_is_within(entry.path, worktrees_root)
        meta = meta_by_path.get(entry.path)
        if meta is not None:
            seen_meta_paths.add(entry.path)

        if is_under_managed or meta is not None:
            dirty: list[str] = []
            unexpected_ignored: list[str] = []
            if entry.path.is_dir():
                dirty, unexpected_ignored = inspect_worktree_state(entry.path, meta)
            status = "clean"
            if entry.prunable or not entry.path.exists():
                status = "missing"
            elif entry.locked:
                status = "locked"
            elif dirty:
                status = "dirty"
            elif unexpected_ignored:
                status = "ignored-data"

            results_dir_str = meta.get("results_dir") if meta else None
            models_target = meta.get("models_target") if meta else None
            saved_outputs = (
                _results_dir_user_entries(Path(results_dir_str), models_target)
                if results_dir_str
                else []
            )
            managed.append(
                {
                    "name": meta["name"] if meta else entry.path.name,
                    "managed": meta is not None,
                    "path": str(entry.path),
                    "branch": entry.branch,
                    "head": entry.head[:7] if entry.head else None,
                    "status": status,
                    "dirty_count": len(dirty),
                    "unexpected_ignored_count": len(unexpected_ignored),
                    "venv_present": (entry.path / ".venv").is_dir()
                    and not (entry.path / ".venv").is_symlink(),
                    "results_dir": results_dir_str,
                    "saved_output_count": len(saved_outputs),
                }
            )
        else:
            unmanaged.append(
                {
                    "path": str(entry.path),
                    "branch": entry.branch,
                    "head": entry.head[:7] if entry.head else None,
                    "detached": entry.detached,
                    "locked": entry.locked,
                    "prunable": entry.prunable,
                }
            )

    for path_key, meta in meta_by_path.items():
        if path_key not in seen_meta_paths:
            orphaned_meta.append(meta["name"])

    return {
        "primary": {
            "path": str(primary),
            "branch": primary_entry.branch,
            "head": primary_entry.head[:7] if primary_entry.head else None,
        },
        "managed": managed,
        "unmanaged": unmanaged,
        "orphaned_metadata": orphaned_meta,
    }


def remove_worktree(
    name: str,
    *,
    repo_dir: Path | None = None,
    delete_branch: bool = False,
) -> dict[str, Any]:
    validate_name(name)
    ctx = resolve_repo_context(repo_dir)
    primary = ctx.primary_root

    worktrees_root = ensure_real_dir_chain(primary, WORKTREES_REL, create=False)
    ensure_real_dir_chain(primary, WORKTREES_REL / META_DIR_NAME, create=False)

    target_path = worktrees_root / name
    if not os.path.lexists(target_path):
        raise WorktreeError(f"Worktree {name!r} does not exist at {target_path}.")
    if target_path.is_symlink():
        raise WorktreeError(f"Refusing to remove symlinked worktree path: {target_path}")
    if not target_path.is_dir():
        raise WorktreeError(f"Expected directory at {target_path}, found non-directory.")
    _assert_direct_child(worktrees_root, target_path)

    resolved_target = target_path.resolve()
    cwd_resolved = (repo_dir or Path.cwd()).resolve()
    if _path_is_within(cwd_resolved, resolved_target):
        raise WorktreeError(
            f"Cannot remove worktree {name!r} while running from inside {resolved_target}. "
            f"Run remove from {primary} or another checkout."
        )

    git_entry: GitWorktreeEntry | None = None
    for entry in ctx.worktrees[1:]:
        if entry.path == resolved_target:
            git_entry = entry
            break
    if git_entry is None:
        raise WorktreeError(
            f"{target_path} is not a registered Git linked worktree. "
            "Refusing to delete unmanaged files."
        )
    if git_entry.locked:
        raise WorktreeError(
            f"Worktree {name!r} is locked in Git. Unlock it explicitly before removal."
        )

    meta_file = _meta_path(primary, name)
    if not meta_file.is_file() or meta_file.is_symlink():
        raise WorktreeError(
            f"Missing managed metadata at {meta_file}. "
            "Refusing to remove an unmanaged worktree. Inspect it and run "
            "`git worktree remove` manually if appropriate."
        )
    meta = _read_meta(meta_file)
    expected_branch = meta.get("branch")
    if meta.get("name") != name or Path(meta["path"]).resolve() != resolved_target:
        raise WorktreeError(
            f"Metadata mismatch in {meta_file}: "
            f"expected name={name!r} path={resolved_target}, "
            f"found name={meta.get('name')!r} path={meta.get('path')!r}."
        )
    if not isinstance(expected_branch, str) or not expected_branch:
        raise WorktreeError(f"Metadata in {meta_file} is missing a valid managed branch name.")

    dirty, unexpected_ignored = inspect_worktree_state(resolved_target, meta)
    if dirty:
        preview = "\n".join(f"  {item}" for item in dirty[:20])
        raise WorktreeError(
            f"Refusing to remove dirty worktree {name!r} "
            f"({len(dirty)} tracked/untracked change(s)):\n"
            f"{preview}\n"
            "Commit, stash, or remove these changes first."
        )
    if unexpected_ignored:
        preview = "\n".join(f"  {item}" for item in unexpected_ignored[:20])
        results_hint = meta.get("results_dir") or str(primary / RESULTS_WORKTREES_REL)
        raise WorktreeError(
            f"Refusing to discard unexpected ignored data in worktree {name!r} "
            f"({len(unexpected_ignored)} entry/entries):\n"
            f"{preview}\n"
            f"Move durable outputs into `results/` (backed by {results_hint}) "
            "or outside the worktree, "
            "or remove disposable ignored files explicitly before retrying."
        )

    checked_out_branch = git_entry.branch
    primary_branch = ctx.worktrees[0].branch
    branch_merged = (
        _is_branch_merged(primary, checked_out_branch) if checked_out_branch else False
    )
    if delete_branch:
        if not checked_out_branch:
            raise WorktreeError(
                f"Worktree {name!r} is on a detached HEAD (expected managed branch "
                f"{expected_branch!r}). Omit --delete-branch to remove the worktree."
            )
        if checked_out_branch != expected_branch:
            raise WorktreeError(
                f"Refusing to delete unrelated branch {checked_out_branch!r}: "
                f"worktree {name!r} was created for managed branch {expected_branch!r}. "
                "Switch back or omit --delete-branch."
            )
        protected = {"main", "master"}
        if primary_branch:
            protected.add(primary_branch)
        if checked_out_branch in protected:
            raise WorktreeError(f"Refusing to delete protected branch {checked_out_branch!r}.")
        if not branch_merged:
            raise WorktreeError(
                f"Refusing to delete unmerged branch {checked_out_branch!r}. "
                "Merge it first, or re-run without --delete-branch to keep the branch intact."
            )

    # Unlink verified managed symlinks before `git worktree remove` so targets can never be touched.
    results_dir_str = meta.get("results_dir")
    vendors_target_str = meta.get("vendors_target")
    models_target_str = meta.get("models_target")
    wt_results = resolved_target / "results"
    wt_vendors = resolved_target / "vendors"
    unlinked_results: str | None = None
    unlinked_vendors: str | None = None

    if wt_results.is_symlink() and _symlink_matches_target(wt_results, results_dir_str):
        unlinked_results = os.readlink(wt_results)
        wt_results.unlink()
    if wt_vendors.is_symlink() and _symlink_matches_target(wt_vendors, vendors_target_str):
        unlinked_vendors = os.readlink(wt_vendors)
        wt_vendors.unlink()

    rm_proc = _run_git(["worktree", "remove", str(resolved_target)], cwd=primary, check=False)
    if rm_proc.returncode != 0:
        if unlinked_results is not None and not os.path.lexists(wt_results):
            os.symlink(unlinked_results, wt_results)
        if unlinked_vendors is not None and not os.path.lexists(wt_vendors):
            os.symlink(unlinked_vendors, wt_vendors)
        detail = (rm_proc.stderr or rm_proc.stdout).strip()
        raise WorktreeError(f"git worktree remove failed (worktree left intact): {detail}")

    meta_file.unlink()

    results_preserved = False
    saved_outputs: list[str] = []
    if results_dir_str:
        results_dir = Path(results_dir_str)
        saved_outputs = _results_dir_user_entries(results_dir, models_target_str)
        if saved_outputs:
            results_preserved = True
        else:
            _prune_empty_results_dir(primary, results_dir, models_target_str)

    branch_deleted = False
    if delete_branch and checked_out_branch:
        _run_git(["branch", "-d", checked_out_branch], cwd=primary)
        branch_deleted = True

    return {
        "name": name,
        "path": str(resolved_target),
        "branch": checked_out_branch,
        "branch_merged": branch_merged,
        "branch_deleted": branch_deleted,
        "results_dir": results_dir_str,
        "results_preserved": results_preserved,
        "saved_outputs": saved_outputs,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="uv run --no-project scripts/worktree.py",
        description=(
            "Manage lightweight linked Git worktrees under PRIMARY/.agent/worktrees/<name>. "
            "Always resolves the primary checkout via Git so worktrees never nest recursively."
        ),
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=None,
        help="Optional path inside the repository (defaults to current working directory).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_create = sub.add_parser(
        "create",
        help="Create a managed linked worktree, feature branch, shared links, and .venv.",
        description=(
            "Create PRIMARY/.agent/worktrees/<name> on a new branch from the current checkout's "
            "committed HEAD (or --base REF), symlink shared vendors/ and results/models, isolate "
            "per-tree outputs in PRIMARY/results/worktrees/<run-id>, and run `uv sync --locked` "
            "(default test group only)."
        ),
    )
    p_create.add_argument(
        "name",
        help="Collision-safe worktree name (lowercase ASCII letters, digits, '.', '_', '-').",
    )
    p_create.add_argument(
        "--base",
        default=None,
        help="Committed Git ref to branch from (defaults to current checkout's committed HEAD).",
    )
    p_create.add_argument(
        "--branch",
        default=None,
        help="New branch name to create (defaults to feat/<name>).",
    )
    p_create.add_argument(
        "--no-sync",
        action="store_true",
        help="Skip `uv sync --locked` (create Git worktree and links only).",
    )
    p_create.add_argument(
        "--offline",
        action="store_true",
        help="Pass --offline to `uv sync --locked` so only cached wheels are used.",
    )
    p_create.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary.",
    )

    p_list = sub.add_parser(
        "list",
        help="List the primary checkout, managed worktrees, and any unmanaged Git worktrees.",
    )
    p_list.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary.",
    )

    p_remove = sub.add_parser(
        "remove",
        help="Safely remove a clean managed worktree and preserve durable results.",
        description=(
            "Remove a registered, clean managed worktree without --force. Blocks on dirty or "
            "untracked files and unexpected ignored user data. Preserves non-empty outputs under "
            "PRIMARY/results/worktrees/<run-id> and keeps the Git branch unless --delete-branch "
            "is passed for an already-merged branch."
        ),
    )
    p_remove.add_argument("name", help="Managed worktree name under PRIMARY/.agent/worktrees/.")
    p_remove.add_argument(
        "--delete-branch",
        action="store_true",
        help="Also delete the worktree branch with `git branch -d` only if already merged.",
    )
    p_remove.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary.",
    )

    return parser


def _print_create(result: dict[str, Any]) -> None:
    print(f"Created worktree: {result['path']}")
    base_short = result["base_commit"][:7]
    print(f"Branch:           {result['branch']} (from {result['base_ref']} @ {base_short})")
    print(f"Durable results:  {result['results_dir']}")
    if result["vendors_target"]:
        print(f"Vendors link:     vendors -> {result['vendors_target']}")
    if result["models_target"]:
        print(f"Models link:      results/models -> {result['models_target']}")
    env_status = ".venv synced (uv sync --locked)" if result["synced"] else "skipped (--no-sync)"
    print(f"Environment:      {env_status}")
    if result.get("results_symlink_ignored") is False:
        print(
            "Warning:          `results` symlink is not ignored by this base commit's .gitignore. "
            "Avoid `git add -A` or add `/results` to .gitignore."
        )


def _print_list(info: dict[str, Any]) -> None:
    p = info["primary"]
    print(f"Primary checkout: {p['path']} [{p['branch'] or 'detached'} @ {p['head'] or 'unknown'}]")
    managed = info["managed"]
    if not managed:
        print("\nManaged worktrees (.agent/worktrees): none")
    else:
        print("\nManaged worktrees (.agent/worktrees):")
        for item in managed:
            venv_tag = "venv" if item["venv_present"] else "no-venv"
            meta_tag = "" if item["managed"] else ", unmanaged-meta"
            out_tag = (
                f"{item['saved_output_count']} saved output(s)"
                if item["saved_output_count"]
                else "no outputs"
            )
            print(
                f"  - {item['name']}: [{item['branch'] or 'detached'} @ {item['head'] or '?'}] "
                f"status={item['status']} ({venv_tag}, {out_tag}{meta_tag})"
            )
            print(f"    path:    {item['path']}")
            if item["results_dir"]:
                print(f"    results: {item['results_dir']}")
    if info["unmanaged"]:
        print("\nOther Git worktrees (unmanaged):")
        for item in info["unmanaged"]:
            print(f"  - {item['path']} [{item['branch'] or 'detached'} @ {item['head'] or '?'}]")
    if info["orphaned_metadata"]:
        print("\nOrphaned metadata entries: " + ", ".join(info["orphaned_metadata"]))


def _print_remove(result: dict[str, Any]) -> None:
    print(f"Removed worktree: {result['path']}")
    if result["results_preserved"]:
        print(
            f"Preserved outputs: {result['results_dir']} "
            f"({len(result['saved_outputs'])} item(s))"
        )
    elif result["results_dir"]:
        print("Cleaned empty results directory.")
    if result["branch"]:
        if result["branch_deleted"]:
            print(f"Deleted merged branch: {result['branch']}")
        elif result["branch_merged"]:
            print(
                f"Kept merged branch: {result['branch']} "
                f"(delete with: git branch -d {result['branch']})"
            )
        else:
            print(f"Kept unmerged branch: {result['branch']}")


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "create":
            result = create_worktree(
                args.name,
                repo_dir=args.repo,
                base=args.base,
                branch=args.branch,
                sync=not args.no_sync,
                offline=args.offline,
            )
            if args.json:
                print(json.dumps(result, indent=2, sort_keys=True))
            else:
                _print_create(result)
            return 0

        if args.command == "list":
            info = list_worktrees(repo_dir=args.repo)
            if args.json:
                print(json.dumps(info, indent=2, sort_keys=True))
            else:
                _print_list(info)
            return 0

        if args.command == "remove":
            result = remove_worktree(
                args.name,
                repo_dir=args.repo,
                delete_branch=args.delete_branch,
            )
            if args.json:
                print(json.dumps(result, indent=2, sort_keys=True))
            else:
                _print_remove(result)
            return 0

        raise WorktreeError(f"Unknown command: {args.command}")
    except WorktreeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
