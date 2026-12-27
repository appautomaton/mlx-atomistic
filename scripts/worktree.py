#!/usr/bin/env python3
"""Manage lightweight linked Git worktrees inside PRIMARY/.agents/worktrees/.

Usage (from primary checkout or any linked worktree):

    uv run --no-project scripts/worktree.py create NAME [--base REF] [--branch BRANCH]
    uv run --no-project scripts/worktree.py run python -m pytest
    uv run --no-project scripts/worktree.py list
    uv run --no-project scripts/worktree.py remove NAME

Resolves PRIMARY via Git so trees never nest, branches from a freshly fetched
origin/main by default, runs tools from the primary .venv with local src/ first,
symlinks shared `vendors/`, `results/models`, and `results/reference-inputs` (read-only
by convention), keeps per-tree `results/` isolated inside the worktree, blocks
removal of dirty or unarchived outputs, preserves branches unconditionally, and
keeps failed checkouts intact.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import runpy
import secrets
import subprocess
import sys
from pathlib import Path
from typing import Any

WORKTREES_REL = Path(".agents") / "worktrees"
META_DIR = ".meta"
# uv treats a regular .venv file as a redirect. An intentionally invalid target
# blocks project sync and shows the safe command without pointing at the primary.
VENV_GUARD = b"Use uv run --no-project scripts/worktree.py run\n"
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
STRIP_ENV = (
    "UV_PROJECT_ENVIRONMENT",
    "VIRTUAL_ENV",
    "VIRTUAL_ENV_PROMPT",
    "UV_ACTIVE",
    "UV_NO_PROJECT",
    "CONDA_PREFIX",
    "CONDA_DEFAULT_ENV",
    "PYTHONHOME",
    "PYTHONPATH",
)
CACHE_DIRS = frozenset({"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"})


class WorktreeError(RuntimeError):
    """Actionable worktree error."""


def _git(args: list[str], cwd: Path, *, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(["git", *args], cwd=cwd, text=True, capture_output=True, check=False)
    if check and proc.returncode != 0:
        raise WorktreeError(f"git {' '.join(args)} failed: {(proc.stderr or proc.stdout).strip()}")
    return proc


def resolve_roots(start: Path | None = None) -> tuple[Path, Path, list[dict[str, Any]]]:
    """Return (primary_root, current_root, worktree_entries) for a Git checkout."""
    cwd = (start or Path.cwd()).resolve()
    if not cwd.exists():
        raise WorktreeError(f"Path does not exist: {cwd}")
    top = _git(["rev-parse", "--show-toplevel"], cwd, check=False)
    if top.returncode != 0:
        raise WorktreeError(f"Not inside a Git working tree: {cwd}")
    current = Path(top.stdout.strip()).resolve()

    entries: list[dict[str, Any]] = []
    for block in _git(["worktree", "list", "--porcelain"], current).stdout.strip().split("\n\n"):
        entry: dict[str, Any] = {}
        for line in block.splitlines():
            if line.startswith("worktree "):
                raw = Path(line[9:])
                entry["path"] = raw.resolve() if os.path.lexists(raw) else raw
            elif line.startswith("HEAD "):
                entry["head"] = line[5:]
            elif line.startswith("branch "):
                entry["branch"] = line[7:].removeprefix("refs/heads/")
            elif line.split()[0] in ("bare", "detached", "locked", "prunable"):
                entry[line.split()[0]] = True
        if "path" in entry:
            entries.append(entry)

    if not entries or entries[0].get("bare"):
        raise WorktreeError("A non-bare primary Git checkout is required.")
    return entries[0]["path"].resolve(), current, entries


def validate_name(name: str) -> str:
    if not NAME_RE.fullmatch(name) or ".." in name or name.endswith((".", ".lock")):
        raise WorktreeError(
            f"Invalid worktree name {name!r}. Use 1-64 lowercase ASCII letters, digits, "
            "'.', '_', or '-', with no '..' and no trailing '.' or '.lock'."
        )
    return name


def _safe_dir(root: Path, rel: Path, *, create: bool) -> Path:
    cur = root
    if cur.is_symlink() or not cur.is_dir():
        raise WorktreeError(f"Root is not a real directory: {cur}")
    for part in rel.parts:
        cur = cur / part
        if os.path.lexists(cur):
            if cur.is_symlink() or not cur.is_dir():
                raise WorktreeError(f"Refusing to traverse symlinked directory or file: {cur}")
        elif create:
            cur.mkdir()
    return cur


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _admission(primary: Path) -> dict[str, Any]:
    # Use a single controller even when the target predates the protocol.
    # Bootstrapping must not import the target branch, MLX or the installed package.
    package = primary / "src/mlx_atomistic"
    if not (package / "_admission.py").is_file():
        package = Path(__file__).resolve().parents[1] / "src/mlx_atomistic"
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(package))
    try:
        return runpy.run_path(str(package / "_admission.py"))
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = previous


def _control_only(command: list[str], *, managed: bool) -> bool:
    if command[0] in {"ruff", "mypy", "pyright"}:
        return True
    # A user must still be able to inspect or release an idle MD owner under pressure.
    args = command[1:]
    while args and args[0] in ("-B", "-P", "-u"):
        args = args[1:]
    return (
        command[0].startswith("python")
        and args[:2] == ["-m", "mlx_atomistic.prep.service"]
        and (args[2:3] in (["status"], ["release"]) or managed and args[2:3] == ["run"])
    )


def run_in_worktree(
    command: list[str], *, repo: Path | None = None, memory_mib: int | None = None
) -> None:
    """Run a primary environment tool with this checkout's code and working directory."""
    if command and command[0] == "--":
        command = command[1:]
    if not command or not command[0] or command[0] == "--" or Path(command[0]).name != command[0]:
        raise WorktreeError("Expected a tool name from the primary .venv/bin, e.g. python or ruff.")
    primary, current, _ = resolve_roots(repo)
    venv = primary / ".venv"
    bin_dir = venv / "bin"
    tool = bin_dir / command[0]
    if not (venv / "pyvenv.cfg").is_file() or not (bin_dir / "python").is_file():
        raise WorktreeError(f"Missing shared environment. Run `uv sync --locked` in {primary}.")
    if not tool.is_file() or not os.access(tool, os.X_OK):
        raise WorktreeError(f"Tool is not installed in the shared environment: {tool}")
    for name in (".python-version", "uv.lock"):
        local = current / name
        base = primary / name
        if not local.is_file() or not base.is_file() or local.read_bytes() != base.read_bytes():
            raise WorktreeError(f"{name} is missing or differs from {primary}. Check dependencies.")
    src = current / "src"
    if not (src / "mlx_atomistic" / "__init__.py").is_file():
        raise WorktreeError(f"Missing local package under {src}. Refusing to import primary code.")

    if memory_mib is not None and memory_mib <= 0:
        raise WorktreeError("--memory-mib must be a positive integer")
    managed = (src / "mlx_atomistic/_admission.py").is_file()
    if memory_mib is not None or not _control_only(command, managed=managed):
        if not managed and memory_mib is None:
            raise WorktreeError("Older checkout. Supply run --memory-mib for this process's peak.")
        try:
            _admission(primary)["admit"]((memory_mib or 0) << 20)
        except (MemoryError, RuntimeError, OSError) as exc:
            raise WorktreeError(f"Cannot admit {command[0]}: {exc}") from exc

    env = {key: value for key, value in os.environ.items() if key not in STRIP_ENV}
    env.update(
        VIRTUAL_ENV=str(venv),
        UV_PROJECT_ENVIRONMENT=str(venv),
        UV_NO_SYNC="1",
        PYTHONPATH=str(src),
        PYTHONDONTWRITEBYTECODE="1",
        PATH=os.pathsep.join((str(bin_dir), os.environ.get("PATH", os.defpath))),
    )
    try:
        os.chdir(current)
        os.execve(tool, [str(tool), *command[1:]], env)
    except OSError as exc:
        raise WorktreeError(f"Cannot run {tool}: {exc}") from exc


def _symlink_matches(link: Path, expected: str | None) -> bool:
    if not expected or not link.is_symlink():
        return False
    exp = Path(expected)
    try:
        return Path(os.readlink(link)) == exp or link.resolve() == exp.resolve()
    except OSError:
        return False


def _meta_path(primary: Path, name: str) -> Path:
    return primary / WORKTREES_REL / META_DIR / f"{name}.json"


def _read_meta(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WorktreeError(f"Unreadable worktree metadata at {path}: {exc}") from exc
    if not isinstance(data, dict) or "path" not in data or "name" not in data:
        raise WorktreeError(f"Invalid worktree metadata at {path}.")
    return data


def _write_meta(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if os.path.lexists(tmp):
            tmp.unlink()
        raise


def _is_venv_guard(path: Path) -> bool:
    return (
        not path.is_symlink()
        and path.is_file()
        and path.stat().st_size == len(VENV_GUARD)
        and path.read_bytes() == VENV_GUARD
    )


def inspect_tree(wt_path: Path, meta: dict[str, Any] | None) -> tuple[list[str], list[str]]:
    """Return (dirty_entries, unexpected_ignored_entries) inside wt_path."""
    proc = subprocess.run(
        ["git", "status", "--porcelain=v1", "-z", "--ignored=matching", "--untracked-files=all"],
        cwd=wt_path,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).decode("utf-8", errors="replace").strip()
        raise WorktreeError(f"git status failed in {wt_path}: {msg}")

    tokens = proc.stdout.split(b"\x00")
    dirty: list[str] = []
    unexpected: list[str] = []
    vendors_target = meta.get("vendors_target") if meta else None
    models_target = meta.get("models_target") if meta else None
    reference_inputs_target = meta.get("reference_inputs_target") if meta else None
    env_target = meta.get("env_target") if meta else None

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        i += 1
        if len(tok) < 4 or tok[2:3] != b" ":
            continue
        xy = tok[:2].decode("utf-8", errors="replace")
        raw_rel = tok[3:].decode("utf-8", errors="surrogateescape")
        if xy[0] in ("R", "C") or xy[1] in ("R", "C"):
            i += 1
        if xy != "!!":
            dirty.append(f"{xy} {raw_rel}")
            continue
        rel = raw_rel.rstrip("/")
        full = wt_path / rel
        if rel == ".venv" and _is_venv_guard(full):
            continue
        if rel == "vendors" and _symlink_matches(full, vendors_target):
            continue
        if rel == ".env" and _symlink_matches(full, env_target):
            continue
        if rel == "results":
            if full.is_dir() and not full.is_symlink():
                for child in sorted(full.iterdir(), key=lambda p: p.name):
                    if child.name == ".DS_Store" and child.is_file() and not child.is_symlink():
                        continue
                    if child.name == "models" and _symlink_matches(child, models_target):
                        continue
                    if child.name == "reference-inputs" and _symlink_matches(
                        child, reference_inputs_target
                    ):
                        continue
                    unexpected.append(f"results/{child.name}")
            else:
                unexpected.append(raw_rel)
            continue
        parts = Path(rel).parts
        leaf = parts[-1] if parts else ""
        is_cache = not full.is_symlink() and (
            (full.is_dir() and leaf in CACHE_DIRS)
            or leaf in (".DS_Store", ".coverage")
            or leaf.startswith(".coverage.")
            or leaf.endswith((".pyc", ".pyo"))
            or any(p in CACHE_DIRS for p in parts[:-1])
        )
        if not is_cache:
            unexpected.append(raw_rel)
    return dirty, unexpected


def _resolve_base(current: Path, base: str | None, *, offline: bool) -> tuple[str, str]:
    """Pin the requested commit before creating any branch, checkout or metadata."""
    ref = "HEAD" if base is None else base
    source = ref
    if base in (None, "origin/main", "refs/remotes/origin/main") and (
        "origin" in _git(["remote"], current).stdout.splitlines()
    ):
        ref = "refs/remotes/origin/main"
        source = "origin/main (offline, cached)" if offline else "origin/main (fetched)"
        if not offline:
            # Other worktrees share the remote-tracking ref. Never use their FETCH_HEAD.
            fetch = _git(
                [
                    "fetch",
                    "--no-tags",
                    "--no-recurse-submodules",
                    "--no-write-fetch-head",
                    "--refmap=",
                    "origin",
                    f"refs/heads/main:{ref}",
                ],
                current,
                check=False,
            )
            if fetch.returncode:
                raise WorktreeError(
                    "Could not refresh origin/main. Check the remote or pass --base <commit> "
                    f"to use a local revision.\n{fetch.stderr.strip()}"
                )
    resolved = _git(
        ["rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"], current, check=False
    )
    if resolved.returncode:
        raise WorktreeError(f"Cannot resolve {source}. Fetch it first or pass --base <commit>.")
    return source, resolved.stdout.strip()


def create_worktree(
    name: str,
    *,
    repo: Path | None = None,
    base: str | None = None,
    branch: str | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    validate_name(name)
    primary, current, entries = resolve_roots(repo)

    wt_root = _safe_dir(primary, WORKTREES_REL, create=False)
    _safe_dir(primary, WORKTREES_REL / META_DIR, create=False)

    target = wt_root / name
    if os.path.lexists(target):
        raise WorktreeError(f"Path already exists: {target}. Choose a different NAME.")
    if wt_root.is_dir() and any(p.name.lower() == name.lower() for p in wt_root.iterdir()):
        raise WorktreeError(f"Name {name!r} collides case-insensitively under {wt_root}.")
    if any(str(e["path"]).lower() == str(target).lower() for e in entries):
        raise WorktreeError(f"Git already tracks a worktree at {target}.")
    meta_file = _meta_path(primary, name)
    if os.path.lexists(meta_file):
        raise WorktreeError(f"Metadata already exists at {meta_file}.")

    branch_name = branch or f"feat/{name}"
    chk = _git(["check-ref-format", "--branch", branch_name], primary, check=False)
    if chk.returncode != 0:
        raise WorktreeError(f"Invalid branch name: {branch_name!r}")
    branch_name = chk.stdout.strip()
    refs = _git(["for-each-ref", "--format=%(refname:short)", "refs/heads"], primary).stdout
    for ref in refs.splitlines():
        if ref.lower() == branch_name.lower():
            raise WorktreeError(f"Branch {ref!r} already exists. Choose a different --branch.")

    base_source, base_sha = _resolve_base(current, base, offline=offline)

    wt_root = _safe_dir(primary, WORKTREES_REL, create=True)
    _safe_dir(primary, WORKTREES_REL / META_DIR, create=True)
    if target.parent.resolve() != wt_root.resolve():
        raise WorktreeError(f"Target {target} escapes {wt_root}.")

    _git(["worktree", "add", "-b", branch_name, str(target), base_sha], primary)

    # Never replace a tracked file or follow a link from the checked-out revision.
    try:
        with (target / ".venv").open("xb") as guard:
            guard.write(VENV_GUARD)
    except OSError as exc:
        raise WorktreeError(f"Cannot guard {target}/.venv. Checkout preserved: {exc}") from exc

    wt_results = target / "results"
    if not os.path.lexists(wt_results):
        wt_results.mkdir()

    models_target: str | None = None
    if (
        (primary / "results" / "models").exists()
        and wt_results.is_dir()
        and not wt_results.is_symlink()
        and not os.path.lexists(wt_results / "models")
    ):
        models_target = str(primary / "results" / "models")
        os.symlink(models_target, wt_results / "models")

    reference_inputs_target: str | None = None
    if (
        (primary / "results" / "reference-inputs").exists()
        and wt_results.is_dir()
        and not wt_results.is_symlink()
        and not os.path.lexists(wt_results / "reference-inputs")
    ):
        reference_inputs_target = str(primary / "results" / "reference-inputs")
        os.symlink(reference_inputs_target, wt_results / "reference-inputs")

    vendors_target: str | None = None
    if (primary / "vendors").exists() and not os.path.lexists(target / "vendors"):
        vendors_target = str(primary / "vendors")
        os.symlink(vendors_target, target / "vendors")

    env_target: str | None = None
    if (primary / ".env").is_file() and not os.path.lexists(target / ".env"):
        env_target = str(primary / ".env")
        os.symlink(env_target, target / ".env")

    meta: dict[str, Any] = {
        "name": name,
        "path": str(target.resolve()),
        "branch": branch_name,
        "base_commit": base_sha,
        "base_source": base_source,
        "vendors_target": vendors_target,
        "models_target": models_target,
        "reference_inputs_target": reference_inputs_target,
        "env_target": env_target,
    }
    _write_meta(meta_file, meta)

    return meta


def list_worktrees(*, repo: Path | None = None) -> dict[str, Any]:
    primary, _, entries = resolve_roots(repo)
    wt_root = primary / WORKTREES_REL
    meta_root = wt_root / META_DIR
    metas: dict[Path, dict[str, Any]] = {}
    if meta_root.is_dir() and not meta_root.is_symlink():
        for mf in sorted(meta_root.glob("*.json")):
            with contextlib.suppress(WorktreeError):
                d = _read_meta(mf)
                metas[Path(d["path"]).resolve()] = d

    managed, other = [], []
    for entry in entries[1:]:
        path: Path = entry["path"]
        meta = metas.get(path)
        if meta is not None or (wt_root.is_dir() and _is_within(path, wt_root)):
            dirty, ignored = inspect_tree(path, meta) if path.is_dir() else ([], [])
            status = (
                "missing"
                if entry.get("prunable") or not path.exists()
                else "locked"
                if entry.get("locked")
                else "dirty"
                if dirty
                else "unarchived-data"
                if ignored
                else "clean"
            )
            managed.append(
                {
                    "name": meta["name"] if meta else path.name,
                    "managed": meta is not None,
                    "path": str(path),
                    "branch": entry.get("branch"),
                    "head": (entry.get("head") or "")[:7],
                    "status": status,
                    "local_venv": os.path.lexists(path / ".venv")
                    and not _is_venv_guard(path / ".venv"),
                }
            )
        else:
            other.append(
                {
                    "path": str(path),
                    "branch": entry.get("branch"),
                    "head": (entry.get("head") or "")[:7],
                }
            )
    return {"primary": entries[0], "managed": managed, "other": other}


def remove_worktree(name: str, *, repo: Path | None = None) -> dict[str, Any]:
    validate_name(name)
    primary, _, entries = resolve_roots(repo)
    wt_root = _safe_dir(primary, WORKTREES_REL, create=False)
    _safe_dir(primary, WORKTREES_REL / META_DIR, create=False)

    target = wt_root / name
    if not os.path.lexists(target):
        raise WorktreeError(f"Worktree {name!r} does not exist at {target}.")
    if target.is_symlink() or not target.is_dir() or target.parent.resolve() != wt_root.resolve():
        raise WorktreeError(f"Refusing to remove symlinked or out-of-root path: {target}")

    resolved = target.resolve()
    if _is_within((repo or Path.cwd()).resolve(), resolved):
        raise WorktreeError(f"Run remove from outside {resolved} (for example from {primary}).")

    git_entry = next((e for e in entries[1:] if e["path"] == resolved), None)
    if git_entry is None:
        raise WorktreeError(f"{target} is not a registered Git worktree. Refusing to delete.")
    if git_entry.get("locked"):
        raise WorktreeError(f"Worktree {name!r} is locked in Git.")

    meta_file = _meta_path(primary, name)
    if not meta_file.is_file() or meta_file.is_symlink():
        raise WorktreeError(f"Missing managed metadata at {meta_file}. Refusing to remove.")
    meta = _read_meta(meta_file)
    if meta["name"] != name or Path(meta["path"]).resolve() != resolved:
        raise WorktreeError(f"Metadata mismatch in {meta_file}. Refusing to remove.")

    dirty, ignored = inspect_tree(resolved, meta)
    if dirty:
        raise WorktreeError(
            f"Refusing to remove dirty worktree {name!r}:\n"
            + "\n".join(f"  {d}" for d in dirty[:20])
        )
    if ignored:
        raise WorktreeError(
            f"Refusing to discard unarchived outputs or ignored data in {name!r}:\n"
            + "\n".join(f"  {p}" for p in ignored[:20])
            + f"\nMove durable outputs to {primary / 'results'} (same-volume rename, no copy) "
            "or delete disposable files explicitly before retrying."
        )

    _git(["worktree", "remove", str(resolved)], primary)
    meta_file.unlink()

    return {
        "name": name,
        "path": str(resolved),
        "branch": git_entry.get("branch") or meta.get("branch"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="uv run --no-project scripts/worktree.py",
        description="Manage linked Git worktrees under PRIMARY/.agents/worktrees/<name>.",
    )
    parser.add_argument("--repo", type=Path, default=None, help="Path inside the Git repository.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_create = sub.add_parser("create", help="Create a linked worktree without a new environment.")
    p_create.add_argument("name", help="Lowercase worktree name under .agents/worktrees/.")
    p_create.add_argument(
        "--base", help="Start from this ref (default: fresh origin/main, or HEAD without origin)."
    )
    p_create.add_argument("--branch", default=None, help="New branch name (default: feat/<name>).")
    p_create.add_argument(
        "--offline", action="store_true", help="Use the cached origin/main without fetching."
    )

    p_run = sub.add_parser("run", help="Use the primary .venv and the current checkout's src/.")
    p_run.add_argument("--memory-mib", type=int, help="Reserve the launched process's peak in MiB.")
    p_run.add_argument("command", nargs=argparse.REMAINDER, metavar="TOOL ...")
    sub.add_parser("memory", help="Show the current user's shared compute budget in bytes.")
    sub.add_parser("list", help="List primary checkout, managed worktrees, and other worktrees.")
    p_rm = sub.add_parser("remove", help="Remove a clean managed worktree (keeps Git branch).")
    p_rm.add_argument("name", help="Managed worktree name to remove.")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "create":
            res = create_worktree(
                args.name,
                repo=args.repo,
                base=args.base,
                branch=args.branch,
                offline=args.offline,
            )
            print(f"Created: {res['path']}")
            print(f"Base:    {res['base_source']}")
            print(f"Branch:  {res['branch']} (from {res['base_commit'][:7]})")
        elif args.cmd == "run":
            run_in_worktree(args.command, repo=args.repo, memory_mib=args.memory_mib)
        elif args.cmd == "memory":
            primary, _, _ = resolve_roots(args.repo)
            try:
                report = _admission(primary)["status"]()
            except (MemoryError, RuntimeError, OSError) as exc:
                raise WorktreeError(f"Cannot inspect the compute budget: {exc}") from exc
            print(json.dumps(report, sort_keys=True))
        elif args.cmd == "list":
            info = list_worktrees(repo=args.repo)
            p = info["primary"]
            head = (p.get("head") or "")[:7]
            print(f"Primary: {p['path']} [{p.get('branch') or 'detached'} @ {head}]")
            print(f"Shared environment: {p['path'] / '.venv'}")
            for m in info["managed"]:
                tag = "" if m["managed"] else ", unmanaged"
                local = ", local .venv present" if m["local_venv"] else ""
                print(
                    f"  {m['name']}: [{m['branch'] or 'detached'} @ {m['head']}] "
                    f"{m['status']}{local}{tag} -> {m['path']}"
                )
            for o in info["other"]:
                print(f"  other: {o['path']} [{o['branch'] or 'detached'} @ {o['head']}]")
        elif args.cmd == "remove":
            res = remove_worktree(args.name, repo=args.repo)
            print(f"Removed: {res['path']}")
            if res["branch"]:
                print(
                    f"Branch kept: {res['branch']} "
                    f"(delete after merge with: git branch -d {res['branch']})"
                )
        return 0
    except WorktreeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
