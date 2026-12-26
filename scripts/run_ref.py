#!/usr/bin/env python3
"""Run a command inside the persistent external reference Python environment.

Resolves the external interpreter from ``MLX_ATOMISTIC_REF_PYTHON`` (process
environment first, then the gitignored ``.env`` file in the checkout root),
prepends the current checkout's ``src/`` directory to ``PYTHONPATH``, and
replaces this process via ``os.execve`` with zero disposable package installs.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

ENV_VAR = "MLX_ATOMISTIC_REF_PYTHON"


def _strip_inline_comment(value: str) -> str:
    for idx, ch in enumerate(value):
        if ch == "#" and (idx == 0 or value[idx - 1].isspace()):
            return value[:idx].rstrip()
    return value.rstrip()


def parse_dotenv_value(dotenv_path: Path, key: str) -> str | None:
    """Read a single KEY=VALUE entry from a dotenv file without external deps."""
    try:
        text = dotenv_path.read_text(encoding="utf-8")
    except OSError:
        return None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") and len(line) > 7:
            line = line[7:].strip()
        if "=" not in line:
            continue
        k, raw_val = line.split("=", 1)
        if k.strip() != key:
            continue
        val = raw_val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            return val[1:-1]
        return _strip_inline_comment(val)
    return None


def resolve_ref_python(
    *,
    repo_root: Path | None = None,
    environ: dict[str, str] | None = None,
) -> Path:
    """Resolve and validate the external reference Python executable."""
    root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
    env = os.environ if environ is None else environ
    raw = (env.get(ENV_VAR) or "").strip()
    source = f"environment variable {ENV_VAR}"
    if not raw:
        dotenv_path = root / ".env"
        raw = (parse_dotenv_value(dotenv_path, ENV_VAR) or "").strip()
        source = str(dotenv_path)
    if not raw:
        raise RuntimeError(
            f"{ENV_VAR} is not set in the environment or in {root / '.env'}. "
            "Copy .env.example to .env and set MLX_ATOMISTIC_REF_PYTHON to your "
            "persistent external reference Python (see docs/testing.md)."
        )
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = (root / candidate).resolve()
    if not candidate.is_file():
        raise RuntimeError(
            f"{ENV_VAR} from {source} does not point to an existing file: {candidate}"
        )
    if not os.access(candidate, os.X_OK):
        raise RuntimeError(
            f"{ENV_VAR} from {source} is not executable: {candidate}"
        )
    return candidate


def build_exec_env(repo_root: Path, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return an environment with ``<repo_root>/src`` prepended to ``PYTHONPATH``."""
    env = dict(os.environ if base_env is None else base_env)
    src_dir = str((repo_root / "src").resolve())
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p] if existing else []
    if not parts or parts[0] != src_dir:
        parts = [src_dir, *[p for p in parts if p != src_dir]]
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if not args or args in (["-h"], ["--help"]):
        print(
            "Usage:\n"
            "  python3 scripts/run_ref.py --print-python\n"
            "  python3 scripts/run_ref.py [--memory-mib N] <python args...>\n\n"
            "Example:\n"
            "  python3 scripts/run_ref.py -m pytest --run-reference "
            "tests/test_openmm_mlx_parity.py"
        )
        return 0 if args else 2

    memory_mib = 0
    if args[0] == "--memory-mib":
        try:
            memory_mib = int(args[1])
            if memory_mib < 1 or len(args) < 3:
                raise ValueError
        except (IndexError, ValueError):
            print("error: expected --memory-mib N followed by Python arguments", file=sys.stderr)
            return 2
        args = args[2:]

    repo_root = Path(__file__).resolve().parents[1]
    try:
        ref_python = resolve_ref_python(repo_root=repo_root)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args == ["--print-python"]:
        print(ref_python)
        return 0

    # execve keeps the reservation under this PID. The reference may not
    # import the native runtime, so charge the job before it starts.
    launcher = runpy.run_path(str(repo_root / "scripts/worktree.py"))
    try:
        primary, _, _ = launcher["resolve_roots"](repo_root)
        launcher["_admission"](primary)["admit"](memory_mib << 20)
    except (MemoryError, RuntimeError, OSError) as exc:
        print(f"error: cannot admit reference job: {exc}", file=sys.stderr)
        return 1
    exec_env = build_exec_env(repo_root)
    os.execve(str(ref_python), [str(ref_python), *args], exec_env)
    return 0  # unreachable


if __name__ == "__main__":
    raise SystemExit(main())
