"""Bind a local worker to the launching package and its initial source contents."""

from __future__ import annotations

import os
import sys
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import mlx_atomistic

_PACKAGE = Path(__file__).resolve().parents[1]
_ROOT_ENV = "MLX_ATOMISTIC_WORKER_ROOT"
_STRIP_ENV = {
    "UV_PROJECT_ENVIRONMENT",
    "VIRTUAL_ENV",
    "VIRTUAL_ENV_PROMPT",
    "UV_ACTIVE",
    "UV_NO_PROJECT",
    "CONDA_PREFIX",
    "CONDA_DEFAULT_ENV",
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONINSPECT",
}


def worker_env(device: str) -> dict[str, str]:
    """Pin package resolution for a fresh interpreter launched with -B -P -m."""
    env = {k: v for k, v in os.environ.items() if k not in _STRIP_ENV}
    env[_ROOT_ENV] = str(_PACKAGE)
    env["PYTHONPATH"] = str(_PACKAGE.parent)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # -B prevents writes but still loads timestamp-based caches after same-size edits.
    env["PYTHONPYCACHEPREFIX"] = os.devnull
    env["MLX_ATOMISTIC_DEVICE"] = device
    return env


def verify_origin() -> None:
    """Reject an unexpected import even if another checkout has identical code."""
    if (
        os.environ.get(_ROOT_ENV) != str(_PACKAGE)
        or Path(mlx_atomistic.__file__).resolve().parent != _PACKAGE
    ):
        raise RuntimeError("worker package origin differs from the launcher's package")


def _snapshot() -> dict[Path, tuple[int, ...]]:
    paths = list(_PACKAGE.rglob("*.py"))
    if _PACKAGE.parent.name == "src":
        for name in ("uv.lock", ".python-version"):
            path = _PACKAGE.parent.parent / name
            if path.is_file():
                paths.append(path)
    result = {}
    for path in paths:
        info = path.stat()
        result[path] = (
            info.st_dev,
            info.st_ino,
            info.st_size,
            info.st_mtime_ns,
            info.st_ctime_ns,
        )
    return result


class SourceGuard:
    """Hash once at startup and refuse mutations after source metadata changes."""

    def __init__(self) -> None:
        self._files = _snapshot()
        digest = sha256(f"{sys.implementation.name} {sys.version_info!r}\0".encode())
        backend = "mlx-metal" if sys.platform == "darwin" else "mlx-cpu"
        for name in ("mlx", backend, "numpy", "scipy"):
            digest.update(f"{name}={version(name)}\0".encode())
        for path in sorted(self._files):
            relative = path.relative_to(_PACKAGE.parent, walk_up=True)
            digest.update(os.fsencode(relative) + b"\0")
            digest.update(sha256(path.read_bytes()).digest())
        self.identity = digest.hexdigest()
        self.check()

    def check(self) -> None:
        """Reject added, removed, replaced or modified sources, including lock files."""
        try:
            if self._files != _snapshot():
                raise RuntimeError("worker source changed since startup")
        except OSError as exc:
            raise RuntimeError("cannot verify worker source since startup") from exc


def source_identity() -> str:
    """Return the content and dependency identity for the current client."""
    return SourceGuard().identity
