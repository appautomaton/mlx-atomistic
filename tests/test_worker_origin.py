"""Read-only checks for the local worker's import and mutation boundaries."""

import os
import sys
from importlib.machinery import PathFinder
from pathlib import Path

import pytest

from mlx_atomistic.prep import _worker_origin as origin


@pytest.fixture(scope="module", autouse=True)
def _block_writes():
    active = True

    def audit(event, args):
        if active and event == "open":
            assert not args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
        if active and event in {"os.mkdir", "os.remove", "os.rename"}:
            pytest.fail(f"unexpected filesystem operation {event}")

    sys.addaudithook(audit)
    try:
        yield
    finally:
        active = False


def test_launch_uses_imported_package_and_verifies_origin(monkeypatch):
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONINSPECT"):
        monkeypatch.setenv(key, "/other")
    env = origin.worker_env("gpu")
    assert env["MLX_ATOMISTIC_DEVICE"] == "gpu"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["PYTHONPYCACHEPREFIX"] == os.devnull
    assert not {"PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONINSPECT"} & env.keys()
    assert os.environ["PYTHONPATH"] == "/other"
    spec = PathFinder.find_spec("mlx_atomistic", env["PYTHONPATH"].split(os.pathsep))
    assert Path(spec.origin).resolve().parent == origin._PACKAGE
    monkeypatch.setenv(origin._ROOT_ENV, env[origin._ROOT_ENV])
    origin.verify_origin()
    monkeypatch.setenv(origin._ROOT_ENV, "/other")
    with pytest.raises(RuntimeError, match="origin"):
        origin.verify_origin()
    monkeypatch.delenv(origin._ROOT_ENV)
    with pytest.raises(RuntimeError, match="origin"):
        origin.verify_origin()


def test_guard_reads_sources_once_and_checks_names_and_stats(monkeypatch):
    reads = []
    read = Path.read_bytes

    def record(path):
        reads.append(path)
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", record)
    guard = origin.SourceGuard()
    root = origin._PACKAGE.parent.parent
    expected = set(origin._PACKAGE.rglob("*.py")) | {root / "uv.lock", root / ".python-version"}
    assert set(reads) == expected
    guard.check()
    files = origin._snapshot()
    monkeypatch.setattr(origin, "_snapshot", lambda: files)
    for path in (origin._PACKAGE / "md.py", root / "uv.lock", root / ".python-version"):
        stamp = files.pop(path)
        with pytest.raises(RuntimeError, match="changed"):
            guard.check()
        files[path] = (*stamp[:-1], stamp[-1] + 1)
        with pytest.raises(RuntimeError, match="changed"):
            guard.check()
        files[path] = stamp
    files[origin._PACKAGE / "added.py"] = stamp
    with pytest.raises(RuntimeError, match="changed"):
        guard.check()
    assert len(reads) == len(expected)


def test_identity_uses_relative_names_contents_and_installed_versions(monkeypatch):
    contents = {"md.py": b"original", "prep/io.py": b"other"}
    versions = {}
    monkeypatch.setattr(origin, "version", lambda name: versions.get(name, "1"))
    monkeypatch.setattr(origin, "_snapshot", lambda: {origin._PACKAGE / p: () for p in contents})
    monkeypatch.setattr(Path, "read_bytes", lambda p: contents[str(p.relative_to(origin._PACKAGE))])
    identity = origin.source_identity()
    monkeypatch.setattr(origin, "_PACKAGE", Path("/another/site-packages/mlx_atomistic"))
    assert origin.source_identity() == identity
    contents["md.py"] = b"modified"
    assert origin.source_identity() != identity
    contents["md.py"] = b"original"
    for name in ("mlx", "numpy", "scipy"):
        versions[name] = "2"
        assert origin.source_identity() != identity
        versions.clear()
    contents["other.py"] = contents.pop("md.py")
    assert origin.source_identity() != identity


def test_guard_rejects_source_changes_during_startup(monkeypatch):
    path = origin._PACKAGE / "__init__.py"
    snapshots = iter(({path: (1,)}, {path: (2,)}))
    monkeypatch.setattr(origin, "_snapshot", lambda: next(snapshots))
    with pytest.raises(RuntimeError, match="changed"):
        origin.SourceGuard()
