"""Tests for scripts/run_ref.py external reference interpreter wrapper."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_ref.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("run_ref_cli", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


run_ref = _load_mod()


def _make_stub_python(path: Path) -> Path:
    path.write_text(
        f"""#!{sys.executable}
import json, os, sys
print(json.dumps({{
    "argv": sys.argv[1:],
    "pythonpath": os.environ.get("PYTHONPATH", ""),
}}))
""",
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_parse_dotenv_supports_export_quotes_and_comments(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "# comment\n"
        "OTHER=1\n"
        'export MLX_ATOMISTIC_REF_PYTHON="/opt/ref/bin/python"\n',
        encoding="utf-8",
    )
    assert run_ref.parse_dotenv_value(dotenv, "MLX_ATOMISTIC_REF_PYTHON") == "/opt/ref/bin/python"

    dotenv.write_text(
        "MLX_ATOMISTIC_REF_PYTHON=/opt/ref2/bin/python  # inline note\n",
        encoding="utf-8",
    )
    assert run_ref.parse_dotenv_value(dotenv, "MLX_ATOMISTIC_REF_PYTHON") == "/opt/ref2/bin/python"


def test_resolve_ref_python_precedence_and_errors(tmp_path: Path) -> None:
    env_stub = _make_stub_python(tmp_path / "env-python")
    dotenv_stub = _make_stub_python(tmp_path / "dotenv-python")

    with pytest.raises(RuntimeError, match="MLX_ATOMISTIC_REF_PYTHON is not set"):
        run_ref.resolve_ref_python(repo_root=tmp_path, environ={})

    (tmp_path / ".env").write_text(
        f"MLX_ATOMISTIC_REF_PYTHON={dotenv_stub}\n",
        encoding="utf-8",
    )
    assert run_ref.resolve_ref_python(repo_root=tmp_path, environ={}) == dotenv_stub
    assert (
        run_ref.resolve_ref_python(
            repo_root=tmp_path,
            environ={"MLX_ATOMISTIC_REF_PYTHON": str(env_stub)},
        )
        == env_stub
    )

    missing = tmp_path / "missing-python"
    with pytest.raises(RuntimeError, match="does not point to an existing file"):
        run_ref.resolve_ref_python(
            repo_root=tmp_path,
            environ={"MLX_ATOMISTIC_REF_PYTHON": str(missing)},
        )

    non_exec = tmp_path / "not-exec"
    non_exec.write_text("plain\n", encoding="utf-8")
    non_exec.chmod(0o644)
    with pytest.raises(RuntimeError, match="not executable"):
        run_ref.resolve_ref_python(
            repo_root=tmp_path,
            environ={"MLX_ATOMISTIC_REF_PYTHON": str(non_exec)},
        )


def test_build_exec_env_prepends_checkout_src_once(tmp_path: Path) -> None:
    src = str((tmp_path / "src").resolve())
    env = run_ref.build_exec_env(tmp_path, {"PYTHONPATH": f"/other{os.pathsep}{src}"})
    assert env["PYTHONPATH"] == f"{src}{os.pathsep}/other"


def test_reference_budget_denies_before_exec(monkeypatch, capsys):
    monkeypatch.setattr(run_ref, "resolve_ref_python", lambda **kwargs: Path(sys.executable))

    def unexpected(*args):
        pytest.fail("a refused reference command started")

    monkeypatch.setattr(run_ref.os, "execve", unexpected)
    assert run_ref.main(["--memory-mib", "0", "-c", "pass"]) == 2
    assert "--memory-mib" in capsys.readouterr().err
    assert run_ref.main(["--memory-mib", str(1 << 40), "-c", "pass"]) == 1
    assert "admission denied" in capsys.readouterr().err


def test_cli_execs_stub_with_src_pythonpath_and_args(tmp_path: Path) -> None:
    stub = _make_stub_python(tmp_path / "stub-python")
    env = os.environ.copy()
    env["MLX_ATOMISTIC_REF_PYTHON"] = str(stub)
    env["PYTHONPATH"] = "/existing/path"

    out_path = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--print-python"],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert out_path.stdout.strip() == str(stub)

    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "-m", "pytest", "--run-reference"],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["argv"] == ["-m", "pytest", "--run-reference"]
    expected_src = str((SCRIPT_PATH.parents[1] / "src").resolve())
    parts = payload["pythonpath"].split(os.pathsep)
    assert parts[0] == expected_src
    assert "/existing/path" in parts
