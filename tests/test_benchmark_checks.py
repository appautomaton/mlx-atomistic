"""Exercise the quick-check selector without a nested pytest session or GPU."""

import shlex
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

from scripts import benchmark_checks as checks


def test_inventory_lists_existing_tests_once(capsys):
    assert checks.main(["--list"]) == 0
    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert {mode for mode, _, _ in rows} == {"cpu", "metal", "sampling"}
    assert len({node for _, _, node in rows}) == len(rows)
    for _, _, node in rows:
        path, name = node.split("::")
        assert f"def {name}(" in Path(path).read_text()


def test_preview_selects_domain_without_probing_metal(monkeypatch, capsys):
    monkeypatch.setattr(mx.metal, "is_available", lambda: pytest.fail("unexpected Metal probe"))
    assert checks.main(["metal", "--domain", "qc", "--argv"]) == 0
    args = shlex.split(capsys.readouterr().out)
    assert "--run-gpu" in args
    assert [a for a in args if "::" in a] == list(checks.CHECKS["metal"]["qc"])
    assert checks.main(["--domain", "dft", "--argv"]) == 0
    args = shlex.split(capsys.readouterr().out)
    assert "--run-gpu" not in args
    assert any("ragged_lanes_with_one_fft_pair" in a for a in args)


@pytest.mark.parametrize("argv", [["metal", "--domain", "runtime"], ["unknown"], ["--run-gpu"]])
def test_invalid_selection_cannot_fall_back_to_daily_suite(argv):
    with pytest.raises(SystemExit) as err:
        checks.main(argv)
    assert err.value.code == 2


def test_unavailable_metal_stops_before_pytest(monkeypatch, capsys):
    monkeypatch.setattr(checks, "os", SimpleNamespace(environ={}))
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    monkeypatch.setattr(pytest, "main", lambda *a, **kw: pytest.fail("unexpected pytest run"))
    with pytest.raises(SystemExit) as err:
        checks.main(["metal"])
    assert err.value.code == 2
    assert "Metal unavailable" in capsys.readouterr().err


@pytest.mark.parametrize(
    "outcome,expected", [("passed", 0), ("skipped", 1), ("missing", 1), ("error", 4)]
)
def test_success_requires_every_check_and_parameter(monkeypatch, outcome, expected):
    env = {"PYTEST_ADDOPTS": "-n auto"}
    monkeypatch.setattr(checks, "os", SimpleNamespace(environ=env))

    def fake_pytest(args, plugins):
        assert "--run-gpu" not in args and "PYTEST_ADDOPTS" not in env
        assert env["OMP_NUM_THREADS"] == "1" and env["MLX_ENABLE_TF32"] == "0"
        nodes = [a for a in args if "::" in a]
        assert any("force_reuse" in node for node in nodes)
        if outcome == "missing":
            nodes.pop()
        for node in nodes:
            for index in range(2):
                skip = outcome == "skipped" and index == 1
                report = SimpleNamespace(
                    nodeid=f"{node}[{index}]", when="call", passed=not skip, skipped=skip
                )
                plugins[0].pytest_runtest_logreport(report)
        return 4 if outcome == "error" else 0

    monkeypatch.setattr(pytest, "main", fake_pytest)
    assert checks.main([]) == expected
