"""Unit tests for AceFF-2.0 benchmark governance, parity, memory caps, and zero-write CLI."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_benchmark_aceff2():
    name = "benchmark_aceff2_under_test"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "benchmark_aceff2.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_list_fixtures_covers_all_five_without_loading_weights(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bench = _load_benchmark_aceff2()

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("_build_bundle must not be called for --list-fixtures")

    monkeypatch.setattr(bench, "_build_bundle", _forbidden)
    assert bench.main(["--list-fixtures"]) == 0
    catalog = json.loads(capsys.readouterr().out)
    assert set(catalog) == {"toluene", "alanine", "ejm_31", "acetate", "methylammonium"}
    assert catalog["toluene"]["category"] == "neutral_aromatic"
    assert catalog["alanine"]["category"] == "neutral_peptide"
    assert catalog["ejm_31"]["category"] == "neutral_ligand"
    assert catalog["acetate"]["charge"] == -1.0
    assert catalog["acetate"]["category"] == "anionic"
    assert catalog["methylammonium"]["charge"] == 1.0
    assert catalog["methylammonium"]["category"] == "cationic"
    assert all(entry["atom_count"] > 0 for entry in catalog.values())


def test_dry_run_plans_without_loading_weights_or_writing_files(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    bench = _load_benchmark_aceff2()

    def _forbidden(name: str):
        def _boom(*_args, **_kwargs):
            raise AssertionError(f"{name} must not be called during --dry-run")

        return _boom

    monkeypatch.setattr(bench, "_build_bundle", _forbidden("_build_bundle"))
    monkeypatch.setattr(bench, "collect_host_provenance", _forbidden("collect_host_provenance"))
    output_file = tmp_path / "should_not_exist.json"

    for mode, expected_batches, expected_warmup, expected_repeats, expected_cap in (
        ("dev", [1], 1, 1, None),
        ("formal", [1, 32], 2, 5, 512 << 20),
    ):
        assert (
            bench.main(
                [
                    "--mode",
                    mode,
                    "--fixture",
                    "acetate",
                    "--dry-run",
                    "--synthetic",
                    "--output",
                    str(output_file),
                ]
            )
            == 0
        )
        plan = json.loads(capsys.readouterr().out)
        assert plan["dry_run"] is True
        assert plan["mode"] == mode
        assert plan["fixture"] == "acetate"
        assert plan["charge"] == -1.0
        assert plan["atom_count_per_molecule"] == 7
        assert plan["batch_sizes"] == expected_batches
        assert plan["abba_order"] == list(bench.ABBA_ORDER)
        assert plan["warmup"] == expected_warmup
        assert plan["repeats"] == expected_repeats
        assert plan["synthetic_weights"] is True
        assert plan["memory_cap_bytes"] == expected_cap
        assert plan["calibration_eligible"] is False
        assert plan["evidence_status"] == "unverified"
        assert not output_file.exists()


def test_dev_budget_rejects_oversized_requests_before_bundle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench = _load_benchmark_aceff2()

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("_build_bundle must not run when dev budget validation fails")

    monkeypatch.setattr(bench, "_build_bundle", _forbidden)
    for argv in (
        ["--mode", "dev", "--batch-sizes", "32"],
        ["--mode", "dev", "--batch-sizes", "1", "2", "3"],
        ["--mode", "dev", "--repeats", "5"],
        ["--mode", "dev", "--warmup", "3"],
        ["--mode", "dev", "--memory-cap-bytes", "0"],
    ):
        with pytest.raises(SystemExit) as exc:
            bench.main(argv)
        assert exc.value.code == 2

    monkeypatch.delenv("MLX_ATOMISTIC_DEVICE", raising=False)
    monkeypatch.setattr(bench.mx.metal, "is_available", lambda: False)
    with pytest.raises(SystemExit) as exc:
        bench.main(["--mode", "dev", "--devices", "abba", "--synthetic"])
    assert exc.value.code == 2


def test_dev_cpu_synthetic_zero_write_and_restores_state(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bench = _load_benchmark_aceff2()
    prev_device = mx.default_device()
    sentinel_cache = 64 << 20
    has_metal = mx.metal.is_available()
    prev_cache = mx.set_cache_limit(sentinel_cache) if has_metal else None
    try:
        assert (
            bench.main(
                [
                    "--mode",
                    "dev",
                    "--devices",
                    "cpu",
                    "--synthetic",
                    "--fixture",
                    "acetate",
                ]
            )
            == 0
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["raw_output_path"] is None
        assert payload["mode"] == "dev"
        assert payload["comparison_status"] == "not_compared"
        assert payload["parity_checked"] is False
        assert payload["parity_passed"] is None
        assert payload["calibration_eligible"] is False
        assert payload["evidence_status"] == "unverified"
        assert payload["batch_sizes"] == [1]
        assert payload["warmup"] == 1
        assert payload["repeats"] == 1
        assert payload["declared_memory_cap_bytes"] is None
        assert payload["memory_checked"] is False
        assert payload["memory_gate_passed"] is None
        (row,) = payload["cases"]
        assert "_e_cold_arr" not in row
        assert "_f_cold_arr" not in row
        assert row["device"] == "cpu"
        assert row["mlx_active_plus_cache_bytes"] is None
        assert row["mlx_peak_memory_bytes"] is None
        assert mx.default_device() == prev_device
        if has_metal:
            assert mx.set_cache_limit(sentinel_cache) == sentinel_cache

        def _boom(*_args, **_kwargs):
            raise RuntimeError("injected bundle failure")

        monkeypatch.setattr(bench, "_build_bundle", _boom)
        with pytest.raises(RuntimeError, match="injected bundle failure"):
            bench._run_slot(
                device_name="cpu",
                model_dir=None,
                synthetic=True,
                fixture="acetate",
                batch_size=1,
                warmup=0,
                repeats=1,
            )
        assert mx.default_device() == prev_device
        if has_metal:
            assert mx.set_cache_limit(sentinel_cache) == sentinel_cache
    finally:
        mx.set_default_device(prev_device)
        if prev_cache is not None:
            mx.set_cache_limit(prev_cache)


def test_parity_memory_cap_and_eligibility_gate() -> None:
    bench = _load_benchmark_aceff2()

    cpu_slot = {
        "device": "cpu",
        "_e_cold_arr": np.array([1.0], dtype=np.float64),
        "_f_cold_arr": np.array([[0.1, -0.2, 0.3]], dtype=np.float64),
    }
    gpu_ok = {
        "device": "gpu",
        "_e_cold_arr": np.array([1.0 + 1e-4], dtype=np.float64),
        "_f_cold_arr": np.array([[0.1 + 1e-3, -0.2, 0.3]], dtype=np.float64),
    }
    gpu_bad = {
        "device": "gpu",
        "_e_cold_arr": np.array([1.0 + 2e-3], dtype=np.float64),
        "_f_cold_arr": np.array([[0.1, -0.2, 0.3]], dtype=np.float64),
    }
    gpu_nan = {
        "device": "gpu",
        "_e_cold_arr": np.array([np.nan], dtype=np.float64),
        "_f_cold_arr": np.array([[0.1, -0.2, 0.3]], dtype=np.float64),
    }

    assert bench._compute_batch_parity([cpu_slot])["comparison_status"] == "not_compared"
    ok_parity = bench._compute_batch_parity([cpu_slot, gpu_ok])
    assert ok_parity["comparison_status"] == "compared"
    assert ok_parity["parity_checked"] is True
    assert ok_parity["parity_passed"] is True
    assert bench._compute_batch_parity([cpu_slot, gpu_bad])["parity_passed"] is False
    nan_parity = bench._compute_batch_parity([cpu_slot, gpu_nan])
    assert nan_parity["parity_passed"] is False
    assert nan_parity["max_abs_energy_diff"] is None

    cap = 1000
    gpu_mem_ok = [
        {"device": "gpu", "mlx_active_plus_cache_bytes": 900, "mlx_peak_memory_bytes": 1000}
    ]
    gpu_mem_over = [
        {"device": "gpu", "mlx_active_plus_cache_bytes": 1001, "mlx_peak_memory_bytes": 900}
    ]
    gpu_mem_missing = [
        {"device": "gpu", "mlx_active_plus_cache_bytes": None, "mlx_peak_memory_bytes": 500}
    ]
    assert bench._evaluate_memory_gate(gpu_mem_ok, cap) == (True, True)
    assert bench._evaluate_memory_gate(gpu_mem_ok, None) == (True, None)
    assert bench._evaluate_memory_gate(gpu_mem_over, cap) == (True, False)
    assert bench._evaluate_memory_gate(gpu_mem_missing, cap) == (False, None)

    base = {
        "mode": "formal",
        "synthetic": False,
        "order": bench.ABBA_ORDER,
        "repeats": 5,
        "all_finite": True,
        "parity_checked": True,
        "parity_passed": True,
        "memory_cap_bytes": cap,
        "memory_checked": True,
        "memory_gate_passed": True,
        "low_power_mode": 0,
        "ac_power_verified": True,
        "quiescent_host_verified": True,
        "calibration_window_approved": True,
    }
    assert bench._evaluate_aceff2_eligibility(**base) == (True, "current-verified", [])

    for override, expected_reason in (
        ({"memory_cap_bytes": None}, "memory_cap_undeclared"),
        ({"memory_gate_passed": False}, "memory_exceeded_declared_cap"),
        ({"synthetic": True}, "synthetic weights cannot calibrate formal metrics"),
        ({"parity_checked": False, "parity_passed": None}, "paired CPU/GPU parity check"),
        ({"order": ("cpu",)}, "device order is not ABBA"),
        ({"repeats": 4}, "repeats (4) is below required 5"),
        ({"low_power_mode": 1}, "low_power_mode 1 is not normal"),
        ({"ac_power_verified": False}, "AC power supply is unverified"),
        ({"quiescent_host_verified": False}, "quiescent host state is unverified"),
        ({"calibration_window_approved": False}, "approved calibration window is unverified"),
    ):
        eligible, status, reasons = bench._evaluate_aceff2_eligibility(**(base | override))
        assert eligible is False
        assert status == "unverified"
        assert any(expected_reason in reason for reason in reasons)
