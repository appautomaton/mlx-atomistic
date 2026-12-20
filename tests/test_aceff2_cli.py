"""Smoke-test the checkout scripts from their documented entry points."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(script, output, *args):
    subprocess.run(
        [sys.executable, f"scripts/{script}.py", "--synthetic", "--output", str(output), *args],
        cwd=ROOT,
        check=True,
        timeout=60,
        capture_output=True,
        text=True,
    )
    return json.loads(output.read_text(encoding="utf-8"))


def test_capped_conformers_do_not_receive_minimum_ranks(tmp_path):
    report = _run(
        "demo_aceff_conformers",
        tmp_path / "demo.json",
        "--max-steps",
        "0",
        "--force-tolerance",
        "1e-12",
    )
    assert report["converged_count"] == 0
    assert len(report["conformers"]) == 5
    for row in report["conformers"]:
        assert row["final_rank"] is None
        assert row["convergence_reason"] == "max_steps"
        assert row["max_force_component_ev_angstrom"] > report["force_tolerance_ev_angstrom"]
        assert len(row["final_positions_angstrom"]) == len(report["atomic_numbers"]) == 22


def test_aceff_cpu_benchmark_reports_charged_case(tmp_path):
    report = _run(
        "benchmark_aceff2",
        tmp_path / "bench.json",
        "--fixture",
        "acetate",
        "--devices",
        "cpu",
        "--batch-sizes",
        "1",
        "--warmup",
        "0",
        "--repeats",
        "2",
    )
    assert report["finite"] and report["synthetic_weights"]
    assert report["protocol"] == "serial"
    (row,) = report["cases"]
    assert row["atom_count"] == 7 and row["device"] == "cpu"
    assert row["graph_build_ms"] > 0
    assert row["forward_and_forces_stats"]["p95_ms"] >= row["forward_and_forces_ms"]


def test_fire_refinement_respects_force_target_and_remaining_steps():
    import mlx.core as mx
    import numpy as np

    from scripts.demo_aceff_conformers import _finish_with_fire

    class RoundedEnergy:
        def energy_forces(self, coords):
            # Near a minimum the energy may stop changing while the gradient remains resolved.
            return mx.array(1.0, dtype=mx.float32), -coords

    start = np.array([[0.02, -0.03, 0.01]], dtype=np.float64)
    term = RoundedEnergy()
    for budget in (1, 200):
        final, energy, max_force, steps = _finish_with_fire(term, start, budget, 1e-4)
        assert steps <= budget
        assert energy == 1.0
        assert max_force == np.max(np.abs(final))
        if budget == 1:
            assert steps == 1 and max_force > 1e-4
        else:
            assert steps > 1 and max_force <= 1e-4
