"""Focused zero-GPU correctness tests for md_performance and md_suite harnesses."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import pytest

import mlx_atomistic.lj as lj_mod
from mlx_atomistic.benchmarks import md_performance
from mlx_atomistic.benchmarks.md_suite import SUITE_SCHEMA, run_suite


def test_md_performance_cli_forwards_fused_lj_through_constructor_and_route(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI --fused-lj forwards to constructor and fused route when Metal GPU is eligible."""

    constructed: list[dict[str, object]] = []
    fused_calls: list[int] = []
    orig_lj = md_performance.LennardJonesPotential

    def spy_lj(*args, **kwargs):
        constructed.append(dict(kwargs))
        return orig_lj(*args, **kwargs)

    def cpu_stub_fused_lj(
        positions: mx.array,
        pairs: mx.array,
        box_lengths: mx.array,
        *,
        epsilon: float,
        sigma: float,
        cutoff: float,
        shift: bool,
    ):
        del box_lengths
        fused_calls.append(int(pairs.shape[0]))
        ref = orig_lj(
            epsilon=epsilon,
            sigma=sigma,
            cutoff=cutoff,
            shift=shift,
            backend="mlx_pairs",
            use_fused_kernel=False,
        )
        return ref._pair_energy_forces(positions, pairs, None)

    monkeypatch.setattr(md_performance, "_can_run_fused_metal_lj", lambda: (True, None))
    monkeypatch.setattr(md_performance, "LennardJonesPotential", spy_lj)
    monkeypatch.setattr(lj_mod, "fused_lj_forces", cpu_stub_fused_lj)

    md_performance.main(
        [
            "--sizes",
            "32",
            "--steps",
            "1",
            "--mode",
            "dynamic-neighbor",
            "--sample-interval",
            "1",
            "--diagnostic-interval",
            "1",
            "--evaluation-interval",
            "1",
            "--fused-lj",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"]["use_fused_kernel"] is True
    assert len(constructed) == 1
    assert constructed[0]["use_fused_kernel"] is True
    assert len(fused_calls) >= 1

    row = payload["cases"][0]
    assert row["use_fused_kernel_requested"] is True
    assert row["use_fused_kernel_active"] is True
    assert row["requested_lj_route"] == "fused_metal_lj"
    assert row["actual_lj_route"] == "fused_metal_lj"
    assert row["backend"] == "dynamic-neighbor+mlx_cell_pairs+fused_lj"
    assert row["selected_backend"] == "dynamic-neighbor+mlx_cell_pairs+fused_lj"
    assert row["fallback_reason"] is None
    assert row["finite"] is True


def test_md_performance_fused_lj_prevents_masquerading_and_reports_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported --fused-lj modes reject or report explicit non-fused fallback routes."""

    # 1. Explicit contradictory CLI/API combinations fail closed before execution.
    with pytest.raises(ValueError, match="neighbor-list"):
        md_performance.build_payload(
            sizes=(32,),
            steps=1,
            dt=0.002,
            mode="dense",
            dense_threshold=1536,
            sample_interval=1,
            diagnostic_interval=1,
            use_fused_kernel=True,
        )
    with pytest.raises(ValueError, match="--replicas 1"):
        md_performance.build_payload(
            sizes=(16,),
            steps=1,
            dt=0.002,
            mode="auto",
            dense_threshold=1536,
            sample_interval=1,
            diagnostic_interval=1,
            replicas=2,
            use_fused_kernel=True,
        )
    with pytest.raises(ValueError, match="--include-atp"):
        md_performance.build_payload(
            sizes=(16,),
            steps=1,
            dt=0.002,
            mode="auto",
            dense_threshold=1536,
            sample_interval=1,
            diagnostic_interval=1,
            include_atp=True,
            use_fused_kernel=True,
        )

    # 2. Sub-threshold auto size (32 <= 1536) reports dense fallback, never fused.
    constructed: list[bool] = []
    orig_lj = md_performance.LennardJonesPotential

    def spy_lj(*args, **kwargs):
        constructed.append(bool(kwargs.get("use_fused_kernel", False)))
        return orig_lj(*args, **kwargs)

    def forbidden_fused(*args, **kwargs):
        raise AssertionError("fused_lj_forces must not execute on fallback routes")

    monkeypatch.setattr(md_performance, "LennardJonesPotential", spy_lj)
    monkeypatch.setattr(lj_mod, "fused_lj_forces", forbidden_fused)

    monkeypatch.setattr(md_performance, "_can_run_fused_metal_lj", lambda: (True, None))
    sub_thresh = md_performance.run_synthetic_case(
        particles=32,
        steps=1,
        dt=0.002,
        mode="auto",
        dense_threshold=1536,
        sample_interval=1,
        diagnostic_interval=1,
        use_fused_kernel=True,
    )
    assert constructed[-1] is False
    assert sub_thresh.use_fused_kernel_requested is True
    assert sub_thresh.use_fused_kernel_active is False
    assert sub_thresh.requested_lj_route == "fused_metal_lj"
    assert sub_thresh.actual_lj_route == "dense_lj"
    assert sub_thresh.backend == "mlx_dense"
    assert sub_thresh.selected_backend == "mlx_dense"
    assert sub_thresh.fallback_reason == "dense_policy_below_threshold"

    # 3. CPU default device / unavailable Metal falls back explicitly to pair op-chain.
    monkeypatch.setattr(
        md_performance,
        "_can_run_fused_metal_lj",
        lambda: (False, "cpu_default_device"),
    )
    cpu_fb = md_performance.run_synthetic_case(
        particles=32,
        steps=1,
        dt=0.002,
        mode="dynamic-neighbor",
        sample_interval=1,
        diagnostic_interval=1,
        use_fused_kernel=True,
    )
    assert constructed[-1] is False
    assert cpu_fb.use_fused_kernel_requested is True
    assert cpu_fb.use_fused_kernel_active is False
    assert cpu_fb.requested_lj_route == "fused_metal_lj"
    assert cpu_fb.actual_lj_route == "neighbor_pair_op_chain"
    assert cpu_fb.backend == "dynamic-neighbor+mlx_cell_pairs"
    assert cpu_fb.selected_backend == "dynamic-neighbor+mlx_cell_pairs"
    assert cpu_fb.fallback_reason == "cpu_default_device"


def _write_stub_registry(tmp_path: Path, case_ids: tuple[str, ...]) -> Path:
    cases = []
    for idx, cid in enumerate(case_ids, start=1):
        prep = tmp_path / "results" / cid / "prepared"
        prep.mkdir(parents=True, exist_ok=True)
        cases.append(
            {
                "id": cid,
                "description": f"stub {cid}",
                "prepared_path": f"results/{cid}/prepared",
                "expected_atom_count": 100 * idx,
                "tier": "local",
                "role": "improvement",
                "neighbor_backend": "mlx_interaction32",
                "features": ["pme"],
                "preparation_command": "python3 scripts/run_ref.py --help",
            }
        )
    reg_path = tmp_path / "registry.json"
    reg_path.write_text(
        json.dumps(
            {
                "schema": "mlx_atomistic.md_suite_cases.v1",
                "suites": {"local": list(case_ids)},
                "cases": cases,
            }
        )
    )
    return reg_path


def test_md_suite_stops_on_failed_rehearsal_or_repeat_and_continues_other_cases(
    tmp_path: Path,
) -> None:
    """Suite stops failed rehearsal/repeats early, lists attempted outputs, and continues."""

    reg_path = _write_stub_registry(
        tmp_path,
        ("case-rehearsal-fail", "case-repeat1-fail", "case-healthy-3rep"),
    )
    calls_by_case: dict[str, list[str]] = {
        "case-rehearsal-fail": [],
        "case-repeat1-fail": [],
        "case-healthy-3rep": [],
    }

    def stub_runner(**kwargs):
        out_path: Path = kwargs["out"]
        case_id = out_path.parent.name
        calls_by_case[case_id].append(out_path.name)
        if case_id == "case-rehearsal-fail":
            return {
                "passed": False,
                "blockers": ["synthetic_rehearsal_error"],
                "atom_count": 100,
                "hardware": {"machine": "arm64"},
                "runtime": {"mlx_version": "stub", "default_device": "gpu"},
            }
        if case_id == "case-repeat1-fail":
            if out_path.name == "rehearsal.json":
                return {
                    "passed": True,
                    "blockers": [],
                    "atom_count": 200,
                    "hardware": {"machine": "arm64"},
                    "runtime": {"mlx_version": "stub", "default_device": "gpu"},
                }
            return {
                "passed": False,
                "blockers": ["nan_detected_in_repeat1"],
                "atom_count": 200,
                "hardware": {"machine": "arm64"},
                "runtime": {"mlx_version": "stub", "default_device": "gpu"},
            }
        step_s = 0.05 + 0.0005 * len(calls_by_case[case_id])
        return {
            "passed": True,
            "blockers": [],
            "atom_count": 300,
            "hardware": {"machine": "arm64"},
            "runtime": {"mlx_version": "stub", "default_device": "gpu"},
            "timings": {"seconds_per_measured_step": step_s},
            "throughput": {"ns_per_day": 100.0 / step_s},
        }

    payload = run_suite(
        repo_root=tmp_path,
        out=tmp_path / "suite_out.json",
        registry_path=reg_path,
        repeats=3,
        warmup_steps=2,
        measured_steps=4,
        rehearsal_steps=2,
        runner=stub_runner,
        host_reader=dict,
    )

    assert payload["schema"] == SUITE_SCHEMA
    assert payload["passed"] is False

    # Case 1: stops immediately after failed rehearsal (1 call total, 0 raw_outputs).
    assert calls_by_case["case-rehearsal-fail"] == ["rehearsal.json"]
    r0 = payload["cases"][0]
    assert r0["case_id"] == "case-rehearsal-fail"
    assert r0["passed"] is False
    assert r0["rehearsal_passed"] is False
    assert r0["sample_count"] == 0
    assert r0["raw_outputs"] == []
    assert "rehearsal_failed" in r0["blockers"]
    assert "synthetic_rehearsal_error" in r0["blockers"]
    assert r0["hardware"] == {"machine": "arm64"}

    # Case 2: stops immediately after unrecoverable repeat-01 (2 calls total, 1 raw_output).
    assert calls_by_case["case-repeat1-fail"] == ["rehearsal.json", "repeat-01.json"]
    r1 = payload["cases"][1]
    assert r1["case_id"] == "case-repeat1-fail"
    assert r1["passed"] is False
    assert r1["rehearsal_passed"] is True
    assert r1["sample_count"] == 1
    assert [Path(p).name for p in r1["raw_outputs"]] == ["repeat-01.json"]
    assert "nan_detected_in_repeat1" in r1["blockers"]

    # Case 3: independent healthy case still executes rehearsal + all 3 repeats (4 calls).
    assert calls_by_case["case-healthy-3rep"] == [
        "rehearsal.json",
        "repeat-01.json",
        "repeat-02.json",
        "repeat-03.json",
    ]
    r2 = payload["cases"][2]
    assert r2["case_id"] == "case-healthy-3rep"
    assert r2["passed"] is True
    assert r2["sample_count"] == 3
    assert [Path(p).name for p in r2["raw_outputs"]] == [
        "repeat-01.json",
        "repeat-02.json",
        "repeat-03.json",
    ]


def test_md_performance_excludes_dense_report_and_empty_pairs_from_fused_claims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dense report backends and zero-pair runs cannot claim fused LJ execution."""

    monkeypatch.setattr(md_performance, "_can_run_fused_metal_lj", lambda: (True, None))

    # 1. Ultra-dilute 4-particle box (density=1e-4 -> spacing ~21.5 >> cutoff 2.5 + skin 1.2)
    # has 0 neighbor pairs, so fused_lj_forces short-circuits before launching the Metal kernel.
    dilute = md_performance.run_synthetic_case(
        particles=4,
        steps=1,
        dt=0.002,
        mode="dynamic-neighbor",
        sample_interval=1,
        diagnostic_interval=1,
        density=1e-4,
        use_fused_kernel=True,
    )
    assert dilute.final_pair_count == 0
    assert dilute.use_fused_kernel_requested is True
    assert dilute.use_fused_kernel_active is False
    assert dilute.requested_lj_route == "fused_metal_lj"
    assert dilute.actual_lj_route == "empty_pairs_short_circuit"
    assert dilute.backend == "dynamic-neighbor+mlx_cell_pairs"
    assert dilute.selected_backend == "dynamic-neighbor+mlx_cell_pairs"
    assert dilute.fallback_reason == "empty_pair_list_no_kernel_launch"

    # 2. Synthetic simulate_nvt report with backend='dense_all_pairs' and
    # representation_kind='pairs' (as emitted by md.py:1828) must also be excluded.
    orig_sim = md_performance.simulate_nvt
    orig_lj = md_performance.LennardJonesPotential
    monkeypatch.setattr(
        lj_mod,
        "fused_lj_forces",
        lambda pos, pairs, box, **kw: orig_lj(
            cutoff=kw["cutoff"],
            shift=kw["shift"],
            backend="mlx_pairs",
            use_fused_kernel=False,
        )._pair_energy_forces(pos, pairs, None),
    )

    def sim_with_dense_report(*args, **kwargs):
        res = orig_sim(*args, **kwargs)
        res.nonbonded_report["backend"] = "dense_all_pairs"
        res.nonbonded_report["representation_kind"] = "pairs"
        return res

    monkeypatch.setattr(md_performance, "simulate_nvt", sim_with_dense_report)
    dense_rep = md_performance.run_synthetic_case(
        particles=32,
        steps=1,
        dt=0.002,
        mode="dynamic-neighbor",
        sample_interval=1,
        diagnostic_interval=1,
        use_fused_kernel=True,
    )
    assert dense_rep.use_fused_kernel_requested is True
    assert dense_rep.use_fused_kernel_active is False
    assert dense_rep.actual_lj_route == "dense_lj"
    assert dense_rep.backend == "dynamic-neighbor+mlx_cell_pairs"
    assert dense_rep.selected_backend == "dynamic-neighbor+mlx_cell_pairs"
    assert dense_rep.fallback_reason == "dense_report_backend"
