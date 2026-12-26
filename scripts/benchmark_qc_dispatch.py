"""Time QC backends or run targeted Step 3a structural dispatch checks."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
from dataclasses import dataclass
from importlib.metadata import version
from itertools import permutations
from math import isqrt
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._ozaki.policy import MAX_WORKSPACE, SLAB_K, blas_provider
from mlx_atomistic._ozaki.workspace import input_usage, tile_usage
from mlx_atomistic.qc import (
    RHFConfig,
    RIIntegrals,
    RIMP2Config,
    RIUMP2Config,
    UHFConfig,
    run_rhf,
    run_uhf,
)
from mlx_atomistic.qc._backend import ensure_ozaki_available, ozaki_gemm_fits, qc_gemm
from mlx_atomistic.qc._dispatch import (
    _CORRELATION_TILE_BYTES,
    _MIN_CORRELATION_ROWS,
    _MIN_EXCHANGE_ROWS,
    _density_exchange_block,
    _exchange_block,
    _half_transform_block,
)
from mlx_atomistic.qc._mp2_metal import _ozaki_single_tile_fits
from mlx_atomistic.qc.mp2 import _run_rimp2_impl
from mlx_atomistic.qc.ump2 import _run_riump2_impl

_DEV_MAX_REPEATS = 2
_DEV_MAX_EXCHANGE_M = 256
_DEV_MAX_EXCHANGE_K = 1024
_DEV_MAX_AO = 128
_DEV_MAX_AUX = 256
_DEV_MAX_OPERAND_BYTES = 4 << 20
_DEV_MAX_ESTIMATED_OPS = 50_000_000
_FORMAL_MIN_REPEATS = 6
_NORMAL_POWER_MODES = frozenset({"normal", "0", "powermode 0", "lowpowermode 0"})


def _load_power_mode():
    if __package__:
        from .benchmark_ozaki import _power_mode

        return _power_mode
    sibling = Path(__file__).resolve().with_name("benchmark_ozaki.py")
    if sibling.is_file():
        try:
            spec = importlib.util.spec_from_file_location("_benchmark_ozaki_helper", sibling)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                fn = getattr(mod, "_power_mode", None)
                if callable(fn):
                    return fn
        except Exception:
            pass
    return lambda: "unknown"


_power_mode = _load_power_mode()


@dataclass(frozen=True)
class _BenchCase:
    name: str
    shape: tuple[int, ...]
    initial_density: bool = False
    dev_only: bool = False


def _exchange_cases() -> tuple[_BenchCase, ...]:
    formal_shapes = (
        (326, 33_592),
        (512, 2048),
        (768, 3072),
        (768, 15_360),
        (1024, 1024),
        (1024, 4096),
        (1536, 3072),
        (2048, 2048),
        (2048, 4096),
        (2560, 2048),
        (3072, 1024),
        (3072, 2048),
        (3584, 1216),
        (4096, 512),
    )
    return (
        _BenchCase("dev_small", (128, 256), dev_only=True),
        *tuple(_BenchCase(f"{m}x{k}", (m, k)) for m, k in formal_shapes),
    )


def _scf_cases() -> tuple[_BenchCase, ...]:
    return (
        _BenchCase("dev_small", (32, 8, 16), dev_only=True),
        _BenchCase("dev_init_density", (32, 8, 16), initial_density=True, dev_only=True),
        _BenchCase("1024_128_32", (1024, 128, 32)),
        _BenchCase("1536_192_16", (1536, 192, 16)),
        _BenchCase("occ256", (1024, 256, 16)),
        _BenchCase("occ256_init_density", (1024, 256, 16), initial_density=True),
    )


def _correlation_cases() -> tuple[_BenchCase, ...]:
    formal_shapes = (
        (8, 64, 256, 0),
        (16, 64, 512, 0),
        (13, 128, 512, 0),
        (16, 128, 512, 0),
        (32, 128, 512, 0),
        (32, 128, 1024, 0),
        (48, 128, 1024, 0),
        (64, 128, 1024, 0),
        (32, 256, 1024, 0),
        (80, 128, 1536, 0),
        (68, 258, 1080, 19),
    )
    return (
        _BenchCase("dev_small", (8, 12, 32, 2), dev_only=True),
        _BenchCase("dev_tail_frozen", (11, 16, 32, 3), dev_only=True),
        *tuple(
            _BenchCase(f"{o}_{v}_{p}_f{f}", (o, v, p, f))
            for o, v, p, f in formal_shapes
        ),
        _BenchCase("tail_frozen", (39, 128, 512, 5)),
    )


_CASES: dict[str, tuple[_BenchCase, ...]] = {
    "exchange": _exchange_cases(),
    "rhf": _scf_cases(),
    "uhf": _scf_cases(),
    "mp2": _correlation_cases(),
    "ump2": _correlation_cases(),
}


def _fixture_digest(method: str, case: _BenchCase, seed: int = 771) -> str:
    payload = {
        "method": method,
        "name": case.name,
        "shape": list(case.shape),
        "initial_density": case.initial_density,
        "seed": seed,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_case_shape(method: str, case: _BenchCase) -> None:
    shape = case.shape
    if method == "exchange":
        if len(shape) != 2 or shape[0] < 1 or shape[1] < 1:
            raise ValueError(f"Invalid exchange shape {shape}, expected (m, k) >= 1")
        return
    if method in ("rhf", "uhf"):
        if len(shape) != 3:
            raise ValueError(f"Invalid {method} shape {shape}, expected (n_ao, occ, n_aux)")
        n_ao, occ, aux = shape
        if n_ao < 1 or aux < 1 or occ < 1:
            raise ValueError(f"Invalid {method} shape {shape}, dimensions must be positive")
        if method == "rhf" and occ > n_ao:
            raise ValueError(f"Invalid rhf shape {shape}, occ exceeds n_ao")
        if method == "uhf" and occ + 1 > n_ao:
            raise ValueError(f"Invalid uhf shape {shape}, n_alpha exceeds n_ao")
        return
    if len(shape) != 4:
        raise ValueError(f"Invalid {method} shape {shape}, expected (occ, virt, n_aux, frozen)")
    occ, virt, aux, frozen = shape
    if occ < 1 or virt < 1 or aux < 1 or frozen < 0:
        raise ValueError(f"Invalid {method} shape {shape}, dimensions out of range")
    if method == "mp2" and frozen >= occ:
        raise ValueError(f"Invalid mp2 shape {shape}, frozen must be less than occ")
    if method == "ump2" and (frozen >= occ - 1 or virt < 2):
        raise ValueError(f"Invalid ump2 shape {shape}, active spin channels are empty")


def _estimated_case_bytes_and_ops(method: str, case: _BenchCase) -> tuple[int, int]:
    shape = case.shape
    if method == "exchange":
        m, k = shape
        # Include input, Gram output, and comparison scratch arrays.
        return 8 * m * k + 24 * m * m, 2 * m * m * k
    if method in ("rhf", "uhf"):
        n_ao, occ, aux = shape
        # Include multi-matrix n_ao^2 SCF scratch and cubic diagonalization ops.
        return 8 * (aux + 12) * n_ao * n_ao, 2 * aux * n_ao * n_ao * occ + 20 * n_ao**3
    occ, virt, aux, frozen = shape
    n_ao = occ + virt
    o_act = max(1, occ - frozen)
    # Include full reference SCF scratch, transformed B_iap, and cubic SCF ops.
    est_bytes = 8 * (aux + 12) * n_ao * n_ao + 8 * occ * virt * aux
    est_ops = 2 * (o_act * virt) ** 2 * aux + 40 * n_ao**3
    return est_bytes, est_ops


def _validate_dev_numerical_budget(method: str, case: _BenchCase, repeats: int) -> None:
    _validate_case_shape(method, case)
    if repeats > _DEV_MAX_REPEATS:
        raise ValueError(
            f"--mode dev numerical smoke limits --repeats to {_DEV_MAX_REPEATS}, got {repeats}"
        )
    if method == "exchange":
        m, k = case.shape
        if m > _DEV_MAX_EXCHANGE_M or k > _DEV_MAX_EXCHANGE_K:
            raise ValueError(
                f"Case {case.name!r} shape {(m, k)} exceeds --mode dev dimension caps "
                f"({_DEV_MAX_EXCHANGE_M}, {_DEV_MAX_EXCHANGE_K}). "
                "Pass --structural-only for metadata planning."
            )
    elif method in ("rhf", "uhf"):
        n_ao, _occ, aux = case.shape
        if n_ao > _DEV_MAX_AO or aux > _DEV_MAX_AUX:
            raise ValueError(
                f"Case {case.name!r} (n_ao={n_ao}, n_aux={aux}) exceeds --mode dev caps "
                f"(n_ao<={_DEV_MAX_AO}, n_aux<={_DEV_MAX_AUX}). "
                "Pass --structural-only for metadata planning."
            )
    else:
        occ, virt, aux, _frozen = case.shape
        n_ao = occ + virt
        if n_ao > _DEV_MAX_AO or aux > _DEV_MAX_AUX:
            raise ValueError(
                f"Case {case.name!r} (n_ao={n_ao}, n_aux={aux}) exceeds --mode dev caps "
                f"(n_ao<={_DEV_MAX_AO}, n_aux<={_DEV_MAX_AUX}). "
                "Pass --structural-only for metadata planning."
            )
    est_bytes, est_ops = _estimated_case_bytes_and_ops(method, case)
    if est_bytes > _DEV_MAX_OPERAND_BYTES:
        raise ValueError(
            f"Case {case.name!r} estimates {est_bytes} bytes, exceeding --mode dev limit "
            f"{_DEV_MAX_OPERAND_BYTES} bytes. Pass --structural-only for metadata planning."
        )
    if est_ops > _DEV_MAX_ESTIMATED_OPS:
        raise ValueError(
            f"Case {case.name!r} estimates {est_ops} ops, exceeding --mode dev limit "
            f"{_DEV_MAX_ESTIMATED_OPS} ops. Pass --structural-only for metadata planning."
        )


def _parse_case_arg(method: str, case_arg: str) -> _BenchCase:
    cases = _CASES[method]
    for item in cases:
        if item.name == case_arg:
            return item
    if case_arg.isdigit():
        idx = int(case_arg)
        if 0 <= idx < len(cases):
            return cases[idx]
    cleaned = case_arg.replace("x", ",").replace("X", ",")
    if "," in cleaned:
        parts = [p.strip() for p in cleaned.split(",") if p.strip()]
        if all(p.isdigit() for p in parts):
            shape = tuple(int(p) for p in parts)
            expected_ndim = 2 if method == "exchange" else (3 if method in ("rhf", "uhf") else 4)
            if len(shape) == expected_ndim:
                return _BenchCase(name=f"custom_{'x'.join(parts)}", shape=shape)
    available = ", ".join(item.name for item in cases)
    raise ValueError(f"Unknown case {case_arg!r} for {method}. Available: {available}")


def _resolve_cases(method: str, *, mode: str, case_arg: str | None, crossover: bool):
    if case_arg is not None:
        selected_case = _parse_case_arg(method, case_arg)
        if mode == "formal" and selected_case.dev_only:
            raise ValueError(
                f"Case {selected_case.name!r} is dev-only and cannot be used with --mode formal"
            )
        return (selected_case,)
    cases = _CASES[method]
    if mode == "dev":
        # Never run an implicit sweep in dev mode.
        return (next(item for item in cases if item.name == "dev_small"),)
    selected = tuple(item for item in cases if not item.dev_only)
    if crossover:
        selected = tuple(
            item
            for item in selected
            if not (
                (method == "exchange" and item.shape[0] > 1536)
                or (method in ("mp2", "ump2") and (item.shape[0] > 32 or item.shape[1] > 128))
            )
        )
    return selected


def _structural_assumptions(*, workspace_bytes: int, value_bounds: str) -> dict[str, Any]:
    return {
        "hardware_probed": False,
        "assumed_hardware": "unprobed-ozaki-capable-workspace-budget-only",
        "assumed_workspace_bytes": workspace_bytes,
        "operands_materialized": False,
        "assumed_operand_value_bounds": value_bounds,
        "actual_route_observed": False,
        "actual_parity_observed": False,
    }


def _plan_case_structural(method: str, case: _BenchCase) -> dict[str, Any]:
    """Plan backend route and tile geometry from shape metadata alone."""
    _validate_case_shape(method, case)
    if method == "exchange":
        m, k = case.shape
        prefix = 18
        workspace = MAX_WORKSPACE
        inp = input_usage(m, m, k, False, shared=True).peak_bytes
        tile = tile_usage(m, m, k, (prefix,)).peak_bytes
        fits_workspace = bool(
            inp + tile <= workspace
            and ozaki_gemm_fits(m, m, k, budget=workspace, prefix=prefix, shared=True)
        )
        row_gate = m >= _MIN_EXCHANGE_ROWS
        min_dim_met = min(m, k) >= 256
        min_ops_met = 2 * m * m * k >= 2**31
        would_auto = (
            "ozaki"
            if (row_gate and min_dim_met and min_ops_met and fits_workspace)
            else "cpu"
        )
        return {
            "method": method,
            "shape": [m, k],
            "plan_basis": "metadata-shape-only",
            "route_policy": "forced-explicit-backends",
            "forced_routes": ["cpu", "ozaki"],
            "allow_cpu_fallback_for_small": False,
            "estimated_input_bytes": 8 * m * k,
            "estimated_output_bytes": 8 * m * m,
            "input_peak_bytes": inp,
            "tile_peak_bytes": tile,
            "workspace_fit": {
                "workspace_bytes": workspace,
                "fits_workspace": fits_workspace,
            },
            "hypothetical_auto_gates": {
                "row_gate_met": row_gate,
                "min_dim_met": min_dim_met,
                "min_ops_met": min_ops_met,
                "would_select_if_auto": would_auto,
            },
            "assumptions": _structural_assumptions(
                workspace_bytes=workspace,
                value_bounds="shape-and-byte-bounds-only",
            ),
        }

    if method in ("rhf", "uhf"):
        n_ao, occ, aux = case.shape
        cfg = (
            RHFConfig(backend="auto", max_iterations=1)
            if method == "rhf"
            else UHFConfig(backend="auto", max_iterations=1)
        )
        occ_counts = (occ,) if method == "rhf" else (occ + 1, occ - 1)
        workspace = cfg.ozaki_workspace_bytes
        prefix = cfg.ozaki_target_prefix
        resident_bytes = 8 * aux * n_ao * n_ao
        exchange_blocks = [
            _exchange_block(n_ao, o_cnt, aux, budget=workspace, prefix=prefix)
            for o_cnt in occ_counts
        ]
        half_transform_blocks = [
            _half_transform_block(n_ao, o_cnt, max(1, blk), budget=workspace, prefix=prefix)
            for o_cnt, blk in zip(occ_counts, exchange_blocks, strict=True)
        ]
        density_block = (
            _density_exchange_block(n_ao, aux, budget=workspace, prefix=prefix)
            if case.initial_density
            else None
        )
        planned = "ozaki"
        if (
            not any(occ_counts)
            or n_ao < max(_MIN_EXCHANGE_ROWS, cfg.ozaki_min_dim)
            or cfg.energy_tol < 1e-10
            or min(cfg.density_tol, cfg.grad_tol) < 1e-8
        ):
            planned = "cpu"
        else:
            for o_cnt, blk, ht_blk in zip(
                occ_counts, exchange_blocks, half_transform_blocks, strict=True
            ):
                if not o_cnt:
                    continue
                k_ex = o_cnt * blk
                if (
                    not blk
                    or k_ex > SLAB_K
                    or k_ex < cfg.ozaki_min_dim
                    or 2 * n_ao * n_ao * k_ex < cfg.ozaki_min_ops
                ):
                    planned = "cpu"
                    break
                if (
                    ht_blk < 1
                    and min(n_ao, o_cnt) >= cfg.ozaki_min_dim
                    and 2 * n_ao * n_ao * o_cnt >= cfg.ozaki_min_ops
                ):
                    planned = "cpu"
                    break
            if planned == "ozaki" and density_block is not None and density_block < 1:
                planned = "cpu"
        return {
            "method": method,
            "shape": [n_ao, occ, aux],
            "plan_basis": "metadata-shape-only",
            "planned_backend": planned,
            "exchange_blocks": exchange_blocks,
            "half_transform_blocks": half_transform_blocks,
            "density_exchange_block": density_block,
            "has_initial_density": case.initial_density,
            "occ_counts": list(occ_counts),
            "resident_factor_bytes": resident_bytes,
            "assumptions": _structural_assumptions(
                workspace_bytes=workspace,
                value_bounds="shape-and-byte-bounds-only",
            ),
        }

    occ, virt, aux, frozen = case.shape
    n_ao = occ + virt
    cfg_corr = RIMP2Config(n_frozen=frozen) if method == "mp2" else RIUMP2Config(n_frozen=frozen)
    if method == "mp2":
        active = [(occ - frozen, virt)]
    else:
        n_alpha = occ + 1
        n_beta = occ - 1
        active = [(n_alpha - frozen, n_ao - n_alpha), (n_beta - frozen, n_ao - n_beta)]
    workspace = cfg_corr.ozaki_workspace_bytes
    prefix = cfg_corr.ozaki_target_prefix
    resident_bytes = 8 * (aux + 1) * n_ao * n_ao
    b_iap_bytes = sum(8 * o_act * v_act * aux for o_act, v_act in active)

    planned = "cpu"
    chosen_block: int | None = None
    if (
        cfg_corr.ozaki_min_dim <= aux <= SLAB_K
        and min(o_act * v_act for o_act, v_act in active) >= _MIN_CORRELATION_ROWS
    ):
        max_occ = max(o_act for o_act, _ in active)
        max_virt = max(v_act for _, v_act in active)
        upper = min(max_occ, isqrt(_CORRELATION_TILE_BYTES // 8) // max_virt)
        for block in range(upper, 0, -1):
            smallest = min((o_act % block or block) * v_act for o_act, v_act in active)
            if (
                smallest < cfg_corr.ozaki_min_dim
                or 2 * smallest * smallest * aux < cfg_corr.ozaki_min_ops
            ):
                continue
            side = block * max_virt
            if _ozaki_single_tile_fits(side, side, aux, prefix, workspace):
                planned = "ozaki"
                chosen_block = block
                break

    return {
        "method": method,
        "shape": [occ, virt, aux, frozen],
        "plan_basis": "metadata-shape-only",
        "planned_backend": planned,
        "block_size": chosen_block,
        "active_occ": [o_act for o_act, _ in active],
        "active_virt": [v_act for _, v_act in active],
        "n_frozen": frozen,
        "n_aux": aux,
        "resident_factor_bytes": resident_bytes,
        "estimated_b_iap_bytes": b_iap_bytes,
        "assumptions": _structural_assumptions(
            workspace_bytes=workspace,
            value_bounds="assumed-safe-dynamic-range-and-finite-normal-scale",
        ),
    }


def _is_normal_power_mode(power_mode: str | None) -> bool:
    if power_mode is None:
        return False
    return power_mode.strip().lower() in _NORMAL_POWER_MODES


def _evaluate_formal_row_eligibility(
    *,
    mode: str,
    structural_only: bool,
    dev_only_case: bool,
    repeats: int,
    counterbalanced: bool,
    parity_checked: bool,
    parity_passed: bool | None,
    compared_backends: list[str],
    route_checks_passed: bool,
    memory_checks_passed: bool | None,
    power_mode: str | None,
    memory_checked: bool = True,
    memory_cap_bytes: int | None = None,
    ac_power_verified: bool = False,
    quiescent_host_verified: bool = False,
    calibration_window_approved: bool = False,
    route_failure_reasons: tuple[str, ...] | list[str] = (),
) -> tuple[bool, str, list[str]]:
    reasons: list[str] = []
    if mode != "formal":
        reasons.append("mode is not formal")
    if structural_only:
        reasons.append("structural-only run has no numerical timings")
    if dev_only_case:
        reasons.append("dev-only fixture cannot calibrate formal thresholds")
    if repeats < _FORMAL_MIN_REPEATS:
        reasons.append(f"repeats ({repeats}) is below required {_FORMAL_MIN_REPEATS}")
    if not counterbalanced:
        reasons.append("backend permutation order is not counterbalanced")
    if not (parity_checked and parity_passed is True):
        reasons.append("paired numerical parity check did not run and pass")
    if "ozaki" not in compared_backends:
        reasons.append("ozaki backend was not compared against CPU baseline")
    if not route_checks_passed:
        reasons.append("route verification did not pass")
        for reason in route_failure_reasons:
            if reason and reason not in reasons:
                reasons.append(reason)
    if memory_cap_bytes is None or memory_cap_bytes <= 0:
        reasons.append("memory_cap_undeclared")
    if not memory_checked:
        reasons.append("memory counters are unavailable")
    elif memory_checks_passed is False:
        reasons.append("memory_exceeded_declared_cap")
    elif memory_checks_passed is not True:
        reasons.append("memory check did not pass")
    if not _is_normal_power_mode(power_mode):
        reasons.append(f"power mode {power_mode!r} is not normal")
    if not ac_power_verified:
        reasons.append("AC power supply is unverified")
    if not quiescent_host_verified:
        reasons.append("quiescent host state is unverified")
    if not calibration_window_approved:
        reasons.append("approved calibration window is unverified")
    if reasons:
        return False, "unverified", reasons
    return True, "current-verified", []


def _build_structural_only_row(
    method: str,
    case: _BenchCase,
    *,
    mode: str,
    source_sha: str,
    source_sha256: str,
    memory_cap_bytes: int | None = None,
) -> dict[str, Any]:
    planner = _plan_case_structural(method, case)
    eligible, evidence_status, disqualifications = _evaluate_formal_row_eligibility(
        mode=mode,
        structural_only=True,
        dev_only_case=case.dev_only,
        repeats=0,
        counterbalanced=False,
        parity_checked=False,
        parity_passed=None,
        compared_backends=[],
        route_checks_passed=False,
        memory_checks_passed=None,
        power_mode=None,
        memory_checked=False,
        memory_cap_bytes=memory_cap_bytes,
        ac_power_verified=False,
        quiescent_host_verified=False,
        calibration_window_approved=False,
    )
    return {
        "method": method,
        "case": case.name,
        "shape": list(case.shape),
        "initial_density": case.initial_density,
        "execution_kind": "structural-only",
        "mode": mode,
        "workload": "non-quiescent/dev-qualitative",
        "calibration_eligible": eligible,
        "evidence_status": evidence_status,
        "calibration_disqualifications": disqualifications,
        "formal_prerequisites": {
            "normal_power_mode": False,
            "ac_power_verified": False,
            "quiescent_host_verified": False,
            "calibration_window_approved": False,
        },
        "ozaki_available": None,
        "ozaki_gpu_executed": False,
        "route_checks_passed": False,
        "route_failure_reasons": [],
        "executed_route": None,
        "auto_backend": None,
        "comparison_status": "not_compared",
        "compared_backends": [],
        "parity_checked": False,
        "parity_passed": None,
        "max_abs_error": None,
        "max_abs_difference": None,
        "check_passed": None,
        "assumptions": planner["assumptions"],
        "planner": planner,
        "seconds": None,
        "transform_seconds": None,
        "prepack_seconds": None,
        "contraction_seconds": None,
        "speedup": None,
        "auto_speedup": None,
        "stage_telemetry": {},
        "declared_memory_cap_bytes": memory_cap_bytes,
        "memory_checked": False,
        "memory_gate_passed": None,
        "sampled_active_plus_cache_bytes": None,
        "peak_active_bytes": None,
        "sampled_active_plus_cache_bytes_by_backend": {},
        "peak_active_bytes_by_backend": {},
        "source_sha": source_sha,
        "source_sha256": source_sha256,
        "fixture_digest": _fixture_digest(method, case),
    }


def _make_initial_density(method: str, n_ao: int, n_occ: int):
    if method == "rhf":
        c0 = np.eye(n_ao, n_occ, dtype=np.float64)
        return 2.0 * (c0 @ c0.T)
    n_alpha = n_occ + 1
    n_beta = n_occ - 1
    ca = np.eye(n_ao, n_alpha, dtype=np.float64)
    cb = np.eye(n_ao, n_beta, dtype=np.float64)
    return (ca @ ca.T, cb @ cb.T)


def _stage_telemetry(resolved: str, infos: tuple[Any, ...]) -> dict[str, Any]:
    stages = [
        {
            "route": info.route,
            "reason": info.reason,
            "tiles": int(info.tiles),
            "slabs": int(info.slabs),
            "copy_bytes": int(info.copy_bytes),
            "peak_bytes": int(info.peak_bytes),
            "prefixes": list(info.prefixes),
        }
        for info in infos
    ]
    return {
        "resolved_backend": resolved,
        "gemm_count": len(infos),
        "routes": sorted({info.route for info in infos}),
        "reasons": sorted({info.reason for info in infos}),
        "total_tiles": sum(int(info.tiles) for info in infos),
        "total_slabs": sum(int(info.slabs) for info in infos),
        "total_copy_bytes": sum(int(info.copy_bytes) for info in infos),
        "max_peak_bytes": max((int(info.peak_bytes) for info in infos), default=0),
        "stages": stages,
    }


def _verify_route(
    method: str,
    request: str,
    resolved: str,
    infos: tuple[Any, ...],
) -> tuple[bool, str | None]:
    """Validate observed QC backend routing against the requested route."""
    if resolved not in ("cpu", "ozaki") or (request != "auto" and request != resolved):
        raise RuntimeError(f"Unexpected QC route {request} -> {resolved}")
    if resolved == "cpu":
        if any(info.route == "gpu" for info in infos):
            raise RuntimeError(f"Unexpected GPU contraction on CPU route for {method}")
        return True, None
    # Legitimate mixed BLAS and GPU routes occur for exact CPU Coulomb J,
    # half-transforms with occ < 256, and small tail blocks.
    if any(info.route not in ("blas", "gpu") for info in infos):
        raise RuntimeError(f"Unexpected route label in {request} -> {resolved}")
    if not infos or not any(info.route == "gpu" for info in infos):
        return False, "ozaki_fell_back_to_blas"
    if (
        method in ("mp2", "ump2")
        and request == "auto"
        and any(
            info.route == "gpu" and info.reason != "prepacked Metal 4"
            for info in infos
        )
    ):
        raise RuntimeError("Automatic correlation dispatch missed the prepacked path")
    return True, None


def _reset_peak_memory() -> None:
    if not mx.metal.is_available():
        return
    try:
        mx.reset_peak_memory()
    except RuntimeError:
        return


def _active_plus_cache_bytes() -> int | None:
    if not mx.metal.is_available():
        return None
    try:
        return int(mx.get_active_memory() + mx.get_cache_memory())
    except RuntimeError:
        return None


def _peak_memory_bytes() -> int | None:
    if not mx.metal.is_available():
        return None
    try:
        return int(mx.get_peak_memory())
    except RuntimeError:
        return None


def _make_case(method: str, case: _BenchCase, *, seed: int = 771):
    _validate_case_shape(method, case)
    rng = np.random.default_rng(seed)
    shape = case.shape

    def plan_info():
        return _plan_case_structural(method, case)

    if method == "exchange":
        a = rng.standard_normal(shape) * 0.001

        def exchange(backend: str):
            value, info = qc_gemm(
                a, a, op_b="T", backend=backend, allow_cpu_fallback_for_small=False
            )
            payload = {"matrix": value}
            timing = {"transform_s": None, "prepack_s": None, "contraction_s": None}
            return payload, (info,), backend, timing

        return exchange, plan_info

    scf = method in ("rhf", "uhf")
    if scf:
        n, occ, aux = shape
        frozen = 0
    else:
        occ, virt, aux, frozen = shape
        n = occ + virt
    factors = rng.standard_normal((aux, n, n)) * 0.001
    factors += factors.transpose(0, 2, 1)
    integrals = RIIntegrals(
        overlap=np.eye(n),
        kinetic=np.diag(np.linspace(-2, 2, n)),
        nuclear=np.zeros((n, n)),
        b_tensor=factors if scf else np.zeros((1, n, n)),
        nuclear_repulsion_energy=0.0,
        n_electrons=2 * occ,
        b_tensor_mp2=None if scf else factors,
    )
    if scf:
        init_density = (
            _make_initial_density(method, n, occ) if case.initial_density else None
        )

        def iteration(backend: str):
            if method == "rhf":
                result = run_rhf(
                    integrals,
                    config=RHFConfig(backend=backend, max_iterations=1),
                    initial_density=init_density,
                )
                payload = {
                    "energy": float(result.total_energy),
                    "fock": result.fock_matrix,
                }
            else:
                result = run_uhf(
                    integrals,
                    spin=2,
                    config=UHFConfig(backend=backend, max_iterations=1),
                    initial_density=init_density,
                )
                payload = {
                    "energy": float(result.total_energy),
                    "fock_alpha": result.fock_matrix_alpha,
                    "fock_beta": result.fock_matrix_beta,
                }
            timing = {"transform_s": None, "prepack_s": None, "contraction_s": None}
            return payload, result.gemm_info, result.backend_used, timing

        return iteration, plan_info

    # Build the diagonal reference once, outside all correlation timings.
    if method == "mp2":
        reference = run_rhf(integrals, config=RHFConfig(backend="cpu"))
        cfg_cls = RIMP2Config
    else:
        reference = run_uhf(integrals, spin=2, config=UHFConfig(backend="cpu"))
        cfg_cls = RIUMP2Config
    if not reference.converged:
        raise RuntimeError("Synthetic reference failed to converge")

    def correlation(backend: str):
        cfg = (
            cfg_cls(n_frozen=frozen)
            if backend == "auto"
            else cfg_cls(n_frozen=frozen, backend=backend, ozaki_min_dim=0, ozaki_min_ops=0)
        )
        profile: dict[str, object] = {}
        if method == "mp2":
            result = _run_rimp2_impl(reference, integrals, config=cfg, profile=profile)
            payload = {
                "same_spin": float(result.same_spin_energy),
                "opposite_spin": float(result.opposite_spin_energy),
                "correlation": float(result.correlation_energy),
            }
        else:
            result = _run_riump2_impl(reference, integrals, config=cfg, profile=profile)
            payload = {
                "alpha_alpha": float(result.alpha_alpha_energy),
                "beta_beta": float(result.beta_beta_energy),
                "same_spin": float(result.same_spin_energy),
                "opposite_spin": float(result.opposite_spin_energy),
                "correlation": float(result.correlation_energy),
            }
        timing = {
            "transform_s": (
                None
                if "b_iap_transform_s" not in profile
                else float(profile["b_iap_transform_s"])
            ),
            "prepack_s": None if "prepack_s" not in profile else float(profile["prepack_s"]),
            "contraction_s": (
                None
                if "contract_reduce_s" not in profile
                else float(profile["contract_reduce_s"])
            ),
        }
        return payload, result.gemm_info, result.backend_used, timing

    return correlation, plan_info


def _channel_errors(
    method: str,
    baseline: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> dict[str, float]:
    def max_diff(key: str) -> float:
        ref = baseline[key]
        worst = 0.0
        for cand in candidates:
            diff = np.abs(np.subtract(ref, cand[key]))
            if not np.isfinite(diff).all():
                raise ArithmeticError(f"Non-finite difference for {method} field {key}")
            worst = max(worst, float(diff.max()))
        return worst

    if method == "exchange":
        err = max_diff("matrix")
        return {"max_abs_difference": err}
    if method == "rhf":
        e_err = max_diff("energy")
        f_err = max_diff("fock")
        return {
            "energy_max_abs_diff": e_err,
            "fock_max_abs_diff": f_err,
            "max_abs_difference": max(e_err, f_err),
        }
    if method == "uhf":
        e_err = max_diff("energy")
        fa_err = max_diff("fock_alpha")
        fb_err = max_diff("fock_beta")
        f_err = max(fa_err, fb_err)
        return {
            "energy_max_abs_diff": e_err,
            "fock_alpha_max_abs_diff": fa_err,
            "fock_beta_max_abs_diff": fb_err,
            "fock_max_abs_diff": f_err,
            "max_abs_difference": max(e_err, f_err),
        }
    if method == "mp2":
        ss_err = max_diff("same_spin")
        os_err = max_diff("opposite_spin")
        corr_err = max_diff("correlation")
        return {
            "same_spin_max_abs_diff": ss_err,
            "opposite_spin_max_abs_diff": os_err,
            "correlation_max_abs_diff": corr_err,
            "max_abs_difference": max(ss_err, os_err, corr_err),
        }
    aa_err = max_diff("alpha_alpha")
    bb_err = max_diff("beta_beta")
    ss_err = max_diff("same_spin")
    os_err = max_diff("opposite_spin")
    corr_err = max_diff("correlation")
    return {
        "alpha_alpha_max_abs_diff": aa_err,
        "beta_beta_max_abs_diff": bb_err,
        "same_spin_max_abs_diff": ss_err,
        "opposite_spin_max_abs_diff": os_err,
        "correlation_max_abs_diff": corr_err,
        "max_abs_difference": max(aa_err, bb_err, ss_err, os_err, corr_err),
    }


def _probe_ozaki_available() -> bool:
    if os.environ.get("MLX_ATOMISTIC_DEVICE", "").strip().lower() == "cpu":
        return False
    try:
        ensure_ozaki_available()
        return True
    except RuntimeError:
        return False


def _measure(
    method: str,
    case: _BenchCase,
    repeats: int,
    *,
    mode: str,
    include_ozaki: bool | None,
    power_mode: str | None,
    source_sha: str,
    source_sha256: str,
    memory_cap_bytes: int | None = None,
) -> dict[str, Any]:
    # Structural planning never reaches this numerical worker.
    case_bytes, _ = _estimated_case_bytes_and_ops(method, case)
    _admission.admit(additional_bytes=case_bytes)
    run, plan_fn = _make_case(method, case)
    planner = plan_fn()
    ozaki_ok = _probe_ozaki_available() if include_ozaki is None else include_ozaki
    backends = ["cpu"]
    if method != "exchange":
        backends.append("auto")
    if ozaki_ok:
        backends.append("ozaki")

    timings: dict[str, list[float]] = {b: [] for b in backends}
    transform_s: dict[str, list[float]] = {b: [] for b in backends}
    prepack_s: dict[str, list[float]] = {b: [] for b in backends}
    contraction_s: dict[str, list[float]] = {b: [] for b in backends}
    telemetry: dict[str, dict[str, Any]] = {}
    orders = tuple(permutations(backends))
    chosen: str | None = None
    sampled_memory: int | None = None
    peak_active: int | None = None
    sampled_by_backend: dict[str, int | None] = {b: None for b in backends}
    peak_by_backend: dict[str, int | None] = {b: None for b in backends}
    route_checks_passed = True
    route_failure_reasons: list[str] = []
    ozaki_gpu_seen: list[bool] = []
    errors: dict[str, float] = {}
    compared_backends: list[str] = []
    iterations = repeats if mode == "dev" else repeats + 1

    for pair in range(iterations):
        outputs: dict[str, dict[str, Any]] = {}
        record = mode == "dev" or pair > 0
        for backend in orders[pair % len(orders)]:
            if record:
                _reset_peak_memory()
            start = perf_counter()
            payload, infos, resolved, stage_t = run(backend)
            elapsed = perf_counter() - start
            route_ok, route_reason = _verify_route(method, backend, resolved, infos)
            if not route_ok:
                route_checks_passed = False
                if route_reason and route_reason not in route_failure_reasons:
                    route_failure_reasons.append(route_reason)
            if resolved == "ozaki":
                ozaki_gpu_seen.append(bool(infos) and any(info.route == "gpu" for info in infos))
            if backend == "auto":
                if chosen is not None and chosen != resolved:
                    raise RuntimeError(f"Unstable dispatch for {method} {case.name}")
                chosen = resolved
            if record:
                timings[backend].append(elapsed)
                if stage_t["transform_s"] is not None:
                    transform_s[backend].append(float(stage_t["transform_s"]))
                if stage_t["prepack_s"] is not None:
                    prepack_s[backend].append(float(stage_t["prepack_s"]))
                if stage_t["contraction_s"] is not None:
                    contraction_s[backend].append(float(stage_t["contraction_s"]))
                current_mem = _active_plus_cache_bytes()
                if current_mem is not None:
                    prev_sampled = sampled_by_backend[backend]
                    sampled_by_backend[backend] = (
                        current_mem if prev_sampled is None else max(prev_sampled, current_mem)
                    )
                    sampled_memory = (
                        current_mem
                        if sampled_memory is None
                        else max(sampled_memory, current_mem)
                    )
                current_peak = _peak_memory_bytes()
                if current_peak is not None:
                    prev_peak = peak_by_backend[backend]
                    peak_by_backend[backend] = (
                        current_peak if prev_peak is None else max(prev_peak, current_peak)
                    )
                    peak_active = (
                        current_peak if peak_active is None else max(peak_active, current_peak)
                    )
            telemetry[backend] = _stage_telemetry(resolved, infos)
            outputs[backend] = payload
        baseline = outputs.pop("cpu")
        if outputs:
            compared_backends = sorted(outputs.keys())
            step_errors = _channel_errors(method, baseline, list(outputs.values()))
            for key, val in step_errors.items():
                if mode == "formal" and val > 1e-10:
                    raise ArithmeticError(
                        f"Numerical mismatch for {method} {case.name} ({key}={val:.3e})"
                    )
                errors[key] = max(errors.get(key, 0.0), val)
        del outputs, baseline

    parity_checked = bool(compared_backends)
    if parity_checked:
        comparison_status = "compared"
        max_err: float | None = float(errors["max_abs_difference"])
        parity_passed: bool | None = bool(np.isfinite(max_err) and max_err <= 1e-10)
        check_passed: bool | None = parity_passed
    else:
        comparison_status = "not_compared"
        max_err = None
        parity_passed = None
        check_passed = None

    ozaki_gpu_executed = bool(ozaki_gpu_seen) and all(ozaki_gpu_seen)
    executed_route = "ozaki" if ozaki_gpu_executed else "cpu"
    counterbalanced = (
        len(backends) >= 2 and repeats >= len(orders) and repeats % len(orders) == 0
    )
    memory_checked = sampled_memory is not None and peak_active is not None
    if not memory_checked or memory_cap_bytes is None:
        memory_gate_passed: bool | None = None
    else:
        memory_gate_passed = bool(
            0 <= sampled_memory <= memory_cap_bytes and 0 <= peak_active <= memory_cap_bytes
        )
    eligible, evidence_status, disqualifications = _evaluate_formal_row_eligibility(
        mode=mode,
        structural_only=False,
        dev_only_case=case.dev_only,
        repeats=repeats,
        counterbalanced=counterbalanced,
        parity_checked=parity_checked,
        parity_passed=parity_passed,
        compared_backends=compared_backends,
        route_checks_passed=route_checks_passed,
        memory_checks_passed=memory_gate_passed,
        power_mode=power_mode,
        memory_checked=memory_checked,
        memory_cap_bytes=memory_cap_bytes,
        ac_power_verified=False,
        quiescent_host_verified=False,
        calibration_window_approved=False,
        route_failure_reasons=route_failure_reasons,
    )
    workload = (
        "formal-calibration"
        if eligible
        else (
            "formal-calibration-unverified"
            if mode == "formal"
            else "non-quiescent/dev-qualitative"
        )
    )
    oz_speedup = (
        median(timings["cpu"]) / median(timings["ozaki"])
        if "ozaki" in timings and timings["ozaki"] and ozaki_gpu_executed
        else None
    )
    auto_speedup = (
        median(timings["cpu"]) / median(timings["auto"])
        if "auto" in timings
        and timings["auto"]
        and (chosen != "ozaki" or ozaki_gpu_executed)
        else None
    )
    row: dict[str, Any] = {
        "method": method,
        "case": case.name,
        "shape": list(case.shape),
        "initial_density": case.initial_density,
        "execution_kind": "dev-numerical-smoke" if mode == "dev" else "formal-benchmark",
        "mode": mode,
        "workload": workload,
        "calibration_eligible": eligible,
        "evidence_status": evidence_status,
        "calibration_disqualifications": disqualifications,
        "formal_prerequisites": {
            "normal_power_mode": _is_normal_power_mode(power_mode),
            "ac_power_verified": False,
            "quiescent_host_verified": False,
            "calibration_window_approved": False,
        },
        "ozaki_available": ozaki_ok,
        "ozaki_gpu_executed": ozaki_gpu_executed,
        "route_checks_passed": route_checks_passed,
        "route_failure_reasons": route_failure_reasons,
        "executed_route": executed_route,
        "auto_backend": chosen,
        "comparison_status": comparison_status,
        "compared_backends": compared_backends,
        "parity_checked": parity_checked,
        "parity_passed": parity_passed,
        "max_abs_error": max_err,
        "max_abs_difference": max_err,
        "check_passed": check_passed,
        "assumptions": None,
        "planner": planner,
        "seconds": timings,
        "transform_seconds": transform_s if method in ("mp2", "ump2") else None,
        "prepack_seconds": prepack_s if method in ("mp2", "ump2") else None,
        "contraction_seconds": contraction_s if method in ("mp2", "ump2") else None,
        "speedup": oz_speedup,
        "auto_speedup": auto_speedup,
        "stage_telemetry": telemetry,
        "declared_memory_cap_bytes": memory_cap_bytes,
        "memory_checked": memory_checked,
        "memory_gate_passed": memory_gate_passed,
        "sampled_active_plus_cache_bytes": sampled_memory,
        "peak_active_bytes": peak_active,
        "sampled_active_plus_cache_bytes_by_backend": sampled_by_backend,
        "peak_active_bytes_by_backend": peak_by_backend,
        "source_sha": source_sha,
        "source_sha256": source_sha256,
        "fixture_digest": _fixture_digest(method, case),
    }
    row.update(errors)
    return row


def _source_sha() -> str:
    root = Path(__file__).resolve().parents[1]
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _source_digest() -> str:
    root = Path(__file__).resolve().parents[1]
    source = root / "src" / "mlx_atomistic"
    digest = hashlib.sha256()
    for path in (
        Path(__file__).resolve(),
        *sorted(source.glob("qc/*.py")),
        *sorted(source.glob("_ozaki/*.py")),
    ):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _device_name() -> str:
    if not mx.metal.is_available():
        return "cpu"
    try:
        return str(mx.device_info(mx.gpu)["device_name"])
    except Exception:
        return "gpu"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("dev", "formal"),
        default="dev",
        help="Execution mode: targeted dev checks or formal calibration intent.",
    )
    parser.add_argument("--method", choices=tuple(_CASES))
    parser.add_argument(
        "--case",
        help="Single case name, 0-based index, or comma/x-separated shape literal.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Repeat count (defaults to 1 in dev mode and 6 in formal mode).",
    )
    parser.add_argument(
        "--crossover",
        action="store_true",
        help="Time shapes around dispatch cutoffs (requires --mode formal).",
    )
    parser.add_argument(
        "--structural-only",
        action="store_true",
        help="In dev mode, run metadata-only shape planning with zero operand allocation.",
    )
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="Print the named case catalog as JSON and exit.",
    )
    parser.add_argument(
        "--memory-cap-bytes",
        type=int,
        default=None,
        help="Declared active+cache and peak memory cap in bytes.",
    )
    args = parser.parse_args()

    if args.list_cases:
        catalog = {
            method: [
                {
                    "name": item.name,
                    "shape": list(item.shape),
                    "initial_density": item.initial_density,
                    "dev_only": item.dev_only,
                }
                for item in cases
            ]
            for method, cases in _CASES.items()
        }
        print(json.dumps(catalog, indent=2), flush=True)
        return

    if args.crossover and args.mode != "formal":
        parser.error("--crossover requires --mode formal")
    if args.structural_only and args.mode == "formal":
        parser.error("--structural-only cannot be combined with --mode formal")
    if args.mode == "dev" and args.method is None:
        parser.error("--mode dev requires --method to avoid an implicit full sweep")
    default_repeats = 1 if args.mode == "dev" else _FORMAL_MIN_REPEATS
    repeats = default_repeats if args.repeats is None else args.repeats
    if repeats < 1:
        parser.error("--repeats must be positive")
    if args.memory_cap_bytes is not None and args.memory_cap_bytes <= 0:
        parser.error("--memory-cap-bytes must be positive")
    effective_memory_cap = (
        args.memory_cap_bytes
        if args.memory_cap_bytes is not None
        else (MAX_WORKSPACE if args.mode == "formal" else None)
    )

    methods = (args.method,) if args.method else tuple(_CASES)
    resolved_work: list[tuple[str, _BenchCase]] = []
    try:
        for method in methods:
            for case in _resolve_cases(
                method,
                mode=args.mode,
                case_arg=args.case,
                crossover=args.crossover,
            ):
                if args.structural_only:
                    _validate_case_shape(method, case)
                elif args.mode == "dev":
                    _validate_dev_numerical_budget(method, case, repeats)
                else:
                    _validate_case_shape(method, case)
                resolved_work.append((method, case))
    except ValueError as exc:
        parser.error(str(exc))

    sha = _source_sha()
    digest = _source_digest()
    if args.structural_only:
        header = {
            "mode": args.mode,
            "execution_kind": "structural-only",
            "workload": "non-quiescent/dev-qualitative",
            "calibration_eligible": False,
            "evidence_status": "unverified",
            "formal_prerequisites": {
                "ac_power_verified": False,
                "quiescent_host_verified": False,
                "calibration_window_approved": False,
            },
            "ozaki_available": None,
            "device": "not-probed",
            "power_mode": None,
            "declared_memory_cap_bytes": effective_memory_cap,
            "blas": blas_provider(),
            "source_sha": sha,
            "source_sha256": digest,
            "mlx": version("mlx"),
            "numpy": np.__version__,
            "platform": platform.platform(),
        }
        print(json.dumps(header), flush=True)
        for method, case in resolved_work:
            row = _build_structural_only_row(
                method,
                case,
                mode=args.mode,
                source_sha=sha,
                source_sha256=digest,
                memory_cap_bytes=effective_memory_cap,
            )
            print(json.dumps(row), flush=True)
        return

    ozaki_available: bool | None = None
    if args.mode == "formal":
        ensure_ozaki_available()
        ozaki_available = True
    power_mode = _power_mode()

    header = {
        "mode": args.mode,
        "execution_kind": "dev-numerical-smoke" if args.mode == "dev" else "formal-benchmark",
        "workload": (
            "non-quiescent/dev-qualitative" if args.mode == "dev" else "formal-calibration-intent"
        ),
        "calibration_eligible": False,
        "evidence_status": "unverified",
        "formal_prerequisites": {
            "ac_power_verified": False,
            "quiescent_host_verified": False,
            "calibration_window_approved": False,
        },
        "ozaki_available": (
            ozaki_available if ozaki_available is not None else "deferred-to-row"
        ),
        "device": _device_name(),
        "power_mode": power_mode,
        "declared_memory_cap_bytes": effective_memory_cap,
        "blas": blas_provider(),
        "source_sha": sha,
        "source_sha256": digest,
        "mlx": version("mlx"),
        "numpy": np.__version__,
        "platform": platform.platform(),
    }
    print(json.dumps(header), flush=True)

    has_metal = mx.metal.is_available()
    previous = mx.set_cache_limit(256 << 20) if has_metal else None
    try:
        for method, case in resolved_work:
            if has_metal:
                mx.clear_cache()
                mx.reset_peak_memory()
            row = _measure(
                method,
                case,
                repeats,
                mode=args.mode,
                include_ozaki=ozaki_available,
                power_mode=power_mode,
                source_sha=sha,
                source_sha256=digest,
                memory_cap_bytes=effective_memory_cap,
            )
            print(json.dumps(row), flush=True)
    finally:
        if previous is not None:
            mx.set_cache_limit(previous)


if __name__ == "__main__":
    main()
