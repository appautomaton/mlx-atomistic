"""Run BioEmu-2 Chignolin sampling or Gate A smoke checks in pure MLX.

Loads the verified original ``microsoft/bioemu2`` ``config.yaml`` and
``checkpoint.ckpt`` directly into MLX without Torch, network calls, or
intermediate disk dumps. Supports full single-sample PDB generation and a
``--smoke-only`` mode that checks determinism, padding invariance, and optional
CPU versus GPU parity.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

# Default to strict IEEE FP32 on Apple M5 NAX GPUs before MLX initializes.
if __name__ == "__main__":
    os.environ.setdefault("MLX_ENABLE_TF32", "0")

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from mlx_atomistic._bioemu2_features import (  # noqa: E402
    CHIGNOLIN_SEQUENCE,
    BioEmu2Features,
    build_chignolin_features,
    evaluate_protein_geometry,
    format_heavy_atom_pdb,
    write_heavy_atom_pdb,
)
from mlx_atomistic._bioemu2_model import (  # noqa: E402
    BIOEMU2_MODE_METHOD_IDS,
    BIOEMU2_MODE_STEP_SCALES,
    DEFAULT_EDM_GAMMA_0,
    DEFAULT_EDM_GAMMA_MIN,
    DEFAULT_EDM_NOISE_SCALE,
    DEFAULT_EDM_RHO,
    compute_static_context,
    compute_trunk_embeddings,
    denoise_step,
    edm_sample_schedule,
    release_mlx_memory,
    run_edm_sampler,
    sample_bioemu2_ensemble,
)
from mlx_atomistic._bioemu2_weights import (  # noqa: E402
    BIOEMU2_CHECKPOINT_FILENAME,
    BIOEMU2_CONFIG_BYTE_SIZE,
    BIOEMU2_CONFIG_FILENAME,
    BIOEMU2_CONFIG_SHA256,
    BioEmu2Config,
    load_bioemu2_checkpoint,
    load_bioemu2_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT_DIR = REPO_ROOT / "results" / "models" / "bioemu2-preview"
DEFAULT_OUTPUT_PDB = REPO_ROOT / "results" / "demos" / "bioemu2_chignolin.pdb"
DEFAULT_RHO = DEFAULT_EDM_RHO
DEFAULT_GAMMA_0 = DEFAULT_EDM_GAMMA_0
DEFAULT_GAMMA_MIN = DEFAULT_EDM_GAMMA_MIN
DEFAULT_NOISE_SCALE = DEFAULT_EDM_NOISE_SCALE
PADDING_CHECK_ATOMS = 128
SMOKE_DETERMINISM_ATOL = 1e-5
SMOKE_PADDING_ATOL = 1e-4
SMOKE_CPU_GPU_ATOL = 1e-3
SMOKE_CPU_GPU_TRUNK_RTOL = 1e-4
MODE_STEP_SCALES: dict[str, float] = dict(BIOEMU2_MODE_STEP_SCALES)
MODE_METHOD_IDS: dict[str, int] = dict(BIOEMU2_MODE_METHOD_IDS)
_BYTES_PER_MIB = 1024.0 * 1024.0


def _validated_multi_model_coords(
    features: BioEmu2Features,
    coords_ensemble: np.ndarray,
) -> np.ndarray:
    """Validate ensemble coordinate shape without copying the full array."""
    coords_arr = np.asarray(coords_ensemble)
    if coords_arr.ndim != 3 or coords_arr.shape[0] < 1 or coords_arr.shape[2] != 3:
        raise ValueError(
            "Expected coords_ensemble with shape (num_models, N, 3) and num_models >= 1, "
            f"got {coords_arr.shape}."
        )
    if coords_arr.shape[1] not in (features.num_atoms, features.num_atoms_padded):
        raise ValueError(
            f"Expected {features.num_atoms} or {features.num_atoms_padded} atoms, "
            f"got {coords_arr.shape[1]}."
        )
    return coords_arr


def _iter_multi_model_pdb_chunks(
    features: BioEmu2Features,
    coords_arr: np.ndarray,
    *,
    chain_id: str = "A",
    title: str = "BIOEMU2 MLX CHIGNOLIN ENSEMBLE",
) -> Iterator[str]:
    """Yield header, per-model PDB blocks, and trailer incrementally."""
    clean_title = " ".join(title.splitlines()).strip()
    yield f"TITLE     {clean_title[:70]:<70}\n"
    for model_idx in range(1, coords_arr.shape[0] + 1):
        single_pdb = format_heavy_atom_pdb(
            features,
            coords_arr[model_idx - 1],
            chain_id=chain_id,
            title=title,
        )
        body_lines = [
            line
            for line in single_pdb.splitlines()
            if not line.startswith("TITLE") and line != "END"
        ]
        yield "\n".join([f"MODEL     {model_idx:4d}", *body_lines, "ENDMDL"]) + "\n"
    yield "END\n"


def format_multi_model_pdb(
    features: BioEmu2Features,
    coords_ensemble: np.ndarray,
    *,
    chain_id: str = "A",
    title: str = "BIOEMU2 MLX CHIGNOLIN ENSEMBLE",
) -> str:
    """Format multiple heavy-atom conformations as a multi-MODEL PDB string."""
    coords_arr = _validated_multi_model_coords(features, coords_ensemble)
    return "".join(
        _iter_multi_model_pdb_chunks(
            features,
            coords_arr,
            chain_id=chain_id,
            title=title,
        )
    )


def write_multi_model_pdb(
    path: str | Path,
    features: BioEmu2Features,
    coords_ensemble: np.ndarray,
    *,
    chain_id: str = "A",
    title: str = "BIOEMU2 MLX CHIGNOLIN ENSEMBLE",
) -> Path:
    """Atomically stream multiple heavy-atom conformations to a multi-MODEL PDB file."""
    coords_arr = _validated_multi_model_coords(features, coords_ensemble)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            for chunk in _iter_multi_model_pdb_chunks(
                features,
                coords_arr,
                chain_id=chain_id,
                title=title,
            ):
                handle.write(chunk)
            handle.flush()
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return dest


def _write_ensemble_npz(
    path: str | Path,
    *,
    features: BioEmu2Features,
    coords_centered: np.ndarray,
    mode: str,
    step_scale: float,
    seed: int,
    num_steps: int,
) -> Path:
    """Atomically write centered ensemble coordinates and metadata to an ``.npz`` archive."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            np.savez(
                handle,
                coords=np.asarray(coords_centered, dtype=np.float32),
                sequence=np.asarray(features.sequence),
                atom_names=np.asarray(features.atom_names),
                residue_names=np.asarray(features.residue_names),
                atom_residue_indices=np.asarray(features.atom_residue_indices, dtype=np.int32),
                mode=np.asarray(mode),
                method_feature=np.int32(MODE_METHOD_IDS[mode]),
                step_scale=np.float32(step_scale),
                seed=np.int64(seed),
                num_steps=np.int32(num_steps),
            )
            handle.flush()
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return dest


def _bytes_to_mb(num_bytes: int) -> float:
    """Convert a byte count to mebibytes."""
    return float(num_bytes) / _BYTES_PER_MIB


def _peak_rss_mb() -> float:
    """Return process peak resident set size in mebibytes."""
    ru_maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return ru_maxrss / _BYTES_PER_MIB
    return ru_maxrss / 1024.0


def _summarize_memory_bytes(samples: list[int]) -> dict[str, float | int | None]:
    """Summarize active MLX memory samples across steps in mebibytes."""
    if not samples:
        return {
            "num_samples": 0,
            "first_mb": None,
            "min_mb": None,
            "max_mb": None,
            "last_mb": None,
            "growth_mb": None,
        }
    first_mb = _bytes_to_mb(samples[0])
    last_mb = _bytes_to_mb(samples[-1])
    return {
        "num_samples": len(samples),
        "first_mb": first_mb,
        "min_mb": _bytes_to_mb(min(samples)),
        "max_mb": _bytes_to_mb(max(samples)),
        "last_mb": last_mb,
        "growth_mb": last_mb - first_mb,
    }


def _config_summary(config: BioEmu2Config) -> dict[str, Any]:
    """Extract plain JSON-serializable architecture and schedule fields."""
    return {
        "token_s": config.token_s,
        "token_z": config.token_z,
        "s_input_dim": config.s_input_dim,
        "msa_s": config.msa_s,
        "msa_blocks": config.msa_blocks,
        "pairmixer_blocks": config.pairmixer_blocks,
        "atom_s": config.atom_s,
        "atom_z": config.atom_z,
        "a_s": config.a_s,
        "a_z": config.a_z,
        "atoms_per_window_queries": config.atoms_per_window_queries,
        "atoms_per_window_keys": config.atoms_per_window_keys,
        "atom_attention_heads": config.atom_attention_heads,
        "token_attention_heads": config.token_attention_heads,
        "diffusion_transformer_depth": config.diffusion_transformer_depth,
        "conditioning_transition_layers": config.conditioning_transition_layers,
        "sigma_min": config.sigma_min,
        "sigma_max": config.sigma_max,
        "sigma_data": config.sigma_data,
        "use_lns": config.use_lns,
        "use_dynamics_conditioning": config.use_dynamics_conditioning,
        "downscale_condition_contrib": config.downscale_condition_contrib,
    }


def _max_abs_diff(lhs: np.ndarray, rhs: np.ndarray) -> float:
    """Return the maximum absolute difference between two float64 arrays."""
    return float(np.max(np.abs(lhs - rhs)))


def _evaluate_smoke_gates(
    smoke: dict[str, Any],
    *,
    compare_cpu: bool,
) -> tuple[bool, list[str], dict[str, float]]:
    """Evaluate numerical pass criteria for ``--smoke-only`` telemetry."""
    tolerances: dict[str, float] = {
        "determinism_atol": SMOKE_DETERMINISM_ATOL,
        "padding_atol": SMOKE_PADDING_ATOL,
        "cpu_gpu_atol": SMOKE_CPU_GPU_ATOL,
        "cpu_gpu_trunk_rtol": SMOKE_CPU_GPU_TRUNK_RTOL,
    }
    failures: list[str] = []

    required_true = [
        "trunk_all_finite",
        "denoise_all_finite",
        "one_step_sampler_all_finite",
        "padding_invariance_all_finite",
    ]
    bounded_checks: list[tuple[str, float]] = [
        ("determinism_max_abs_diff", SMOKE_DETERMINISM_ATOL),
        ("determinism_raw_score_max_abs_diff", SMOKE_DETERMINISM_ATOL),
        ("trunk_s_max_abs_diff", SMOKE_PADDING_ATOL),
        ("trunk_z_max_abs_diff", SMOKE_PADDING_ATOL),
        ("padding_invariance_max_abs_diff", SMOKE_PADDING_ATOL),
        ("padding_invariance_raw_score_max_abs_diff", SMOKE_PADDING_ATOL),
    ]
    nonneg_finite_checks: list[str] = []
    if compare_cpu:
        required_true.append("cpu_vs_gpu_all_finite")
        bounded_checks.extend(
            [
                ("cpu_vs_gpu_trunk_s_rel_diff", SMOKE_CPU_GPU_TRUNK_RTOL),
                ("cpu_vs_gpu_trunk_z_rel_diff", SMOKE_CPU_GPU_TRUNK_RTOL),
                ("cpu_vs_gpu_denoise_max_abs_diff", SMOKE_CPU_GPU_ATOL),
                ("cpu_vs_gpu_raw_score_max_abs_diff", SMOKE_CPU_GPU_ATOL),
            ]
        )
        nonneg_finite_checks.extend(
            [
                "cpu_vs_gpu_trunk_s_max_abs_diff",
                "cpu_vs_gpu_trunk_z_max_abs_diff",
            ]
        )

    for key in required_true:
        if smoke.get(key) is not True:
            failures.append(f"{key} is not True ({smoke.get(key)!r})")

    for key, atol in bounded_checks:
        val = smoke.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            failures.append(f"{key} is not numeric ({val!r})")
        elif not math.isfinite(val) or val < 0.0:
            failures.append(f"{key} is invalid or non-finite ({val!r})")
        elif val > atol:
            failures.append(f"{key} exceeds tolerance {atol:g} ({val:.6g})")

    for key in nonneg_finite_checks:
        val = smoke.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            failures.append(f"{key} is not numeric ({val!r})")
        elif not math.isfinite(val) or val < 0.0:
            failures.append(f"{key} is invalid or non-finite ({val!r})")

    return (len(failures) == 0, failures, tolerances)


def _run_smoke_checks(
    *,
    features_96: Any,
    trunk_96: Any,
    static_96: Any,
    weights: dict[str, mx.array],
    config: BioEmu2Config,
    mode: str,
    seed: int,
    num_steps: int,
    num_recycles: int,
    step_scale: float,
    compare_cpu: bool,
) -> tuple[dict[str, Any], list[int], int]:
    """Run determinism, 1-step sampling, padding, and optional CPU checks."""
    smoke_t0 = time.perf_counter()
    num_real = features_96.num_atoms
    step_active_bytes: list[int] = []
    peak_bytes = int(mx.get_peak_memory())

    sigmas_mx = edm_sample_schedule(
        num_steps,
        config.sigma_min,
        config.sigma_max,
        config.sigma_data,
        rho=DEFAULT_RHO,
    )
    sigma_val = float(np.asarray(sigmas_mx, dtype=np.float32)[0])
    del sigmas_mx

    rng = np.random.default_rng(seed)
    coords_96_np = rng.standard_normal(
        (1, features_96.num_atoms_padded, 3), dtype=np.float32
    ) * np.float32(sigma_val)
    coords_96 = mx.array(coords_96_np, dtype=mx.float32)
    sigma_vec = mx.full((1,), sigma_val, dtype=mx.float32)
    mx.eval(coords_96, sigma_vec)

    trunk_96_s_np = np.asarray(trunk_96.s_trunk, dtype=np.float64)
    trunk_96_z_np = np.asarray(trunk_96.z_trunk, dtype=np.float64)
    trunk_all_finite = bool(
        np.all(np.isfinite(trunk_96_s_np)) and np.all(np.isfinite(trunk_96_z_np))
    )

    out_a = None
    out_b = None
    sampler_diag = None
    features_128 = None
    coords_128 = None
    trunk_128 = None
    static_128 = None
    out_128 = None

    try:
        out_a = denoise_step(
            features_96,
            trunk_96,
            static_96,
            coords_96,
            sigma_vec,
            weights,
            config,
            multiplicity=1,
        )
        mx.eval(out_a.denoised_coords, out_a.raw_score)
        step_active_bytes.append(int(mx.get_active_memory()))
        denoised_a_np = np.asarray(out_a.denoised_coords, dtype=np.float64)
        raw_a_np = np.asarray(out_a.raw_score, dtype=np.float64)
        denoise_all_finite = bool(
            np.all(np.isfinite(denoised_a_np)) and np.all(np.isfinite(raw_a_np))
        )
        del out_a
        out_a = None

        out_b = denoise_step(
            features_96,
            trunk_96,
            static_96,
            coords_96,
            sigma_vec,
            weights,
            config,
            multiplicity=1,
        )
        mx.eval(out_b.denoised_coords, out_b.raw_score)
        step_active_bytes.append(int(mx.get_active_memory()))
        denoised_b_np = np.asarray(out_b.denoised_coords, dtype=np.float64)
        raw_b_np = np.asarray(out_b.raw_score, dtype=np.float64)
        determinism_max_abs_diff = _max_abs_diff(denoised_a_np, denoised_b_np)
        determinism_raw_score_max_abs_diff = _max_abs_diff(raw_a_np, raw_b_np)
        del out_b
        out_b = None

        sampler_diag = run_edm_sampler(
            features_96,
            trunk_96,
            static_96,
            weights,
            config,
            num_samples=1,
            seed=seed,
            num_steps=1,
            step_scale=step_scale,
            noise_scale=DEFAULT_NOISE_SCALE,
            rho=DEFAULT_RHO,
            gamma_0=DEFAULT_GAMMA_0,
            gamma_min=DEFAULT_GAMMA_MIN,
            alignment_reverse_diff=True,
        )
        sampler_coords_np = np.asarray(sampler_diag.coords[:, :num_real], dtype=np.float64)
        one_step_sampler_all_finite = bool(np.all(np.isfinite(sampler_coords_np)))
        one_step_sampler_num_steps = sampler_diag.num_steps
        step_active_bytes.extend(sampler_diag.step_active_memory_bytes)
        peak_bytes = max(peak_bytes, sampler_diag.peak_mlx_memory_bytes, int(mx.get_peak_memory()))
        del sampler_diag
        sampler_diag = None

        window_size = config.atoms_per_window_queries
        features_128 = build_chignolin_features(
            mode=mode,
            window_size=window_size,
            padded_atoms=PADDING_CHECK_ATOMS,
        )
        coords_128_np = np.empty((1, features_128.num_atoms_padded, 3), dtype=np.float32)
        coords_128_np[:, :num_real, :] = coords_96_np[:, :num_real, :]
        junk_shape = (1, features_128.num_atoms_padded - num_real, 3)
        junk = rng.standard_normal(junk_shape, dtype=np.float32) * np.float32(sigma_val)
        junk = junk + np.float32(13.0)
        coords_128_np[:, num_real:, :] = np.where(junk == 0.0, np.float32(13.0), junk)
        coords_128 = mx.array(coords_128_np, dtype=mx.float32)
        mx.eval(coords_128)

        trunk_128 = compute_trunk_embeddings(
            features_128, weights, config, num_steps_recycle=num_recycles
        )
        static_128 = compute_static_context(features_128, trunk_128, weights, config)
        out_128 = denoise_step(
            features_128,
            trunk_128,
            static_128,
            coords_128,
            sigma_vec,
            weights,
            config,
            multiplicity=1,
        )
        mx.eval(out_128.denoised_coords, out_128.raw_score)
        step_active_bytes.append(int(mx.get_active_memory()))

        trunk_128_s_np = np.asarray(trunk_128.s_trunk, dtype=np.float64)
        trunk_128_z_np = np.asarray(trunk_128.z_trunk, dtype=np.float64)
        denoised_128_np = np.asarray(out_128.denoised_coords, dtype=np.float64)
        raw_128_np = np.asarray(out_128.raw_score, dtype=np.float64)
        padding_invariance_all_finite = bool(
            np.all(np.isfinite(trunk_128_s_np))
            and np.all(np.isfinite(trunk_128_z_np))
            and np.all(np.isfinite(denoised_128_np[:, :num_real, :]))
            and np.all(np.isfinite(raw_128_np[:, :num_real, :]))
        )
        trunk_s_max_abs_diff = _max_abs_diff(trunk_128_s_np, trunk_96_s_np)
        trunk_z_max_abs_diff = _max_abs_diff(trunk_128_z_np, trunk_96_z_np)
        padding_invariance_max_abs_diff = _max_abs_diff(
            denoised_128_np[:, :num_real, :],
            denoised_a_np[:, :num_real, :],
        )
        padding_invariance_raw_score_max_abs_diff = _max_abs_diff(
            raw_128_np[:, :num_real, :],
            raw_a_np[:, :num_real, :],
        )
        peak_bytes = max(peak_bytes, int(mx.get_peak_memory()))

        del features_128, coords_128, trunk_128, static_128, out_128
        features_128 = None
        coords_128 = None
        trunk_128 = None
        static_128 = None
        out_128 = None

        smoke: dict[str, Any] = {
            "sigma": sigma_val,
            "padded_atoms_default": features_96.num_atoms_padded,
            "padded_atoms_check": PADDING_CHECK_ATOMS,
            "trunk_all_finite": trunk_all_finite,
            "denoise_all_finite": denoise_all_finite,
            "determinism_max_abs_diff": determinism_max_abs_diff,
            "determinism_raw_score_max_abs_diff": determinism_raw_score_max_abs_diff,
            "one_step_sampler_num_steps": one_step_sampler_num_steps,
            "one_step_sampler_all_finite": one_step_sampler_all_finite,
            "padding_invariance_all_finite": padding_invariance_all_finite,
            "trunk_s_max_abs_diff": trunk_s_max_abs_diff,
            "trunk_z_max_abs_diff": trunk_z_max_abs_diff,
            "padding_invariance_max_abs_diff": padding_invariance_max_abs_diff,
            "padding_invariance_raw_score_max_abs_diff": (
                padding_invariance_raw_score_max_abs_diff
            ),
        }

        if compare_cpu:
            prev_device = mx.default_device()
            trunk_cpu = None
            static_cpu = None
            out_cpu = None
            mx.synchronize()
            try:
                mx.set_default_device(mx.cpu)
                trunk_cpu = compute_trunk_embeddings(
                    features_96, weights, config, num_steps_recycle=num_recycles
                )
                static_cpu = compute_static_context(features_96, trunk_cpu, weights, config)
                out_cpu = denoise_step(
                    features_96,
                    trunk_cpu,
                    static_cpu,
                    coords_96,
                    sigma_vec,
                    weights,
                    config,
                    multiplicity=1,
                )
                mx.eval(out_cpu.denoised_coords, out_cpu.raw_score)
                cpu_s_np = np.asarray(trunk_cpu.s_trunk, dtype=np.float64)
                cpu_z_np = np.asarray(trunk_cpu.z_trunk, dtype=np.float64)
                cpu_den_np = np.asarray(out_cpu.denoised_coords, dtype=np.float64)
                cpu_raw_np = np.asarray(out_cpu.raw_score, dtype=np.float64)
                smoke["cpu_vs_gpu_all_finite"] = bool(
                    np.all(np.isfinite(cpu_s_np))
                    and np.all(np.isfinite(cpu_z_np))
                    and np.all(np.isfinite(cpu_den_np))
                    and np.all(np.isfinite(cpu_raw_np))
                )
                cpu_s_diff = _max_abs_diff(cpu_s_np, trunk_96_s_np)
                cpu_z_diff = _max_abs_diff(cpu_z_np, trunk_96_z_np)
                cpu_s_scale = max(float(np.max(np.abs(cpu_s_np))), 1.0)
                cpu_z_scale = max(float(np.max(np.abs(cpu_z_np))), 1.0)
                smoke["cpu_vs_gpu_trunk_s_max_abs_diff"] = cpu_s_diff
                smoke["cpu_vs_gpu_trunk_z_max_abs_diff"] = cpu_z_diff
                smoke["cpu_vs_gpu_trunk_s_rel_diff"] = cpu_s_diff / cpu_s_scale
                smoke["cpu_vs_gpu_trunk_z_rel_diff"] = cpu_z_diff / cpu_z_scale
                smoke["cpu_vs_gpu_denoise_max_abs_diff"] = _max_abs_diff(
                    cpu_den_np[:, :num_real, :], denoised_a_np[:, :num_real, :]
                )
                smoke["cpu_vs_gpu_raw_score_max_abs_diff"] = _max_abs_diff(
                    cpu_raw_np[:, :num_real, :], raw_a_np[:, :num_real, :]
                )
            finally:
                del trunk_cpu, static_cpu, out_cpu
                mx.synchronize()
                mx.set_default_device(prev_device)

        peak_bytes = max(peak_bytes, int(mx.get_peak_memory()))
        smoke["smoke_s"] = time.perf_counter() - smoke_t0
        return smoke, step_active_bytes, peak_bytes
    finally:
        del out_a, out_b, sampler_diag
        del features_128, coords_128, trunk_128, static_128, out_128
        del coords_96, sigma_vec


def _run_scoped(
    *,
    checkpoint_dir: Path,
    output_path: Path,
    seed: int,
    num_steps: int,
    num_recycles: int,
    mode: str,
    smoke_only: bool,
    compare_cpu: bool,
    num_samples: int = 1,
    batch_size: int | None = None,
    out_npz: Path | None = None,
) -> tuple[dict[str, Any], int]:
    """Execute loading and inference in an isolated scope returning plain telemetry."""
    step_scale = MODE_STEP_SCALES[mode]
    method_feature = MODE_METHOD_IDS[mode]
    resolved_batch_size = num_samples if batch_size is None else batch_size
    config_path = checkpoint_dir / BIOEMU2_CONFIG_FILENAME
    checkpoint_path = checkpoint_dir / BIOEMU2_CHECKPOINT_FILENAME

    checkpoint = None
    weights = None
    trunk = None
    static_context = None
    diag = None
    ensemble_diag = None
    exit_code = 0

    try:
        load_t0 = time.perf_counter()
        config = load_bioemu2_config(config_path)
        checkpoint = load_bioemu2_checkpoint(checkpoint_path, config=config)
        load_s = time.perf_counter() - load_t0

        weights = checkpoint.weights
        num_tensors = len(weights)
        num_elements = int(sum(arr.size for arr in weights.values()))
        ckpt_meta = {
            "checkpoint_dir": str(checkpoint_dir),
            "config_path": str(config_path),
            "checkpoint_path": str(checkpoint_path),
            "model_fingerprint": checkpoint.model_fingerprint,
            "n_averaged": checkpoint.n_averaged,
            "num_tensors": num_tensors,
            "num_elements": num_elements,
            "checkpoint_sha256": checkpoint.checkpoint_sha256,
            "checkpoint_byte_size": checkpoint.checkpoint_byte_size,
            "config_sha256": BIOEMU2_CONFIG_SHA256,
            "config_byte_size": BIOEMU2_CONFIG_BYTE_SIZE,
        }
        del checkpoint
        checkpoint = None

        features = build_chignolin_features(
            mode=mode,
            window_size=config.atoms_per_window_queries,
        )

        trunk_t0 = time.perf_counter()
        trunk = compute_trunk_embeddings(
            features, weights, config, num_steps_recycle=num_recycles
        )
        trunk_s = time.perf_counter() - trunk_t0

        static_t0 = time.perf_counter()
        static_context = compute_static_context(features, trunk, weights, config)
        static_s = time.perf_counter() - static_t0

        timings: dict[str, float] = {
            "load_s": load_s,
            "trunk_s": trunk_s,
            "static_s": static_s,
        }
        payload: dict[str, Any] = {
            "sequence": CHIGNOLIN_SEQUENCE,
            "num_tokens": features.num_tokens,
            "num_atoms": features.num_atoms,
            "num_atoms_padded": features.num_atoms_padded,
            "mode": mode,
            "method_feature": method_feature,
            "step_scale": step_scale,
            "num_samples": num_samples,
            "batch_size": resolved_batch_size,
            "seed": seed,
            "num_steps": num_steps,
            "num_recycles": num_recycles,
            "smoke_only": smoke_only,
            "compare_cpu": compare_cpu,
            "device": str(mx.default_device()),
            "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32"),
            "config": _config_summary(config),
            "checkpoint": ckpt_meta,
            "output_pdb": None,
            "output_npz": None,
        }

        if smoke_only:
            smoke_payload, step_active_bytes, peak_mlx_bytes = _run_smoke_checks(
                features_96=features,
                trunk_96=trunk,
                static_96=static_context,
                weights=weights,
                config=config,
                mode=mode,
                seed=seed,
                num_steps=num_steps,
                num_recycles=num_recycles,
                step_scale=step_scale,
                compare_cpu=compare_cpu,
            )
            trunk = None
            static_context = None
            timings["smoke_s"] = smoke_payload.pop("smoke_s")
            smoke_passed, smoke_failures, smoke_tolerances = _evaluate_smoke_gates(
                smoke_payload, compare_cpu=compare_cpu
            )
            smoke_payload["smoke_tolerances"] = smoke_tolerances
            smoke_payload["smoke_passed"] = smoke_passed
            smoke_payload["smoke_failures"] = smoke_failures
            if not smoke_passed:
                exit_code = 1
            payload["smoke"] = smoke_payload
        else:
            sample_t0 = time.perf_counter()
            if num_samples == 1 and batch_size is None:
                diag = run_edm_sampler(
                    features,
                    trunk,
                    static_context,
                    weights,
                    config,
                    num_samples=1,
                    seed=seed,
                    num_steps=num_steps,
                    step_scale=step_scale,
                    noise_scale=DEFAULT_NOISE_SCALE,
                    rho=DEFAULT_RHO,
                    gamma_0=DEFAULT_GAMMA_0,
                    gamma_min=DEFAULT_GAMMA_MIN,
                    alignment_reverse_diff=True,
                )
                coords_raw = np.asarray(diag.coords[:, : features.num_atoms], dtype=np.float64)
                step_active_bytes = list(diag.step_active_memory_bytes)
                peak_mlx_bytes = max(diag.peak_mlx_memory_bytes, int(mx.get_peak_memory()))
                del diag
                diag = None
            else:
                ensemble_diag = sample_bioemu2_ensemble(
                    features,
                    weights,
                    config,
                    total_samples=num_samples,
                    batch_size=resolved_batch_size,
                    mode=mode,
                    num_steps=num_steps,
                    num_recycles=num_recycles,
                    step_scale=step_scale,
                    noise_scale=DEFAULT_NOISE_SCALE,
                    rho=DEFAULT_RHO,
                    gamma_0=DEFAULT_GAMMA_0,
                    gamma_min=DEFAULT_GAMMA_MIN,
                    alignment_reverse_diff=True,
                    seed=seed,
                    trunk=trunk,
                    static_context=static_context,
                )
                coords_raw = np.asarray(
                    ensemble_diag.coords[:, : features.num_atoms], dtype=np.float64
                )
                step_active_bytes = list(ensemble_diag.step_active_memory_bytes)
                peak_mlx_bytes = max(
                    ensemble_diag.peak_mlx_memory_bytes, int(mx.get_peak_memory())
                )
                payload["chunk_sizes"] = list(ensemble_diag.chunk_sizes)
                del ensemble_diag
                ensemble_diag = None
            sample_s = time.perf_counter() - sample_t0
            timings["sample_s"] = sample_s

            coords_centered = coords_raw - coords_raw.mean(axis=1, keepdims=True)
            geometries = [
                evaluate_protein_geometry(features, coords_centered[idx])
                for idx in range(coords_centered.shape[0])
            ]
            payload["geometry"] = geometries[0]
            if coords_centered.shape[0] > 1:
                payload["ensemble_geometry"] = {
                    "num_samples": int(coords_centered.shape[0]),
                    "all_finite_count": sum(1 for g in geometries if g["all_finite"]),
                    "geometry_windows_passed_count": sum(
                        1 for g in geometries if g["geometry_windows_passed"]
                    ),
                }

            title = (
                f"BIOEMU2 MLX CHIGNOLIN MODE={mode.upper()} "
                f"SEED={seed} STEPS={num_steps}"
            )
            try:
                if coords_centered.shape[0] == 1:
                    written_path = write_heavy_atom_pdb(
                        output_path,
                        features,
                        coords_centered[0],
                        chain_id="A",
                        title=title,
                    )
                else:
                    written_path = write_multi_model_pdb(
                        output_path,
                        features,
                        coords_centered,
                        chain_id="A",
                        title=title,
                    )
                payload["output_pdb"] = str(written_path)
            except ValueError as error:
                payload["output_error"] = str(error)
                exit_code = 1

            if out_npz is not None:
                written_npz = _write_ensemble_npz(
                    out_npz,
                    features=features,
                    coords_centered=coords_centered,
                    mode=mode,
                    step_scale=step_scale,
                    seed=seed,
                    num_steps=num_steps,
                )
                payload["output_npz"] = str(written_npz)

        payload["timings"] = timings
        payload["peak_rss_mb"] = _peak_rss_mb()
        payload["peak_mlx_memory_mb"] = _bytes_to_mb(peak_mlx_bytes)
        payload["step_active_memory_mb"] = _summarize_memory_bytes(step_active_bytes)
        return payload, exit_code
    finally:
        del ensemble_diag, diag, static_context, trunk, weights, checkpoint


def run_demo(
    *,
    checkpoint_dir: Path,
    output_path: Path,
    seed: int,
    num_steps: int,
    num_recycles: int,
    mode: str,
    device: str,
    smoke_only: bool,
    compare_cpu: bool,
    num_samples: int = 1,
    batch_size: int | None = None,
    out_npz: Path | None = None,
) -> tuple[dict[str, Any], int]:
    """Configure device, run the scoped workflow, and report teardown memory."""
    total_t0 = time.perf_counter()
    mx.set_default_device(mx.cpu if device == "cpu" else mx.gpu)
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    payload: dict[str, Any] | None = None
    exit_code = 0
    try:
        payload, exit_code = _run_scoped(
            checkpoint_dir=checkpoint_dir,
            output_path=output_path,
            seed=seed,
            num_steps=num_steps,
            num_recycles=num_recycles,
            mode=mode,
            smoke_only=smoke_only,
            compare_cpu=compare_cpu,
            num_samples=num_samples,
            batch_size=batch_size,
            out_npz=out_npz,
        )
    finally:
        gc.collect()
        teardown_cache_bytes = int(release_mlx_memory())
        teardown_active_bytes = int(mx.get_active_memory())
        if payload is not None:
            payload["teardown_mlx_active_bytes"] = teardown_active_bytes
            payload["teardown_mlx_cache_bytes"] = teardown_cache_bytes
            if smoke_only and teardown_cache_bytes != 0:
                smoke = payload.get("smoke")
                if isinstance(smoke, dict):
                    smoke["smoke_passed"] = False
                    smoke.setdefault("smoke_failures", []).append(
                        f"teardown_mlx_cache_bytes != 0 ({teardown_cache_bytes})"
                    )
                exit_code = 1
            payload["timings"]["total_s"] = time.perf_counter() - total_t0
            payload["peak_rss_mb"] = max(payload["peak_rss_mb"], _peak_rss_mb())

    assert payload is not None
    return payload, exit_code


def _build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="BioEmu-2 MLX Chignolin sampling demo and Gate A smoke test."
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR,
        help="Directory containing config.yaml and checkpoint.ckpt.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PDB,
        help="Destination path for the centered 76-atom PDB in full sample mode.",
    )
    parser.add_argument(
        "--out-npz",
        type=Path,
        default=None,
        help="Optional destination path for saving sampled coordinates as an .npz archive.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for deterministic NumPy Gaussian noise draws.",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=200,
        help="Number of EDM reverse diffusion steps (must be >= 1).",
    )
    parser.add_argument(
        "--num-recycles",
        type=int,
        default=3,
        help="Number of trunk recycling steps after the initial pass.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1,
        help="Total number of independent conformations to sample (must be >= 1).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Maximum conformations generated per chunk (defaults to --num-samples).",
    )
    parser.add_argument(
        "--mode",
        choices=tuple(MODE_STEP_SCALES),
        default="structure",
        help="Inference mode (structure uses step_scale=1.5, equilibrium uses step_scale=1.0).",
    )
    parser.add_argument(
        "--device",
        choices=("gpu", "cpu"),
        default="gpu",
        help="Default MLX execution device.",
    )
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        help="Run Gate A real-weight smoke checks without writing a PDB.",
    )
    parser.add_argument(
        "--compare-cpu",
        action="store_true",
        help="Also compare trunk and one denoise step on CPU during --smoke-only.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, execute the demo or smoke test, and print JSON telemetry."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.num_steps < 1:
        parser.error("--num-steps must be >= 1.")
    if args.num_recycles < 0:
        parser.error("--num-recycles must be >= 0.")
    if args.num_samples < 1:
        parser.error("--num-samples must be >= 1.")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be >= 1.")
    if args.compare_cpu and not args.smoke_only:
        parser.error("--compare-cpu requires --smoke-only.")
    if args.compare_cpu and args.device != "gpu":
        parser.error("--compare-cpu requires --device gpu.")

    payload, exit_code = run_demo(
        checkpoint_dir=args.checkpoint_dir,
        output_path=args.output,
        seed=args.seed,
        num_steps=args.num_steps,
        num_recycles=args.num_recycles,
        mode=args.mode,
        device=args.device,
        smoke_only=args.smoke_only,
        compare_cpu=args.compare_cpu,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        out_npz=args.out_npz,
    )
    print(json.dumps(payload, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
