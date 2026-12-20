"""Predefined, zero-post-selection paired-window DHFR NPT audit script.

Reuses statistical estimators, loaders, and reporting helpers from
``scripts/analyze_dhfr_npt_stats.py`` without duplicating math. Runs strictly
on CPU with NumPy and the Python standard library. It never imports MLX,
OpenMM, Torch, or Metal APIs and never modifies frozen protocols, thresholds,
docs, or input archives.

Predefined evaluation windows (frozen, never adjusted post hoc):
  - ``w_25_50``:  ``(25, 50] ps``   (steps ``25025..50000``, inclusive)
  - ``w_50_100``: ``(50, 100] ps``  (steps ``50025..100000``, inclusive)
  - ``w_50_75``:  ``(50, 75] ps``   (steps ``50025..75000``, inclusive)
  - ``w_75_100``: ``(75, 100] ps``  (steps ``75025..100000``, inclusive)

Paired mode audits:
  1. ``seed-7`` vs ``seed-19`` on common window ``(25, 50] ps``.
  2. ``seed-19`` held-out window ``(50, 100] ps``.
  3. ``seed-19`` equal sub-windows ``(50, 75] ps`` and ``(75, 100] ps``.

Single-seed mode validates the same predefined windows on one seed directory
(marking uncovered windows as ``insufficient_data`` rather than truncating).

Example usage::

    MLX_ATOMISTIC_DEVICE=cpu uv run --no-sync python scripts/analyze_dhfr_paired_windows.py \
        --seed7-dir /path/to/seed-7 \
        --seed19-dir /path/to/seed-19 \
        --out-dir results/dhfr-paired-window-audit

    MLX_ATOMISTIC_DEVICE=cpu uv run --no-sync python scripts/analyze_dhfr_paired_windows.py \
        --single-seed-dir /path/to/seed-7 \
        --out-dir results/dhfr-single-seed-audit
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scripts import analyze_dhfr_npt_stats as npt_stats
except ImportError:  # pragma: no cover - direct `python scripts/...` execution path.
    import analyze_dhfr_npt_stats as npt_stats  # type: ignore[no-redef]

SCHEMA = "mlx-atomistic.dhfr-paired-window-audit.v1"
SINGLE_SEED_SCHEMA = "mlx-atomistic.dhfr-single-seed-window-audit.v1"

ENGINES = ("mlx", "openmm")

PRIMARY_THERMO_OBSERVABLES = (
    "volume_angstrom3",
    "density_g_cm3",
    "potential_energy_kj_mol",
    "pressure_bar",
)

DIRECTIONAL_PRESSURE_OBSERVABLES = (
    "pressure_xx_bar",
    "pressure_yy_bar",
    "pressure_zz_bar",
)

SHAPE_OBSERVABLES = (
    "lx_angstrom",
    "ly_angstrom",
    "lz_angstrom",
    "aspect_lx_ly",
    "aspect_lx_lz",
    "aspect_ly_lz",
)

CONSTRAINT_OBSERVABLES = ("constraint_error_angstrom",)

VELOCITY_DEPENDENT_OBSERVABLES = (
    "temperature_K",
    "kinetic_energy_kj_mol",
    "total_energy_kj_mol",
)

AUDITED_OBSERVABLES = (
    *PRIMARY_THERMO_OBSERVABLES,
    *SHAPE_OBSERVABLES,
    *DIRECTIONAL_PRESSURE_OBSERVABLES,
    *CONSTRAINT_OBSERVABLES,
    *VELOCITY_DEPENDENT_OBSERVABLES,
)

# Descriptive adaptation reference band matching MLX _adapt_anisotropic_volume_step
# and standard anisotropic MC barostat tuning. NOT a pass/fail gate.
BAROSTAT_ADAPTATION_BAND = (0.25, 0.75)
MIN_BAROSTAT_WINDOW_ATTEMPTS = 40
MIN_BAROSTAT_QUARTER_ATTEMPTS = 10
MIN_ACCEPTED_FOR_STEP_RATIO = 10
STEP_RATIO_SHIFT_BOUNDS = (0.5, 2.0)

SHARED_START_STRUCTURE_CAVEAT = (
    "Compared trajectories share the same prepared starting structure and differ only in "
    "RNG streams (or engine implementation, integrator, and virial/barostat details). "
    "Never call two engines on the same starting structure, or un-decorrelated seeds "
    "sharing that starting structure, independent equilibrium replicas."
)

ADJACENT_SUBWINDOW_CAVEAT = (
    "Sub-windows (50, 75] ps and (75, 100] ps are adjacent temporal slices of one "
    "trajectory. They share boundary correlation, so combined SE values computed from "
    "separate half-window SEs are descriptive approximations rather than formal tests "
    "of independent draws."
)

SHAPE_STATIONARITY_CAVEAT = (
    "Box lengths (Lx, Ly, Lz) and aspect ratios (Lx/Ly, Lx/Lz, Ly/Lz) are audited "
    "descriptively for slow drift, low N_eff, and missing blocking plateaus. Under an "
    "anisotropic barostat on a solvated system, cell shape can diffuse slowly without "
    "preventing bulk scalar sampling, so shape stationarity is NOT declared a universal "
    "liquid requirement."
)

BAROSTAT_ADAPTATION_CAVEAT = (
    "Internal proposal volume_step values are not persisted in scalars.npz or "
    "trajectory.npz, so accepted |dV|/V and |dL|/L quantiles act only as empirical "
    "proxies for step-size adaptation. Rejected-proposal axis selection is also unlogged, "
    "so per-axis change rates divide by total scheduled attempts rather than per-axis "
    "attempts. The [0.25, 0.75] acceptance band is a descriptive adaptation indicator "
    "and not a pass/fail gate."
)

ZERO_POST_SELECTION_NOTE = (
    "Window boundaries are frozen constants defined before reading seed-19 outputs. "
    "MSER-raw and MSER-5 outputs inside each window are strictly descriptive and never "
    "shift or re-slice evaluation bounds. insufficient_data is a valid outcome, no "
    "margin is relaxed, and wide error bars never produce a pass."
)


@dataclass(frozen=True)
class WindowSpec:
    """Frozen step and time boundaries for a predefined audit window."""

    key: str
    label: str
    step_min_inclusive: int
    step_max_inclusive: int
    time_start_exclusive_ps: float
    time_end_inclusive_ps: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize window specification to a plain JSON-safe dictionary."""
        return {
            "key": self.key,
            "label": self.label,
            "step_min_inclusive": self.step_min_inclusive,
            "step_max_inclusive": self.step_max_inclusive,
            "time_start_exclusive_ps": self.time_start_exclusive_ps,
            "time_end_inclusive_ps": self.time_end_inclusive_ps,
        }


WINDOW_25_50 = WindowSpec(
    key="w_25_50",
    label="(25, 50] ps",
    step_min_inclusive=25025,
    step_max_inclusive=50000,
    time_start_exclusive_ps=25.0,
    time_end_inclusive_ps=50.0,
)
WINDOW_50_100 = WindowSpec(
    key="w_50_100",
    label="(50, 100] ps",
    step_min_inclusive=50025,
    step_max_inclusive=100000,
    time_start_exclusive_ps=50.0,
    time_end_inclusive_ps=100.0,
)
WINDOW_50_75 = WindowSpec(
    key="w_50_75",
    label="(50, 75] ps",
    step_min_inclusive=50025,
    step_max_inclusive=75000,
    time_start_exclusive_ps=50.0,
    time_end_inclusive_ps=75.0,
)
WINDOW_75_100 = WindowSpec(
    key="w_75_100",
    label="(75, 100] ps",
    step_min_inclusive=75025,
    step_max_inclusive=100000,
    time_start_exclusive_ps=75.0,
    time_end_inclusive_ps=100.0,
)

PREDEFINED_WINDOWS: tuple[WindowSpec, ...] = (
    WINDOW_25_50,
    WINDOW_50_100,
    WINDOW_50_75,
    WINDOW_75_100,
)


def _standard_caveats() -> dict[str, str]:
    """Return all mandatory scientific caveats for audit payloads."""
    return {
        "velocity_convention": npt_stats.VELOCITY_CONVENTION_CAVEAT,
        "shared_start_structure_and_rng": SHARED_START_STRUCTURE_CAVEAT,
        "adjacent_subwindows": ADJACENT_SUBWINDOW_CAVEAT,
        "shape_stationarity": SHAPE_STATIONARITY_CAVEAT,
        "barostat_adaptation": BAROSTAT_ADAPTATION_CAVEAT,
        "kappa_T": npt_stats.KAPPA_T_CAVEAT,
        "conformational_equilibrium": npt_stats.CONFORMATIONAL_EQUILIBRIUM_CAVEAT,
        "guardrails": f"{npt_stats.GUARDRAIL_NOTE} {ZERO_POST_SELECTION_NOTE}",
    }


def _policy_flags() -> dict[str, Any]:
    """Return mandatory non-gating governance flags included in every report."""
    return {
        "formal_pass_fail": False,
        "density_margin_applied": False,
        "relaxed_margins_applied": False,
        "bulk_water_compressibility_certified": False,
        "shape_stationarity_is_universal_liquid_requirement": False,
        "zero_post_selection": True,
        "predefined_window_bounds": [w.to_dict() for w in PREDEFINED_WINDOWS],
    }


def load_engine_dir(
    engine_dir: Path,
    *,
    engine: str | None = None,
    prefer_format: str = "auto",
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Load one engine directory supporting both ``trajectory.npz`` and ``scalars.npz``.

    Args:
        engine_dir: Directory containing ``scalars.npz`` and/or ``trajectory.npz``
            plus optional ``report.json`` and ``post_discard.npz``.
        engine: Optional explicit engine label (``"mlx"`` or ``"openmm"``).
        prefer_format: One of ``"auto"`` (prefers ``trajectory.npz`` when present,
            matching ``analyze_dhfr_npt_stats.py``), ``"trajectory"``, or ``"scalars"``.
        verify_hashes: If True and ``report.json`` lists the loaded archive, verify
            its byte size and SHA-256 digest.

    Returns:
        Normalized dataset dictionary from ``analyze_dhfr_npt_stats``.

    Raises:
        FileNotFoundError: If the requested archive is missing.
        ValueError: If ``prefer_format`` is invalid.
    """
    if prefer_format not in ("auto", "trajectory", "scalars"):
        raise ValueError(
            f"prefer_format must be 'auto', 'trajectory', or 'scalars', got {prefer_format!r}"
        )
    engine_dir = Path(engine_dir)
    if not engine_dir.is_dir():
        raise FileNotFoundError(engine_dir)

    rep_path = engine_dir / "report.json"
    rep_meta = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else None
    pd_path = engine_dir / "post_discard.npz"
    traj_path = engine_dir / "trajectory.npz"
    scalars_path = engine_dir / "scalars.npz"

    if prefer_format == "trajectory":
        use_traj = True
        if not traj_path.is_file():
            raise FileNotFoundError(f"trajectory.npz not found under {engine_dir}")
    elif prefer_format == "scalars":
        use_traj = False
        if not scalars_path.is_file():
            raise FileNotFoundError(f"scalars.npz not found under {engine_dir}")
    elif traj_path.is_file():
        use_traj = True
    elif scalars_path.is_file():
        use_traj = False
    else:
        raise FileNotFoundError(
            f"neither trajectory.npz nor scalars.npz found under {engine_dir}"
        )

    if use_traj:
        return npt_stats.load_dhfr_trajectory_npz(
            traj_path,
            engine=engine,
            report=rep_meta,
            post_discard_path=pd_path if pd_path.is_file() else None,
            verify_hashes=verify_hashes,
        )
    return npt_stats.load_dhfr_scalars_npz(
        scalars_path,
        engine=engine,
        report=rep_meta,
        verify_hashes=verify_hashes,
    )


def _align_post_discard_override(
    dataset: Mapping[str, Any],
    kept_steps: np.ndarray,
) -> tuple[np.ndarray | None, str | None]:
    """Return constraint errors aligned exactly to ``kept_steps`` from ``post_discard.npz``."""
    pd_steps = dataset.get("post_discard_override_steps")
    pd_series = dataset.get("post_discard_override_series") or {}
    override = pd_series.get("constraint_error_angstrom")
    if pd_steps is None or override is None:
        return None, None
    pd_steps_arr = np.asarray(pd_steps, dtype=np.int64)
    if pd_steps_arr.size != override.size or pd_steps_arr.size == 0:
        return None, None
    if np.any(np.diff(pd_steps_arr) <= 0):
        return None, None
    idx = np.searchsorted(pd_steps_arr, kept_steps)
    if np.any(idx >= pd_steps_arr.size):
        return None, None
    if not np.array_equal(pd_steps_arr[idx], kept_steps):
        return None, None
    return np.asarray(override[idx], dtype=np.float64), "post_discard.npz_aligned_window"


def _rate_band_label(rate: float) -> str:
    """Classify an acceptance rate relative to the descriptive [0.25, 0.75] band."""
    lo, hi = BAROSTAT_ADAPTATION_BAND
    if rate < lo:
        return "below_0.25"
    if rate > hi:
        return "above_0.75"
    return "within_0.25_0.75"


def _two_proportion_z(k1: int, n1: int, k2: int, n2: int) -> tuple[float | None, float | None]:
    """Compute a pooled two-proportion z-score and two-sided normal p-value."""
    if n1 <= 0 or n2 <= 0:
        return None, None
    p1 = k1 / n1
    p2 = k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    denom = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    if denom <= 0.0:
        return (0.0, 1.0) if p1 == p2 else (None, None)
    z = (p2 - p1) / denom
    return float(z), npt_stats._normal_two_sided_p(z)


def _step_size_quantiles(values: np.ndarray) -> dict[str, float | None]:
    """Summarize positive move magnitudes using median, p95, and max."""
    if values.size == 0:
        return {"median": None, "p95": None, "max": None}
    return {
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
    }


def _audit_barostat_transitions(
    dataset: Mapping[str, Any],
    *,
    transition_mask: np.ndarray,
    full_window_report: Mapping[str, Any],
) -> dict[str, Any]:
    """Audit barostat acceptance and empirical step-size adaptation proxies."""
    cell_changes = dataset.get("cell_changes")
    base_acceptance = full_window_report.get("barostat_acceptance")
    if not cell_changes:
        return {
            "available": False,
            "reason": "no_cell_change_data",
            "proposal_step_size_logged": False,
            "adaptation_status": "insufficient_data",
            "caveat": BAROSTAT_ADAPTATION_CAVEAT,
        }

    counter_audit = {
        "acceptance_method": cell_changes.get("acceptance_method"),
        "cadence_matched": bool(cell_changes.get("cadence_matched")),
        "barostat_interval": cell_changes.get("barostat_interval"),
        "metadata_barostat_attempts": cell_changes.get("metadata_barostat_attempts"),
        "metadata_barostat_accepted": cell_changes.get("metadata_barostat_accepted"),
        "has_barostat_accepted": cell_changes.get("has_barostat_accepted"),
        "barostat_accepted_counter_available": (
            cell_changes.get("metadata_barostat_accepted") is not None
        ),
        "barostat_observed_cell_changes_final": cell_changes.get(
            "barostat_observed_cell_changes_final"
        ),
        "observed_vs_array_match": cell_changes.get("observed_vs_array_match"),
        "observed_vs_metadata_accepted_match": cell_changes.get(
            "observed_vs_metadata_accepted_match"
        ),
    }

    if not base_acceptance or not base_acceptance.get("available"):
        return {
            "available": False,
            "reason": (
                base_acceptance.get("reason")
                if isinstance(base_acceptance, Mapping)
                else "acceptance_unavailable"
            ),
            "proposal_step_size_logged": False,
            "counter_audit": counter_audit,
            "adaptation_status": "insufficient_data",
            "caveat": BAROSTAT_ADAPTATION_CAVEAT,
        }

    any_changed = np.asarray(cell_changes["any"], dtype=bool)[transition_mask]
    axes_raw = cell_changes["axes"]
    axis_changed = {
        ax: np.asarray(axes_raw[ax], dtype=bool)[transition_mask] for ax in ("x", "y", "z")
    }
    n_attempts = int(any_changed.size)
    n_accepted = int(np.count_nonzero(any_changed))

    n_axes_per_step = (
        axis_changed["x"].astype(np.int64)
        + axis_changed["y"].astype(np.int64)
        + axis_changed["z"].astype(np.int64)
    )
    axes_changed_histogram = {
        str(count): int(np.count_nonzero(n_axes_per_step == count)) for count in range(4)
    }

    series = dataset["series"]
    vol = np.asarray(series["volume_angstrom3"], dtype=np.float64)
    abs_dv = np.abs(np.diff(vol))[transition_mask]
    rel_dv = abs_dv / vol[:-1][transition_mask]

    axis_abs_dl: dict[str, np.ndarray] = {}
    axis_rel_dl: dict[str, np.ndarray] = {}
    for ax in ("x", "y", "z"):
        key = f"l{ax}_angstrom"
        if key in series:
            arr = np.asarray(series[key], dtype=np.float64)
            dl = np.abs(np.diff(arr))[transition_mask]
            axis_abs_dl[ax] = dl
            axis_rel_dl[ax] = dl / arr[:-1][transition_mask]

    steps = np.asarray(dataset["steps"], dtype=np.int64)
    t_starts = steps[:-1][transition_mask]
    t_ends = steps[1:][transition_mask]
    time_ps = dataset.get("time_ps")
    t_end_times = (
        np.asarray(time_ps, dtype=np.float64)[1:][transition_mask]
        if time_ps is not None
        else None
    )

    overall_base = base_acceptance["overall"]
    quarters_out: list[dict[str, Any]] = []
    idx_chunks = np.array_split(np.arange(n_attempts), 4)
    for q_idx, idx in enumerate(idx_chunks, start=1):
        if idx.size == 0:
            continue
        q_mask = any_changed[idx]
        q_n = int(idx.size)
        q_acc = int(np.count_nonzero(q_mask))
        q_rate = float(q_acc / q_n)
        q_abs_dv = abs_dv[idx][q_mask]
        q_rel_dv = rel_dv[idx][q_mask]
        q_entry: dict[str, Any] = {
            "quarter": q_idx,
            "attempts": q_n,
            "accepted": q_acc,
            "acceptance_rate": q_rate,
            "wilson_95_ci": npt_stats._wilson_ci(q_acc, q_n),
            "rate_relative_to_band": _rate_band_label(q_rate),
            "step_start_exclusive": int(t_starts[idx[0]]),
            "step_end_inclusive": int(t_ends[idx[-1]]),
            "accepted_abs_dv_angstrom3": _step_size_quantiles(q_abs_dv),
            "accepted_rel_abs_dv": _step_size_quantiles(q_rel_dv),
        }
        if t_end_times is not None:
            q_entry["time_end_ps"] = float(t_end_times[idx[-1]])
        quarters_out.append(q_entry)

    per_axis_summary: dict[str, Any] = {}
    for ax in ("x", "y", "z"):
        ax_mask = axis_changed[ax]
        ax_count = int(np.count_nonzero(ax_mask))
        ax_info: dict[str, Any] = {
            "changed_count": ax_count,
            "share_of_total_attempts": float(ax_count / n_attempts) if n_attempts else None,
            "share_of_accepted_moves": float(ax_count / n_accepted) if n_accepted else None,
            "denominator_note": (
                "selected_axis_not_logged_for_rejections_so_share_of_total_attempts_"
                "is_not_per_axis_acceptance_rate"
            ),
            "quarter_counts": [
                {
                    "quarter": q_idx,
                    "attempts_total": int(idx.size),
                    "changed_count": int(np.count_nonzero(ax_mask[idx])),
                    "share_of_total_attempts": float(np.count_nonzero(ax_mask[idx]) / idx.size),
                }
                for q_idx, idx in enumerate(idx_chunks, start=1)
                if idx.size > 0
            ],
        }
        if ax in axis_abs_dl:
            ax_info["accepted_abs_dl_angstrom"] = _step_size_quantiles(axis_abs_dl[ax][ax_mask])
            ax_info["accepted_rel_abs_dl"] = _step_size_quantiles(axis_rel_dl[ax][ax_mask])
        per_axis_summary[ax] = ax_info

    quarters_outside_band = [
        q["quarter"] for q in quarters_out if q["rate_relative_to_band"] != "within_0.25_0.75"
    ]
    q1_vs_q4: dict[str, Any] = {"available": False}
    ratio_shifted = False
    z_shifted = False
    if len(quarters_out) == 4:
        q1, q4 = quarters_out[0], quarters_out[3]
        z_14, p_14 = _two_proportion_z(
            q1["accepted"], q1["attempts"], q4["accepted"], q4["attempts"]
        )
        m1 = q1["accepted_rel_abs_dv"]["median"]
        m4 = q4["accepted_rel_abs_dv"]["median"]
        med_ratio = (
            float(m4 / m1) if (m1 is not None and m4 is not None and m1 > 0.0) else None
        )
        if z_14 is not None and abs(z_14) >= npt_stats.DRIFT_Z_FLAG_THRESHOLD:
            z_shifted = True
        if (
            med_ratio is not None
            and q1["accepted"] >= MIN_ACCEPTED_FOR_STEP_RATIO
            and q4["accepted"] >= MIN_ACCEPTED_FOR_STEP_RATIO
            and not (STEP_RATIO_SHIFT_BOUNDS[0] <= med_ratio <= STEP_RATIO_SHIFT_BOUNDS[1])
        ):
            ratio_shifted = True
        q1_vs_q4 = {
            "available": True,
            "q1_acceptance_rate": q1["acceptance_rate"],
            "q4_acceptance_rate": q4["acceptance_rate"],
            "q4_minus_q1_rate": float(q4["acceptance_rate"] - q1["acceptance_rate"]),
            "two_proportion_z": z_14,
            "approx_two_sided_p": p_14,
            "q1_median_rel_abs_dv": m1,
            "q4_median_rel_abs_dv": m4,
            "q4_over_q1_median_rel_abs_dv_ratio": med_ratio,
            "median_step_ratio_outside_0.5_2.0": ratio_shifted,
        }

    enough_data = (
        n_attempts >= MIN_BAROSTAT_WINDOW_ATTEMPTS
        and len(quarters_out) == 4
        and all(q["attempts"] >= MIN_BAROSTAT_QUARTER_ATTEMPTS for q in quarters_out)
    )
    if not enough_data:
        adaptation_status = "insufficient_data"
    elif quarters_outside_band or z_shifted or ratio_shifted:
        adaptation_status = "adaptation_activity_flagged"
    else:
        adaptation_status = "no_strong_adaptation_shift_observed"

    overall_rate = float(n_accepted / n_attempts) if n_attempts else None
    return {
        "available": True,
        "proposal_step_size_logged": False,
        "adaptation_reference_band": list(BAROSTAT_ADAPTATION_BAND),
        "adaptation_status": adaptation_status,
        "formal_pass_fail": False,
        "counter_audit": counter_audit,
        "overall": {
            "attempts": overall_base["attempts"],
            "accepted": overall_base["accepted"],
            "acceptance_rate": overall_rate,
            "wilson_95_ci": overall_base["wilson_95_ci"],
            "rate_relative_to_band": (
                None if overall_rate is None else _rate_band_label(overall_rate)
            ),
            "accepted_abs_dv_angstrom3": _step_size_quantiles(abs_dv[any_changed]),
            "accepted_rel_abs_dv": _step_size_quantiles(rel_dv[any_changed]),
        },
        "axes_changed_per_transition_histogram": axes_changed_histogram,
        "quarters": quarters_out,
        "quarters_outside_reference_band": quarters_outside_band,
        "q1_vs_q4": q1_vs_q4,
        "per_axis": per_axis_summary,
        "caveat": BAROSTAT_ADAPTATION_CAVEAT,
    }


def _summarize_group_status(
    observables: Mapping[str, Any],
    keys: Sequence[str],
    *,
    shape_group: bool = False,
) -> dict[str, Any]:
    """Summarize diagnostic statuses for a named group of observables."""
    present = [k for k in keys if k in observables]
    if not present:
        return {"status": "unavailable", "present_keys": [], "statuses": {}}
    statuses = {k: observables[k]["diagnostics"]["sampling_status"] for k in present}
    insufficient = [k for k, s in statuses.items() if s.startswith("insufficient")]
    marginal = [k for k, s in statuses.items() if s == "marginal"]
    if shape_group:
        if any(statuses[k] == "insufficient_nonstationary" for k in insufficient):
            agg = "shape_nonstationarity_or_diffusion_flagged"
        elif insufficient:
            agg = "insufficient_data"
        elif marginal:
            agg = "marginal_shape_sampling"
        else:
            agg = "no_clear_shift_observed"
        return {
            "status": agg,
            "present_keys": present,
            "statuses": statuses,
            "shape_stationarity_is_universal_liquid_requirement": False,
            "caveat": SHAPE_STATIONARITY_CAVEAT,
        }
    if insufficient:
        agg = "insufficient_data"
    elif marginal:
        agg = "marginal_sampling"
    else:
        agg = "adequate_for_mean_se_only"
    return {"status": agg, "present_keys": present, "statuses": statuses}


def _audit_directional_pressure(observables: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize isotropic and directional pressure means and anisotropy spread."""
    diag_present = [k for k in DIRECTIONAL_PRESSURE_OBSERVABLES if k in observables]
    out: dict[str, Any] = {
        "diagonal_pressure_available": len(diag_present) == 3,
        "isotropic_pressure_available": "pressure_bar" in observables,
    }
    if "pressure_bar" in observables:
        iso = observables["pressure_bar"]
        out["isotropic_mean_bar"] = iso["summary"]["mean"]
        out["isotropic_geyer_se_bar"] = iso["geyer_ips"].get("se_mean")
        out["isotropic_sampling_status"] = iso["diagnostics"]["sampling_status"]
    if len(diag_present) == 3:
        means = {k: observables[k]["summary"]["mean"] for k in diag_present}
        out["diagonal_means_bar"] = means
        out["mean_anisotropy_range_bar"] = float(max(means.values()) - min(means.values()))
        if "pressure_bar" in observables:
            diag_avg = float(np.mean(list(means.values())))
            out["isotropic_minus_diag_mean_bar"] = float(
                observables["pressure_bar"]["summary"]["mean"] - diag_avg
            )
    if "pressure_anisotropy_spread_bar" in observables:
        out["instantaneous_spread_mean_bar"] = observables["pressure_anisotropy_spread_bar"][
            "summary"
        ]["mean"]
    return out


def _extract_raw_series_for_window(
    dataset: Mapping[str, Any],
    window: WindowSpec,
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
    """Slice a dataset strictly to a predefined window with zero post-selection."""
    steps = np.asarray(dataset["steps"], dtype=np.int64)
    if steps.size < 2 or np.any(np.diff(steps) <= 0):
        return (
            {
                "available": False,
                "status": "insufficient_data",
                "reason": "non_monotonic_or_too_short_steps",
                "window": window.to_dict(),
                "formal_pass_fail": False,
            },
            None,
        )

    keep = (steps >= window.step_min_inclusive) & (steps <= window.step_max_inclusive)
    kept_idx = np.flatnonzero(keep)
    actual_range = [int(steps[0]), int(steps[-1])]
    if kept_idx.size < 4:
        return (
            {
                "available": False,
                "status": "insufficient_data",
                "reason": "window_out_of_range",
                "window": window.to_dict(),
                "actual_dataset_step_range": actual_range,
                "matched_samples": int(kept_idx.size),
                "formal_pass_fail": False,
            },
            None,
        )
    kept_steps = steps[keep]
    if np.unique(np.diff(kept_steps)).size != 1:
        raise ValueError(f"non-uniform step stride inside predefined window {window.label}")
    if (
        int(kept_steps[0]) != window.step_min_inclusive
        or int(kept_steps[-1]) != window.step_max_inclusive
    ):
        return (
            {
                "available": False,
                "status": "insufficient_data",
                "reason": "incomplete_window_bounds",
                "window": window.to_dict(),
                "actual_dataset_step_range": actual_range,
                "matched_step_range": [int(kept_steps[0]), int(kept_steps[-1])],
                "matched_samples": int(kept_steps.size),
                "formal_pass_fail": False,
            },
            None,
        )

    time_ps = dataset.get("time_ps")
    kept_time = np.asarray(time_ps, dtype=np.float64)[keep] if time_ps is not None else None
    if kept_time is not None and (
        kept_time[0] <= window.time_start_exclusive_ps
        or abs(float(kept_time[-1]) - window.time_end_inclusive_ps) > 1e-6
    ):
        return (
            {
                "available": False,
                "status": "insufficient_data",
                "reason": "time_bounds_mismatch",
                "window": window.to_dict(),
                "matched_time_range_ps": [float(kept_time[0]), float(kept_time[-1])],
                "formal_pass_fail": False,
            },
            None,
        )

    raw_series: dict[str, np.ndarray] = {
        key: np.asarray(arr, dtype=np.float64)[keep] for key, arr in dataset["series"].items()
    }
    constraint_prov = dataset.get("constraint_provenance")
    if "constraint_error_angstrom" not in raw_series:
        aligned_c, aligned_prov = _align_post_discard_override(dataset, kept_steps)
        if aligned_c is not None:
            raw_series["constraint_error_angstrom"] = aligned_c
            constraint_prov = aligned_prov

    t_keep = (steps[1:] >= window.step_min_inclusive) & (steps[1:] <= window.step_max_inclusive)
    first_transition_included = bool(kept_idx[0] > 0)

    slice_meta = {
        "available": True,
        "window": window.to_dict(),
        "kept_steps": kept_steps,
        "kept_time_ps": kept_time,
        "transition_mask": t_keep,
        "first_transition_included": first_transition_included,
        "constraint_provenance": constraint_prov,
    }
    return slice_meta, raw_series


def audit_predefined_window(
    dataset: Mapping[str, Any],
    window: WindowSpec,
    *,
    min_blocks: int = 4,
    sokal_c: float = 5.0,
    mser_batch: int = 5,
    geweke_first: float = 0.1,
    geweke_last: float = 0.5,
    block_target_per_half: int = 4,
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
    """Audit one engine dataset on a frozen predefined window.

    Args:
        dataset: Normalized dataset dictionary from :func:`load_engine_dir`.
        window: Frozen :class:`WindowSpec` entry from ``PREDEFINED_WINDOWS``.
        min_blocks: Minimum block count for Flyvbjerg-Petersen levels.
        sokal_c: Windowing multiplier for Sokal automatic windowing.
        mser_batch: Batch size for descriptive MSER-b (never alters bounds).
        geweke_first: Leading window fraction for Geweke z-score.
        geweke_last: Trailing window fraction for Geweke z-score.
        block_target_per_half: Target sub-blocks per half for half-window block SE.

    Returns:
        Tuple of ``(window_audit_report, sliced_series_map_or_None)``.
    """
    slice_meta, raw_series = _extract_raw_series_for_window(dataset, window)
    if not slice_meta["available"] or raw_series is None:
        return slice_meta, None

    steps = np.asarray(dataset["steps"], dtype=np.int64)
    time_ps = dataset.get("time_ps")
    t_mask = slice_meta["transition_mask"]
    cell_changes = dataset.get("cell_changes")
    win_change = np.asarray(cell_changes["any"], dtype=bool)[t_mask] if cell_changes else None
    win_axes = (
        {ax: np.asarray(mask, dtype=bool)[t_mask] for ax, mask in cell_changes["axes"].items()}
        if cell_changes
        else None
    )
    cadence_matched = bool(cell_changes["cadence_matched"]) if cell_changes else False

    win_report = npt_stats._analyze_window(
        raw_series,
        steps=slice_meta["kept_steps"],
        time_ps=slice_meta["kept_time_ps"],
        target_temperature_K=dataset.get("target_temperature_K"),
        cell_change_mask=win_change,
        axis_change_masks=win_axes,
        transition_start_steps=steps[:-1][t_mask] if cell_changes else None,
        transition_end_steps=steps[1:][t_mask] if cell_changes else None,
        transition_end_times_ps=(
            np.asarray(time_ps, dtype=np.float64)[1:][t_mask]
            if (cell_changes and time_ps is not None)
            else None
        ),
        cadence_matched_acceptance=cadence_matched,
        min_blocks=min_blocks,
        sokal_c=sokal_c,
        mser_batch=mser_batch,
        geweke_first=geweke_first,
        geweke_last=geweke_last,
        block_target_per_half=block_target_per_half,
    )
    barostat_audit = _audit_barostat_transitions(
        dataset, transition_mask=t_mask, full_window_report=win_report
    )
    observables = win_report["observables"]
    primary_group = _summarize_group_status(observables, PRIMARY_THERMO_OBSERVABLES)
    shape_group = _summarize_group_status(observables, SHAPE_OBSERVABLES, shape_group=True)
    pdiag_group = _summarize_group_status(observables, DIRECTIONAL_PRESSURE_OBSERVABLES)
    constraint_group = _summarize_group_status(observables, CONSTRAINT_OBSERVABLES)

    report = {
        "available": True,
        "window": window.to_dict(),
        "engine": dataset.get("engine"),
        "seed": dataset.get("seed"),
        "source_kind": dataset.get("source_kind"),
        "source_path": dataset.get("source_path"),
        "velocity_convention": dataset.get("velocity_convention"),
        "constraint_provenance": slice_meta["constraint_provenance"],
        "first_transition_included": slice_meta["first_transition_included"],
        "n_samples": win_report["n_samples"],
        "first_step": win_report["first_step"],
        "last_step": win_report["last_step"],
        "first_time_ps": win_report["first_time_ps"],
        "last_time_ps": win_report["last_time_ps"],
        "status": primary_group["status"],
        "primary_thermodynamic_group": primary_group,
        "shape_group": shape_group,
        "directional_pressure_group": pdiag_group,
        "directional_pressure_summary": _audit_directional_pressure(observables),
        "constraint_group": constraint_group,
        "mser_post_selection_note": (
            "MSER-raw and MSER-5 inside this window are diagnostic-only and never alter "
            "the predefined window bounds."
        ),
        "formal_pass_fail": False,
        "shape_stationarity_is_universal_liquid_requirement": False,
        "observables": observables,
        "apparent_kappa_T": win_report["apparent_kappa_T"],
        "aspect_ratio_summary": win_report["aspect_ratio_summary"],
        "barostat_acceptance_and_adaptation": barostat_audit,
        "correlations": win_report["correlations"],
    }
    return report, raw_series


def audit_full_trajectory_barostat_context(dataset: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize quarter-by-quarter barostat acceptance and adaptation across the full run.

    Marked explicitly as context only rather than an evaluation window so readers
    can see Q1 proposal-step adaptation without introducing post-selection.
    """
    steps = np.asarray(dataset["steps"], dtype=np.int64)
    cell_changes = dataset.get("cell_changes")
    if not cell_changes or steps.size < 2:
        return {
            "scope": "context_only_not_evaluation_window",
            "available": False,
            "reason": "no_cell_change_data",
            "formal_pass_fail": False,
        }
    t_mask = np.ones(steps.size - 1, dtype=bool)
    time_ps = dataset.get("time_ps")
    t_starts = steps[:-1]
    t_ends = steps[1:]
    t_end_times = np.asarray(time_ps, dtype=np.float64)[1:] if time_ps is not None else None
    if cell_changes.get("cadence_matched"):
        overall = npt_stats._quarter_acceptance(
            np.asarray(cell_changes["any"], dtype=bool),
            transition_start_steps=t_starts,
            transition_end_steps=t_ends,
            transition_end_times_ps=t_end_times,
        )
        base_acceptance: dict[str, Any] = {"available": True, "overall": overall}
    else:
        base_acceptance = {"available": False, "reason": "sample_and_barostat_cadence_mismatch"}

    audit = _audit_barostat_transitions(
        dataset,
        transition_mask=t_mask,
        full_window_report={"barostat_acceptance": base_acceptance},
    )
    audit["scope"] = "context_only_not_evaluation_window"
    audit["step_range"] = [int(steps[0]), int(steps[-1])]
    audit["time_range_ps"] = (
        None if time_ps is None else [float(time_ps[0]), float(time_ps[-1])]
    )
    return audit


def _blocking_se_and_plateau(obs_report: Mapping[str, Any]) -> tuple[float | None, bool]:
    """Return Flyvbjerg-Petersen plateau SE (or max-level lower bound) and plateau flag."""
    blk = obs_report.get("blocking") or {}
    plateau = bool(blk.get("plateau_observed"))
    se = blk.get("plateau_se") if plateau else blk.get("max_level_se")
    return (None if se is None else float(se)), plateau


def _collect_insufficient_reasons(prefix: str, obs_report: Mapping[str, Any]) -> list[str]:
    """Collect explicit reasons why a single series lacks sufficiency for z-inference."""
    reasons: list[str] = []
    status = obs_report["diagnostics"]["sampling_status"]
    if not status.startswith("insufficient"):
        return reasons
    flags = obs_report["diagnostics"].get("flags") or []
    if flags:
        reasons.extend(f"{prefix}_{flag}" for flag in flags)
    else:
        reasons.append(f"{prefix}_{status}")
    return reasons


def compare_observable_pair(
    name: str,
    label_a: str,
    label_b: str,
    obs_a: Mapping[str, Any] | None,
    obs_b: Mapping[str, Any] | None,
    arr_a: np.ndarray | None,
    arr_b: np.ndarray | None,
    *,
    relationship_kind: str,
    velocity_mismatch: bool = False,
) -> dict[str, Any]:
    """Compare one observable across two predefined window reports (A minus B).

    Never emits a pass/fail verdict or relaxed margin. Returns ``insufficient_data``
    whenever either series fails sampling sufficiency or stationarity checks.

    Args:
        name: Observable key.
        label_a: Human-readable label for series A.
        label_b: Human-readable label for series B.
        obs_a: Output of ``analyze_scalar_series`` for A, or ``None``.
        obs_b: Output of ``analyze_scalar_series`` for B, or ``None``.
        arr_a: Optional raw 1D array for A (used for Wasserstein-1 and CDF gap).
        arr_b: Optional raw 1D array for B.
        relationship_kind: Relationship tag (cross-seed, cross-engine, or sub-window).
        velocity_mismatch: True when comparing engines with different velocity conventions.

    Returns:
        Structured comparison entry with SE-aware z-scores, status, and caveats.
    """
    is_shape = name in SHAPE_OBSERVABLES
    is_vel_dep = name in ("temperature_K", "kinetic_energy_kj_mol")
    if obs_a is None or obs_b is None:
        return {
            "observable": name,
            "label_a": label_a,
            "label_b": label_b,
            "relationship_kind": relationship_kind,
            "is_independent_equilibrium_replica_pair": False,
            "comparison_status": "unavailable",
            "reason": "observable_missing_in_one_or_both_windows",
            "formal_pass_fail": False,
            "density_margin_applied": False,
            "equivalence_claimed": False,
        }

    mean_a = float(obs_a["summary"]["mean"])
    mean_b = float(obs_b["summary"]["mean"])
    diff = mean_a - mean_b

    se_g_a = obs_a["geyer_ips"].get("se_mean")
    se_g_b = obs_b["geyer_ips"].get("se_mean")
    comb_se_g = (
        math.hypot(se_g_a, se_g_b) if (se_g_a is not None and se_g_b is not None) else None
    )
    z_g = (
        diff / comb_se_g
        if (comb_se_g is not None and comb_se_g > 0.0)
        else (0.0 if (comb_se_g == 0.0 and diff == 0.0) else None)
    )

    se_s_a = obs_a["sokal"].get("se_mean")
    se_s_b = obs_b["sokal"].get("se_mean")
    comb_se_s = (
        math.hypot(se_s_a, se_s_b) if (se_s_a is not None and se_s_b is not None) else None
    )
    z_s = diff / comb_se_s if (comb_se_s is not None and comb_se_s > 0.0) else None

    se_b_a, plat_a = _blocking_se_and_plateau(obs_a)
    se_b_b, plat_b = _blocking_se_and_plateau(obs_b)
    comb_se_b = (
        math.hypot(se_b_a, se_b_b) if (se_b_a is not None and se_b_b is not None) else None
    )
    z_b = diff / comb_se_b if (comb_se_b is not None and comb_se_b > 0.0) else None

    status_a = obs_a["diagnostics"]["sampling_status"]
    status_b = obs_b["diagnostics"]["sampling_status"]
    insufficient_reasons = (
        _collect_insufficient_reasons("a", obs_a) + _collect_insufficient_reasons("b", obs_b)
    )
    flags: list[str] = []
    if velocity_mismatch and is_vel_dep:
        flags.append("velocity_convention_mismatch_caveat")
    if is_shape:
        flags.append("shape_not_universal_liquid_requirement")
    if relationship_kind == "adjacent_temporal_subwindows_same_trajectory":
        flags.append("adjacent_temporal_boundary_correlation")

    if insufficient_reasons or z_g is None:
        comp_status = "insufficient_data"
        if z_g is not None and abs(z_g) >= npt_stats.DRIFT_Z_FLAG_THRESHOLD:
            flags.append("large_apparent_z_under_insufficient_data")
        approx_p = None
    elif abs(z_g) >= npt_stats.DRIFT_Z_FLAG_THRESHOLD:
        comp_status = "mean_offset_detected"
        approx_p = npt_stats._normal_two_sided_p(z_g)
    elif abs(z_g) >= npt_stats.Z_FLAG_THRESHOLD:
        comp_status = "marginal_mean_offset"
        approx_p = npt_stats._normal_two_sided_p(z_g)
    elif status_a == "marginal" or status_b == "marginal":
        comp_status = "inconclusive_marginal_sampling"
        approx_p = None
    else:
        comp_status = "no_clear_difference_observed"
        approx_p = npt_stats._normal_two_sided_p(z_g)

    entry: dict[str, Any] = {
        "observable": name,
        "label_a": label_a,
        "label_b": label_b,
        "relationship_kind": relationship_kind,
        "is_independent_equilibrium_replica_pair": False,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_a_minus_b": float(diff),
        "combined_se_geyer_ips": comb_se_g,
        "z_geyer_ips": z_g,
        "approx_two_sided_p_geyer_ips": approx_p,
        "combined_se_sokal": comb_se_s,
        "z_sokal": z_s,
        "combined_se_blocking": comb_se_b,
        "z_blocking": z_b,
        "both_blocking_plateaus_observed": bool(plat_a and plat_b),
        "ess_geyer_a": obs_a["geyer_ips"].get("ess"),
        "ess_geyer_b": obs_b["geyer_ips"].get("ess"),
        "sokal_tau_int_a": obs_a["sokal"].get("sokal_tau_int"),
        "sokal_tau_int_b": obs_b["sokal"].get("sokal_tau_int"),
        "sampling_status_a": status_a,
        "sampling_status_b": status_b,
        "insufficient_reasons": insufficient_reasons,
        "flags": flags,
        "comparison_status": comp_status,
        "formal_pass_fail": False,
        "density_margin_applied": False,
        "equivalence_claimed": False,
    }
    if (
        arr_a is not None
        and arr_b is not None
        and arr_a.size == arr_b.size
        and arr_a.size > 0
    ):
        emp = npt_stats._empirical_differences(arr_a, arr_b)
        entry["wasserstein_1"] = emp["wasserstein_1"]
        entry["max_empirical_cdf_gap"] = emp["max_empirical_cdf_gap"]
    if velocity_mismatch and is_vel_dep:
        entry["caveat"] = npt_stats.VELOCITY_CONVENTION_CAVEAT
    elif is_shape:
        entry["caveat"] = SHAPE_STATIONARITY_CAVEAT
    elif relationship_kind == "adjacent_temporal_subwindows_same_trajectory":
        entry["caveat"] = ADJACENT_SUBWINDOW_CAVEAT
    return entry


def compare_window_reports(
    label_a: str,
    label_b: str,
    report_a: Mapping[str, Any],
    report_b: Mapping[str, Any],
    series_a: Mapping[str, np.ndarray] | None,
    series_b: Mapping[str, np.ndarray] | None,
    *,
    relationship_kind: str,
    velocity_mismatch: bool = False,
) -> dict[str, Any]:
    """Compare all audited observables between two predefined window audit reports."""
    if not report_a.get("available") or not report_b.get("available"):
        return {
            "available": False,
            "status": "insufficient_data",
            "reason": "one_or_both_windows_unavailable",
            "label_a": label_a,
            "label_b": label_b,
            "relationship_kind": relationship_kind,
            "is_independent_equilibrium_replica_pair": False,
            "formal_pass_fail": False,
            "density_margin_applied": False,
            "equivalence_claimed": False,
        }

    obs_a = report_a["observables"]
    obs_b = report_b["observables"]
    per_obs: dict[str, Any] = {}
    for key in AUDITED_OBSERVABLES:
        per_obs[key] = compare_observable_pair(
            key,
            label_a,
            label_b,
            obs_a.get(key),
            obs_b.get(key),
            None if series_a is None else series_a.get(key),
            None if series_b is None else series_b.get(key),
            relationship_kind=relationship_kind,
            velocity_mismatch=velocity_mismatch,
        )

    primary_statuses = [
        per_obs[k]["comparison_status"]
        for k in PRIMARY_THERMO_OBSERVABLES
        if per_obs[k]["comparison_status"] != "unavailable"
    ]
    if not primary_statuses or "insufficient_data" in primary_statuses:
        summary_status = "insufficient_data"
    elif "mean_offset_detected" in primary_statuses:
        summary_status = "mean_offset_detected"
    elif "marginal_mean_offset" in primary_statuses:
        summary_status = "marginal_mean_offset"
    elif "inconclusive_marginal_sampling" in primary_statuses:
        summary_status = "inconclusive_marginal_sampling"
    else:
        summary_status = "no_clear_difference_observed"

    shape_statuses = [
        per_obs[k]["comparison_status"]
        for k in SHAPE_OBSERVABLES
        if per_obs[k]["comparison_status"] != "unavailable"
    ]
    if not shape_statuses or "insufficient_data" in shape_statuses:
        shape_summary = "insufficient_data"
    elif "mean_offset_detected" in shape_statuses:
        shape_summary = "shape_offset_or_diffusion_observed"
    elif "marginal_mean_offset" in shape_statuses:
        shape_summary = "marginal_shape_offset"
    elif "inconclusive_marginal_sampling" in shape_statuses:
        shape_summary = "inconclusive_marginal_sampling"
    else:
        shape_summary = "no_clear_difference_observed"

    caveats = [SHARED_START_STRUCTURE_CAVEAT, SHAPE_STATIONARITY_CAVEAT]
    if velocity_mismatch:
        caveats.append(npt_stats.VELOCITY_CONVENTION_CAVEAT)
    if relationship_kind == "adjacent_temporal_subwindows_same_trajectory":
        caveats.append(ADJACENT_SUBWINDOW_CAVEAT)

    seed_a = report_a.get("seed")
    seed_b = report_b.get("seed")
    return {
        "available": True,
        "label_a": label_a,
        "label_b": label_b,
        "window_a": report_a["window"]["label"],
        "window_b": report_b["window"]["label"],
        "relationship_kind": relationship_kind,
        "is_independent_equilibrium_replica_pair": False,
        "different_rng_seeds": (
            None if (seed_a is None or seed_b is None) else bool(seed_a != seed_b)
        ),
        "velocity_convention_a": report_a.get("velocity_convention"),
        "velocity_convention_b": report_b.get("velocity_convention"),
        "primary_thermodynamic_status": summary_status,
        "shape_comparison_status": shape_summary,
        "shape_stationarity_is_universal_liquid_requirement": False,
        "status": summary_status,
        "formal_pass_fail": False,
        "density_margin_applied": False,
        "equivalence_claimed": False,
        "caveats": caveats,
        "observables": per_obs,
    }


def _load_seed_pair(
    seed_dir: Path,
    *,
    prefer_format: str = "auto",
    verify_hashes: bool = True,
) -> dict[str, dict[str, Any]]:
    """Load ``mlx/`` and ``openmm/`` subdirectories for one DHFR seed directory."""
    seed_dir = Path(seed_dir)
    if not seed_dir.is_dir():
        raise FileNotFoundError(seed_dir)
    return {
        eng: load_engine_dir(
            seed_dir / eng,
            engine=eng,
            prefer_format=prefer_format,
            verify_hashes=verify_hashes,
        )
        for eng in ENGINES
    }


def _detected_seed(datasets: Mapping[str, Mapping[str, Any]]) -> Any:
    """Return the seed value reported by MLX or OpenMM metadata if present."""
    for eng in ENGINES:
        val = datasets[eng].get("seed")
        if val is not None:
            return val
    return None


def analyze_single_seed_dir(
    seed_dir: Path,
    *,
    prefer_format: str = "auto",
    verify_hashes: bool = True,
    input_evidence: str = "historical-frozen",
    min_blocks: int = 4,
    sokal_c: float = 5.0,
    mser_batch: int = 5,
    geweke_first: float = 0.1,
    geweke_last: float = 0.5,
    block_target_per_half: int = 4,
) -> dict[str, Any]:
    """Run predefined-window validation on a single DHFR seed directory.

    Evaluates all four predefined windows. Any window not covered by the run
    (such as ``(50, 100] ps`` on a 50 ps pilot run) is explicitly returned with
    ``available=False`` and ``status="insufficient_data"``.

    Args:
        seed_dir: Seed directory containing ``mlx/`` and ``openmm/``.
        prefer_format: ``"auto"``, ``"trajectory"``, or ``"scalars"``.
        verify_hashes: Verify SHA-256 digests against ``report.json`` when listed.
        input_evidence: Evidence class label for input archives.
        min_blocks: Minimum Flyvbjerg-Petersen block count.
        sokal_c: Sokal automatic windowing multiplier.
        mser_batch: Descriptive MSER batch size.
        geweke_first: Geweke leading fraction.
        geweke_last: Geweke trailing fraction.
        block_target_per_half: Target blocks per half for half-window block SE.

    Returns:
        Structured single-seed predefined-window audit dictionary.
    """
    datasets = _load_seed_pair(
        seed_dir, prefer_format=prefer_format, verify_hashes=verify_hashes
    )
    seed_val = _detected_seed(datasets)
    kw = {
        "min_blocks": min_blocks,
        "sokal_c": sokal_c,
        "mser_batch": mser_batch,
        "geweke_first": geweke_first,
        "geweke_last": geweke_last,
        "block_target_per_half": block_target_per_half,
    }

    windows_out: dict[str, Any] = {}
    for wspec in PREDEFINED_WINDOWS:
        eng_reports: dict[str, Any] = {}
        eng_series: dict[str, dict[str, np.ndarray] | None] = {}
        for eng in ENGINES:
            rep, raw = audit_predefined_window(datasets[eng], wspec, **kw)
            eng_reports[eng] = rep
            eng_series[eng] = raw
        cross_eng = compare_window_reports(
            f"mlx {wspec.label}",
            f"openmm {wspec.label}",
            eng_reports["mlx"],
            eng_reports["openmm"],
            eng_series["mlx"],
            eng_series["openmm"],
            relationship_kind="cross_engine_shared_start_structure_different_rng",
            velocity_mismatch=True,
        )
        windows_out[wspec.key] = {
            "window": wspec.to_dict(),
            "engines": eng_reports,
            "cross_engine_mlx_minus_openmm": cross_eng,
        }

    return {
        "schema": SINGLE_SEED_SCHEMA,
        "mode": "single_seed",
        "evidence": "project-derived",
        "input_evidence": input_evidence,
        "seed_dir": str(Path(seed_dir)),
        "seed": seed_val,
        **_policy_flags(),
        "caveats": _standard_caveats(),
        "full_trajectory_barostat_context": {
            eng: audit_full_trajectory_barostat_context(datasets[eng]) for eng in ENGINES
        },
        "windows": windows_out,
    }


def analyze_paired_seed_dirs(
    seed7_dir: Path,
    seed19_dir: Path,
    *,
    prefer_format: str = "auto",
    verify_hashes: bool = True,
    allow_same_seed: bool = False,
    input_evidence: str = "historical-frozen",
    min_blocks: int = 4,
    sokal_c: float = 5.0,
    mser_batch: int = 5,
    geweke_first: float = 0.1,
    geweke_last: float = 0.5,
    block_target_per_half: int = 4,
) -> dict[str, Any]:
    """Run the frozen three-part paired-window audit on ``seed-7`` and ``seed-19``.

    Audits:
      1. ``seed-7`` vs ``seed-19`` on common window ``(25, 50] ps`` (steps ``25025..50000``).
      2. ``seed-19`` held-out ``(50, 100] ps`` (steps ``50025..100000``).
      3. ``seed-19`` equal sub-windows ``(50, 75] ps`` and ``(75, 100] ps``.

    Args:
        seed7_dir: Baseline seed directory containing ``mlx/`` and ``openmm/``.
        seed19_dir: Held-out longer seed directory containing ``mlx/`` and ``openmm/``.
        prefer_format: ``"auto"``, ``"trajectory"``, or ``"scalars"``.
        verify_hashes: Verify SHA-256 digests against ``report.json`` when listed.
        allow_same_seed: If False, reject identical non-None seed metadata.
        input_evidence: Evidence class label for input archives.
        min_blocks: Minimum Flyvbjerg-Petersen block count.
        sokal_c: Sokal automatic windowing multiplier.
        mser_batch: Descriptive MSER batch size.
        geweke_first: Geweke leading fraction.
        geweke_last: Geweke trailing fraction.
        block_target_per_half: Target blocks per half for half-window block SE.

    Returns:
        Structured paired-window audit dictionary.

    Raises:
        ValueError: If both directories report the same seed and ``allow_same_seed`` is False.
    """
    ds_s7 = _load_seed_pair(
        seed7_dir, prefer_format=prefer_format, verify_hashes=verify_hashes
    )
    ds_s19 = _load_seed_pair(
        seed19_dir, prefer_format=prefer_format, verify_hashes=verify_hashes
    )
    seed7_val = _detected_seed(ds_s7)
    seed19_val = _detected_seed(ds_s19)
    if (
        not allow_same_seed
        and seed7_val is not None
        and seed19_val is not None
        and seed7_val == seed19_val
    ):
        raise ValueError(
            f"seed directories report identical seed {seed7_val}; "
            "pass allow_same_seed=True only for deliberate self-checks"
        )

    kw = {
        "min_blocks": min_blocks,
        "sokal_c": sokal_c,
        "mser_batch": mser_batch,
        "geweke_first": geweke_first,
        "geweke_last": geweke_last,
        "block_target_per_half": block_target_per_half,
    }

    s7_25_50: dict[str, Any] = {}
    s7_25_50_raw: dict[str, dict[str, np.ndarray] | None] = {}
    s19_windows: dict[str, dict[str, Any]] = {}
    s19_raw: dict[str, dict[str, dict[str, np.ndarray] | None]] = {}

    for eng in ENGINES:
        rep, raw = audit_predefined_window(ds_s7[eng], WINDOW_25_50, **kw)
        s7_25_50[eng] = rep
        s7_25_50_raw[eng] = raw

    for wspec in PREDEFINED_WINDOWS:
        s19_windows[wspec.key] = {}
        s19_raw[wspec.key] = {}
        for eng in ENGINES:
            rep, raw = audit_predefined_window(ds_s19[eng], wspec, **kw)
            s19_windows[wspec.key][eng] = rep
            s19_raw[wspec.key][eng] = raw

    common_cross_seed = {
        eng: compare_window_reports(
            f"seed-19 {eng} {WINDOW_25_50.label}",
            f"seed-7 {eng} {WINDOW_25_50.label}",
            s19_windows[WINDOW_25_50.key][eng],
            s7_25_50[eng],
            s19_raw[WINDOW_25_50.key][eng],
            s7_25_50_raw[eng],
            relationship_kind="different_rng_seeds_same_engine_shared_start_structure",
            velocity_mismatch=False,
        )
        for eng in ENGINES
    }
    common_cross_engine = {
        "seed_7": compare_window_reports(
            f"seed-7 mlx {WINDOW_25_50.label}",
            f"seed-7 openmm {WINDOW_25_50.label}",
            s7_25_50["mlx"],
            s7_25_50["openmm"],
            s7_25_50_raw["mlx"],
            s7_25_50_raw["openmm"],
            relationship_kind="cross_engine_shared_start_structure_different_rng",
            velocity_mismatch=True,
        ),
        "seed_19": compare_window_reports(
            f"seed-19 mlx {WINDOW_25_50.label}",
            f"seed-19 openmm {WINDOW_25_50.label}",
            s19_windows[WINDOW_25_50.key]["mlx"],
            s19_windows[WINDOW_25_50.key]["openmm"],
            s19_raw[WINDOW_25_50.key]["mlx"],
            s19_raw[WINDOW_25_50.key]["openmm"],
            relationship_kind="cross_engine_shared_start_structure_different_rng",
            velocity_mismatch=True,
        ),
    }

    heldout_cross_engine = compare_window_reports(
        f"seed-19 mlx {WINDOW_50_100.label}",
        f"seed-19 openmm {WINDOW_50_100.label}",
        s19_windows[WINDOW_50_100.key]["mlx"],
        s19_windows[WINDOW_50_100.key]["openmm"],
        s19_raw[WINDOW_50_100.key]["mlx"],
        s19_raw[WINDOW_50_100.key]["openmm"],
        relationship_kind="cross_engine_shared_start_structure_different_rng",
        velocity_mismatch=True,
    )

    subwindow_within_engine = {
        eng: compare_window_reports(
            f"seed-19 {eng} {WINDOW_75_100.label}",
            f"seed-19 {eng} {WINDOW_50_75.label}",
            s19_windows[WINDOW_75_100.key][eng],
            s19_windows[WINDOW_50_75.key][eng],
            s19_raw[WINDOW_75_100.key][eng],
            s19_raw[WINDOW_50_75.key][eng],
            relationship_kind="adjacent_temporal_subwindows_same_trajectory",
            velocity_mismatch=False,
        )
        for eng in ENGINES
    }
    subwindow_cross_engine = {
        wspec.key: compare_window_reports(
            f"seed-19 mlx {wspec.label}",
            f"seed-19 openmm {wspec.label}",
            s19_windows[wspec.key]["mlx"],
            s19_windows[wspec.key]["openmm"],
            s19_raw[wspec.key]["mlx"],
            s19_raw[wspec.key]["openmm"],
            relationship_kind="cross_engine_shared_start_structure_different_rng",
            velocity_mismatch=True,
        )
        for wspec in (WINDOW_50_75, WINDOW_75_100)
    }

    return {
        "schema": SCHEMA,
        "mode": "paired",
        "evidence": "project-derived",
        "input_evidence": input_evidence,
        "seed7_dir": str(Path(seed7_dir)),
        "seed19_dir": str(Path(seed19_dir)),
        "seeds": {"seed_7_slot": seed7_val, "seed_19_slot": seed19_val},
        **_policy_flags(),
        "caveats": _standard_caveats(),
        "full_trajectory_barostat_context": {
            "seed_7": {
                eng: audit_full_trajectory_barostat_context(ds_s7[eng]) for eng in ENGINES
            },
            "seed_19": {
                eng: audit_full_trajectory_barostat_context(ds_s19[eng]) for eng in ENGINES
            },
        },
        "common_25_50_ps": {
            "window": WINDOW_25_50.to_dict(),
            "seed_7": s7_25_50,
            "seed_19": s19_windows[WINDOW_25_50.key],
            "cross_seed_seed19_minus_seed7": common_cross_seed,
            "cross_engine_mlx_minus_openmm": common_cross_engine,
        },
        "seed19_heldout_50_100_ps": {
            "window": WINDOW_50_100.to_dict(),
            "engines": s19_windows[WINDOW_50_100.key],
            "cross_engine_mlx_minus_openmm": heldout_cross_engine,
        },
        "seed19_subwindows_50_75_vs_75_100_ps": {
            "windows": {
                WINDOW_50_75.key: WINDOW_50_75.to_dict(),
                WINDOW_75_100.key: WINDOW_75_100.to_dict(),
            },
            "w_50_75": s19_windows[WINDOW_50_75.key],
            "w_75_100": s19_windows[WINDOW_75_100.key],
            "within_engine_75_100_minus_50_75": subwindow_within_engine,
            "cross_engine_mlx_minus_openmm": subwindow_cross_engine,
        },
    }


def _fmt_obs(val: float | None, name: str) -> str:
    """Format an observable value concisely for Markdown tables."""
    if val is None or not math.isfinite(val):
        return "n/a"
    if name == "constraint_error_angstrom":
        return f"{val:.2e}"
    return npt_stats._fmt(val, _obs_precision(name))


def _obs_precision(name: str) -> int:
    """Return display precision for an observable key in Markdown tables."""
    if name == "density_g_cm3":
        return 5
    if name in ("aspect_lx_ly", "aspect_lx_lz", "aspect_ly_lz"):
        return 4
    return 2


def _render_window_table(title: str, engine_reports: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Render per-observable statistics for MLX and OpenMM on one window."""
    lines = [f"### {title}", ""]
    if not any(rep.get("available") for rep in engine_reports.values()):
        reasons = {eng: rep.get("reason", "unavailable") for eng, rep in engine_reports.items()}
        lines.append(f"Status: `insufficient_data` ({reasons}).")
        lines.append("")
        return lines

    lines.append(
        "| Engine | Obs | Mean | Std | Geyer g | Geyer N_eff | Sokal tau | Sokal N_eff | "
        "FP Plateau | Drift z_adj | Half z (within) | Status |"
    )
    lines.append(
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    for eng in ENGINES:
        rep = engine_reports.get(eng)
        if not rep or not rep.get("available"):
            lines.append(
                f"| {eng} | all | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | "
                "`insufficient_data` |"
            )
            continue
        for key in AUDITED_OBSERVABLES:
            if key not in rep["observables"]:
                continue
            d = rep["observables"][key]
            lines.append(
                f"| {eng} | {key} | {_fmt_obs(d['summary']['mean'], key)} | "
                f"{_fmt_obs(d['summary']['sample_std'], key)} | "
                f"{npt_stats._fmt(d['geyer_ips'].get('statistical_inefficiency_g'), 2)} | "
                f"{npt_stats._fmt(d['geyer_ips'].get('ess'), 2)} | "
                f"{npt_stats._fmt(d['sokal'].get('sokal_tau_int'), 2)} | "
                f"{npt_stats._fmt(d['sokal'].get('ess'), 2)} | "
                f"{d['blocking'].get('plateau_observed')} | "
                f"{npt_stats._fmt(d['linear_drift'].get('autocorr_adjusted_z'), 2)} | "
                f"{npt_stats._fmt(d['half_window'].get('z_within_half_geyer'), 2)} | "
                f"`{d['diagnostics']['sampling_status']}` |"
            )
    lines.append("")
    for eng in ENGINES:
        rep = engine_reports.get(eng)
        if not rep or not rep.get("available"):
            continue
        baro = rep.get("barostat_acceptance_and_adaptation") or {}
        if baro.get("available"):
            ov = baro["overall"]
            q_str = ", ".join(
                f"Q{q['quarter']}={q['accepted']}/{q['attempts']} ({q['acceptance_rate']:.3f})"
                for q in baro["quarters"]
            )
            lines.append(
                f"- **{eng} barostat**: `{ov['accepted']}/{ov['attempts']}` "
                f"(`{ov['acceptance_rate']:.3f}`), status=`{baro['adaptation_status']}`, {q_str}"
            )
        else:
            lines.append(
                f"- **{eng} barostat**: unavailable (`{baro.get('reason', 'unknown')}`)"
            )
    lines.append("")
    return lines


def _render_comparison_table(title: str, comp: Mapping[str, Any]) -> list[str]:
    """Render a pairwise comparison table (cross-seed, cross-engine, or sub-window)."""
    lines = [f"#### {title}", ""]
    if not comp.get("available"):
        lines.append(
            f"Status: `{comp.get('status', 'insufficient_data')}` "
            f"({comp.get('reason', 'unavailable')})."
        )
        lines.append("")
        return lines

    lines.append(
        f"Relationship: `{comp['relationship_kind']}`, "
        f"`is_independent_equilibrium_replica_pair=false`, "
        f"primary=`{comp['primary_thermodynamic_status']}`, "
        f"shape=`{comp['shape_comparison_status']}`."
    )
    lines.append("")
    lines.append(
        "| Obs | Mean A | Mean B | A - B | SE (Geyer) | z (Geyer) | z (Sokal) | "
        "z (Block) | Status |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for key in AUDITED_OBSERVABLES:
        item = comp["observables"].get(key)
        if not item or item["comparison_status"] == "unavailable":
            continue
        lines.append(
            f"| {key} | {_fmt_obs(item['mean_a'], key)} | "
            f"{_fmt_obs(item['mean_b'], key)} | "
            f"{_fmt_obs(item['mean_a_minus_b'], key)} | "
            f"{_fmt_obs(item['combined_se_geyer_ips'], key)} | "
            f"{npt_stats._fmt(item['z_geyer_ips'], 2)} | "
            f"{npt_stats._fmt(item['z_sokal'], 2)} | "
            f"{npt_stats._fmt(item['z_blocking'], 2)} | "
            f"`{item['comparison_status']}` |"
        )
    lines.append("")
    return lines


def _render_barostat_context_lines(
    heading: str, ctx_map: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    """Render full-trajectory context-only barostat adaptation lines."""
    lines = [f"### {heading}", ""]
    for eng in ENGINES:
        ctx = ctx_map.get(eng) or {}
        if not ctx.get("available"):
            lines.append(f"- **{eng}**: unavailable (`{ctx.get('reason', 'unknown')}`)")
            continue
        q_str = ", ".join(
            f"Q{q['quarter']}={q['accepted']}/{q['attempts']} ({q['acceptance_rate']:.3f}, "
            f"med |dV|/V={npt_stats._fmt(q['accepted_rel_abs_dv']['median'], 5)})"
            for q in ctx["quarters"]
        )
        lines.append(
            f"- **{eng}** (context only, steps `{ctx['step_range'][0]}..{ctx['step_range'][1]}`): "
            f"`{ctx['overall']['accepted']}/{ctx['overall']['attempts']}` "
            f"(`{ctx['overall']['acceptance_rate']:.3f}`), "
            f"adaptation=`{ctx['adaptation_status']}`: {q_str}"
        )
    lines.append("")
    return lines


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a compact Markdown audit summary for paired or single-seed reports."""
    lines = [
        "# DHFR Predefined Paired-Window NPT Audit",
        "",
        f"Evidence: `{report.get('evidence')}` from `{report.get('input_evidence')}` inputs. "
        "`formal_pass_fail=false`, `density_margin_applied=false`, "
        "`bulk_water_compressibility_certified=false`, "
        "`shape_stationarity_is_universal_liquid_requirement=false`.",
        "",
        "## Mandatory Scientific Caveats",
        "",
    ]
    for label, text in (report.get("caveats") or {}).items():
        lines.append(f"- **{label}:** {text}")
    lines.append("")

    if report.get("mode") == "single_seed":
        lines.append(f"## Single-Seed Validation (seed={report.get('seed')})")
        lines.append("")
        lines.extend(
            _render_barostat_context_lines(
                "Full-Trajectory Barostat Adaptation Context (Not an Evaluation Window)",
                report["full_trajectory_barostat_context"],
            )
        )
        for wspec in PREDEFINED_WINDOWS:
            wblock = report["windows"][wspec.key]
            lines.extend(
                _render_window_table(
                    f"Window {wspec.label} "
                    f"(steps {wspec.step_min_inclusive}..{wspec.step_max_inclusive})",
                    wblock["engines"],
                )
            )
            lines.extend(
                _render_comparison_table(
                    f"Cross-Engine MLX minus OpenMM on {wspec.label}",
                    wblock["cross_engine_mlx_minus_openmm"],
                )
            )
        return "\n".join(lines)

    lines.append(
        f"## Paired Audit (seed_7_slot={report['seeds']['seed_7_slot']}, "
        f"seed_19_slot={report['seeds']['seed_19_slot']})"
    )
    lines.append("")
    lines.extend(
        _render_barostat_context_lines(
            "Seed-7 Full-Trajectory Barostat Adaptation Context",
            report["full_trajectory_barostat_context"]["seed_7"],
        )
    )
    lines.extend(
        _render_barostat_context_lines(
            "Seed-19 Full-Trajectory Barostat Adaptation Context",
            report["full_trajectory_barostat_context"]["seed_19"],
        )
    )

    c25 = report["common_25_50_ps"]
    lines.append("## 1. Common Window (25, 50] ps (steps 25025..50000)")
    lines.append("")
    lines.extend(_render_window_table("Seed-7 on (25, 50] ps", c25["seed_7"]))
    lines.extend(_render_window_table("Seed-19 on (25, 50] ps", c25["seed_19"]))
    for eng in ENGINES:
        lines.extend(
            _render_comparison_table(
                f"Cross-Seed ({eng}): seed-19 minus seed-7 on (25, 50] ps",
                c25["cross_seed_seed19_minus_seed7"][eng],
            )
        )
    for slot in ("seed_7", "seed_19"):
        lines.extend(
            _render_comparison_table(
                f"Cross-Engine ({slot}): MLX minus OpenMM on (25, 50] ps",
                c25["cross_engine_mlx_minus_openmm"][slot],
            )
        )

    h50 = report["seed19_heldout_50_100_ps"]
    lines.append("## 2. Seed-19 Held-Out (50, 100] ps (steps 50025..100000)")
    lines.append("")
    lines.extend(_render_window_table("Seed-19 on (50, 100] ps", h50["engines"]))
    lines.extend(
        _render_comparison_table(
            "Cross-Engine (seed-19): MLX minus OpenMM on (50, 100] ps",
            h50["cross_engine_mlx_minus_openmm"],
        )
    )

    sub = report["seed19_subwindows_50_75_vs_75_100_ps"]
    lines.append("## 3. Seed-19 Sub-Windows (50, 75] ps vs (75, 100] ps")
    lines.append("")
    lines.extend(_render_window_table("Seed-19 on (50, 75] ps", sub["w_50_75"]))
    lines.extend(_render_window_table("Seed-19 on (75, 100] ps", sub["w_75_100"]))
    for eng in ENGINES:
        lines.extend(
            _render_comparison_table(
                f"Sub-Window ({eng}): (75, 100] minus (50, 75] ps",
                sub["within_engine_75_100_minus_50_75"][eng],
            )
        )
    for wspec in (WINDOW_50_75, WINDOW_75_100):
        lines.extend(
            _render_comparison_table(
                f"Cross-Engine (seed-19): MLX minus OpenMM on {wspec.label}",
                sub["cross_engine_mlx_minus_openmm"][wspec.key],
            )
        )
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--single-seed-dir",
        type=Path,
        help="Validate predefined windows on one seed directory (mlx/ and openmm/).",
    )
    parser.add_argument(
        "--seed7-dir",
        type=Path,
        help="Baseline seed-7 directory containing mlx/ and openmm/.",
    )
    parser.add_argument(
        "--seed19-dir",
        type=Path,
        help="Held-out seed-19 directory containing mlx/ and openmm/.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Output directory for report.json and report.md.",
    )
    parser.add_argument("--out-json", type=Path, help="Single JSON output path.")
    parser.add_argument(
        "--prefer-format",
        choices=("auto", "trajectory", "scalars"),
        default="auto",
        help="Input archive preference inside mlx/ and openmm/.",
    )
    parser.add_argument(
        "--no-verify-hashes",
        action="store_true",
        help="Skip SHA-256 verification against report.json.",
    )
    parser.add_argument(
        "--allow-same-seed",
        action="store_true",
        help="Allow paired mode when both directories report identical seed metadata.",
    )
    parser.add_argument(
        "--input-evidence",
        type=str,
        default="historical-frozen",
        help="Evidence class label for input archives.",
    )
    parser.add_argument("--min-blocks", type=int, default=4)
    parser.add_argument("--sokal-c", type=float, default=5.0)
    parser.add_argument("--mser-batch", type=int, default=5)
    parser.add_argument("--geweke-first", type=float, default=0.1)
    parser.add_argument("--geweke-last", type=float, default=0.5)
    parser.add_argument("--block-target-per-half", type=int, default=4)
    args = parser.parse_args(argv)

    has_single = args.single_seed_dir is not None
    has_s7 = args.seed7_dir is not None
    has_s19 = args.seed19_dir is not None
    if has_single and (has_s7 or has_s19):
        parser.error("--single-seed-dir cannot be combined with --seed7-dir or --seed19-dir")
    if not has_single and not (has_s7 and has_s19):
        parser.error("provide either --single-seed-dir or both --seed7-dir and --seed19-dir")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for predefined paired-window DHFR NPT auditing."""
    args = _parse_args(argv)
    if args.single_seed_dir is not None:
        raw_report = analyze_single_seed_dir(
            args.single_seed_dir,
            prefer_format=args.prefer_format,
            verify_hashes=not args.no_verify_hashes,
            input_evidence=args.input_evidence,
            min_blocks=args.min_blocks,
            sokal_c=args.sokal_c,
            mser_batch=args.mser_batch,
            geweke_first=args.geweke_first,
            geweke_last=args.geweke_last,
            block_target_per_half=args.block_target_per_half,
        )
    else:
        raw_report = analyze_paired_seed_dirs(
            args.seed7_dir,
            args.seed19_dir,
            prefer_format=args.prefer_format,
            verify_hashes=not args.no_verify_hashes,
            allow_same_seed=args.allow_same_seed,
            input_evidence=args.input_evidence,
            min_blocks=args.min_blocks,
            sokal_c=args.sokal_c,
            mser_batch=args.mser_batch,
            geweke_first=args.geweke_first,
            geweke_last=args.geweke_last,
            block_target_per_half=args.block_target_per_half,
        )

    report = npt_stats._json_sanitize(raw_report)
    if args.out_dir is not None:
        npt_stats._atomic_write_json(args.out_dir / "report.json", report)
        npt_stats._atomic_write_text(
            args.out_dir / "report.md", render_markdown_report(report)
        )
        print(args.out_dir / "report.json")
    if args.out_json is not None:
        npt_stats._atomic_write_json(args.out_json, report)
        print(args.out_json)
    if args.out_dir is None and args.out_json is None:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
