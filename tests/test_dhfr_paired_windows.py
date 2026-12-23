"""CPU-only unit, synthetic-truth, and optional local fixture tests for paired-window audits."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from scripts import analyze_dhfr_npt_stats as npt_stats
from scripts import analyze_dhfr_paired_windows as paired

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED7_PILOT_DIR = REPO_ROOT / "results" / "dhfr-pilot50-seed7-a6f1022" / "seed-7"

TOTAL_MASS_DALTON = 144510.7723903656
THERMAL_DOF = 48381
DT_PS = 0.001
STRIDE = 25


def _ar1(rng: np.random.Generator, n: int, phi: float, sigma_eps: float) -> np.ndarray:
    """Simulate a stationary Gaussian AR(1) series."""
    out = np.empty(n, dtype=np.float64)
    out[0] = rng.normal(0.0, sigma_eps / math.sqrt(1.0 - phi * phi))
    eps = rng.normal(0.0, sigma_eps, size=n - 1)
    for idx in range(1, n):
        out[idx] = phi * out[idx - 1] + eps[idx - 1]
    return out


def _random_walk(rng: np.random.Generator, n: int, sigma_step: float) -> np.ndarray:
    """Simulate a zero-start Gaussian random walk."""
    out = np.zeros(n, dtype=np.float64)
    out[1:] = np.cumsum(rng.normal(0.0, sigma_step, size=n - 1))
    return out


def _make_barostat_cells(
    rng: np.random.Generator,
    n: int,
    *,
    accept_probs: np.ndarray,
    log_step_stds: np.ndarray,
    vol_series: np.ndarray,
    aspect_log_xy: np.ndarray | None = None,
    aspect_log_xz: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build orthorhombic cell matrices matching a target volume and acceptance schedule.

    When ``aspect_log_xy`` is provided, box lengths follow the supplied shape path
    exactly while preserving ``Lx * Ly * Lz == vol_series``. Otherwise, cells update
    single-axis length ratios only on accepted Monte Carlo transitions.
    """
    if aspect_log_xy is not None:
        log_xz = np.zeros(n, dtype=np.float64) if aspect_log_xz is None else aspect_log_xz
        # Lx * Ly * Lz = V, Lx/Ly = exp(a_xy), Lx/Lz = exp(a_xz)
        lx = (vol_series * np.exp(aspect_log_xy + log_xz)) ** (1.0 / 3.0)
        ly = lx * np.exp(-aspect_log_xy)
        lz = lx * np.exp(-log_xz)
        lengths = np.stack([lx, ly, lz], axis=1)
        cells = np.zeros((n, 3, 3), dtype=np.float64)
        for i in range(n):
            cells[i] = np.diag(lengths[i])
        obs = np.zeros(n, dtype=np.int64)
        changes = np.max(np.abs(np.diff(cells, axis=0)), axis=(1, 2)) > 1e-7
        obs[1:] = np.cumsum(changes.astype(np.int64))
        return cells, lengths, obs

    l0 = float(vol_series[0] ** (1.0 / 3.0))
    lengths = np.empty((n, 3), dtype=np.float64)
    lengths[0] = np.array([l0, l0, l0], dtype=np.float64)
    accepted_flags = np.zeros(n - 1, dtype=bool)
    for i in range(1, n):
        cur = lengths[i - 1].copy()
        if rng.random() < accept_probs[i - 1]:
            axis = int(rng.integers(0, 3))
            delta = float(rng.normal(0.0, log_step_stds[i - 1]))
            if abs(delta) < 1e-5:
                delta = math.copysign(1e-5, delta if delta != 0.0 else 1.0)
            cur[axis] *= math.exp(delta)
            accepted_flags[i - 1] = True
        lengths[i] = cur
    cells = np.zeros((n, 3, 3), dtype=np.float64)
    for i in range(n):
        cells[i] = np.diag(lengths[i])
    obs = np.zeros(n, dtype=np.int64)
    obs[1:] = np.cumsum(accepted_flags.astype(np.int64))
    return cells, lengths, obs


def _write_scalars_engine(
    eng_dir: Path,
    *,
    engine: str,
    seed: int,
    n_samples: int,
    rng_seed: int,
    vol_mean: float = 235000.0,
    vol_std: float = 500.0,
    vol_phi: float = 0.0,
    vol_drift: float = 0.0,
    pe_mean: float = -301700.0,
    pe_std: float = 500.0,
    pe_drift: float = 0.0,
    temp_mean: float = 300.0,
    pressure_mean: float = 1.0,
    pressure_std: float = 180.0,
    shape_mode: str = "stationary",
    has_pressure_diagonal: bool = True,
    has_barostat_accepted: bool | None = None,
    early_adaptation: bool = False,
) -> Path:
    """Create a synthetic ``scalars.npz`` (v1) engine directory."""
    eng_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(rng_seed)
    steps = np.arange(n_samples, dtype=np.int64) * STRIDE
    time_ps = steps.astype(np.float64) * DT_PS

    if vol_phi > 0.0:
        eps_sigma = vol_std * math.sqrt(1.0 - vol_phi * vol_phi)
        vol = vol_mean + _ar1(rng, n_samples, vol_phi, eps_sigma)
    else:
        vol = vol_mean + rng.normal(0.0, vol_std, size=n_samples)
    if vol_drift != 0.0:
        vol = vol + vol_drift * (time_ps - time_ps[0])

    pe = pe_mean + rng.normal(0.0, pe_std, size=n_samples) + pe_drift * (time_ps - time_ps[0])
    temp = temp_mean + rng.normal(0.0, 1.8, size=n_samples)
    ke = 0.5 * THERMAL_DOF * npt_stats.BOLTZMANN_KJ_MOL_K * temp
    tot = pe + ke

    if has_pressure_diagonal:
        p_diag = pressure_mean + rng.normal(0.0, pressure_std, size=(n_samples, 3))
        p_iso = p_diag.mean(axis=1)
    else:
        p_diag = np.full((n_samples, 3), np.nan, dtype=np.float64)
        p_iso = pressure_mean + rng.normal(0.0, pressure_std, size=n_samples)

    if shape_mode == "stationary":
        a_xy = rng.normal(0.0, 0.002, size=n_samples)
        a_xz = rng.normal(0.0, 0.002, size=n_samples)
        cells, lengths, obs_changes = _make_barostat_cells(
            rng,
            n_samples,
            accept_probs=np.full(n_samples - 1, 0.35),
            log_step_stds=np.full(n_samples - 1, 0.001),
            vol_series=vol,
            aspect_log_xy=a_xy,
            aspect_log_xz=a_xz,
        )
    elif shape_mode == "ar1_diffusion":
        a_xy = _ar1(rng, n_samples, 0.985, 0.002)
        a_xz = _ar1(rng, n_samples, 0.985, 0.002)
        cells, lengths, obs_changes = _make_barostat_cells(
            rng,
            n_samples,
            accept_probs=np.full(n_samples - 1, 0.35),
            log_step_stds=np.full(n_samples - 1, 0.001),
            vol_series=vol,
            aspect_log_xy=a_xy,
            aspect_log_xz=a_xz,
        )
    elif shape_mode == "random_walk":
        a_xy = _random_walk(rng, n_samples, 0.0015)
        a_xz = _random_walk(rng, n_samples, 0.0015)
        cells, lengths, obs_changes = _make_barostat_cells(
            rng,
            n_samples,
            accept_probs=np.full(n_samples - 1, 0.35),
            log_step_stds=np.full(n_samples - 1, 0.001),
            vol_series=vol,
            aspect_log_xy=a_xy,
            aspect_log_xz=a_xz,
        )
    elif shape_mode == "barostat_moves":
        if early_adaptation:
            n_tr = n_samples - 1
            probs = np.full(n_tr, 0.38, dtype=np.float64)
            step_stds = np.full(n_tr, 0.0008, dtype=np.float64)
            q1_end = n_tr // 4
            probs[:q1_end] = 0.14
            step_stds[:q1_end] = 0.0035
        else:
            probs = np.full(n_samples - 1, 0.35, dtype=np.float64)
            step_stds = np.full(n_samples - 1, 0.0008, dtype=np.float64)
        cells, lengths, obs_changes = _make_barostat_cells(
            rng,
            n_samples,
            accept_probs=probs,
            log_step_stds=step_stds,
            vol_series=vol,
        )
        vol = np.linalg.det(cells)
    else:
        raise ValueError(f"unknown shape_mode {shape_mode}")

    density = (TOTAL_MASS_DALTON / npt_stats.AVOGADRO) / (vol * 1e-24)
    constraint_err = np.abs(rng.normal(1.2e-5 if engine == "mlx" else 8e-7, 1e-7, size=n_samples))
    attempts = np.arange(n_samples, dtype=np.int64)
    eff_has_acc = (engine == "mlx") if has_barostat_accepted is None else has_barostat_accepted
    accepted = obs_changes.copy() if eff_has_acc else np.full(n_samples, -1, dtype=np.int64)

    meta = {
        "schema": npt_stats.SCALARS_V1_SCHEMA,
        "engine": engine,
        "dt_ps": DT_PS,
        "sample_interval": STRIDE,
        "barostat_interval": STRIDE,
        "total_steps": int(steps[-1]),
        "total_mass_dalton": TOTAL_MASS_DALTON,
        "thermal_degrees_of_freedom": THERMAL_DOF,
        "target_pressure_bar": 1.0,
        "seed": seed,
        "has_pressure_diagonal": has_pressure_diagonal,
        "has_barostat_accepted": eff_has_acc,
        "pressure_diagnostics": True,
    }
    scalars_path = eng_dir / "scalars.npz"
    np.savez(
        scalars_path,
        step=steps,
        time_ps=time_ps,
        cell_matrix_angstrom=cells,
        cell_lengths_angstrom=lengths,
        volume_angstrom3=vol,
        density_g_cm3=density,
        pressure_bar=p_iso,
        pressure_diagonal_bar=p_diag,
        potential_energy_kj_mol=pe,
        kinetic_energy_kj_mol=ke,
        total_energy_kj_mol=tot,
        temperature_K=temp,
        constraint_max_error_angstrom=constraint_err,
        barostat_attempts=attempts,
        barostat_accepted=accepted,
        barostat_observed_cell_changes=obs_changes,
        metadata_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
    )
    return scalars_path


def _write_scalars_seed(
    seed_dir: Path,
    *,
    seed: int,
    n_samples: int,
    mlx_kwargs: dict | None = None,
    omm_kwargs: dict | None = None,
) -> Path:
    """Create both ``mlx/`` and ``openmm/`` synthetic ``scalars.npz`` archives."""
    rng_seeds = {
        (7, "mlx"): 3000,
        (7, "openmm"): 4000,
        (19, "mlx"): 5000,
        (19, "openmm"): 6000,
    }
    _write_scalars_engine(
        seed_dir / "mlx",
        engine="mlx",
        seed=seed,
        n_samples=n_samples,
        rng_seed=rng_seeds.get((seed, "mlx"), 1000 + seed * 17),
        **(mlx_kwargs or {}),
    )
    _write_scalars_engine(
        seed_dir / "openmm",
        engine="openmm",
        seed=seed,
        n_samples=n_samples,
        rng_seed=rng_seeds.get((seed, "openmm"), 2000 + seed * 31),
        **(omm_kwargs or {}),
    )
    return seed_dir


def _write_dense_trajectory_seed(seed_dir: Path, *, seed: int, n_samples: int) -> Path:
    """Create synthetic dense ``trajectory.npz`` archives for both MLX and OpenMM."""
    rng = np.random.default_rng(5000 + seed)
    steps = np.arange(n_samples, dtype=np.int64) * STRIDE
    vol = 235000.0 + rng.normal(0.0, 400.0, size=n_samples)
    cells, _, obs_changes = _make_barostat_cells(
        rng,
        n_samples,
        accept_probs=np.full(n_samples - 1, 0.35),
        log_step_stds=np.full(n_samples - 1, 0.001),
        vol_series=vol,
        aspect_log_xy=rng.normal(0.0, 0.002, size=n_samples),
        aspect_log_xz=rng.normal(0.0, 0.002, size=n_samples),
    )
    temp_arr = 300.0 + rng.normal(0.0, 1.5, n_samples)
    ke = 0.5 * THERMAL_DOF * npt_stats.BOLTZMANN_KJ_MOL_K * temp_arr
    pe = -301700.0 + rng.normal(0.0, 450.0, n_samples)
    p_diag_bar = 1.0 + rng.normal(0.0, 150.0, size=(n_samples, 3))

    plan = {
        "total_mass_dalton": TOTAL_MASS_DALTON,
        "thermal_degrees_of_freedom": THERMAL_DOF,
        "discard_through_step": 25000,
        "protocol": {
            "dt_ps": DT_PS,
            "pressure_bar": 1.0,
            "temperature_K": 300.0,
            "seeds": [seed],
            "barostat": {"interval": STRIDE},
        },
    }

    # MLX dense trajectory.npz with pressure_tensor and constraint_max_error.
    mlx_dir = seed_dir / "mlx"
    mlx_dir.mkdir(parents=True, exist_ok=True)
    p_tensor = np.zeros((n_samples, 3, 3), dtype=np.float64)
    for i in range(n_samples):
        p_tensor[i] = np.diag(p_diag_bar[i]) * npt_stats.BAR_KJ_MOL_ANGSTROM3
        p_tensor[i, 0, 1] = 0.5 * npt_stats.BAR_KJ_MOL_ANGSTROM3
        p_tensor[i, 1, 0] = 0.5 * npt_stats.BAR_KJ_MOL_ANGSTROM3
    p_iso = np.diagonal(p_tensor, axis1=1, axis2=2).mean(axis=1)
    mlx_meta = {
        "dt": DT_PS,
        "barostat_interval": STRIDE,
        "barostat_attempts": n_samples - 1,
        "barostat_accepted": int(obs_changes[-1]),
        "temperature": 300.0,
        "seed": seed,
    }
    np.savez(
        mlx_dir / "trajectory.npz",
        sampled_steps=steps,
        diagnostic_steps=steps,
        sampled_positions=np.zeros((n_samples, 3, 3), dtype=np.float32),
        sampled_velocities=np.zeros((n_samples, 3, 3), dtype=np.float32),
        cell_history=cells,
        kinetic_energy=ke,
        potential_energy=pe,
        pressure=p_iso,
        pressure_tensor=p_tensor,
        constraint_max_error=np.full(n_samples, 1.3e-5, dtype=np.float64),
        metadata_json=np.frombuffer(json.dumps(mlx_meta).encode("utf-8"), dtype=np.uint8),
    )
    (mlx_dir / "report.json").write_text(json.dumps({"plan": plan}), encoding="utf-8")

    # OpenMM dense trajectory.npz with post_discard.npz supplying constraint errors.
    omm_dir = seed_dir / "openmm"
    omm_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        omm_dir / "trajectory.npz",
        sampled_steps=steps,
        sampled_positions=np.zeros((n_samples, 3, 3), dtype=np.float32),
        sampled_velocities=np.zeros((n_samples, 3, 3), dtype=np.float32),
        cell_history=cells,
        kinetic_energy=ke + 50.0,
        potential_energy=pe,
        pressure_diagonal_bar=p_diag_bar,
    )
    keep_pd = steps > 25000
    np.savez(
        omm_dir / "post_discard.npz",
        step=steps[keep_pd],
        constraint_error_angstrom=np.full(int(np.count_nonzero(keep_pd)), 7.5e-7, dtype=np.float64),
    )
    (omm_dir / "report.json").write_text(json.dumps({"plan": plan}), encoding="utf-8")
    return seed_dir


def test_predefined_window_bounds_and_zero_post_selection(tmp_path: Path) -> None:
    s19 = _write_scalars_seed(tmp_path / "seed-19", seed=19, n_samples=4001)
    ds = paired.load_engine_dir(s19 / "mlx", engine="mlx")

    expected = [
        (paired.WINDOW_25_50, 25025, 50000, 1000, 1000),
        (paired.WINDOW_50_100, 50025, 100000, 2000, 2000),
        (paired.WINDOW_50_75, 50025, 75000, 1000, 1000),
        (paired.WINDOW_75_100, 75025, 100000, 1000, 1000),
    ]
    for wspec, s_min, s_max, n_samp, n_trans in expected:
        rep, raw = paired.audit_predefined_window(ds, wspec)
        assert rep["available"] is True
        assert raw is not None
        assert rep["first_step"] == s_min
        assert rep["last_step"] == s_max
        assert rep["n_samples"] == n_samp
        assert rep["first_transition_included"] is True
        assert rep["barostat_acceptance_and_adaptation"]["overall"]["attempts"] == n_trans
        assert rep["formal_pass_fail"] is False
        assert "never alter" in rep["mser_post_selection_note"]

    # Truncated dataset stops before 100 ps: uncovered windows must report insufficient_data.
    short = _write_scalars_seed(tmp_path / "short-seed", seed=7, n_samples=2001)
    ds_short = paired.load_engine_dir(short / "mlx", engine="mlx")
    rep_50_100, raw_50_100 = paired.audit_predefined_window(ds_short, paired.WINDOW_50_100)
    assert rep_50_100["available"] is False
    assert rep_50_100["status"] == "insufficient_data"
    assert rep_50_100["reason"] == "window_out_of_range"
    assert raw_50_100 is None

    # Incomplete upper bound must NOT silently analyze a partial window.
    partial = _write_scalars_seed(tmp_path / "partial", seed=19, n_samples=3500)
    ds_partial = paired.load_engine_dir(partial / "mlx", engine="mlx")
    rep_partial, raw_partial = paired.audit_predefined_window(ds_partial, paired.WINDOW_50_100)
    assert rep_partial["available"] is False
    assert rep_partial["status"] == "insufficient_data"
    assert rep_partial["reason"] == "incomplete_window_bounds"
    assert raw_partial is None

    # Time-bounds mismatch is rejected cleanly.
    bad_time_ds = dict(ds_short)
    bad_time_ds["time_ps"] = ds_short["time_ps"] * 2.0
    rep_bt, _ = paired.audit_predefined_window(bad_time_ds, paired.WINDOW_25_50)
    assert rep_bt["available"] is False
    assert rep_bt["status"] == "insufficient_data"
    assert rep_bt["reason"] == "time_bounds_mismatch"

    # Missing interior step (non-uniform stride) raises ValueError.
    gap_ds = dict(ds_short)
    keep_gap = ds_short["steps"] != 30000
    gap_ds["steps"] = ds_short["steps"][keep_gap]
    gap_ds["time_ps"] = ds_short["time_ps"][keep_gap]
    gap_ds["series"] = {k: v[keep_gap] for k, v in ds_short["series"].items()}
    with pytest.raises(ValueError, match="non-uniform step stride"):
        paired._extract_raw_series_for_window(gap_ds, paired.WINDOW_25_50)


def test_independent_stationary_seeds_and_mandatory_caveats(tmp_path: Path) -> None:
    s7 = _write_scalars_seed(tmp_path / "seed-7", seed=7, n_samples=2001)
    s19 = _write_scalars_seed(tmp_path / "seed-19", seed=19, n_samples=4001)
    out_dir = tmp_path / "audit-out"

    rc = paired.main(
        [
            "--seed7-dir",
            str(s7),
            "--seed19-dir",
            str(s19),
            "--out-dir",
            str(out_dir),
            "--input-evidence",
            "project-derived",
        ]
    )
    assert rc == 0
    rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    md = (out_dir / "report.md").read_text(encoding="utf-8")

    # Mandatory governance flags.
    assert rep["formal_pass_fail"] is False
    assert rep["density_margin_applied"] is False
    assert rep["relaxed_margins_applied"] is False
    assert rep["bulk_water_compressibility_certified"] is False
    assert rep["shape_stationarity_is_universal_liquid_requirement"] is False
    assert rep["zero_post_selection"] is True
    assert "LangevinMiddle" in rep["caveats"]["velocity_convention"]
    assert "BAOAB" in rep["caveats"]["velocity_convention"]
    assert "independent equilibrium replicas" in rep["caveats"]["shared_start_structure_and_rng"]
    assert "universal liquid requirement" in rep["caveats"]["shape_stationarity"]

    # Common (25, 50] cross-seed and cross-engine.
    c25 = rep["common_25_50_ps"]
    for eng in ("mlx", "openmm"):
        cs = c25["cross_seed_seed19_minus_seed7"][eng]
        assert cs["is_independent_equilibrium_replica_pair"] is False
        assert cs["different_rng_seeds"] is True
        assert cs["primary_thermodynamic_status"] == "no_clear_difference_observed"
        assert cs["formal_pass_fail"] is False
        assert cs["equivalence_claimed"] is False
        vol_cmp = cs["observables"]["volume_angstrom3"]
        assert abs(vol_cmp["z_geyer_ips"]) < 3.0
        assert vol_cmp["ess_geyer_a"] > 500.0
        assert vol_cmp["ess_geyer_b"] > 500.0
        assert vol_cmp["both_blocking_plateaus_observed"] is True

    for slot in ("seed_7", "seed_19"):
        ce = c25["cross_engine_mlx_minus_openmm"][slot]
        assert ce["is_independent_equilibrium_replica_pair"] is False
        assert ce["primary_thermodynamic_status"] == "no_clear_difference_observed"
        t_cmp = ce["observables"]["temperature_K"]
        assert "velocity_convention_mismatch_caveat" in t_cmp["flags"]
        assert "LangevinMiddle" in t_cmp["caveat"]

    # Held-out (50, 100] and sub-windows (50, 75] vs (75, 100].
    h50 = rep["seed19_heldout_50_100_ps"]
    assert h50["engines"]["mlx"]["n_samples"] == 2000
    assert h50["cross_engine_mlx_minus_openmm"]["primary_thermodynamic_status"] == (
        "no_clear_difference_observed"
    )
    sub = rep["seed19_subwindows_50_75_vs_75_100_ps"]
    for eng in ("mlx", "openmm"):
        sw = sub["within_engine_75_100_minus_50_75"][eng]
        assert sw["relationship_kind"] == "adjacent_temporal_subwindows_same_trajectory"
        assert sw["is_independent_equilibrium_replica_pair"] is False
        assert sw["primary_thermodynamic_status"] == "no_clear_difference_observed"
        assert "adjacent_temporal_boundary_correlation" in (
            sw["observables"]["volume_angstrom3"]["flags"]
        )

    assert "no_clear_difference_observed" in md
    assert "independent_equilibrium_replica_pair=false" in md
    assert "bulk_water_compressibility_certified=false" in md


@pytest.mark.parametrize("shape_mode", ["ar1_diffusion", "random_walk"])
def test_seeded_shape_diffusion_isolated_from_universal_liquid_requirement(
    tmp_path: Path, shape_mode: str
) -> None:
    s7 = _write_scalars_seed(
        tmp_path / f"s7-{shape_mode}",
        seed=7,
        n_samples=2001,
        mlx_kwargs={"shape_mode": shape_mode},
        omm_kwargs={"shape_mode": shape_mode},
    )
    s19 = _write_scalars_seed(
        tmp_path / f"s19-{shape_mode}",
        seed=19,
        n_samples=4001,
        mlx_kwargs={"shape_mode": shape_mode},
        omm_kwargs={"shape_mode": shape_mode},
    )
    rep = paired.analyze_paired_seed_dirs(s7, s19, input_evidence="project-derived")

    c25 = rep["common_25_50_ps"]
    # Bulk thermodynamic observables remain stationary while shape diffuses.
    assert c25["cross_seed_seed19_minus_seed7"]["mlx"]["primary_thermodynamic_status"] == (
        "no_clear_difference_observed"
    )
    shape_grp = c25["seed_19"]["mlx"]["shape_group"]
    assert shape_grp["shape_stationarity_is_universal_liquid_requirement"] is False
    assert shape_grp["status"] in (
        "insufficient_data",
        "shape_nonstationarity_or_diffusion_flagged",
    )
    assert "universal liquid requirement" in shape_grp["caveat"]

    shape_cmp = c25["cross_seed_seed19_minus_seed7"]["mlx"]
    assert shape_cmp["shape_comparison_status"] == "insufficient_data"
    assert shape_cmp["observables"]["aspect_lx_ly"]["comparison_status"] == "insufficient_data"
    assert (
        "shape_not_universal_liquid_requirement"
        in shape_cmp["observables"]["aspect_lx_ly"]["flags"]
    )
    assert rep["formal_pass_fail"] is False


def test_biased_offset_detected_with_velocity_caveat(tmp_path: Path) -> None:
    s7 = _write_scalars_seed(
        tmp_path / "seed-7",
        seed=7,
        n_samples=2001,
        mlx_kwargs={"vol_mean": 235000.0, "pe_mean": -301700.0, "temp_mean": 299.2},
        omm_kwargs={"vol_mean": 235000.0, "pe_mean": -301700.0, "temp_mean": 300.0},
    )
    s19 = _write_scalars_seed(
        tmp_path / "seed-19",
        seed=19,
        n_samples=4001,
        mlx_kwargs={"vol_mean": 235250.0, "pe_mean": -301400.0, "temp_mean": 299.2},
        omm_kwargs={"vol_mean": 235000.0, "pe_mean": -301700.0, "temp_mean": 300.0},
    )
    rep = paired.analyze_paired_seed_dirs(s7, s19, input_evidence="project-derived")
    cs_mlx = rep["common_25_50_ps"]["cross_seed_seed19_minus_seed7"]["mlx"]
    assert cs_mlx["primary_thermodynamic_status"] == "mean_offset_detected"
    vol_cmp = cs_mlx["observables"]["volume_angstrom3"]
    assert vol_cmp["comparison_status"] == "mean_offset_detected"
    assert vol_cmp["mean_a_minus_b"] == pytest.approx(250.0, abs=60.0)
    assert vol_cmp["z_geyer_ips"] > 8.0
    assert vol_cmp["approx_two_sided_p_geyer_ips"] < 1e-6
    assert vol_cmp["formal_pass_fail"] is False

    # Cross-engine temperature offset carries explicit velocity-convention caveat.
    ce_s7 = rep["common_25_50_ps"]["cross_engine_mlx_minus_openmm"]["seed_7"]
    t_cmp = ce_s7["observables"]["temperature_K"]
    assert t_cmp["comparison_status"] == "mean_offset_detected"
    assert t_cmp["mean_a_minus_b"] == pytest.approx(-0.8, abs=0.25)
    assert "velocity_convention_mismatch_caveat" in t_cmp["flags"]
    assert "BAOAB" in t_cmp["caveat"]
    assert "LangevinMiddle" in t_cmp["caveat"]


def test_drifting_transient_and_insufficient_neff_return_insufficient_data(
    tmp_path: Path,
) -> None:
    # Linear drift transient (volume drifts +120 A^3/ps in seed-19).
    s7_d = _write_scalars_seed(tmp_path / "drift-s7", seed=7, n_samples=2001)
    s19_d = _write_scalars_seed(
        tmp_path / "drift-s19",
        seed=19,
        n_samples=4001,
        mlx_kwargs={"vol_drift": 120.0, "pe_drift": -50.0},
    )
    rep_d = paired.analyze_paired_seed_dirs(s7_d, s19_d, input_evidence="project-derived")
    vol_d = rep_d["common_25_50_ps"]["cross_seed_seed19_minus_seed7"]["mlx"]["observables"][
        "volume_angstrom3"
    ]
    assert vol_d["comparison_status"] == "insufficient_data"
    assert vol_d["approx_two_sided_p_geyer_ips"] is None
    assert "a_linear_drift_detected" in vol_d["insufficient_reasons"]
    assert "large_apparent_z_under_insufficient_data" in vol_d["flags"]
    assert rep_d["seed19_heldout_50_100_ps"]["engines"]["mlx"]["status"] == "insufficient_data"
    assert (
        rep_d["seed19_subwindows_50_75_vs_75_100_ps"]["within_engine_75_100_minus_50_75"]["mlx"][
            "observables"
        ]["volume_angstrom3"]["comparison_status"]
        == "insufficient_data"
    )

    # Very slow stationary AR(1) yielding insufficient N_eff (< 20 on 1000 samples).
    s7_l = _write_scalars_seed(
        tmp_path / "lowess-s7",
        seed=7,
        n_samples=2001,
        mlx_kwargs={"vol_phi": 0.99},
    )
    s19_l = _write_scalars_seed(
        tmp_path / "lowess-s19",
        seed=19,
        n_samples=4001,
        mlx_kwargs={"vol_phi": 0.99},
    )
    rep_l = paired.analyze_paired_seed_dirs(s7_l, s19_l, input_evidence="project-derived")
    vol_l = rep_l["common_25_50_ps"]["cross_seed_seed19_minus_seed7"]["mlx"]["observables"][
        "volume_angstrom3"
    ]
    assert vol_l["comparison_status"] == "insufficient_data"
    assert vol_l["approx_two_sided_p_geyer_ips"] is None
    assert (
        "a_low_ess_geyer_ips" in vol_l["insufficient_reasons"]
        or "b_low_ess_geyer_ips" in vol_l["insufficient_reasons"]
    )
    assert rep_l["formal_pass_fail"] is False


def test_barostat_adaptation_and_openmm_sentinels(tmp_path: Path) -> None:
    s7 = _write_scalars_seed(
        tmp_path / "baro-s7",
        seed=7,
        n_samples=2001,
        mlx_kwargs={"shape_mode": "barostat_moves", "early_adaptation": True},
        omm_kwargs={
            "shape_mode": "barostat_moves",
            "early_adaptation": False,
            "has_pressure_diagonal": False,
            "has_barostat_accepted": False,
        },
    )
    rep = paired.analyze_single_seed_dir(s7, input_evidence="project-derived")

    # Full-trajectory context detects Q1 adaptation shift on MLX and steady moves on OpenMM.
    ctx_mlx = rep["full_trajectory_barostat_context"]["mlx"]
    assert ctx_mlx["scope"] == "context_only_not_evaluation_window"
    assert ctx_mlx["proposal_step_size_logged"] is False
    assert ctx_mlx["adaptation_status"] == "adaptation_activity_flagged"
    assert 1 in ctx_mlx["quarters_outside_reference_band"]
    assert ctx_mlx["q1_vs_q4"]["q4_minus_q1_rate"] > 0.10
    assert ctx_mlx["q1_vs_q4"]["two_proportion_z"] > 3.0
    assert ctx_mlx["q1_vs_q4"]["q4_over_q1_median_rel_abs_dv_ratio"] < 0.5
    assert ctx_mlx["axes_changed_per_transition_histogram"]["2"] == 0
    assert ctx_mlx["axes_changed_per_transition_histogram"]["3"] == 0
    assert ctx_mlx["counter_audit"]["barostat_accepted_counter_available"] is True
    assert ctx_mlx["counter_audit"]["observed_vs_metadata_accepted_match"] is True
    assert "not_per_axis_acceptance_rate" in ctx_mlx["per_axis"]["x"]["denominator_note"]

    ctx_omm = rep["full_trajectory_barostat_context"]["openmm"]
    assert ctx_omm["adaptation_status"] == "no_strong_adaptation_shift_observed"
    assert ctx_omm["counter_audit"]["barostat_accepted_counter_available"] is False
    assert ctx_omm["counter_audit"]["metadata_barostat_accepted"] is None
    assert ctx_omm["counter_audit"]["observed_vs_array_match"] is True

    # Single-seed mode marks uncovered 50..100 ps windows as insufficient_data.
    assert rep["windows"]["w_25_50"]["engines"]["mlx"]["available"] is True
    assert rep["windows"]["w_50_100"]["engines"]["mlx"]["available"] is False
    assert rep["windows"]["w_50_100"]["engines"]["mlx"]["status"] == "insufficient_data"
    assert (
        rep["windows"]["w_25_50"]["engines"]["openmm"]["directional_pressure_summary"][
            "diagonal_pressure_available"
        ]
        is False
    )


def test_dense_trajectory_npz_and_mixed_format_skip_coordinates(tmp_path: Path) -> None:
    s7 = _write_dense_trajectory_seed(tmp_path / "traj-s7", seed=7, n_samples=2001)
    s19 = _write_scalars_seed(tmp_path / "scal-s19", seed=19, n_samples=4001)

    real_load = np.load
    accessed_keys: list[str] = []

    class _TrackingNpz:
        def __init__(self, inner: np.lib.npyio.NpzFile) -> None:
            self._inner = inner

        @property
        def files(self) -> list[str]:
            return self._inner.files

        def __getitem__(self, key: str) -> np.ndarray:
            accessed_keys.append(key)
            return self._inner[key]

        def __enter__(self) -> _TrackingNpz:
            self._inner.__enter__()
            return self

        def __exit__(self, *args) -> None:
            self._inner.__exit__(*args)

    def _wrapped_load(*args, **kwargs):
        return _TrackingNpz(real_load(*args, **kwargs))

    with mock.patch("scripts.analyze_dhfr_npt_stats.np.load", side_effect=_wrapped_load):
        rep = paired.analyze_paired_seed_dirs(s7, s19, input_evidence="project-derived")

    assert "sampled_positions" not in accessed_keys
    assert "sampled_velocities" not in accessed_keys
    s7_mlx = rep["common_25_50_ps"]["seed_7"]["mlx"]
    s7_omm = rep["common_25_50_ps"]["seed_7"]["openmm"]
    assert s7_mlx["source_kind"] == "dhfr_mlx_trajectory_npz"
    assert s7_omm["source_kind"] == "dhfr_openmm_trajectory_npz"
    assert s7_omm["constraint_provenance"] == "post_discard.npz_aligned_window"
    assert s7_omm["observables"]["constraint_error_angstrom"]["summary"]["mean"] == pytest.approx(
        7.5e-7
    )
    assert rep["common_25_50_ps"]["seed_19"]["mlx"]["source_kind"] == "dhfr_scalars_v1_npz"

    # Reject identical seed metadata unless allow_same_seed=True.
    with pytest.raises(ValueError, match="identical seed"):
        paired.analyze_paired_seed_dirs(s7, s7)
    self_rep = paired.analyze_paired_seed_dirs(s7, s7, allow_same_seed=True)
    assert self_rep["common_25_50_ps"]["cross_seed_seed19_minus_seed7"]["mlx"]["available"] is True

    # CLI rejects invalid flag combinations and exposes no post-selection window flags.
    with pytest.raises(SystemExit):
        paired.main(["--single-seed-dir", str(s7), "--seed7-dir", str(s7)])
    with pytest.raises(SystemExit):
        paired.main(["--seed7-dir", str(s7)])
    with pytest.raises(SystemExit):
        paired.main(["--single-seed-dir", str(s7), "--start-step", "30000"])


@pytest.mark.data
@pytest.mark.skipif(
    not SEED7_PILOT_DIR.is_dir(),
    reason=f"Optional local seed-7 pilot fixture unavailable at {SEED7_PILOT_DIR}",
)
def test_optional_local_seed7_pilot_single_seed_validation(tmp_path: Path) -> None:
    out_dir = tmp_path / "seed7-audit"
    rc = paired.main(
        [
            "--single-seed-dir",
            str(SEED7_PILOT_DIR),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert rep["schema"] == paired.SINGLE_SEED_SCHEMA
    assert rep["seed"] == 7
    assert rep["formal_pass_fail"] is False
    assert rep["windows"]["w_25_50"]["engines"]["mlx"]["n_samples"] == 1000
    assert rep["windows"]["w_25_50"]["engines"]["openmm"]["n_samples"] == 1000
    assert rep["windows"]["w_50_100"]["engines"]["mlx"]["status"] == "insufficient_data"
    assert rep["windows"]["w_50_75"]["engines"]["mlx"]["status"] == "insufficient_data"
    assert rep["windows"]["w_75_100"]["engines"]["mlx"]["status"] == "insufficient_data"
