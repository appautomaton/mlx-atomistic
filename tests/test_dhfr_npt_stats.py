"""CPU-only unit, synthetic-truth, and read-only historical tests for analyze_dhfr_npt_stats."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from scripts import analyze_dhfr_npt_stats as stats

REPO_ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_ROOT = REPO_ROOT / "results" / "science-c361d1e" / "dhfr-long"
SMOKE_SCALARS_ROOT = (
    REPO_ROOT / "results" / "dhfr-stream-smoke-a6f1022" / "stream" / "seed-7"
)


def _simulate_ar1(
    rng: np.random.Generator, n: int, phi: float, sigma_eps: float = 1.0
) -> np.ndarray:
    """Simulate a stationary Gaussian AR(1) process with known analytical moments."""
    stationary_std = sigma_eps / math.sqrt(1.0 - phi * phi)
    x = np.empty(n, dtype=np.float64)
    x[0] = rng.normal(0.0, stationary_std)
    eps = rng.normal(0.0, sigma_eps, size=n - 1)
    for idx in range(1, n):
        x[idx] = phi * x[idx - 1] + eps[idx - 1]
    return x


def _simulate_two_state_markov(
    rng: np.random.Generator,
    n: int,
    switch_prob: float,
    amplitude: float = 5.0,
    noise_std: float = 0.0,
) -> np.ndarray:
    """Simulate a symmetric two-state Markov chain with exact ACF (1 - 2p)^k."""
    state = np.empty(n, dtype=np.float64)
    state[0] = amplitude if rng.random() < 0.5 else -amplitude
    flips = rng.random(size=n - 1) < switch_prob
    for idx in range(1, n):
        state[idx] = -state[idx - 1] if flips[idx - 1] else state[idx - 1]
    if noise_std > 0.0:
        state = state + rng.normal(0.0, noise_std, size=n)
    return state


def test_white_noise_matches_analytical_truth() -> None:
    rng = np.random.default_rng(12345)
    n = 20000
    sigma = 2.5
    mu = 10.0
    x = rng.normal(mu, sigma, size=n)
    t = np.arange(n, dtype=np.float64) * 0.01

    report = stats.analyze_scalar_series(x, time_ps=t)

    # Analytical ACF: rho(0)=1, rho(k>=1)=0.
    assert report["acf"]["lags"][0] == pytest.approx(1.0, abs=1e-12)
    assert max(abs(v) for v in report["acf"]["lags"][1:21]) < 0.03

    # Analytical Geyer IPS and Sokal: g=1.0, sokal_tau_int=0.5, ESS=N.
    true_se = sigma / math.sqrt(n)
    assert report["geyer_ips"]["statistical_inefficiency_g"] == pytest.approx(1.0, abs=0.05)
    assert report["geyer_ips"]["sokal_tau_int"] == pytest.approx(0.5, abs=0.025)
    assert report["geyer_ips"]["ess"] / n == pytest.approx(1.0, abs=0.05)
    assert report["geyer_ips"]["se_mean"] == pytest.approx(true_se, rel=0.05)
    assert report["geyer_ips"]["truncated_at_end"] is False

    assert report["sokal"]["sokal_tau_int"] == pytest.approx(0.5, abs=0.025)
    assert report["sokal"]["statistical_inefficiency_g"] == pytest.approx(1.0, abs=0.05)
    assert report["sokal"]["window_converged"] is True
    assert report["sokal"]["se_mean"] == pytest.approx(true_se, rel=0.05)

    # Flyvbjerg-Petersen blocking plateaus immediately at sigma / sqrt(N).
    assert report["blocking"]["plateau_observed"] is True
    assert report["blocking"]["plateau_se"] == pytest.approx(true_se, rel=0.05)

    # Drift, half-window, Geweke, and MSER-5 show no false non-stationarity.
    assert abs(report["linear_drift"]["slope"]) < 0.01
    assert abs(report["linear_drift"]["autocorr_adjusted_z"]) < 3.0
    assert report["linear_drift"]["drift_status"] == "no_clear_drift_observed"
    assert abs(report["half_window"]["z_within_half_geyer"]) < 3.0
    assert abs(report["half_window"]["z_block"]) < 3.0
    assert report["half_window"]["block_se_reliable"] is True
    assert report["geweke"]["reliable"] is True
    assert abs(report["geweke"]["z_score"]) < 3.0
    assert report["mser_5"]["discard_fraction"] < 0.15
    assert report["mser_5"]["reduction_ratio"] > 0.9
    assert report["diagnostics"]["sampling_status"] == "adequate_for_mean_se_only"
    assert report["diagnostics"]["formal_pass_fail"] is False


@pytest.mark.parametrize("phi", [0.0, 0.5, 0.8, 0.9])
def test_exact_ar1_acf_in_geyer_and_sokal(phi: float) -> None:
    # Check closed-form ACF directly against g=(1+phi)/(1-phi) and tau=g/2.
    lags = np.arange(1000, dtype=np.float64)
    rho = phi**lags
    true_g = (1.0 + phi) / (1.0 - phi)
    true_tau = 0.5 * true_g

    g_res = stats.geyer_ips(rho, n=10000)
    assert g_res["statistical_inefficiency_g"] == pytest.approx(true_g, rel=1e-6)
    assert g_res["sokal_tau_int"] == pytest.approx(true_tau, rel=1e-6)
    assert g_res["ess"] == pytest.approx(10000.0 / true_g, rel=1e-6)

    s_res = stats.sokal_tau_int(rho, n=10000, c=5.0)
    assert s_res["window_converged"] is True
    assert s_res["sokal_tau_int"] == pytest.approx(true_tau, rel=0.03)
    assert s_res["statistical_inefficiency_g"] == pytest.approx(true_g, rel=0.03)


@pytest.mark.parametrize("phi", [0.5, 0.8])
def test_simulated_ar1_matches_analytical_truth(phi: float) -> None:
    rng = np.random.default_rng(2026 + int(phi * 100))
    n = 40000
    sigma_eps = 1.0
    x = _simulate_ar1(rng, n=n, phi=phi, sigma_eps=sigma_eps)

    true_g = (1.0 + phi) / (1.0 - phi)
    true_tau = 0.5 * true_g
    true_se = sigma_eps / ((1.0 - phi) * math.sqrt(n))

    report = stats.analyze_scalar_series(x, max_acf_lags_saved=10)
    # Check ACF at lags 1..5 against phi^k.
    for lag in range(1, 6):
        assert report["acf"]["lags"][lag] == pytest.approx(phi**lag, abs=0.03)

    assert report["geyer_ips"]["statistical_inefficiency_g"] == pytest.approx(true_g, rel=0.15)
    assert report["geyer_ips"]["sokal_tau_int"] == pytest.approx(true_tau, rel=0.15)
    assert report["geyer_ips"]["se_mean"] == pytest.approx(true_se, rel=0.10)

    assert report["sokal"]["window_converged"] is True
    assert report["sokal"]["sokal_tau_int"] == pytest.approx(true_tau, rel=0.15)
    assert report["sokal"]["se_mean"] == pytest.approx(true_se, rel=0.10)

    assert report["blocking"]["plateau_observed"] is True
    assert report["blocking"]["plateau_se"] == pytest.approx(true_se, rel=0.15)


def test_short_correlated_ar1_flags_insufficiency() -> None:
    rng = np.random.default_rng(77)
    x = _simulate_ar1(rng, n=200, phi=0.95, sigma_eps=1.0)
    report = stats.analyze_scalar_series(x)

    assert report["geyer_ips"]["ess"] < stats.MIN_ESS_ADEQUATE
    assert report["diagnostics"]["sampling_status"].startswith("insufficient")
    assert "low_ess_geyer_ips" in report["diagnostics"]["flags"]
    assert report["diagnostics"]["formal_pass_fail"] is False


def test_linear_drift_detected_by_all_stationarity_diagnostics() -> None:
    rng = np.random.default_rng(314)
    n = 400
    t = np.linspace(0.0, 10.0, n)
    true_slope = 1.2
    true_intercept = 50.0
    sigma = 0.5
    x = true_intercept + true_slope * t + rng.normal(0.0, sigma, size=n)

    true_r2 = float(np.var(true_slope * t) / (np.var(true_slope * t) + sigma * sigma))
    t1, t2 = np.array_split(t, 2)
    true_half_diff = float(true_slope * (np.mean(t2) - np.mean(t1)))

    report = stats.analyze_scalar_series(x, time_ps=t)

    assert report["linear_drift"]["slope"] == pytest.approx(true_slope, abs=0.05)
    assert report["linear_drift"]["r_squared"] == pytest.approx(true_r2, abs=0.03)
    assert report["linear_drift"]["drift_status"] == "drift_detected"
    assert report["linear_drift"]["autocorr_adjusted_z"] > 10.0

    assert report["summary"]["second_minus_first_half_mean"] == pytest.approx(
        true_half_diff, abs=0.25
    )
    # For 4 blocks per half of a noiseless ramp, analytical z_block is 4.382.
    assert report["half_window"]["status"] == "half_shift_detected"
    assert report["half_window"]["z_within_half_geyer"] > 3.0
    assert report["half_window"]["z_block"] == pytest.approx(4.382, abs=0.35)

    # Segment B (last 50%) itself contains a ramp, inflating S_B(0); z is still ~ -8.
    assert report["geweke"]["z_score"] < -5.0
    assert report["geweke"]["status"] == "nonstationary_flagged"
    assert report["blocking"]["plateau_observed"] is False
    assert report["mser_5"]["at_search_boundary"] is True
    assert report["diagnostics"]["sampling_status"] == "insufficient_nonstationary"


def test_step_transient_recovered_by_mser_and_detected_by_within_half_se() -> None:
    rng = np.random.default_rng(999)
    n = 400
    step_idx = 120
    jump = 8.0
    sigma = 0.5
    x = rng.normal(0.0, sigma, size=n)
    x[step_idx:] += jump
    steps = np.arange(n, dtype=np.int64) * 25
    t = steps.astype(np.float64) * 0.001

    report = stats.analyze_scalar_series(x, time_ps=t, steps=steps)

    # MSER-raw and MSER-5 recover the true step index precisely.
    assert abs(report["mser_raw"]["discard_index"] - step_idx) <= 2
    assert abs(report["mser_5"]["discard_index"] - step_idx) <= 5
    assert report["mser_5"]["discard_step"] == steps[report["mser_5"]["discard_index"]]
    assert report["mser_5"]["reduction_ratio"] < 0.05

    # Half 1 has 120 points at 0 and 80 at +8. Half 2 has 200 points at +8.
    expected_half_diff = jump * (step_idx / (n / 2))
    assert report["summary"]["second_minus_first_half_mean"] == pytest.approx(
        expected_half_diff, abs=0.25
    )

    # Step sits inside half 1 ([0, 0, 3.2, 8.0] blocks), so analytical z_block is ~2.75.
    assert report["half_window"]["z_within_half_geyer"] > 3.0
    assert report["half_window"]["z_block"] == pytest.approx(2.75, abs=0.5)
    assert report["geweke"]["z_score"] < -20.0
    assert report["diagnostics"]["sampling_status"] == "insufficient_nonstationary"

    # When the step falls at the midpoint, within-half Geyer IPS is completely unblinded.
    x_mid = rng.normal(0.0, sigma, size=n)
    x_mid[n // 2 :] += jump
    mid_rep = stats.analyze_scalar_series(x_mid, time_ps=t, steps=steps)
    assert mid_rep["half_window"]["z_within_half_geyer"] > 20.0
    assert mid_rep["half_window"]["z_block"] > 20.0
    assert mid_rep["half_window"]["status"] == "half_shift_detected"

    # After truncating at MSER-5 discard index, post-discard tail behaves as white noise.
    tail = x[report["mser_5"]["discard_index"] :]
    tail_report = stats.analyze_scalar_series(tail)
    assert tail_report["summary"]["mean"] == pytest.approx(jump, abs=0.1)
    assert tail_report["geyer_ips"]["statistical_inefficiency_g"] == pytest.approx(1.0, abs=0.25)
    assert tail_report["linear_drift"]["drift_status"] == "no_clear_drift_observed"


def test_bimodal_two_state_markov_and_stalled_constant_series() -> None:
    rng = np.random.default_rng(42)
    p_switch = 0.02
    # Exact analytical ACF for symmetric two-state Markov chain: rho(k) = (1 - 2p)^k.
    # Therefore g = (1 + (1-2p)) / (1 - (1-2p)) = (1 - p) / p = 49.0.
    true_g = (1.0 - p_switch) / p_switch
    true_tau = 0.5 * true_g
    x_long = _simulate_two_state_markov(rng, n=40000, switch_prob=p_switch, amplitude=5.0)
    long_rep = stats.analyze_scalar_series(x_long, max_acf_lags_saved=10)
    assert long_rep["acf"]["lags"][1] == pytest.approx(1.0 - 2.0 * p_switch, abs=0.02)
    assert long_rep["geyer_ips"]["statistical_inefficiency_g"] == pytest.approx(true_g, rel=0.2)
    assert long_rep["sokal"]["sokal_tau_int"] == pytest.approx(true_tau, rel=0.2)

    # Short realization of slow bimodal switching flags insufficiency.
    x_short = _simulate_two_state_markov(rng, n=200, switch_prob=0.005, amplitude=5.0)
    x_short[:100] = -5.0
    x_short[100:] = 5.0
    x_short += rng.normal(0.0, 0.2, size=200)
    short_rep = stats.analyze_scalar_series(x_short)
    assert short_rep["diagnostics"]["sampling_status"].startswith("insufficient")
    assert short_rep["geyer_ips"]["ess"] < stats.MIN_ESS_ADEQUATE

    # Stalled constant series must never report ESS == N.
    stalled = np.full(100, 236000.0, dtype=np.float64)
    stalled_rep = stats.analyze_scalar_series(stalled)
    assert stalled_rep["summary"]["is_constant"] is True
    assert stalled_rep["geyer_ips"]["ess"] is None
    assert stalled_rep["sokal"]["ess"] is None
    assert stalled_rep["blocking"]["plateau_observed"] is False
    assert stalled_rep["diagnostics"]["sampling_status"] == "insufficient_constant_or_stalled"


def test_apparent_kappa_t_exact_formula_and_guardrail_caveat() -> None:
    vol = np.array([1000.0, 1002.0, 998.0, 1001.0, 999.0], dtype=np.float64)
    temp = 300.0
    expected = (
        float(np.var(vol, ddof=1))
        / (stats.BOLTZMANN_KJ_MOL_K * temp * float(np.mean(vol)))
        * stats.BAR_KJ_MOL_ANGSTROM3
    )
    res = stats.compute_apparent_kappa_t(vol, temperature_K=temp, volume_ess_geyer_ips=4.0)
    assert res["apparent_kappa_T_bar_inv"] == pytest.approx(expected, rel=1e-12)
    assert res["apparent_kappa_T_gpa_inv"] == pytest.approx(expected * 1e4, rel=1e-12)
    assert res["do_not_certify_against_bulk_water"] is True
    assert res["reliable_estimate"] is False
    assert "bulk-water" in res["caveat"]
    assert res["approx_relative_se_gaussian_note"] == pytest.approx(math.sqrt(0.5), rel=1e-12)


def test_wide_error_bars_never_produce_a_pass() -> None:
    # Small mean diff buried inside huge variance and low ESS.
    rng = np.random.default_rng(55)
    n = 120
    steps = np.arange(1, n + 1, dtype=np.int64) * 25
    t = steps.astype(np.float64) * 0.001
    v_mlx = 235000.0 + 100.0 * _simulate_ar1(rng, n=n, phi=0.95)
    v_omm = 235010.0 + 100.0 * _simulate_ar1(rng, n=n, phi=0.95)

    def _make_ds(engine: str, vol: np.ndarray) -> dict:
        return {
            "source_path": f"mem://{engine}",
            "source_kind": "synthetic",
            "engine": engine,
            "evidence": "project-derived",
            "steps": steps,
            "time_ps": t,
            "series": {
                "volume_angstrom3": vol,
                "density_g_cm3": 240000.0 / vol,
                "temperature_K": np.full(n, 300.0),
                "pressure_bar": rng.normal(1.0, 150.0, size=n),
                "potential_energy_kj_mol": -300000.0 + rng.normal(0.0, 500.0, size=n),
                "kinetic_energy_kj_mol": 60000.0 + rng.normal(0.0, 300.0, size=n),
                "total_energy_kj_mol": -240000.0 + rng.normal(0.0, 500.0, size=n),
                "constraint_error_angstrom": np.full(n, 1e-6),
            },
            "discard_through_step": 0,
            "target_temperature_K": 300.0,
            "velocity_convention": stats.VELOCITY_CONVENTIONS[engine],
            "pressure_method": stats.PRESSURE_METHODS[engine],
        }

    ds_m = _make_ds("mlx", v_mlx)
    ds_o = _make_ds("openmm", v_omm)
    rep_m = stats.analyze_dataset(ds_m, discard_through_step=0)
    rep_o = stats.analyze_dataset(ds_o, discard_through_step=0)
    comp = stats.compare_engine_reports(ds_m, ds_o, rep_m, rep_o)

    assert comp["formal_pass_fail"] is False
    assert comp["density_margin_applied"] is False
    vol_cmp = comp["post_discard_differences"]["volume_angstrom3"]
    assert vol_cmp["comparison_precision_status"] == "insufficient_statistical_evidence"
    assert vol_cmp["formal_pass_fail"] is False
    assert "full-step projected baoab" in comp["velocity_convention_caveat"].lower()
    assert "LangevinMiddle" in comp["velocity_convention_caveat"]
    assert "conformational equilibrium" in comp["conformational_equilibrium_caveat"]


def test_loaders_skip_positions_and_validate_inputs(tmp_path: Path) -> None:
    n = 17
    steps = np.arange(n, dtype=np.int64) * 25
    cells = np.zeros((n, 3, 3), dtype=np.float32)
    for i in range(n):
        bump = 0.01 if i in (2, 5, 9, 14) else 0.0
        cells[i] = np.diag([62.0 + bump * i, 62.1, 61.9])
    p_tensor = np.zeros((n, 3, 3), dtype=np.float32)
    for i in range(n):
        p_tensor[i] = np.array(
            [[1.0, 0.2, 0.0], [0.2, 2.0, -0.1], [0.0, -0.1, 3.0]],
            dtype=np.float32,
        ) * stats.BAR_KJ_MOL_ANGSTROM3
    p_iso = np.diagonal(p_tensor, axis1=1, axis2=2).mean(axis=1)
    meta = {
        "dt": 0.001,
        "barostat_interval": 25,
        "barostat_attempts": n - 1,
        "barostat_accepted": 7,
        "temperature": 300.0,
        "seed": 11,
    }
    mlx_path = tmp_path / "trajectory.npz"
    np.savez(
        mlx_path,
        sampled_steps=steps,
        diagnostic_steps=steps,
        sampled_positions=np.zeros((n, 5, 3), dtype=np.float32),
        sampled_velocities=np.zeros((n, 5, 3), dtype=np.float32),
        cell_history=cells,
        kinetic_energy=np.full(n, 60000.0, dtype=np.float32),
        potential_energy=np.full(n, -300000.0, dtype=np.float32),
        temperature=np.full(n, 300.0, dtype=np.float32),
        pressure=p_iso,
        pressure_tensor=p_tensor,
        constraint_max_error=np.full(n, 1e-5, dtype=np.float32),
        metadata_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
    )

    with np.load(mlx_path, allow_pickle=False) as raw:
        assert "sampled_positions" in raw.files
    ds = stats.load_dhfr_trajectory_npz(
        mlx_path, total_mass_dalton=144510.77, thermal_dof=48381, verify_hashes=False
    )
    assert ds["engine"] == "mlx"
    assert ds["series"]["pressure_bar"][0] == pytest.approx(2.0, abs=1e-4)
    assert ds["series"]["pressure_off_diag_max_abs_bar"][0] == pytest.approx(0.2, abs=1e-4)
    assert ds["series"]["aspect_lx_lz"][0] == pytest.approx(62.0 / 61.9, rel=1e-6)
    assert ds["cell_changes"]["cadence_matched"] is True

    rep = stats.analyze_dataset(ds, discard_through_step=100, mser_batch=1)
    assert "mser_1" not in rep["full_trajectory"]["observables"]["volume_angstrom3"]
    assert rep["full_trajectory"]["barostat_acceptance"]["available"] is True
    quarters = rep["full_trajectory"]["barostat_acceptance"]["overall"]["quarters"]
    assert sum(q["attempts"] for q in quarters) == n - 1
    assert quarters[0]["step_start_exclusive"] == 0

    # Generic nested JSON and flat JSON and NPZ loaders.
    nested_json = tmp_path / "generic_nested.json"
    nested_json.write_text(
        json.dumps(
            {
                "metadata": {"temperature_K": 300.0, "engine": "toy"},
                "time_ps": (np.arange(30) * 0.1).tolist(),
                "series": {"volume_angstrom3": (1000.0 + np.linspace(0, 5, 30)).tolist()},
            }
        ),
        encoding="utf-8",
    )
    gds = stats.load_generic_scalar_series(nested_json)
    assert gds["engine"] == "toy"
    assert gds["series"]["volume_angstrom3"].size == 30

    flat_json = tmp_path / "generic_flat.json"
    flat_json.write_text(
        json.dumps({"time_ps": [0.0, 0.1, 0.2, 0.3], "pressure_bar": [1.0, 2.0, 1.5, 0.5]}),
        encoding="utf-8",
    )
    fds = stats.load_generic_scalar_series(flat_json)
    assert fds["series"]["pressure_bar"].size == 4

    generic_npz = tmp_path / "generic.npz"
    np.savez(
        generic_npz,
        step=np.arange(10, dtype=np.int64) * 5,
        cell=np.tile([10.0, 11.0, 12.0], (10, 1)),
        pressure_diagonal_bar=np.tile([1.0, 2.0, 3.0], (10, 1)),
    )
    nds = stats.load_generic_scalar_series(generic_npz, dt_ps=0.002, total_mass_dalton=600.0)
    assert nds["series"]["volume_angstrom3"][0] == pytest.approx(1320.0)
    assert nds["series"]["pressure_bar"][0] == pytest.approx(2.0)
    assert "density_g_cm3" in nds["series"]

    # CLI smoke test on generic JSON.
    out_json = tmp_path / "cli_out.json"
    rc = stats.main(["--input", str(nested_json), "--out-json", str(out_json)])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["formal_pass_fail"] is False
    assert payload["full_trajectory"]["apparent_kappa_T"]["do_not_certify_against_bulk_water"]

    # Reject non-finite values and shape mismatches.
    bad_json = tmp_path / "bad.json"
    bad_json.write_text(
        json.dumps({"time_ps": [0.0, 0.1, 0.2], "volume_angstrom3": [1.0, float("inf"), 2.0]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-finite"):
        stats.load_generic_scalar_series(bad_json)

    mismatch_json = tmp_path / "mismatch.json"
    mismatch_json.write_text(
        json.dumps({"time_ps": [0.0, 0.1, 0.2], "volume_angstrom3": [1.0, 2.0]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="length"):
        stats.load_generic_scalar_series(mismatch_json)


def test_read_only_npz_never_indexes_coordinates(tmp_path: Path) -> None:
    n = 10
    steps = np.arange(n, dtype=np.int64) * 25
    cells = np.tile(np.eye(3, dtype=np.float64) * 50.0, (n, 1, 1))
    path = tmp_path / "openmm_traj.npz"
    np.savez(
        path,
        sampled_steps=steps,
        sampled_positions=np.zeros((n, 4, 3), dtype=np.float64),
        sampled_velocities=np.zeros((n, 4, 3), dtype=np.float64),
        cell_history=cells,
        kinetic_energy=np.full(n, 100.0, dtype=np.float64),
        potential_energy=np.full(n, -500.0, dtype=np.float64),
        pressure_diagonal_bar=np.zeros((n, 3), dtype=np.float64),
    )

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
        ds = stats.load_dhfr_trajectory_npz(path, dt_ps=0.001, verify_hashes=False)
    assert ds["engine"] == "openmm"
    assert "sampled_positions" not in accessed_keys
    assert "sampled_velocities" not in accessed_keys
    assert ds["constraint_provenance"] == "unavailable_in_openmm_trajectory_npz"


@pytest.mark.data
def test_historical_dhfr_runs_reproduce_comparison_and_coordinator_figures(
    tmp_path: Path,
) -> None:
    if not HISTORICAL_ROOT.is_dir():
        pytest.skip(f"Historical DHFR inputs unavailable at {HISTORICAL_ROOT}")

    out_dir = tmp_path / "dhfr-stats"
    rc = stats.main(
        [
            "--seed-dir",
            str(HISTORICAL_ROOT / "seed-313"),
            "--seed-dir",
            str(HISTORICAL_ROOT / "seed-7"),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "seed-313.json").is_file()
    assert (out_dir / "seed-7.json").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "summary.md").is_file()

    for seed_name in ("seed-313", "seed-7"):
        rep = json.loads((out_dir / f"{seed_name}.json").read_text(encoding="utf-8"))
        assert rep["comparison"]["historical_cross_check"]["matches"] is True
        assert rep["formal_pass_fail"] is False
        assert rep["density_margin_applied"] is False
        for eng in ("mlx", "openmm"):
            assert rep["engines"][eng]["artifact_check"]["matches_report"] is True
            assert rep["engines"][eng]["post_discard"]["apparent_kappa_T"][
                "do_not_certify_against_bulk_water"
            ]

    s7 = json.loads((out_dir / "seed-7.json").read_text(encoding="utf-8"))
    mlx_v = s7["engines"]["mlx"]["post_discard"]["observables"]["volume_angstrom3"]
    omm_v = s7["engines"]["openmm"]["post_discard"]["observables"]["volume_angstrom3"]

    assert mlx_v["summary"]["second_minus_first_half_mean"] == pytest.approx(-963.436, abs=0.01)
    assert omm_v["summary"]["second_minus_first_half_mean"] == pytest.approx(947.789, abs=0.01)
    assert mlx_v["geyer_ips"]["ess"] == pytest.approx(4.84, abs=0.02)
    assert omm_v["geyer_ips"]["ess"] == pytest.approx(3.86, abs=0.02)
    assert mlx_v["diagnostics"]["sampling_status"].startswith("insufficient")
    assert omm_v["diagnostics"]["sampling_status"].startswith("insufficient")


def _write_synthetic_scalars_npz(
    path: Path,
    *,
    engine: str,
    has_pressure_diagonal: bool,
    has_barostat_accepted: bool,
    p_diag_override: np.ndarray | None = None,
    accepted_override: np.ndarray | None = None,
    schema: str = stats.SCALARS_V1_SCHEMA,
) -> None:
    """Create a synthetic mlx-atomistic.dhfr-npt-scalars.v1 archive."""
    n = 12
    steps = np.arange(n, dtype=np.int64) * 25
    time_ps = steps.astype(np.float64) * 0.001
    lengths = np.tile(np.array([62.0, 62.1, 61.9], dtype=np.float64), (n, 1))
    lengths[4:, 0] -= 0.05
    lengths[8:, 2] += 0.04
    cells = np.zeros((n, 3, 3), dtype=np.float64)
    for idx in range(n):
        cells[idx] = np.diag(lengths[idx])
    vols = np.linalg.det(cells)
    total_mass = 144510.7723903656
    densities = (total_mass / stats.AVOGADRO) / (vols * 1e-24)
    if p_diag_override is not None:
        p_diag = p_diag_override
    elif has_pressure_diagonal:
        p_diag = np.tile(np.array([-10.0, 2.0, 14.0], dtype=np.float64), (n, 1))
    else:
        p_diag = np.full((n, 3), np.nan, dtype=np.float64)
    p_iso = (
        p_diag.mean(axis=1)
        if has_pressure_diagonal and np.isfinite(p_diag).all()
        else np.linspace(-50.0, 20.0, n)
    )
    attempts = np.arange(n, dtype=np.int64)
    obs_changes = np.zeros(n, dtype=np.int64)
    obs_changes[4:8] = 1
    obs_changes[8:] = 2
    if accepted_override is not None:
        accepted = accepted_override
    elif has_barostat_accepted:
        accepted = obs_changes.copy()
    else:
        accepted = np.full(n, -1, dtype=np.int64)
    meta = {
        "schema": schema,
        "engine": engine,
        "dt_ps": 0.001,
        "sample_interval": 25,
        "barostat_interval": 25,
        "total_steps": int(steps[-1]),
        "total_mass_dalton": total_mass,
        "thermal_degrees_of_freedom": 48381,
        "target_pressure_bar": 1.0,
        "seed": 7,
        "has_pressure_diagonal": has_pressure_diagonal,
        "has_barostat_accepted": has_barostat_accepted,
        "pressure_diagnostics": True,
    }
    np.savez(
        path,
        step=steps,
        time_ps=time_ps,
        cell_matrix_angstrom=cells,
        cell_lengths_angstrom=lengths,
        volume_angstrom3=vols,
        density_g_cm3=densities,
        pressure_bar=p_iso,
        pressure_diagonal_bar=p_diag,
        potential_energy_kj_mol=np.linspace(-300000.0, -300200.0, n),
        kinetic_energy_kj_mol=np.linspace(60300.0, 60350.0, n),
        total_energy_kj_mol=np.linspace(-239700.0, -239850.0, n),
        temperature_K=np.linspace(299.8, 300.2, n),
        constraint_max_error_angstrom=np.full(n, 1.2e-5, dtype=np.float64),
        barostat_attempts=attempts,
        barostat_accepted=accepted,
        barostat_observed_cell_changes=obs_changes,
        metadata_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
    )


def test_scalars_v1_loader_finite_and_all_nan_diagonal(tmp_path: Path) -> None:
    mlx_path = tmp_path / "mlx_scalars.npz"
    _write_synthetic_scalars_npz(
        mlx_path,
        engine="mlx",
        has_pressure_diagonal=True,
        has_barostat_accepted=True,
    )
    ds_mlx = stats.load_dhfr_scalars_npz(mlx_path)
    assert ds_mlx["source_kind"] == "dhfr_scalars_v1_npz"
    assert ds_mlx["engine"] == "mlx"
    assert ds_mlx["constraint_provenance"] == "scalars.npz:constraint_max_error_angstrom"
    assert ds_mlx["series"]["constraint_error_angstrom"][0] == pytest.approx(1.2e-5)
    assert ds_mlx["series"]["pressure_xx_bar"][0] == pytest.approx(-10.0)
    assert ds_mlx["series"]["pressure_anisotropy_spread_bar"][0] == pytest.approx(24.0)
    assert ds_mlx["pressure_metadata"]["diagonal_pressure_available"] is True
    assert ds_mlx["cell_changes"]["metadata_barostat_accepted"] == 2
    assert ds_mlx["cell_changes"]["observed_vs_metadata_accepted_match"] is True
    assert ds_mlx["cell_changes"]["observed_vs_array_match"] is True
    assert "barostat_attempts" not in ds_mlx["series"]
    assert "barostat_accepted" not in ds_mlx["series"]

    # Generic loader and CLI delegate natively to the scalars.v1 reader.
    delegated = stats.load_generic_scalar_series(mlx_path)
    assert delegated["source_kind"] == "dhfr_scalars_v1_npz"
    out_json = tmp_path / "scalars_cli.json"
    assert stats.main(["--input", str(mlx_path), "--out-json", str(out_json)]) == 0
    cli_rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert cli_rep["source_kind"] == "dhfr_scalars_v1_npz"
    assert cli_rep["barostat_metadata"]["metadata_barostat_accepted"] == 2

    # All-NaN diagonal pressure + -1 barostat_accepted sentinel must skip cleanly.
    omm_path = tmp_path / "openmm_scalars_nodiag.npz"
    _write_synthetic_scalars_npz(
        omm_path,
        engine="openmm",
        has_pressure_diagonal=False,
        has_barostat_accepted=False,
    )
    ds_omm = stats.load_dhfr_scalars_npz(omm_path)
    assert ds_omm["engine"] == "openmm"
    assert ds_omm["pressure_metadata"]["diagonal_pressure_available"] is False
    assert "pressure_xx_bar" not in ds_omm["series"]
    assert "pressure_yy_bar" not in ds_omm["series"]
    assert "pressure_zz_bar" not in ds_omm["series"]
    assert "pressure_anisotropy_spread_bar" not in ds_omm["series"]
    assert ds_omm["cell_changes"]["metadata_barostat_accepted"] is None
    assert ds_omm["cell_changes"]["observed_vs_metadata_accepted_match"] is None
    assert ds_omm["cell_changes"]["observed_vs_array_match"] is True

    rep_omm = stats.analyze_dataset(ds_omm, discard_through_step=100)
    assert rep_omm["barostat_metadata"]["metadata_barostat_accepted"] is None
    assert "pressure_bar" in rep_omm["full_trajectory"]["observables"]
    assert "pressure_xx_bar" not in rep_omm["full_trajectory"]["observables"]
    assert "constraint_error_angstrom" in rep_omm["full_trajectory"]["observables"]


def test_scalars_v1_loader_rejects_bad_sentinels_and_schema(tmp_path: Path) -> None:
    bad_pdiag = tmp_path / "bad_pdiag.npz"
    _write_synthetic_scalars_npz(
        bad_pdiag,
        engine="mlx",
        has_pressure_diagonal=True,
        has_barostat_accepted=True,
        p_diag_override=np.full((12, 3), np.nan, dtype=np.float64),
    )
    with pytest.raises(ValueError, match="pressure_diagonal_bar"):
        stats.load_dhfr_scalars_npz(bad_pdiag)

    bad_acc = tmp_path / "bad_acc.npz"
    _write_synthetic_scalars_npz(
        bad_acc,
        engine="mlx",
        has_pressure_diagonal=True,
        has_barostat_accepted=True,
        accepted_override=np.full(12, -1, dtype=np.int64),
    )
    with pytest.raises(ValueError, match="barostat_accepted"):
        stats.load_dhfr_scalars_npz(bad_acc)

    bad_schema = tmp_path / "bad_schema.npz"
    _write_synthetic_scalars_npz(
        bad_schema,
        engine="mlx",
        has_pressure_diagonal=True,
        has_barostat_accepted=True,
        schema="unexpected.schema.v0",
    )
    with pytest.raises(ValueError, match="schema"):
        stats.load_dhfr_scalars_npz(bad_schema)


@pytest.mark.data
def test_real_smoke_scalars_v1_read_only() -> None:
    if not SMOKE_SCALARS_ROOT.is_dir():
        pytest.skip(f"Smoke scalars inputs unavailable at {SMOKE_SCALARS_ROOT}")

    seed_rep = stats.analyze_seed_dir(
        SMOKE_SCALARS_ROOT, discard_steps=500, verify_hashes=False
    )
    assert seed_rep["engines"]["mlx"]["source_kind"] == "dhfr_scalars_v1_npz"
    assert seed_rep["engines"]["openmm"]["source_kind"] == "dhfr_scalars_v1_npz"
    assert seed_rep["engines"]["mlx"]["full_trajectory"]["n_samples"] == 41
    assert seed_rep["engines"]["openmm"]["full_trajectory"]["n_samples"] == 41
    assert seed_rep["engines"]["mlx"]["barostat_metadata"]["metadata_barostat_accepted"] == 4
    assert (
        seed_rep["engines"]["mlx"]["barostat_metadata"]["observed_vs_metadata_accepted_match"]
        is True
    )
    assert seed_rep["engines"]["openmm"]["barostat_metadata"]["metadata_barostat_accepted"] is None
    assert seed_rep["engines"]["mlx"]["pressure_metadata"]["diagonal_pressure_available"] is True
    assert seed_rep["engines"]["openmm"]["pressure_metadata"]["diagonal_pressure_available"] is True
    assert "constraint_error_angstrom" in (
        seed_rep["engines"]["openmm"]["full_trajectory"]["observables"]
    )
    assert seed_rep["formal_pass_fail"] is False
    # Delegating via load_generic_scalar_series produces the same schema.
    gen_omm = stats.load_generic_scalar_series(SMOKE_SCALARS_ROOT / "openmm" / "scalars.npz")
    assert gen_omm["source_kind"] == "dhfr_scalars_v1_npz"
    assert gen_omm["cell_changes"]["metadata_barostat_accepted"] is None
