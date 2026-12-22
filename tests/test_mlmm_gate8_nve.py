"""Check the drift fit, block errors and limits of the gate 8 NVE script."""

import importlib.util
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_mlmm_gate8_nve.py"


@pytest.fixture(scope="module")
def gate8():
    """Import the script and restore the variable that it sets for MLX."""

    previous = os.environ.get("MLX_ENABLE_TF32")
    spec = importlib.util.spec_from_file_location("run_mlmm_gate8_nve_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    # Dataclasses look their module up by name while the class body runs.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        assert os.environ["MLX_ENABLE_TF32"] == "0"
        yield module
    finally:
        del sys.modules[spec.name]
        if previous is None:
            os.environ.pop("MLX_ENABLE_TF32", None)
        else:
            os.environ["MLX_ENABLE_TF32"] = previous


def _runs(gate8, *, isolated=0.0, classical=0.0, error=0.0, hybrid=0.0, rms=(0.4, 0.1)):
    """Return report entries with chosen slopes, block errors and fluctuations."""

    values = (
        (isolated, 0.0, 0.1),
        (classical, error, 0.4),
        (hybrid, 0.01, rms[0]),
        (hybrid, 0.01, rms[1]),
    )
    return {
        plan.name: {
            "all_finite": True,
            "max_solute_extent_angstrom": 9.0,
            "drift": {
                "slope_kj_mol_ps": slope,
                "block_standard_error_kj_mol_ps": standard_error,
                "detrended_rms_kj_mol": fluctuation,
            },
        }
        for plan, (slope, standard_error, fluctuation) in zip(gate8.RUNS, values, strict=True)
    }


def test_locked_protocol(gate8):
    assert [(plan.system, plan.dt_ps, plan.steps) for plan in gate8.RUNS] == [
        ("isolated", 0.0005, 40_000),
        ("classical", 0.0005, 40_000),
        ("hybrid", 0.0005, 40_000),
        ("hybrid", 0.00025, 80_000),
    ]
    assert all(plan.dt_ps * plan.steps == pytest.approx(20.0) for plan in gate8.RUNS)
    for plan in gate8.RUNS:
        config = gate8.md_config(plan.steps, plan.dt_ps)
        assert config.diagnostic_interval * plan.dt_ps == pytest.approx(0.005)
        assert config.kinetic_energy_scale == 0.01
        assert config.force_to_acceleration_scale == 100.0
        assert config.boltzmann_constant == gate8.BOLTZMANN_CONSTANT_KJ_MOL_K
        assert not config.pressure_diagnostics


def test_drift_fit_recovers_a_line_and_its_fluctuation(gate8):
    times = np.arange(4001) * 0.005
    wave = 0.3 * np.sin(2.0 * np.pi * 50.0 * times)
    fit = gate8.fit_drift(times, -20_000.0 + 0.07 * times + wave)
    assert fit["slope_kj_mol_ps"] == pytest.approx(0.07, abs=2.0e-4)
    assert fit["detrended_rms_kj_mol"] == pytest.approx(0.3 / np.sqrt(2.0), rel=1.0e-3)


def test_block_error_matches_the_scatter_of_fitted_slopes(gate8):
    rng = np.random.default_rng(8)
    times = np.arange(2000) * 0.01
    # The noise stays correlated for 0.2 ps, much longer than one sample.
    kernel = np.ones(20) / 20.0
    fits = [
        gate8.fit_drift(times, np.convolve(rng.normal(size=2019), kernel, "valid"))
        for _ in range(300)
    ]
    scatter = np.std([fit["slope_kj_mol_ps"] for fit in fits], ddof=1)
    errors = [fit["block_standard_error_kj_mol_ps"] for fit in fits]
    assert np.sqrt(np.mean(np.square(errors))) == pytest.approx(scatter, rel=0.15)
    # An error that ignores the correlation would be about four times too small.
    independent = np.std(np.convolve(rng.normal(size=2019), kernel, "valid")) / np.sqrt(
        np.sum((times - times.mean()) ** 2)
    )
    assert scatter > 3.0 * independent


def test_drift_fit_rejects_short_or_mismatched_series(gate8):
    with pytest.raises(ValueError, match="equal length"):
        gate8.fit_drift(np.arange(50.0), np.arange(49.0))
    with pytest.raises(ValueError, match="cannot fill"):
        gate8.fit_drift(np.arange(39.0), np.arange(39.0))


@pytest.mark.parametrize(
    ("values", "failed"),
    [
        ({}, set()),
        ({"isolated": -0.02}, set()),
        ({"isolated": -0.0201}, {"isolated_solute_drift"}),
        # The floor of 0.05 applies when the baseline barely drifts.
        ({"hybrid": 0.05, "classical": 0.01}, set()),
        ({"hybrid": 0.051, "classical": 0.01}, {"hybrid_drift"}),
        # Twice the baseline slope or twice its error can raise the limit.
        ({"hybrid": -0.08, "classical": 0.04}, set()),
        ({"hybrid": 0.08, "error": 0.04}, set()),
        ({"hybrid": 0.081, "classical": 0.04}, {"hybrid_drift"}),
        # The ceiling holds no matter how much the baseline drifts.
        ({"hybrid": 0.1, "classical": 5.0}, set()),
        ({"hybrid": 0.101, "classical": 5.0, "error": 5.0}, {"hybrid_drift"}),
        ({"rms": (0.75, 0.25)}, set()),
        ({"rms": (1.125, 0.25)}, set()),
        ({"rms": (0.29, 0.1)}, {"integration_order"}),
        ({"rms": (0.46, 0.1)}, {"integration_order"}),
        ({"rms": (0.4, 0.0)}, {"integration_order"}),
    ],
)
def test_gate_limits(gate8, values, failed):
    result = gate8.evaluate_gate(_runs(gate8, **values))
    assert {name for name, check in result["checks"].items() if not check["passed"]} == failed
    assert result["passed"] is not bool(failed)


def test_gate_requires_finite_values_and_the_cutoff_rule(gate8):
    for field, value in (("all_finite", False), ("max_solute_extent_angstrom", 12.0)):
        for plan in gate8.RUNS:
            runs = _runs(gate8)
            runs[plan.name][field] = value
            result = gate8.evaluate_gate(runs)
            assert not result["checks"]["finite_and_inside_cutoff"]["passed"]
            assert not result["passed"]


def test_nonfinite_slopes_fail(gate8):
    for name in ("isolated", "hybrid"):
        assert not gate8.evaluate_gate(_runs(gate8, **{name: float("nan")}))["passed"]


def test_rounding_floor_is_removed_in_quadrature(gate8):
    full, half = np.hypot(0.4, 0.2), np.hypot(0.1, 0.2)
    assert gate8.remove_rounding_floor(full, half, 0.2) == pytest.approx(4.0)
    assert gate8.remove_rounding_floor(full, 0.19, 0.2) is None


def test_cutoff_energy_matches_a_direct_sum(gate8):
    rng = np.random.default_rng(3)
    lengths = np.array([26.0, 27.0, 28.0])
    positions = rng.uniform(size=(60, 3)) * lengths
    sigma = rng.uniform(1.0, 3.5, size=60)
    epsilon = rng.uniform(0.1, 0.7, size=60)
    epsilon[30:40] = 0.0
    expected = 0.0
    for first in range(60):
        for second in range(max(first + 1, gate8.SOLUTE.size), 60):
            delta = positions[first] - positions[second]
            delta -= lengths * np.round(delta / lengths)
            if delta @ delta < gate8.REAL_CUTOFF**2:
                sixth = (0.5 * (sigma[first] + sigma[second]) / gate8.REAL_CUTOFF) ** 6
                depth = np.sqrt(epsilon[first] * epsilon[second])
                expected += 4.0 * depth * (sixth**2 - sixth)
    measure = gate8.CutoffTruncation(sigma, epsilon, lengths)
    measured = measure(mx.array(positions.astype(np.float32)))
    assert measured == pytest.approx(expected, rel=1.0e-5)
