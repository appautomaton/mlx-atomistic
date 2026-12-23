"""Engine-free checks for the opt-in physical NPT diagnostic."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_dhfr_npt_physical as physical


@pytest.fixture
def inputs(monkeypatch, tmp_path):
    contract = physical.v2.load_contract()
    target = contract["target"]
    units = {
        "coordinates": "angstrom",
        "mass": "dalton",
        "energy": "kilojoule_per_mole",
        "charge": "elementary_charge",
        "time": "picosecond",
        "temperature": "kelvin",
    }
    prepared = SimpleNamespace(
        atom_count=3,
        masses=np.array([10.0, 20.0, 30.0]),
        metadata=SimpleNamespace(units=units),
        constraints=np.array([[0, 1]]),
        constraint_distance=np.array([1.0]),
    )
    monkeypatch.setattr(physical.v2, "load_contract", lambda: contract)
    monkeypatch.setattr(physical.v2, "implementation_inventory", lambda: [])
    monkeypatch.setattr(
        physical,
        "validate_prepared_boundary",
        lambda *_: {"manifest_fingerprint": contract["provenance"]["source_manifest_fingerprint"]},
    )
    monkeypatch.setattr(physical, "load_prepared_system", lambda _: prepared)
    digests = {
        target["pdb_asset_id"]: target["pdb_sha256"],
        target["benchmark_asset_id"]: target["vendor_benchmark_sha256"],
    }
    monkeypatch.setattr(physical, "resolve_reference_input", lambda asset_id, **_: asset_id)
    monkeypatch.setattr(physical, "_sha", lambda path: digests.get(path, "a" * 64))
    args = SimpleNamespace(
        prepared=tmp_path, steps=5000, discard_steps=2500, seed=313, platform="CPU", threads=4
    )
    return args


def _raw(plan, engine):
    steps = np.arange(0, plan["protocol"]["steps"] + 1, 25)
    count = len(steps)
    positions = np.zeros((count, 3, 3))
    positions[:, 1, 0] = 1.0
    raw = {
        "sampled_steps": steps,
        "sampled_positions": positions,
        "sampled_velocities": positions * 0.0,
        "cell_history": np.tile(np.eye(3) * 10, (count, 1, 1)),
        "potential_energy": np.full(count, -100.0),
        "kinetic_energy": np.full(count, 0.5 * 5 * 300 * physical.BOLTZMANN_CONSTANT_KJ_MOL_K),
    }
    # A large transient exactly at the boundary must be excluded.
    pressure = np.where(steps <= plan["discard_through_step"], 900.0, 1.0)
    if engine == "mlx":
        metadata = {
            "pressure_diagnostics": True,
            "barostat_pressure_internal": 6.02214076e-5,
            "barostat_attempts": count - 1,
            "barostat_accepted": 0,
        }
        raw.update(
            diagnostic_steps=steps,
            metadata_json=np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8),
            pressure=pressure * 6.02214076e-5,
            constraint_max_error=np.zeros(count),
        )
    else:
        raw["pressure_diagonal_bar"] = pressure[:, None] + np.array([-1.0, 0.0, 1.0])
    return raw


def test_extended_plan_keeps_frozen_schedule_and_uses_one_physical_bar(inputs, monkeypatch):
    monkeypatch.setattr(physical, "_pressure_atm_to_internal", lambda value, _: 6.101934e-5 * value)
    contract, _, plan = physical._inputs(inputs)
    assert contract["workload"]["steps"] == 750
    assert contract["npt_gates"]["required_attempts_per_seed"] == 30
    assert contract["workload"]["seeds"] == [7, 19]
    assert plan["protocol"]["barostat"]["expected_attempts"] == 200
    assert plan["protocol"]["seeds"] == [313]
    assert plan["thermal_degrees_of_freedom"] == 5
    assert plan["mlx_api_pressure_atm"] * 6.101934e-5 == pytest.approx(6.02214076e-5)
    assert plan["total_mass_dalton"] == 60.0


@pytest.mark.parametrize(
    ("field", "value"),
    [("steps", 5001), ("discard_steps", -25), ("discard_steps", 4975), ("seed", 0), ("threads", 0)],
)
def test_plan_rejects_invalid_schedule_or_seed(inputs, field, value):
    setattr(inputs, field, value)
    with pytest.raises(ValueError):
        physical._inputs(inputs)


def test_exact_source_fingerprint_and_raw_files_are_both_required(inputs, monkeypatch):
    monkeypatch.setattr(physical, "_sha", lambda _: "f" * 64)
    with pytest.raises(ValueError, match="raw source"):
        physical._inputs(inputs)
    monkeypatch.setattr(
        physical, "validate_prepared_boundary", lambda *_: {"manifest_fingerprint": "f" * 64}
    )
    with pytest.raises(ValueError, match="exact 5DFR"):
        physical._inputs(inputs)


def test_serial_cli_replays_both_trajectories_without_engines(inputs, monkeypatch, tmp_path):
    def simulate(prepared, plan, directory, contract=None):
        if directory.name == "mlx":
            (directory / "checkpoint.npz").write_bytes(b"checkpoint")
        np.savez(directory / "trajectory.npz", **_raw(plan, directory.name))
        return {}

    monkeypatch.setattr(physical, "_run_mlx", simulate)
    monkeypatch.setattr(physical, "_run_openmm", simulate)
    args = ["--prepared", str(inputs.prepared), "--out", str(tmp_path)]
    for stage in ("mlx", "openmm", "compare"):
        assert physical.main([*args, "--stage", stage]) == 0
    root = tmp_path / "seed-313"
    report = json.loads((root / "comparison.json").read_text())
    for engine in ("mlx", "openmm"):
        analysis = report["engines"][engine]["analysis"]
        assert analysis["full_trajectory"]["sample_count"] == 201
        assert analysis["full_trajectory"]["maximum_abs_pressure_bar"] == pytest.approx(900.0)
        assert analysis["first_retained_step"] == 2525
        assert analysis["retained_samples"] == 100
        assert analysis["stability_flags"] == ["post_discard_cell_motion"]
        stats = analysis["post_discard"]
        assert stats["pressure_bar"]["mean"] == pytest.approx(1.0)
        assert stats["temperature_K"]["mean"] == pytest.approx(300.0)
        assert stats["volume_angstrom3"]["mean"] == pytest.approx(1000.0)
        assert stats["density_g_cm3"]["mean"] == pytest.approx(0.099632344)
        assert stats["constraint_error_angstrom"]["mean"] == 0.0
        with np.load(root / engine / "post_discard.npz") as data:
            assert data["time_ps"][[0, -1]].tolist() == pytest.approx([2.525, 5.0])
            assert data["pressure_bar"] == pytest.approx(np.ones(100))
    assert report["post_discard_differences"]["pressure_bar"]["wasserstein_1"] == pytest.approx(0)
    with pytest.raises(FileExistsError):
        physical.main([*args, "--stage", "mlx"])
    with pytest.raises(ValueError, match="mismatch"):
        physical.main([*args, "--stage", "compare", "--discard-steps", "1250"])
    (root / "openmm/trajectory.npz").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="mismatch"):
        physical.main([*args, "--stage", "compare"])


@pytest.mark.parametrize("fault", ["pressure", "schedule", "target", "nonfinite"])
def test_rejects_unavailable_or_inconsistent_quantities(inputs, tmp_path, fault):
    _, prepared, plan = physical._inputs(inputs)
    raw = _raw(plan, "mlx")
    if fault == "schedule":
        raw["diagnostic_steps"] = raw["diagnostic_steps"] + 1
    elif fault == "nonfinite":
        raw["kinetic_energy"][0] = np.nan
    else:
        metadata = json.loads(raw["metadata_json"].tobytes())
        if fault == "pressure":
            metadata["pressure_diagnostics"] = False
        else:
            metadata["barostat_pressure_internal"] = 5.943390831e-5
        raw["metadata_json"] = np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8)
    path = tmp_path / "trajectory.npz"
    np.savez(path, **raw)
    with pytest.raises(ValueError):
        physical._read_samples(path, prepared, plan, "mlx")


def test_empirical_distances_ignore_order_and_handle_ties():
    x = np.array([3.0, 1.0, 1.0, 3.0])
    assert physical._differences(x, x[::-1])["max_empirical_cdf_gap"] == 0
    assert physical._differences(x, x + 1.0) == {
        "mean_mlx_minus_openmm": -1.0,
        "wasserstein_1": 1.0,
        "max_empirical_cdf_gap": 0.5,
    }


def test_locked_dhfr_atmosphere_target_and_pressure_reporting_are_one_bar(inputs):
    _, _, plan = physical._inputs(inputs)
    assert plan["mlx_api_pressure_atm"] == pytest.approx(100000 / 101325, rel=1e-14)
    assert plan["mlx_api_pressure_atm"] == pytest.approx(plan["protocol"]["pressure_atm"])
    assert pytest.approx(1.0) == physical.runner.PRESSURE_KJ_MOL_A3_TO_BAR * 6.02214076e-5
