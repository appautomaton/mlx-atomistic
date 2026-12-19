"""Study controls must preserve the integer basis and the registered protocols."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_mgo_q10_cutoff_study

    return run_mgo_q10_cutoff_study


def test_held_shells_keep_every_integer_index(study):
    from diagnose_mgo_basis_shells import _basis_counts

    a = np.array(study.validation_lattice_constants()) * study.ANGSTROM_TO_BOHR
    for cutoff, grid in ((40, 36), (50, 48), (60, 48), (80, 48), (100, 60)):
        fixed = study._schedule(cutoff, grid, False)
        assert fixed == [cutoff] * 7
        control = study._schedule(cutoff, grid, True)
        np.testing.assert_allclose(a**2 * control, a[3] ** 2 * cutoff, rtol=1e-14)
        counts = np.array(
            [
                _basis_counts(np.array([length]), energy, [grid] * 3)[0]
                for length, energy in zip(a, control, strict=True)
            ]
        )
        np.testing.assert_array_equal(counts, np.tile(counts[3], (7, 1)))
    with pytest.raises(ValueError, match="alias"):
        study._schedule(100, 36, False)


@pytest.mark.parametrize("failure", [None, 4])
def test_cold_curve_stops_before_fitting_failed_points(study, monkeypatch, tmp_path, failure):
    workload = {"workload_fingerprint": "test", "solver": {"scf": {"max_iterations": 80}}}
    monkeypatch.setattr(study, "load_mgo_workload", lambda _: (workload, {}))
    monkeypatch.setattr(study, "_check_workload", lambda _: None)
    profiles = dict(study.PROFILE_SPECS)
    visits = []

    def run_point(*, manifest_path, profile, volume_index, out):
        assert profile not in profiles
        visits.append(volume_index)
        assert study.PROFILE_SPECS[profile]["pseudopotential_mode"] == "q10"
        return {
            "point": {"point_fingerprint": str(volume_index)},
            "numerical_passed": volume_index != failure,
            "result": {
                "total_energy_hartree": -75.0 + 0.001 * (volume_index - 3) ** 2,
                "scf_iterations": 16,
                "maximum_orbital_residual": 1.4e-6,
                "observation": {"memory": {"coefficient_payload_bytes": 17}},
            },
        }

    monkeypatch.setattr(study, "run_mgo_eos_point", run_point)
    report = study.run_curve(tmp_path / "manifest", tmp_path, 40, 36, True)
    assert profiles == study.PROFILE_SPECS
    assert visits == ([3, 4] if failure else [3, 4, 5, 2, 1, 0, 6])
    assert report["curve_complete"] is (failure is None)
    assert ("quadratic_rmse_mev_per_atom" in report) is (failure is None)
    assert "verified" not in report
