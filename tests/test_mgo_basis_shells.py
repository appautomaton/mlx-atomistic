"""Offline tests for the primitive MgO basis-count diagnostic."""

import json
from pathlib import Path

import numpy as np
import pytest

from mlx_atomistic.benchmarks import dft_mgo_eos_runner as runner
from mlx_atomistic.benchmarks._dft_eos_runner_core import build_point_spec

# Exact enumeration for the registered 40 Ha FCC cells. Full counts sum all
# 64 k-points. Reduced counts sum one representative per cubic orbit.
_FULL_COUNTS = np.array([94305, 96353, 98405, 100373, 102659, 104459, 106067])
_REDUCED_COUNTS = (11779, 12021, 12254, 12472, 12827, 13078, 13280)


@pytest.fixture
def diagnostic(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import diagnose_mgo_basis_shells

    return diagnose_mgo_basis_shells


@pytest.fixture
def curve(tmp_path: Path) -> Path:
    """Give a synthetic quadratic a known, anticorrelated shell perturbation."""

    profile = "q10-primitive-c40-k4"
    workload = next(
        item["workload_fingerprint"]
        for item in runner.load_gth_transferability_contract()["candidates"]
        if item["candidate_id"] == "rocksalt-mgo-primitive-q10-q6-c40-k4"
    )
    for index, lattice in enumerate(runner.validation_lattice_constants()):
        point = build_point_spec(
            {
                **runner.PROFILE_SPECS[profile],
                "profile": profile,
                "runtime_fingerprint": "a" * 64,
                "eos_implementation_fingerprint": "b" * 64,
                "workload_fingerprint": workload,
                "reference_sha256": runner.REFERENCE_SHA256,
                "initial_density_sha256": None,
                "timeout_seconds": runner.POINT_TIMEOUT_SECONDS,
                "volume_index": index,
                "lattice_constant_angstrom": lattice,
            }
        )
        volume = lattice**3 / 4
        expected = volume * runner.ANGSTROM_TO_BOHR**3 * 80**1.5 / (6 * np.pi**2)
        perturbation = _FULL_COUNTS[index] / (64 * expected) - 1
        energy = -75 + 0.001 * (volume - 19.25) ** 2 - 0.1 * perturbation
        path = tmp_path / f"v{index}" / "report.json"
        path.parent.mkdir()
        density = runner.save_density_artifact(path, np.zeros((36,) * 3, np.float32))
        runner.write_atomic(
            path,
            {
                "schema_version": runner.POINT_SCHEMA,
                "point": point,
                "status": "ok",
                "numerical_passed": True,
                "method": {
                    "atoms": 2,
                    "symbols": ["Mg", "O"],
                    "electrons": 16,
                    "bands": 8,
                    "functional": "PBE-PW92",
                    "occupation": "zero-temperature fixed occupations",
                    "cell_representation": "primitive",
                    "pseudopotential_mode": "q10",
                    "pseudopotentials": ["Mg GTH-PBE-q10", "O GTH-PBE-q6"],
                    "kpoint_sampling": "full_cubic_point_group",
                    "point_group_density_reconstruction": True,
                    "system_fingerprint": str(index) * 64,
                },
                "result": {
                    "total_energy_hartree": energy,
                    "density_artifact": density,
                    "explicit_kpoint_count": 8,
                    "representative_kpoint_count": 8,
                    "converged": True,
                    "scf_iterations": 15,
                    "final_iteration": {
                        "iteration": 15,
                        "all_kpoints_converged": "true",
                        "orbital_residual_source": "direct_operator",
                        "max_orbital_residual": 2e-6,
                        "total_energy_hartree": energy,
                        "density_residual": 1e-7,
                        "energy_delta_hartree": -1e-7,
                    },
                    "maximum_orbital_residual": 2e-6,
                    "density_residual": 1e-7,
                    "energy_delta_hartree": -1e-7,
                    "electron_count": 16,
                    "electron_count_error": 0,
                    "maximum_orthonormality_error": 1e-7,
                    "observation": {
                        "memory": {"coefficient_payload_bytes": _REDUCED_COUNTS[index] * 64}
                    },
                },
            },
        )
    return tmp_path


def test_shell_counts_detrending_and_raw_fit(curve, capsys, diagnostic):
    diagnostic.main([str(curve)])
    report = json.loads(capsys.readouterr().out)
    assert report["evidence_class"] == "project-derived"
    assert report["status"] == "diagnostic_only"
    assert report["quadratic_residual_correlation"] == pytest.approx(-1)
    points = report["points"]
    assert [p["mean_plane_waves"] for p in points] == (_FULL_COUNTS / 64).tolist()
    assert [p["reduced_plane_wave_sum"] for p in points] == list(_REDUCED_COUNTS)
    assert points[4]["energy_residual_mev_per_atom"] == pytest.approx(-2.53756, abs=1e-4)
    raw = [json.loads((curve / f"v{i}/report.json").read_bytes()) for i in range(7)]
    fit = runner.fit_birch_murnaghan(
        [p["point"]["lattice_constant_angstrom"] ** 3 / 8 for p in raw],
        [p["result"]["total_energy_hartree"] * runner.HARTREE_TO_EV / 2 for p in raw],
    )
    assert fit["status"] == "ok"
    assert report["raw_fit"]["rmse_mev_per_atom"] == fit["rmse_mev_per_atom"]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("status", "failed"),
        ("numerical_passed", False),
        ("point.point_fingerprint", "0" * 64),
        ("point.volume_index", 5),
        ("point.fft_shape", [48] * 3),
        ("point.cutoff_hartree", 41.0),
        ("point.profile", "alternate"),
        ("point.runtime_fingerprint", "c" * 64),
        ("method.bands", 16),
        ("method.system_fingerprint", "0" * 64),
        ("result.converged", False),
        ("result.scf_iterations", 80),
        ("result.final_iteration.all_kpoints_converged", "false"),
        ("result.final_iteration.total_energy_hartree", -80),
        ("result.maximum_orbital_residual", 2.1e-6),
        ("result.maximum_orthonormality_error", 1.1e-4),
        ("result.density_residual", 1.1e-6),
        ("result.electron_count", 15),
        ("result.energy_delta_hartree", -9e-6),
        ("result.observation.memory.coefficient_payload_bytes", 820929),
    ],
)
def test_invalid_raw_evidence_is_rejected(curve, key, value, diagnostic):
    path = curve / "v4/report.json"
    report = json.loads(path.read_bytes())
    section = report
    *parents, field = key.split(".")
    for name in parents:
        section = section[name]
    section[field] = value
    if key.startswith("point.") and field != "point_fingerprint":
        del report["point"]["point_fingerprint"]
        report["point"] = build_point_spec(report["point"])
    mirror = {"scf_iterations": "iteration", "maximum_orbital_residual": "max_orbital_residual"}
    if field in (*mirror, "density_residual", "energy_delta_hartree"):
        report["result"]["final_iteration"][mirror.get(field, field)] = value
    runner.write_atomic(path, report)
    with pytest.raises(ValueError, match="v4|repeated system fingerprint"):
        diagnostic.diagnose_mgo_basis_shells(curve)


def test_cli_rejects_missing_point_and_stale_density(curve, capsys, diagnostic):
    (curve / "v6/report.json").unlink()
    with pytest.raises(SystemExit) as error:
        diagnostic.main([str(curve)])
    assert error.value.code != 0
    assert "v6" in capsys.readouterr().err
    (curve / "v2/density.npy").write_bytes(b"stale")
    with pytest.raises(ValueError, match="v2: density artifact mismatch"):
        diagnostic.diagnose_mgo_basis_shells(curve)


def test_new_cutoff_uses_kpoint_multiplicities_and_handles_flat_energy(curve, diagnostic):
    # Independent 50 Ha counts for all 64 k-points. Each entry counts (u,v,w)
    # all even or all odd inside the sphere in units of 2 pi/(4 a).
    reduced = [16498, 16850, 17177, 17507, 17893, 18186, 18556]
    for index, count in enumerate(reduced):
        path = curve / f"v{index}/report.json"
        report = json.loads(path.read_bytes())
        spec = report["point"]
        del spec["point_fingerprint"]
        report["point"] = build_point_spec(
            {**spec, "profile": "diagnostic-primitive-c50-k4-grid36", "cutoff_hartree": 50.0}
        )
        result = report["result"]
        result["total_energy_hartree"] = result["final_iteration"]["total_energy_hartree"] = -76
        result["observation"]["memory"]["coefficient_payload_bytes"] = count * 64
        runner.write_atomic(path, report)
    output = diagnostic.diagnose_mgo_basis_shells(curve)
    assert output["quadratic_residual_correlation"] is None
    assert output["raw_fit"]["status"] == "blocked"
    assert [p["mean_plane_waves"] for p in output["points"]] == [
        2061.796875,
        2108.796875,
        2151.171875,
        2197.484375,
        2239.859375,
        2276.234375,
        2324.078125,
    ]
