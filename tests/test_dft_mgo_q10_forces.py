"""Exercise cold Mg and O displacements with a harmonic energy oracle."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from mlx_atomistic import dft
from mlx_atomistic.benchmarks import dft_mgo_q10_forces as probe
from mlx_atomistic.benchmarks.dft_mgo import prepare_mgo_workload


@pytest.fixture
def workload(tmp_path):
    source = tmp_path / "GTH_POTENTIALS"
    source.write_text(
        "".join(
            f"{symbol} GTH-PBE-q{charge}\n{charge}\n0.2 1 -4.0\n1\n0.2 1 1.0\n"
            for symbol, charge in (("Mg", 2), ("Mg", 10), ("O", 6))
        )
    )
    return prepare_mgo_workload(gth_source=source, out=tmp_path / "workload")


def test_unregistered_workload_is_rejected_before_scf(workload, tmp_path):
    with pytest.raises(ValueError, match="registered primitive MgO q10"):
        probe.run_mgo_q10_force_diagnostic(
            manifest_path=workload["manifest"], out=tmp_path / "report.json"
        )


@pytest.fixture
def harmonic_probe(monkeypatch, workload, tmp_path):
    state = SimpleNamespace(
        systems=[],
        stiffness=0.2,
        force_error=0.0,
        oxygen_error=0.0,
        residual=2e-6,
        overlap=1e-6,
        electrons=16.0,
        converged=True,
        mismatched_point=None,
    )
    monkeypatch.setattr(probe, "_check_workload", lambda fingerprint: None)

    def solve(system, *, cutoff_hartree, kpoint_mesh, n_bands, config, observer):
        state.systems.append(system)
        assert cutoff_hartree == 40.0 and n_bands == 8
        assert len(kpoint_mesh.points) == 64 and not kpoint_mesh.point_group_symmetry_reduced
        assert any(tuple(point.vector) == (0, 0, 0) for point in kpoint_mesh.points)
        assert config.max_batch_transient_bytes == 512 * 1024**2
        assert config.density_tolerance == 4e-7 and config.energy_tolerance == 5e-7
        assert config.davidson.tolerance == config.orbital_tolerance == 2e-6
        eigen = SimpleNamespace(orthonormality_error=state.overlap, residuals=[state.residual])
        relative = system.positions[0, 0] - (
            system.positions[1, 0] - state.systems[0].positions[1, 0]
        )
        return SimpleNamespace(
            electron_count=state.electrons,
            total_energy=-75.0 + 0.5 * state.stiffness * relative**2,
            density=np.ones(system.grid.shape, dtype=np.float32),
            system_fingerprint=(
                "mismatched" if len(state.systems) == state.mismatched_point else system.fingerprint
            ),
            point_group_symmetry_reduced=False,
            kpoints=kpoint_mesh.points,
            owned_kpoints=[SimpleNamespace(eigen=eigen)] * 36,
            converged=state.converged,
            iterations=20,
            history=[{"orbital_residual_source": "direct_operator"}],
            density_residual=1e-7,
            energy_delta=1e-8,
            timings={},
        )

    def forces(system, result):
        assert system is state.systems[0]
        value = float(-state.stiffness * system.positions[0, 0] + state.force_error)
        return SimpleNamespace(
            to_dict=lambda: {
                "forces_hartree_per_bohr": [[value, 0, 0], [-value + state.oxygen_error, 0, 0]],
            }
        )

    monkeypatch.setattr(dft, "run_periodic_scf", solve)
    monkeypatch.setattr(dft, "periodic_scf_forces", forces)
    out = tmp_path / "report.json"

    def run(**kwargs):
        report = probe.run_mgo_q10_force_diagnostic(
            manifest_path=workload["manifest"], out=out, **kwargs
        )
        assert json.loads(out.read_text()) == report
        return report

    return state, run


def test_cold_displacements_bind_one_nonzero_mg_force(harmonic_probe):
    state, run = harmonic_probe
    report = run()
    assert report["passed"] is True and report["validation_complete"] is False
    assert report["numerical_hartree_per_bohr"] == pytest.approx(-0.01)
    assert report["absolute_deviation_hartree_per_bohr"] < 1e-10
    assert report["point"]["force_threshold_hartree_per_bohr"] == 1e-4
    assert len({p["calculation_fingerprint"] for p in report["points"].values()}) == 3
    assert len(state.systems) == 3
    for system, offset in zip(state.systems, (0.05, 0.04, 0.06), strict=True):
        assert system.symbols == ("Mg", "O") and system.charges == (10.0, 6.0)
        assert system.grid.shape == (36, 36, 36) and system.electron_count == 16
        np.testing.assert_allclose(system.positions[0], [offset, 0, 0])
        np.testing.assert_array_equal(system.positions[1], state.systems[0].positions[1])


@pytest.mark.parametrize(
    ("field", "value", "status"),
    [
        ("stiffness", 0.0, "blocked"),
        ("force_error", 1.01e-4, "failed"),
        ("force_error", 9.99e-5, "passed"),
        ("residual", 2.01e-6, "blocked"),
        ("overlap", 1.01e-4, "blocked"),
        ("electrons", 16.000101, "blocked"),
        ("converged", False, "blocked"),
    ],
)
def test_force_and_numerical_gates(harmonic_probe, field, value, status):
    state, run = harmonic_probe
    setattr(state, field, value)
    report = run()
    assert report["status"] == status
    assert report["passed"] is (status == "passed")
    if status == "blocked" and field != "stiffness":
        assert report["blocker"] == "scf_gate_failed:center"
        assert len(state.systems) == 1 and "analytic_forces" not in report


def test_bad_displaced_identity_blocks_comparison(harmonic_probe):
    state, run = harmonic_probe
    state.mismatched_point = 2
    report = run()
    assert report["passed"] is False
    assert report["blocker"] == "scf_gate_failed:minus"
    assert set(report["points"]) == {"center", "minus"}
    assert "numerical_hartree_per_bohr" not in report


@pytest.mark.parametrize("oxygen_error", [0.0, 1.01e-4])
def test_both_x_uses_one_center_and_an_independent_oxygen_stencil(
    harmonic_probe, tmp_path, oxygen_error
):
    state, run = harmonic_probe
    state.oxygen_error = oxygen_error
    report = run(both_x=True, save_density=True)
    assert len(state.systems) == 5
    assert report["passed"] is (oxygen_error == 0.0)
    assert report["validation_complete"] is False
    assert report["components_x"]["O"]["numerical_hartree_per_bohr"] == pytest.approx(0.01)
    assert abs(report["numerical_net_x_hartree_per_bohr"]) < 1e-10
    for system, dx in zip(state.systems[3:], [-0.01, 0.01], strict=True):
        delta = np.asarray(system.positions) - state.systems[0].positions
        np.testing.assert_allclose(delta, [[0, 0, 0], [dx, 0, 0]], atol=1e-10)
    assert probe.sha256_file(tmp_path / "density.npy") == report["density_artifact"]["sha256"]
    np.testing.assert_array_equal(report["cell_bohr"], state.systems[0].grid.cell.matrix)
