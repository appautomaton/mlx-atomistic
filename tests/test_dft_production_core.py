import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mlx_atomistic.benchmarks._reference_inputs import resolve_reference_input
from mlx_atomistic.dft import (
    BandPath,
    DavidsonDiagonalizer,
    DenseHamiltonianReference,
    DFTSystem,
    FermiDiracOccupations,
    FixedOccupations,
    Ion,
    IonCollection,
    KohnShamOperator,
    KPoint,
    KPointMesh,
    MonkhorstPackGrid,
    NonlocalProjectorData,
    NonlocalPseudopotentialOperator,
    PseudopotentialData,
    PseudopotentialFormat,
    ReferenceDFTCase,
    SCFConfig,
    compare_reference_case,
    density_from_orbitals,
    dft_qm_scope_readiness_report,
    finite_difference_stress,
    get_dft_qm_scope_report,
    load_dense_scf_restart,
    magnetization_density,
    read_upf,
    run_band_structure,
    run_scf,
    save_dense_scf_restart,
    spin_density_from_orbitals,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.data  # needs materialized reference inputs, skipped on CI fast lane
def test_nonlocal_projector_operator_is_hermitian_and_matches_dense_reference():
    upf = read_upf(resolve_reference_input("qe/7.5/Si_r.upf"))
    system = DFTSystem(
        cell=(8.0, 8.0, 8.0),
        grid_shape=(4, 4, 4),
        ions=IonCollection([Ion("Si", (4.0, 4.0, 4.0), upf)]),
    )
    result = run_scf(
        system,
        config=SCFConfig(max_iterations=1, solver="dense", seed=3),
    )
    nonlocal_operator = NonlocalPseudopotentialOperator.from_ions(system.ions, system.grid)
    operator = KohnShamOperator.from_density(
        system.grid,
        system.pseudopotential.field(system.grid),
        result.density,
        nonlocal_operator=nonlocal_operator,
    )
    reference = DenseHamiltonianReference(operator)
    trial = result.orbitals[0]

    dense = np.array(reference.matvec(trial))
    applied = np.array(operator.apply_hamiltonian(trial))

    assert nonlocal_operator.projectors.count > 0
    np.testing.assert_allclose(dense, applied, atol=1e-5)
    assert np.isfinite(float(nonlocal_operator.energy(result.orbitals, occupations=[2.0, 2.0])))


def test_davidson_agrees_with_dense_on_tiny_grid():
    system = DFTSystem.one_center(grid_shape=(4, 4, 4))
    result = run_scf(system, config=SCFConfig(max_iterations=1, solver="dense", seed=5))
    operator = KohnShamOperator.from_density(
        system.grid,
        system.pseudopotential.field(system.grid),
        result.density,
    )

    dense = DenseHamiltonianReference(operator).diagonalize(1)
    davidson = DavidsonDiagonalizer().solve(operator, n_orbitals=1)

    with pytest.raises(ValueError, match="n_orbitals cannot exceed"):
        DenseHamiltonianReference(operator).diagonalize(system.grid.size + 1)

    np.testing.assert_allclose(
        np.array(dense.eigenvalues),
        np.array(davidson.eigenvalues),
        atol=1e-6,
    )
    assert davidson.metadata["solver"] == "davidson-dense-reference"


def test_spin_occupations_and_magnetization_are_json_safe():
    fixed = FixedOccupations([1.0, 0.5], spin_mode="polarized").resolve()
    fermi = FermiDiracOccupations(2.0, temperature=0.05).resolve([-0.5, -0.1, 0.2])
    system = DFTSystem.one_center(grid_shape=(4, 4, 4))
    result = run_scf(system, config=SCFConfig(max_iterations=1, solver="dense", seed=11))

    up, down = spin_density_from_orbitals(
        result.orbitals,
        result.orbitals,
        system.grid,
        up_occupations=[1.0],
        down_occupations=[1.0],
    )
    magnetization = magnetization_density(up, down)

    assert fixed.electron_count == pytest.approx(1.5)
    assert fermi.electron_count == pytest.approx(2.0, abs=1e-8)
    assert float(np.sum(np.array(magnetization)) * system.grid.dv) == pytest.approx(0.0, abs=1e-6)
    json.dumps(fermi.to_dict())


def test_scf_result_returns_consistent_density_and_orbitals():
    system = DFTSystem.one_center(grid_shape=(4, 4, 4))
    result = run_scf(system, config=SCFConfig(max_iterations=1, solver="dense", seed=19))
    reconstructed = density_from_orbitals(
        result.orbitals,
        system.grid,
        occupations=[2.0],
    )

    assert result.status == "max_iterations"
    np.testing.assert_allclose(
        np.array(result.density),
        np.array(reconstructed),
        atol=1e-6,
    )


def test_kpoint_mesh_and_band_structure_reuse_density():
    system = DFTSystem.one_center(grid_shape=(4, 4, 4))
    result = run_scf(system, config=SCFConfig(max_iterations=1, solver="dense", seed=5))
    gamma = KPointMesh.gamma()
    mesh = MonkhorstPackGrid((1, 1, 2))
    path = BandPath([KPoint.gamma(), KPoint((0.25, 0.0, 0.0), label="X")])

    bands = run_band_structure(system, result, path, n_bands=1)

    assert len(gamma.points) == 1
    assert len(mesh.points) == 2
    assert all(point.coordinate_system == "reduced" for point in mesh.points)
    assert bands.eigenvalues.shape == (2, 1)
    assert bands.reused_density
    json.dumps(bands.to_dict())

    with pytest.raises(ValueError, match="n_bands cannot exceed"):
        run_band_structure(system, result, path, n_bands=system.grid.size + 1)

    reduced_path = BandPath([KPoint((0.0, 0.0, 0.0), coordinate_system="reduced")])
    with pytest.raises(ValueError, match="cartesian"):
        run_band_structure(system, result, reduced_path, n_bands=1)


def test_band_structure_applies_nonlocal_projectors_for_ion_system():
    pseudopotential = PseudopotentialData(
        element="X",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.6,
        gth_coefficients=(0.0,),
        nonlocal_projectors=(
            NonlocalProjectorData(
                angular_momentum=0,
                cutoff_radius=1.1,
                coupling=3.0,
            ),
        ),
    )
    system = DFTSystem(
        cell=(4.0, 4.0, 4.0),
        grid_shape=(2, 2, 2),
        ions=IonCollection([Ion("X", (2.0, 2.0, 2.0), pseudopotential)]),
    )
    result = run_scf(
        system,
        config=SCFConfig(max_iterations=1, solver="dense", seed=17),
    )
    path = BandPath([KPoint.gamma()])
    bands = run_band_structure(system, result, path, n_bands=1)
    local_only = run_band_structure(system, result, path, n_bands=1, apply_nonlocal=False)
    local_scf = run_scf(
        system,
        config=SCFConfig(max_iterations=1, solver="dense", seed=17, apply_nonlocal=False),
    )
    default_from_local_scf = run_band_structure(system, local_scf, path, n_bands=1)
    forced_from_local_scf = run_band_structure(
        system,
        local_scf,
        path,
        n_bands=1,
        apply_nonlocal=True,
    )
    nonlocal_operator = NonlocalPseudopotentialOperator.from_ions(system.ions, system.grid)
    expected = DenseHamiltonianReference(
        KohnShamOperator.from_density(
            system.grid,
            system.pseudopotential.field(system.grid),
            result.density,
            nonlocal_operator=nonlocal_operator,
            kpoint=path.points[0].vector,
        )
    ).diagonalize(1)

    assert bands.nonlocal_available
    assert bands.nonlocal_applied
    assert bands.nonlocal_projector_count == nonlocal_operator.projectors.count
    assert local_only.nonlocal_available
    assert not local_only.nonlocal_applied
    assert local_only.nonlocal_projector_count == 0
    assert default_from_local_scf.nonlocal_available
    assert not default_from_local_scf.nonlocal_applied
    assert forced_from_local_scf.nonlocal_available
    assert forced_from_local_scf.nonlocal_applied
    assert forced_from_local_scf.nonlocal_projector_count == nonlocal_operator.projectors.count
    np.testing.assert_allclose(
        np.array(bands.eigenvalues[0]),
        np.array(expected.eigenvalues),
        atol=1e-6,
    )
    assert not np.allclose(
        np.array(bands.eigenvalues),
        np.array(local_only.eigenvalues),
        atol=1e-5,
    )
    assert bands.to_dict()["nonlocal_applied"]

    with pytest.raises(ValueError, match="Γ-point"):
        run_band_structure(system, result, BandPath([KPoint((0.25, 0.0, 0.0))]), n_bands=1)


@pytest.mark.parametrize("pressure", [1.0, -0.5])
def test_finite_difference_pressure_is_negative_volume_derivative(monkeypatch, pressure):
    # For E = -P V each diagonal component is P, even for unequal edge lengths.
    system = DFTSystem.one_center(cell=(4.0, 6.0, 8.0), grid_shape=(4, 4, 4))

    def volume_energy(strained, **kwargs):
        return SimpleNamespace(
            total_energy=-pressure * float(strained.cell.volume), converged=True, residual=0.0
        )

    monkeypatch.setattr("mlx_atomistic.dft.stress.run_scf", volume_energy)
    result = finite_difference_stress(system, displacement=0.125)
    np.testing.assert_allclose(result.stress, pressure)
    assert result.pressure == pytest.approx(pressure)
    assert result.to_dict()["pressure"] == pytest.approx(pressure)


def test_stress_restart_and_reference_comparison(tmp_path):
    system = DFTSystem.one_center(grid_shape=(4, 4, 4))
    config = SCFConfig(max_iterations=64, solver="dense", seed=13)
    result = run_scf(system, config=config)
    stress = finite_difference_stress(system, config=config, displacement=1e-3)
    restart_path = tmp_path / "restart.npz"

    save_dense_scf_restart(
        restart_path,
        result,
        positions=np.array(system.centers),
        cell_lengths=np.array(system.cell.lengths),
        metadata={"case": "one-center"},
    )
    restart = load_dense_scf_restart(restart_path)
    reference = ReferenceDFTCase(
        name="toy",
        source="static-fixture",
        expected_energy=result.total_energy,
        energy_tolerance=1e-8,
    )
    comparison = compare_reference_case(reference, observed_energy=result.total_energy)

    assert stress.stress.shape == (3,)
    assert stress.pressure == pytest.approx(float(np.asarray(stress.stress).mean()), abs=1e-8)
    assert restart.density.shape == system.grid.shape
    assert restart.metadata["user"]["case"] == "one-center"
    assert comparison.passed
    json.dumps(stress.to_dict())
    json.dumps(restart.to_dict())
    json.dumps(comparison.to_dict())


def test_dft_qm_scope_report_classifies_cp2k_qe_boundaries():
    report = get_dft_qm_scope_report()
    payload = report.to_dict()
    entries = {entry["feature"]: entry for entry in payload["entries"]}

    assert payload["product_runtime"] == "mlx_atomistic"
    assert "cp2k" in payload["reference_policy"]
    assert "quantum_espresso" in payload["reference_policy"]
    assert entries["plane_wave_scf"]["status"] == "verified"
    # Verified is scoped to the bulk-silicon PBE EOS workload only; the rationale
    # must say so and must not claim general/production DFT or a closed QE parity.
    pwscf_rationale = entries["plane_wave_scf"]["rationale"]
    assert "silicon" in pwscf_rationale.lower()
    assert "all-electron" in pwscf_rationale
    assert "diagnostic" in pwscf_rationale
    assert entries["pseudopotentials"]["status"] == "proof-level"
    assert entries["geometry_and_stress"]["status"] == "verified"
    assert "2H-Silicon" in entries["geometry_and_stress"]["rationale"]
    assert entries["static_reference_comparison"]["status"] == "supported"
    assert entries["qmmm_orchestration"]["status"] == "deferred"
    assert entries["external_runtime_execution"]["status"] == "anti-goal"
    assert "CP2K Quickstep" in entries["plane_wave_scf"]["reference_families"]
    assert "Quantum ESPRESSO PWscf" in entries["plane_wave_scf"]["reference_families"]
    json.dumps(payload)

    ready = dft_qm_scope_readiness_report("pwscf").to_dict()
    assert ready["name"] == "dft_qm_scope"
    assert ready["status"] == "verified"
    assert ready["blockers"] == []

    deferred = dft_qm_scope_readiness_report("qmmm").to_dict()
    assert deferred["status"] == "deferred"
    assert deferred["blockers"] == ["qmmm_orchestration:deferred"]

    unknown = dft_qm_scope_readiness_report("cp2k-runtime-wrapper").to_dict()
    assert unknown["status"] == "fail-closed"
    assert unknown["blockers"] == ["unknown_dft_qm_feature:cp2k_runtime_wrapper"]


def test_dft_material_validation_documentation_preserves_scope_and_limits():
    root_summary = (
        ROOT / "docs/benchmarks/dft-material-validation.md"
    ).read_text()
    production_doc = (ROOT / "docs/dft-production-core.md").read_text()

    assert "PeriodicDFTSystem" in root_summary
    assert "0.578 eV" in root_summary
    assert "0.438 meV/atom" in root_summary
    assert "16.89%" in root_summary
    assert "21 of 24" in root_summary
    assert "2.246e-4 Ha/bohr" in root_summary
    assert "threshold was not weakened" in root_summary
    assert "universal periodic DFT accuracy" in root_summary
    normalized_production = " ".join(production_doc.split())
    assert "legacy `DFTSystem`/`run_scf`" in normalized_production
    assert "`PeriodicDFTSystem`/`run_periodic_scf`" in normalized_production
