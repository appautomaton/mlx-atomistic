from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic._artifact_identity import ArtifactIntegrityError
from mlx_atomistic.dft import (
    GTHProjectorChannel,
    KPoint,
    KPointMesh,
    PeriodicCellOptimizationConfig,
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicForceResult,
    PeriodicSCFConfig,
    PeriodicSCFResult,
    PeriodicStressConfig,
    PeriodicStressResult,
    PseudopotentialData,
    PseudopotentialFormat,
    optimize_periodic_cell,
)


def _system(length: float = 5.4) -> PeriodicDFTSystem:
    pseudo = PseudopotentialData(
        element="He",
        format=PseudopotentialFormat.GTH,
        valence_charge=2.0,
        gth_rloc=0.3,
        gth_coefficients=(-1.0,),
    )
    return PeriodicDFTSystem(
        (length, length, length),
        (4, 4, 4),
        ((0.2 * length, 0.3 * length, 0.4 * length),),
        pseudo,
    )


def _mesh() -> KPointMesh:
    return KPointMesh((KPoint((0.0, 0.0, 0.0)),))


def _mock_elastic_runtime(
    monkeypatch,
    *,
    target_length: float = 6.0,
    force_constant: float = 0.0,
    mock_ionic_runtime: bool = False,
):
    import mlx_atomistic.dft.periodic_cell_optimization as module
    import mlx_atomistic.dft.periodic_optimization as opt_module

    target_volume = target_length**3
    target_frac = np.asarray(((0.5, 0.5, 0.5),), dtype=np.float64)
    calls: list[dict[str, object]] = []
    results: list[PeriodicSCFResult] = []

    def ionic_delta(system: PeriodicDFTSystem) -> np.ndarray:
        matrix = np.asarray(system.grid.cell.matrix, dtype=np.float64)
        return np.asarray(system.positions, dtype=np.float64) - target_frac @ matrix

    def make_scf(
        system: PeriodicDFTSystem,
        basis_integer_g=None,
    ) -> PeriodicSCFResult:
        volume = float(system.grid.volume)
        logarithmic_volume = float(np.log(volume / target_volume))
        energy = 0.5 * logarithmic_volume**2
        if force_constant:
            delta = ionic_delta(system)
            energy += 0.5 * force_constant * float(np.sum(delta * delta))
        active_g = (
            np.asarray(((0, 0, 0),), dtype=np.int32)
            if basis_integer_g is None
            else np.asarray(basis_integer_g[0], dtype=np.int32)
        )
        basis = SimpleNamespace(
            active_integer_g=active_g,
            active_count=int(active_g.shape[0]),
        )
        eigen = SimpleNamespace(_compact_coefficients=object())
        return PeriodicSCFResult(
            converged=True,
            status="converged",
            iterations=2,
            total_energy=energy,
            electron_count=system.electron_count,
            density_residual=0.0,
            energy_delta=0.0,
            density=mx.full(system.grid.shape, system.electron_count / volume),
            kpoints=(SimpleNamespace(basis=basis, eigen=eigen),),
            energy_by_term={"total": energy},
            history=(),
            timings={"total": 0.1},
            system_fingerprint=system.fingerprint,
        )

    def make_run_scf(caller: str):
        def run_scf(system, **kwargs):
            result = make_scf(system, kwargs.get("basis_integer_g"))
            calls.append(
                {
                    "caller": caller,
                    "system": system,
                    "initial_density": kwargs.get("initial_density"),
                    "initial_coefficients": kwargs.get("initial_coefficients"),
                    "basis_integer_g": kwargs.get("basis_integer_g"),
                }
            )
            results.append(result)
            return result

        return run_scf

    def forces(system, _result):
        values = mx.array((-force_constant * ionic_delta(system)).astype(np.float32))
        zeros = mx.zeros_like(values)
        return PeriodicForceResult(
            forces=values,
            local=values,
            nonlocal_force=zeros,
            ion_ewald=zeros,
            timings={"total": 0.1},
            provenance={"test": "elastic-harmonic"},
        )

    def stress(system, *, config, base_result, **_kwargs):
        volume = float(system.grid.volume)
        virial = (
            force_constant * float(np.sum(ionic_delta(system) ** 2)) / 3.0
            if force_constant
            else 0.0
        )
        pressure = -(float(np.log(volume / target_volume)) + virial) / volume
        return PeriodicStressResult(
            stress=np.eye(3) * pressure,
            pressure=pressure,
            base_scf=base_result,
            samples=(),
            config=config,
            elapsed_ms=0.1,
            scf_evaluations=0,
            continuation_density_uses=0,
        )

    cell_scf = make_run_scf("cell")
    monkeypatch.setattr(module, "run_periodic_scf", cell_scf)
    monkeypatch.setattr(module, "_run_periodic_scf_fixed_topology", cell_scf)
    monkeypatch.setattr(module, "periodic_analytic_stress", stress)
    if mock_ionic_runtime:
        ionic_scf = make_run_scf("ionic")
        monkeypatch.setattr(opt_module, "run_periodic_scf", ionic_scf)
        monkeypatch.setattr(opt_module, "_run_periodic_scf_fixed_topology", ionic_scf)
        monkeypatch.setattr(opt_module, "periodic_scf_forces", forces)
    return calls, results, make_scf


def _config(**overrides) -> PeriodicCellOptimizationConfig:
    values = {
        "max_steps": 12,
        "stress_tolerance": 5.0e-7,
        "strain_tolerance": 5.0e-5,
        "cell_compliance": 50.0,
        "max_strain": 0.08,
        "stress_config": PeriodicStressConfig(mode="isotropic"),
    }
    values.update(overrides)
    return PeriodicCellOptimizationConfig(**values)


def test_cell_only_relaxation_converges_elastic_oracle(monkeypatch):
    calls, _results, _make_scf = _mock_elastic_runtime(monkeypatch)
    initial = _system()
    initial_fractional = np.asarray(initial.positions) @ np.linalg.inv(
        np.asarray(initial.grid.cell.matrix)
    )

    result = optimize_periodic_cell(
        initial,
        cutoff_hartree=2.0,
        kpoint_mesh=_mesh(),
        n_bands=1,
        config=_config(),
        scf_config=PeriodicSCFConfig(max_iterations=4),
    )

    assert result.status == "converged"
    assert result.scf_evaluations == len(calls)
    assert calls[0]["basis_integer_g"] is None
    assert all(call["basis_integer_g"] is not None for call in calls[1:])
    assert result.stress_evaluations == 1 + len(result.steps)
    assert all(step.enthalpy <= step.armijo_limit for step in result.steps)
    np.testing.assert_allclose(
        np.diag(result.final_system.grid.cell.matrix),
        6.0,
        atol=2.0e-3,
    )
    np.testing.assert_allclose(
        np.asarray(result.final_system.positions)
        @ np.linalg.inv(np.asarray(result.final_system.grid.cell.matrix)),
        initial_fractional,
        atol=1.0e-7,
    )


def test_rejected_cell_trials_reuse_only_accepted_density(monkeypatch):
    calls, results, _make_scf = _mock_elastic_runtime(monkeypatch)

    result = optimize_periodic_cell(
        _system(5.9),
        cutoff_hartree=2.0,
        kpoint_mesh=_mesh(),
        n_bands=1,
        config=_config(max_steps=1, cell_compliance=1000.0, max_strain=0.19),
        scf_config=PeriodicSCFConfig(max_iterations=4),
    )

    assert result.steps[0].line_search_iterations > 1
    first_trials = calls[1 : 1 + result.steps[0].line_search_iterations]
    assert first_trials
    assert all(call["initial_density"] is results[0].density for call in first_trials)
    assert all(
        call["initial_coefficients"][0]
        is results[0].continuation_coefficients[0]
        for call in first_trials
    )


def test_coupled_relaxation_composes_fixed_cell_ionic_optimizer(monkeypatch):
    calls, _results, make_scf = _mock_elastic_runtime(monkeypatch)
    import mlx_atomistic.dft.periodic_cell_optimization as module

    ionic_calls: list[tuple[object, object, object]] = []

    def optimize_ions(system, **kwargs):
        ionic_calls.append(
            (
                kwargs.get("initial_density"),
                kwargs.get("initial_coefficients"),
                kwargs.get("initial_scf"),
            )
        )
        scf = kwargs.get("initial_scf") or make_scf(system)
        zeros = mx.zeros((len(system.positions), 3))
        force = PeriodicForceResult(
            forces=zeros,
            local=zeros,
            nonlocal_force=zeros,
            ion_ewald=zeros,
            timings={"total": 0.1},
            provenance={"test": "zero-force"},
        )
        return SimpleNamespace(
            status="converged",
            converged=True,
            final_system=system,
            final_scf=scf,
            final_force=force,
            scf_evaluations=0 if kwargs.get("initial_scf") is not None else 1,
            steps=(),
        )

    monkeypatch.setattr(
        module,
        "_optimize_periodic_geometry_fixed_topology",
        optimize_ions,
    )
    result = optimize_periodic_cell(
        _system(),
        cutoff_hartree=2.0,
        kpoint_mesh=_mesh(),
        n_bands=1,
        config=_config(relaxation_mode="ions_and_cell"),
        scf_config=PeriodicSCFConfig(max_iterations=4),
    )

    assert result.status == "converged"
    assert result.ionic_scf_evaluations == 1
    assert result.scf_evaluations == len(calls) + 1
    assert ionic_calls[0] == (None, None, None)
    assert all(
        density is None and coeffs is None and scf is not None
        for density, coeffs, scf in ionic_calls[1:]
    )


def test_cell_checkpoint_resume_matches_uninterrupted(tmp_path, monkeypatch):
    _mock_elastic_runtime(monkeypatch)
    kwargs = {
        "cutoff_hartree": 2.0,
        "kpoint_mesh": _mesh(),
        "n_bands": 1,
        "config": _config(),
        "scf_config": PeriodicSCFConfig(max_iterations=4),
    }
    uninterrupted = optimize_periodic_cell(_system(), **kwargs)
    checkpoint = tmp_path / "cell-checkpoint"
    partial = optimize_periodic_cell(
        _system(),
        **kwargs,
        checkpoint_to=checkpoint,
        checkpoint_step=2,
    )
    resumed = optimize_periodic_cell(
        _system(),
        **kwargs,
        resume_from=checkpoint,
    )

    assert partial.status == "checkpointed"
    assert partial.checkpoint_manifest is not None
    assert resumed.status == uninterrupted.status == "converged"
    assert len(resumed.steps) == len(uninterrupted.steps)
    assert resumed.lineage == (partial.checkpoint_manifest["manifest_sha256"],)
    assert resumed.final_enthalpy == pytest.approx(
        uninterrupted.final_enthalpy,
        abs=1.0e-12,
    )
    np.testing.assert_allclose(
        resumed.final_system.grid.cell.matrix,
        uninterrupted.final_system.grid.cell.matrix,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        resumed.final_system.positions,
        uninterrupted.final_system.positions,
        atol=1.0e-12,
    )

    with pytest.raises(ArtifactIntegrityError, match="settings do not match"):
        optimize_periodic_cell(
            _system(),
            **{**kwargs, "cutoff_hartree": 3.0},
            resume_from=checkpoint,
        )


def test_initial_stress_failure_is_not_mislabeled_as_scf_failure(monkeypatch):
    calls, _results, _make_scf = _mock_elastic_runtime(monkeypatch)
    import mlx_atomistic.dft.periodic_cell_optimization as module

    def fail_stress(*_args, **_kwargs):
        raise ValueError("non-smooth frozen derivative")

    monkeypatch.setattr(module, "periodic_analytic_stress", fail_stress)
    result = optimize_periodic_cell(
        _system(),
        cutoff_hartree=2.0,
        kpoint_mesh=_mesh(),
        n_bands=1,
        config=_config(),
        scf_config=PeriodicSCFConfig(max_iterations=4),
    )

    assert result.status == "stress_failed"
    assert result.steps == ()
    assert result.scf_evaluations == len(calls) == 1


def test_cell_optimization_config_fails_closed():
    with pytest.raises(ValueError, match="relaxation_mode"):
        PeriodicCellOptimizationConfig(relaxation_mode="both")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_strain"):
        PeriodicCellOptimizationConfig(max_strain=0.2)
    with pytest.raises(ValueError, match="external_pressure"):
        PeriodicCellOptimizationConfig(external_pressure=np.inf)


def test_real_scf_cell_relaxation_expands_a_compressed_crystal_to_zero_pressure():
    helium = PseudopotentialData(
        element="He",
        format=PseudopotentialFormat.GTH,
        valence_charge=2.0,
        gth_rloc=0.3,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )
    mesh = KPointMesh(
        tuple(
            KPoint((value,) * 3, weight=0.5, coordinate_system="reduced") for value in (0.25, -0.25)
        )
    )
    result = optimize_periodic_cell(
        PeriodicDFTSystem((2.5, 2.5, 2.5), (8, 8, 8), ((1.25, 1.25, 1.25),), helium),
        cutoff_hartree=6.0,
        kpoint_mesh=mesh,
        n_bands=1,
        config=PeriodicCellOptimizationConfig(
            max_steps=4,
            stress_tolerance=1.0e-4,
            strain_tolerance=5.0e-3,
            cell_compliance=20.0,
        ),
        scf_config=PeriodicSCFConfig(
            max_iterations=40,
            density_tolerance=1.0e-5,
            energy_tolerance=1.0e-6,
            orbital_tolerance=1.0e-5,
            davidson=PeriodicDavidsonConfig(
                max_iterations=40, tolerance=5.0e-6, max_subspace_size=24
            ),
        ),
    )

    assert result.status == "converged"
    first, last = result.steps
    assert 2.5**3 < first.volume < last.volume
    assert first.pressure > 5.0 * abs(last.pressure)
    # The energy change of a step is the work of the mean pressure.
    work = 0.5 * (first.pressure + last.pressure) * (last.volume - first.volume)
    assert first.energy - last.energy == pytest.approx(work, rel=0.06)


def test_coupled_relaxation_avoids_duplicate_scf_and_respects_reuse_scf_state(
    monkeypatch,
):
    from mlx_atomistic.dft import PeriodicGeometryOptimizationConfig

    # reuse_scf_state=True with zero forces reuses every accepted cell-trial SCF.
    calls, _results, _make_scf = _mock_elastic_runtime(
        monkeypatch,
        force_constant=0.0,
        mock_ionic_runtime=True,
    )
    reused = optimize_periodic_cell(
        _system(),
        cutoff_hartree=2.0,
        kpoint_mesh=_mesh(),
        n_bands=1,
        config=_config(
            relaxation_mode="ions_and_cell",
            ionic_config=PeriodicGeometryOptimizationConfig(
                max_steps=3,
                reuse_scf_state=True,
            ),
        ),
        scf_config=PeriodicSCFConfig(max_iterations=4),
    )
    assert reused.status == "converged"
    assert reused.ionic_scf_evaluations == 1
    assert reused.scf_evaluations == len(calls) == 1 + reused.line_search_evaluations
    for prev, curr in zip(calls, calls[1:], strict=False):
        assert prev["system"].fingerprint != curr["system"].fingerprint

    # reuse_scf_state=False with nonzero forces does not crash, skips duplicate
    # candidate SCF, and never warm-starts ionic step >= 1.
    cold_calls, _results, _make_scf = _mock_elastic_runtime(
        monkeypatch,
        force_constant=0.05,
        mock_ionic_runtime=True,
    )
    cold = optimize_periodic_cell(
        _system(),
        cutoff_hartree=2.0,
        kpoint_mesh=_mesh(),
        n_bands=1,
        config=_config(
            max_steps=3,
            relaxation_mode="ions_and_cell",
            ionic_config=PeriodicGeometryOptimizationConfig(
                max_steps=2,
                initial_step_size=1.0,
                max_step=0.2,
                reuse_scf_state=False,
            ),
        ),
        scf_config=PeriodicSCFConfig(max_iterations=4),
    )
    assert cold.status in {"converged", "max_steps"}
    assert len(cold.steps) >= 1
    assert cold.scf_evaluations == len(cold_calls)
    for prev, curr in zip(cold_calls, cold_calls[1:], strict=False):
        assert prev["system"].fingerprint != curr["system"].fingerprint
    ionic_calls = [call for call in cold_calls if call["caller"] == "ionic"]
    assert len(ionic_calls) == cold.ionic_scf_evaluations >= 2
    assert all(
        call["initial_density"] is None and call["initial_coefficients"] is None
        for call in ionic_calls
    )


def test_coupled_relaxation_resume_with_reuse_scf_state_false_gates_resume_density(
    monkeypatch,
):
    import mlx_atomistic.dft.periodic_cell_optimization as cell_module
    from mlx_atomistic.dft import PeriodicGeometryOptimizationConfig
    from mlx_atomistic.dft._periodic_cell_optimization_state import (
        _PeriodicCellContinuationState,
    )

    calls, _results, _make_scf = _mock_elastic_runtime(
        monkeypatch,
        force_constant=0.0,
        mock_ionic_runtime=True,
    )
    initial = _system()
    cell = np.diag([5.7, 5.7, 5.7])
    frac = np.asarray(((0.2, 0.3, 0.4),), dtype=np.float64)
    resumed_state = _PeriodicCellContinuationState(
        completed_step=1,
        cell=cell,
        positions=frac @ cell,
        fractional_positions=frac,
        density=mx.full(initial.grid.shape, 0.05),
        energy=0.01,
        stress=np.eye(3) * 1.0e-3,
        forces=np.zeros((1, 3), dtype=np.float64),
        steps=(),
        scf_evaluations=2,
        stress_evaluations=2,
        line_search_evaluations=1,
        ionic_scf_evaluations=1,
        lineage=("parent-sha",),
    )
    monkeypatch.setattr(
        cell_module,
        "_load_periodic_cell_checkpoint",
        lambda *_args, **_kwargs: resumed_state,
    )
    result = optimize_periodic_cell(
        initial,
        cutoff_hartree=2.0,
        kpoint_mesh=_mesh(),
        n_bands=1,
        config=_config(
            max_steps=4,
            relaxation_mode="ions_and_cell",
            ionic_config=PeriodicGeometryOptimizationConfig(
                max_steps=2,
                reuse_scf_state=False,
            ),
        ),
        scf_config=PeriodicSCFConfig(max_iterations=4),
        resume_from="in-memory-checkpoint",
    )

    assert result.status in {"converged", "max_steps"}
    assert calls[0]["caller"] == "ionic"
    assert calls[0]["initial_density"] is None
    assert calls[0]["initial_coefficients"] is None
