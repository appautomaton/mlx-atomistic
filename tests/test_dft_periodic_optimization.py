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
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicForceResult,
    PeriodicGeometryOptimizationConfig,
    PeriodicSCFConfig,
    PseudopotentialData,
    PseudopotentialFormat,
    optimize_periodic_geometry,
)


def _system(position=(3.1, 3.0, 3.0)):
    pseudo = PseudopotentialData(
        element="He",
        format=PseudopotentialFormat.GTH,
        valence_charge=2.0,
        gth_rloc=0.3,
        gth_coefficients=(-1.0,),
    )
    return PeriodicDFTSystem(
        (6.0, 6.0, 6.0),
        (4, 4, 4),
        (position,),
        pseudo,
    )


def _mesh():
    return KPointMesh((KPoint((0.0, 0.0, 0.0)),))


def _mock_harmonic(monkeypatch, *, force_constant=1.0, converged=True):
    import mlx_atomistic.dft.periodic_optimization as module

    target = np.asarray(((3.0, 3.0, 3.0),), dtype=np.float64)
    calls = []
    results = []

    def run_scf(system, **kwargs):
        delta = np.asarray(system.positions, dtype=np.float64) - target
        result = SimpleNamespace(
            converged=converged,
            status="converged" if converged else "max_iterations",
            total_energy=0.5 * force_constant * float(np.sum(delta * delta)),
            electron_count=system.electron_count,
            iterations=3,
            density=mx.full(system.grid.shape, 0.01 * (len(results) + 1)),
            continuation_coefficients=(
                mx.full((1, *system.grid.shape), complex(len(results) + 1)),
            ),
        )
        calls.append(
            {
                "system": system,
                "initial_density": kwargs.get("initial_density"),
                "initial_coefficients": kwargs.get("initial_coefficients"),
            }
        )
        results.append(result)
        return result

    def forces(system, _result):
        delta = np.asarray(system.positions, dtype=np.float64) - target
        values = mx.array((-force_constant * delta).astype(np.float32))
        zeros = mx.zeros_like(values)
        return PeriodicForceResult(
            forces=values,
            local=values,
            nonlocal_force=zeros,
            ion_ewald=zeros,
            timings={"total": 0.1},
            provenance={"test": "harmonic"},
        )

    monkeypatch.setattr(module, "run_periodic_scf", run_scf)
    monkeypatch.setattr(module, "periodic_scf_forces", forces)
    return calls, results


def _config(**overrides):
    values = {
        "max_steps": 12,
        "force_tolerance": 2.0e-3,
        "rms_force_tolerance": 2.0e-3,
        "displacement_tolerance": 3.0e-3,
        "initial_step_size": 0.5,
        "max_step": 0.2,
    }
    values.update(overrides)
    return PeriodicGeometryOptimizationConfig(**values)


def test_periodic_geometry_config_and_system_position_update_fail_closed():
    source = _system()
    moved = source.with_positions(((3.0, 3.0, 3.0),))

    assert moved.fingerprint != source.fingerprint
    assert moved.grid.shape == source.grid.shape
    np.testing.assert_array_equal(moved.grid.cell.matrix, source.grid.cell.matrix)
    assert moved.pseudopotentials == source.pseudopotentials
    assert moved.electron_count == source.electron_count
    with pytest.raises(ValueError, match="fixed-cell ions"):
        PeriodicGeometryOptimizationConfig(
            relaxation_mode="cell"  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="armijo_constant"):
        PeriodicGeometryOptimizationConfig(armijo_constant=1.0)
    with pytest.raises(ValueError, match="reuse_scf_state"):
        PeriodicGeometryOptimizationConfig(
            reuse_scf_state=1  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="finite"):
        source.with_positions(((np.nan, 0.0, 0.0),))


def test_periodic_relaxation_converges_without_duplicate_scf_refresh(monkeypatch):
    calls, _results = _mock_harmonic(monkeypatch)

    result = optimize_periodic_geometry(
        _system(),
        cutoff_hartree=1.0,
        kpoint_mesh=_mesh(),
        n_bands=1,
        config=_config(),
        scf_config=PeriodicSCFConfig(max_iterations=4),
    )

    assert result.status == "converged"
    assert result.convergence_reason == "force_and_displacement_tolerances"
    assert result.scf_evaluations == 1 + result.line_search_evaluations
    assert len(calls) == result.scf_evaluations
    assert result.continuation_density_uses == result.line_search_evaluations
    assert result.continuation_coefficient_uses == result.line_search_evaluations
    assert all(step.energy <= step.armijo_limit for step in result.steps)
    assert all(step.energy_delta < 0.0 for step in result.steps)
    assert result.steps[-1].step_norm <= result.config.displacement_tolerance
    assert result.steps[-1].max_force <= result.config.force_tolerance
    np.testing.assert_allclose(result.final_positions, ((3.0, 3.0, 3.0),), atol=2e-3)


def test_rejected_trials_reuse_only_the_last_accepted_electronic_state(monkeypatch):
    calls, results = _mock_harmonic(monkeypatch, force_constant=4.0)

    result = optimize_periodic_geometry(
        _system(),
        cutoff_hartree=1.0,
        kpoint_mesh=_mesh(),
        n_bands=1,
        config=_config(
            max_steps=1,
            initial_step_size=1.0,
            force_tolerance=1.0e-6,
            rms_force_tolerance=1.0e-6,
        ),
        scf_config=PeriodicSCFConfig(max_iterations=4),
    )

    assert result.line_search_evaluations == 3
    assert result.scf_evaluations == 4
    assert calls[0]["initial_density"] is None
    for call in calls[1:]:
        assert call["initial_density"] is results[0].density
        assert call["initial_coefficients"] is results[0].continuation_coefficients


def test_periodic_relaxation_rejects_an_unconverged_initial_scf(monkeypatch):
    calls, _results = _mock_harmonic(monkeypatch, converged=False)

    result = optimize_periodic_geometry(
        _system(),
        cutoff_hartree=1.0,
        kpoint_mesh=_mesh(),
        n_bands=1,
        config=_config(),
        scf_config=PeriodicSCFConfig(max_iterations=4),
    )

    assert result.status == "scf_failed"
    assert result.steps == ()
    assert result.scf_evaluations == 1
    assert len(calls) == 1


def test_periodic_relaxation_accepts_explicit_initial_electronic_state(monkeypatch):
    calls, _results = _mock_harmonic(monkeypatch)
    density = mx.full(_system().grid.shape, 0.25)
    coefficients = (mx.ones((1, *_system().grid.shape), dtype=mx.complex64),)

    result = optimize_periodic_geometry(
        _system(),
        cutoff_hartree=1.0,
        kpoint_mesh=_mesh(),
        n_bands=1,
        config=_config(max_steps=1),
        scf_config=PeriodicSCFConfig(max_iterations=4),
        initial_density=density,
        initial_coefficients=coefficients,
    )

    assert result.status in {"converged", "max_steps"}
    assert calls[0]["initial_density"] is not None
    assert calls[0]["initial_coefficients"] is coefficients
    np.testing.assert_array_equal(calls[0]["initial_density"], density)
    with pytest.raises(ValueError, match="reuse_scf_state"):
        optimize_periodic_geometry(
            _system(),
            cutoff_hartree=1.0,
            kpoint_mesh=_mesh(),
            n_bands=1,
            config=_config(reuse_scf_state=False),
            initial_density=density,
            initial_coefficients=coefficients,
        )


def test_periodic_relaxation_checkpoint_resume_matches_uninterrupted(
    tmp_path,
    monkeypatch,
):
    _mock_harmonic(monkeypatch)
    kwargs = {
        "cutoff_hartree": 1.0,
        "kpoint_mesh": _mesh(),
        "n_bands": 1,
        "config": _config(),
        "scf_config": PeriodicSCFConfig(max_iterations=4),
    }
    uninterrupted = optimize_periodic_geometry(_system(), **kwargs)
    checkpoint = tmp_path / "relaxation-checkpoint"
    partial = optimize_periodic_geometry(
        _system(),
        **kwargs,
        checkpoint_to=checkpoint,
        checkpoint_step=2,
    )
    resumed = optimize_periodic_geometry(
        _system(),
        **kwargs,
        resume_from=checkpoint,
    )

    assert partial.status == "checkpointed"
    assert partial.checkpoint_manifest is not None
    assert resumed.status == uninterrupted.status == "converged"
    assert len(resumed.steps) == len(uninterrupted.steps)
    assert resumed.lineage == (partial.checkpoint_manifest["manifest_sha256"],)
    assert resumed.final_energy == pytest.approx(uninterrupted.final_energy, abs=1e-12)
    np.testing.assert_allclose(
        resumed.final_positions,
        uninterrupted.final_positions,
        atol=1e-12,
    )

    with pytest.raises(ArtifactIntegrityError, match="settings do not match"):
        optimize_periodic_geometry(
            _system(),
            **{**kwargs, "cutoff_hartree": 2.0},
            resume_from=checkpoint,
        )


def test_warm_start_adaptive_scf_caps_initial_eigensolver_tolerance():
    from mlx_atomistic.dft import (
        GTHProjectorChannel,
        PeriodicDavidsonConfig,
        run_periodic_scf,
    )

    pseudo = PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.25,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )
    system = PeriodicDFTSystem(
        (6.0, 6.0, 6.0),
        (6, 6, 6),
        ((2.0, 3.0, 3.0), (4.0, 3.0, 3.0)),
        pseudo,
    )
    mesh = KPointMesh((KPoint((0.0, 0.0, 0.0), coordinate_system="reduced"),))
    config = PeriodicSCFConfig(
        max_iterations=25,
        min_iterations=2,
        density_tolerance=1.0e-4,
        energy_tolerance=1.0e-5,
        orbital_tolerance=1.0e-4,
        mixer="diis",
        adaptive_eigensolver_tolerance=True,
        initial_eigensolver_tolerance=1.0e-2,
        eigensolver_tolerance_scale=0.1,
        davidson=PeriodicDavidsonConfig(
            max_iterations=25,
            tolerance=1.0e-5,
            max_subspace_size=12,
        ),
    )
    initial = run_periodic_scf(
        system,
        cutoff_hartree=2.5,
        kpoint_mesh=mesh,
        n_bands=1,
        config=config,
    )
    assert initial.converged
    assert float(initial.history[0]["eigensolver_tolerance"]) == pytest.approx(1.0e-2)

    displaced = system.with_positions(((2.08, 3.0, 3.0), (4.0, 3.0, 3.0)))
    warm = run_periodic_scf(
        displaced,
        cutoff_hartree=2.5,
        kpoint_mesh=mesh,
        n_bands=1,
        config=config,
        initial_density=initial.density,
        initial_coefficients=initial.continuation_coefficients,
    )
    assert warm.converged
    assert float(warm.history[0]["eigensolver_tolerance"]) == pytest.approx(1.0e-4)
    assert warm.iterations <= initial.iterations


def test_real_scf_relaxation_lowers_the_energy_by_the_work_of_the_forces():
    hydrogen = PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.25,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )
    system = PeriodicDFTSystem(
        (6.0, 6.0, 6.0), (8, 8, 8), ((2.0, 3.0, 3.0), (4.0, 3.0, 3.0)), hydrogen
    )
    result = optimize_periodic_geometry(
        system,
        cutoff_hartree=2.5,
        kpoint_mesh=KPointMesh((KPoint((0.0, 0.0, 0.0), coordinate_system="reduced"),)),
        n_bands=1,
        config=PeriodicGeometryOptimizationConfig(max_steps=3),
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

    assert result.status == "max_steps"
    first, second, last = result.steps
    assert last.energy < second.energy < first.energy
    assert last.max_force < 0.6 * second.max_force < 0.36 * first.max_force
    # The energy change of a step is the work of the mean force along it. The curvature of
    # the force makes the mean 3 to 6 percent too large.
    for before, after in ((first, second), (second, last)):
        work = np.sum(0.5 * (before.forces + after.forces) * (after.positions - before.positions))
        assert before.energy - after.energy == pytest.approx(work, rel=0.12)
    moved = result.final_positions - system.positions
    # The atoms move apart toward equal gaps in the periodic row.
    assert moved[0, 0] < -0.2
    np.testing.assert_allclose(moved[1], -moved[0], atol=1.0e-5)
    np.testing.assert_allclose(moved[:, 1:], 0.0, atol=1.0e-5)


def test_fixed_topology_initial_scf_reuses_step_zero_and_fails_closed():
    from mlx_atomistic.dft import run_periodic_scf
    from mlx_atomistic.dft.periodic_optimization import (
        _optimize_periodic_geometry_fixed_topology,
        _PeriodicGeometryController,
    )

    helium = PseudopotentialData(
        element="He",
        format=PseudopotentialFormat.GTH,
        valence_charge=2.0,
        gth_rloc=0.3,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )
    system = PeriodicDFTSystem((5.0, 5.0, 5.0), (6, 6, 6), ((2.5, 2.5, 2.5),), helium)
    mesh = KPointMesh((KPoint((0.0, 0.0, 0.0), coordinate_system="reduced"),))
    scf_config = PeriodicSCFConfig(
        max_iterations=25,
        density_tolerance=1.0e-4,
        energy_tolerance=1.0e-5,
        orbital_tolerance=1.0e-4,
        davidson=PeriodicDavidsonConfig(
            max_iterations=25,
            tolerance=5.0e-5,
            max_subspace_size=12,
        ),
    )
    base_scf = run_periodic_scf(
        system,
        cutoff_hartree=2.5,
        kpoint_mesh=mesh,
        n_bands=1,
        config=scf_config,
    )
    basis_g = tuple(
        np.asarray(point.basis.active_integer_g, dtype=np.int32)
        for point in base_scf.kpoints
    )
    kwargs = {
        "cutoff_hartree": 2.5,
        "kpoint_mesh": mesh,
        "n_bands": 1,
        "scf_config": scf_config,
        "xc_functional": None,
        "observer": None,
        "initial_density": None,
        "initial_coefficients": None,
        "basis_integer_g": basis_g,
        "initial_scf": base_scf,
    }

    for reuse_scf_state in (True, False):
        reused = _optimize_periodic_geometry_fixed_topology(
            system,
            config=PeriodicGeometryOptimizationConfig(
                max_steps=2,
                reuse_scf_state=reuse_scf_state,
            ),
            **kwargs,
        )
        assert reused.status == "converged"
        assert reused.final_scf is base_scf
        assert reused.scf_evaluations == 0

    with pytest.raises(ValueError, match="mutually exclusive"):
        _optimize_periodic_geometry_fixed_topology(
            system,
            config=PeriodicGeometryOptimizationConfig(max_steps=2),
            **{**kwargs, "initial_density": base_scf.density},
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        _PeriodicGeometryController.create(
            system,
            config=PeriodicGeometryOptimizationConfig(max_steps=2),
            checkpoint_to=None,
            checkpoint_step=None,
            resume_from="dummy-checkpoint",
            provenance=None,
            **kwargs,
        )
    with pytest.raises(ValueError, match="exact system"):
        _optimize_periodic_geometry_fixed_topology(
            system.with_positions(((2.6, 2.5, 2.5),)),
            config=PeriodicGeometryOptimizationConfig(max_steps=2),
            **kwargs,
        )
    with pytest.raises(ValueError, match="integer-G topology"):
        _optimize_periodic_geometry_fixed_topology(
            system,
            config=PeriodicGeometryOptimizationConfig(max_steps=2),
            **{
                **kwargs,
                "basis_integer_g": (np.asarray(((0, 0, 0),), dtype=np.int32),),
            },
        )
