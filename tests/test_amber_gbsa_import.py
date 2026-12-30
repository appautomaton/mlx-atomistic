"""Tests for opt-in AMBER GBSA OBC2 topology import."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.artifacts import build_mlx_system_from_artifact, load_prepared_mlx_artifact
from mlx_atomistic.enhanced_sampling import (
    DihedralCV,
    PeriodicTorsionBiasPotential,
    circular_statistical_inefficiency,
    evaluate_umbrella_bias_matrix,
    pmf_2d_from_mbar,
    run_umbrella_window,
    solve_mbar,
)
from mlx_atomistic.gbsa import GBSAForcePotential
from mlx_atomistic.md import LangevinThermostat, SimulationConfig
from mlx_atomistic.prep.io import save_prepared_system
from mlx_atomistic.prep.runner import simulation_from_prepared
from mlx_atomistic.prep.topology_import import import_amber_prmtop
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K, DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "amber"
PRMTOP = FIXTURES / "alanine-dipeptide-implicit.prmtop"
INPCRD = FIXTURES / "alanine-dipeptide-implicit.inpcrd"
EXPLICIT_PRMTOP = FIXTURES / "alanine-dipeptide-explicit.prmtop"
EXPLICIT_INPCRD = FIXTURES / "alanine-dipeptide-explicit.inpcrd"


def test_import_amber_prmtop_obc2_builds_runnable_gbsa_system(tmp_path):
    prepared = import_amber_prmtop(
        prmtop_path=PRMTOP,
        coords_path=INPCRD,
        implicit_solvent="obc2",
    )
    assert "gbsa" in prepared.metadata.compatibility_report["supported_terms"]
    assert prepared.metadata.source["implicit_solvent"] == "obc2"
    assert prepared.gbsa_radius.shape == (prepared.atom_count,)
    assert prepared.gbsa_scale.shape == (prepared.atom_count,)
    assert prepared.metadata.protocol_metadata["gbsa"]["model"] == "obc2"

    save_prepared_system(prepared, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    system, terms, constraints = build_mlx_system_from_artifact(artifact)
    gbsa_terms = [term for term in terms if isinstance(term, GBSAForcePotential)]
    assert len(gbsa_terms) == 1
    assert constraints is not None

    positions = mx.array(prepared.positions, dtype=mx.float32)
    total_e = 0.0
    total_f = np.zeros_like(prepared.positions, dtype=np.float64)
    for term in terms:
        e, f = term.energy_forces(positions, cell=system.cell)
        assert np.isfinite(float(e))
        assert np.all(np.isfinite(np.asarray(f)))
        total_e += float(e)
        total_f += np.asarray(f, dtype=np.float64)
    assert np.isfinite(total_e)
    assert np.all(np.isfinite(total_f))


def test_amber_gbsa_prepared_session_advances_without_tracing_host_checks():
    prepared = import_amber_prmtop(
        prmtop_path=PRMTOP, coords_path=INPCRD, implicit_solvent="obc2"
    )
    session = simulation_from_prepared(prepared, dt=0.0001, sample_interval=1)
    session.run(1)
    assert session.step == 1


def test_import_amber_prmtop_default_stays_vacuum_and_rejects_invalid_model(tmp_path):
    prepared = import_amber_prmtop(prmtop_path=PRMTOP, coords_path=INPCRD)
    assert "gbsa" not in prepared.metadata.compatibility_report["supported_terms"]
    assert prepared.gbsa_radius.size == 0
    assert prepared.gbsa_scale.size == 0

    with pytest.raises(ValueError, match="unsupported implicit_solvent"):
        import_amber_prmtop(
            prmtop_path=PRMTOP,
            coords_path=INPCRD,
            implicit_solvent="gbn2",
        )

    no_radii = tmp_path / "no_radii.prmtop"
    text = PRMTOP.read_text()
    no_radii.write_text(text.replace("%FLAG RADII", "%FLAG NO_RADII"))
    with pytest.raises(ValueError, match="missing %FLAG RADII"):
        import_amber_prmtop(
            prmtop_path=no_radii,
            coords_path=INPCRD,
            implicit_solvent="obc2",
        )

    no_screen = tmp_path / "no_screen.prmtop"
    no_screen.write_text(text.replace("%FLAG SCREEN", "%FLAG NO_SCREEN"))
    with pytest.raises(ValueError, match="missing %FLAG SCREEN"):
        import_amber_prmtop(
            prmtop_path=no_screen,
            coords_path=INPCRD,
            implicit_solvent="obc2",
        )


def test_import_amber_prmtop_obc2_rejects_periodic_topology():
    with pytest.raises(ValueError, match="not supported for periodic AMBER topologies"):
        import_amber_prmtop(
            prmtop_path=EXPLICIT_PRMTOP,
            coords_path=EXPLICIT_INPCRD,
            implicit_solvent="obc2",
        )


@pytest.mark.reference
def test_import_amber_prmtop_obc2_matches_openmm_reference(tmp_path):
    openmm = pytest.importorskip("openmm")
    app = pytest.importorskip("openmm.app")
    unit = pytest.importorskip("openmm.unit")

    prepared = import_amber_prmtop(
        prmtop_path=PRMTOP,
        coords_path=INPCRD,
        implicit_solvent="obc2",
    )
    save_prepared_system(prepared, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    system, terms, _ = build_mlx_system_from_artifact(artifact)

    positions = mx.array(prepared.positions, dtype=mx.float32)
    e_mlx = 0.0
    f_mlx = np.zeros_like(prepared.positions, dtype=np.float64)
    for term in terms:
        e, f = term.energy_forces(positions, cell=system.cell)
        e_mlx += float(e)
        f_mlx += np.asarray(f, dtype=np.float64)
    f_mlx_nm = f_mlx * 10.0

    omm_prmtop = app.AmberPrmtopFile(str(PRMTOP))
    omm_inpcrd = app.AmberInpcrdFile(str(INPCRD))
    omm_system = omm_prmtop.createSystem(implicitSolvent=app.OBC2)
    context = openmm.Context(
        omm_system,
        openmm.VerletIntegrator(0.001),
        mm_platform := openmm.Platform.getPlatformByName("Reference"),
    )
    del mm_platform
    context.setPositions(omm_inpcrd.positions)
    state = context.getState(getEnergy=True, getForces=True)
    e_omm = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    f_omm_nm = state.getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole / unit.nanometer
    )

    assert abs(e_mlx - e_omm) <= 5e-3
    assert float(np.max(np.abs(f_mlx_nm - f_omm_nm))) <= 0.1


@pytest.mark.reference
def test_alanine_gbsa_phi_umbrella_mbar_smoke_vs_openmm(tmp_path):
    openmm = pytest.importorskip("openmm")
    app = pytest.importorskip("openmm.app")
    unit = pytest.importorskip("openmm.unit")

    prepared = import_amber_prmtop(
        prmtop_path=PRMTOP,
        coords_path=INPCRD,
        implicit_solvent="obc2",
    )
    save_prepared_system(prepared, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    system, terms, constraints = build_mlx_system_from_artifact(artifact)

    phi_atoms = [4, 6, 8, 14]
    cv = DihedralCV(phi_atoms, name="phi")
    temperature = 300.0
    kbt = BOLTZMANN_CONSTANT_KJ_MOL_K * temperature
    centers = np.linspace(-np.pi, np.pi, 8, endpoint=False)
    k_bias = 80.0
    eq_steps = 250
    prod_steps = 600
    sample_interval = 10
    restraints = [
        PeriodicTorsionBiasPotential(
            cv=cv, centers=[float(c)], force_constants=[k_bias], form="cosine"
        )
        for c in centers
    ]

    # Run MLX umbrella windows (GBSAForcePotential validates with NumPy, so uncompiled).
    mlx_samples = []
    mlx_counts = []
    mlx_g = []
    positions0 = mx.array(prepared.positions, dtype=mx.float32)
    masses_mx = mx.array(prepared.masses, dtype=mx.float32)
    for idx, restraint in enumerate(restraints):
        eq_cfg = SimulationConfig(
            dt=0.002,
            steps=eq_steps,
            sample_interval=eq_steps,
            diagnostic_interval=eq_steps,
            compile_force_evaluator=False,
            kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
            force_to_acceleration_scale=1.0 / DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
            boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
        )
        eq_out = run_umbrella_window(
            positions0,
            mx.zeros_like(positions0),
            base_force_terms=terms,
            restraint=restraint,
            masses=masses_mx,
            cell=system.cell,
            config=eq_cfg,
            thermostat=LangevinThermostat(temperature=temperature, friction=2.0, seed=100 + idx),
            constraints=constraints,
        )
        prod_cfg = SimulationConfig(
            dt=0.002,
            steps=prod_steps,
            sample_interval=sample_interval,
            diagnostic_interval=prod_steps,
            compile_force_evaluator=False,
            kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
            force_to_acceleration_scale=1.0 / DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
            boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
        )
        prod_out = run_umbrella_window(
            eq_out.result.final_state.positions,
            eq_out.result.final_state.velocities,
            base_force_terms=terms,
            restraint=restraint,
            masses=masses_mx,
            cell=system.cell,
            config=prod_cfg,
            thermostat=LangevinThermostat(temperature=temperature, friction=2.0, seed=200 + idx),
            constraints=constraints,
        )
        phi_traj = prod_out.cv_trajectory[1:, 0]
        mlx_samples.append(phi_traj)
        mlx_counts.append(len(phi_traj))
        mlx_g.append(circular_statistical_inefficiency(phi_traj, prod_out.bias_energy[1:]))

    mlx_phi = np.concatenate(mlx_samples)
    mlx_n_k = np.asarray(mlx_counts, dtype=np.int64)
    mlx_u_kn = evaluate_umbrella_bias_matrix(mlx_phi, restraints, kbt)
    mlx_mbar = solve_mbar(mlx_u_kn, mlx_n_k, tol=1e-12)
    mlx_pmf = pmf_2d_from_mbar(
        np.column_stack([mlx_phi, np.zeros_like(mlx_phi)]),
        mlx_mbar,
        mlx_u_kn,
        mlx_n_k,
        bins=(16, 1),
        kbt=kbt,
        statistical_inefficiencies=np.asarray(mlx_g),
    )

    # Run matching OpenMM Reference umbrella windows.
    omm_prmtop = app.AmberPrmtopFile(str(PRMTOP))
    omm_inpcrd = app.AmberInpcrdFile(str(INPCRD))
    omm_system = omm_prmtop.createSystem(
        implicitSolvent=app.OBC2,
        constraints=app.HBonds,
    )
    bias_force = openmm.CustomTorsionForce("k*(1 - cos(theta - theta0))")
    bias_force.addGlobalParameter("theta0", 0.0)
    bias_force.addGlobalParameter("k", k_bias)
    bias_force.addTorsion(*phi_atoms)
    omm_system.addForce(bias_force)
    platform = openmm.Platform.getPlatformByName("Reference")

    omm_samples = []
    omm_counts = []
    for idx, c in enumerate(centers):
        integrator = openmm.LangevinMiddleIntegrator(
            temperature * unit.kelvin,
            2.0 / unit.picosecond,
            0.002 * unit.picosecond,
        )
        integrator.setRandomNumberSeed(300 + idx)
        context = openmm.Context(omm_system, integrator, platform)
        context.setParameter("theta0", float(c))
        context.setPositions(omm_inpcrd.positions)
        context.setVelocitiesToTemperature(temperature * unit.kelvin, 400 + idx)
        integrator.step(eq_steps)
        phi_win = []
        for _ in range(prod_steps // sample_interval):
            integrator.step(sample_interval)
            pos_a = context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(
                unit.angstrom
            )
            phi_win.append(float(np.asarray(cv.evaluate(mx.array(pos_a, dtype=mx.float32)))[0]))
        omm_samples.append(np.asarray(phi_win, dtype=np.float64))
        omm_counts.append(len(phi_win))

    omm_phi = np.concatenate(omm_samples)
    omm_n_k = np.asarray(omm_counts, dtype=np.int64)
    omm_u_kn = evaluate_umbrella_bias_matrix(omm_phi, restraints, kbt)
    omm_mbar = solve_mbar(omm_u_kn, omm_n_k, tol=1e-12)
    omm_pmf = pmf_2d_from_mbar(
        np.column_stack([omm_phi, np.zeros_like(omm_phi)]),
        omm_mbar,
        omm_u_kn,
        omm_n_k,
        bins=(16, 1),
        kbt=kbt,
    )

    assert mlx_mbar.converged
    assert omm_mbar.converged
    mlx_curve = mlx_pmf.free_energy[:, 0]
    omm_curve = omm_pmf.free_energy[:, 0]
    common = np.isfinite(mlx_curve) & np.isfinite(omm_curve)
    corr = (
        float(np.corrcoef(mlx_curve[common], omm_curve[common])[0, 1])
        if int(np.sum(common)) >= 3
        else float("nan")
    )
    rmsd = (
        float(np.sqrt(np.mean((mlx_curve[common] - omm_curve[common]) ** 2)))
        if int(np.sum(common)) >= 1
        else float("nan")
    )

    summary = {
        "system": "alanine-dipeptide-implicit-obc2",
        "cv": "phi (4, 6, 8, 14)",
        "n_windows": len(centers),
        "bias_form": "cosine",
        "k_kj_mol": k_bias,
        "temperature_k": temperature,
        "eq_steps": eq_steps,
        "prod_steps": prod_steps,
        "sample_interval": sample_interval,
        "mlx_converged": bool(mlx_mbar.converged),
        "omm_converged": bool(omm_mbar.converged),
        "mlx_max_gradient": float(mlx_mbar.max_gradient),
        "omm_max_gradient": float(omm_mbar.max_gradient),
        "mlx_overlap_eigenvalues": [float(v) for v in mlx_mbar.overlap_eigenvalues],
        "omm_overlap_eigenvalues": [float(v) for v in omm_mbar.overlap_eigenvalues],
        "mlx_mean_g": float(np.mean(mlx_g)),
        "common_bins": int(np.sum(common)),
        "pmf_correlation": corr,
        "pmf_rmsd_kj_mol": rmsd,
        "phi_centers_rad": [float(v) for v in mlx_pmf.phi_centers],
        "mlx_pmf_kj_mol": [None if np.isnan(v) else float(v) for v in mlx_curve],
        "omm_pmf_kj_mol": [None if np.isnan(v) else float(v) for v in omm_curve],
    }
    (tmp_path / "alanine_gbsa_phi_umbrella_smoke.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    assert int(np.sum(common)) >= 10
    assert corr > 0.75
