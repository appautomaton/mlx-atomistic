from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.bomd import (
    ANGSTROM_TO_BOHR,
    BOHR_TO_ANGSTROM,
    HARTREE_PER_BOHR_TO_KJ_PER_MOL_ANGSTROM,
    HARTREE_TO_KJ_PER_MOL,
    PeriodicDFTForceTerm,
)
from mlx_atomistic.core import Atoms, Cell
from mlx_atomistic.dft import (
    GTHProjectorChannel,
    KPoint,
    KPointMesh,
    PeriodicDFTSystem,
    PeriodicSCFConfig,
    PseudopotentialData,
    PseudopotentialFormat,
    periodic_scf_forces,
    run_periodic_scf,
)
from mlx_atomistic.forcefields import HarmonicBondPotential
from mlx_atomistic.md import SimulationConfig, simulate_nve
from mlx_atomistic.units import PRODUCTION_MD_UNITS


def _he_gth_pseudo() -> PseudopotentialData:
    return PseudopotentialData(
        element="He",
        format=PseudopotentialFormat.GTH,
        valence_charge=2.0,
        gth_rloc=0.55,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.55, ((0.5,),)),),
    )


def _fast_scf_config() -> PeriodicSCFConfig:
    return PeriodicSCFConfig(
        max_iterations=30,
        density_tolerance=1e-5,
        energy_tolerance=1e-6,
        orbital_tolerance=1e-5,
    )


def test_periodic_dft_force_term_unit_conversion_and_fd_consistency():
    pseudo = _he_gth_pseudo()
    cell_bohr = np.diag([6.0, 6.0, 6.0])
    pos_bohr = np.array([[1.2, 1.5, 1.4], [3.9, 4.2, 4.0]], dtype=np.float64)
    cell_ang = Cell(cell_bohr * BOHR_TO_ANGSTROM)
    pos_ang = mx.array((pos_bohr * BOHR_TO_ANGSTROM).astype(np.float32))
    atoms = Atoms.from_sequences(["He", "He"], pos_ang, masses=[4.0026, 4.0026])

    mesh = KPointMesh((KPoint((0.0, 0.0, 0.0), coordinate_system="reduced"),))
    cfg = _fast_scf_config()
    # Match the exact FP32-rounded cell and coordinates received by PeriodicDFTForceTerm
    # so both solves share identical inputs and never straddle an SCF iteration boundary.
    ref_cell_bohr = np.asarray(cell_ang.matrix, dtype=np.float64) * ANGSTROM_TO_BOHR
    ref_pos_bohr = np.asarray(pos_ang, dtype=np.float64) * ANGSTROM_TO_BOHR
    ref_system = PeriodicDFTSystem(ref_cell_bohr, (8, 8, 8), ref_pos_bohr, pseudo)
    ref_scf = run_periodic_scf(ref_system, cutoff_hartree=4.0, kpoint_mesh=mesh, config=cfg)
    ref_forces = periodic_scf_forces(ref_system, ref_scf)

    term = PeriodicDFTForceTerm(
        pseudopotentials={"He": pseudo},
        grid_shape=(8, 8, 8),
        cutoff_hartree=4.0,
        scf_config=cfg,
        cell=cell_ang,
    )
    assert term.uses_neighbor_list is False
    assert term.supports_virial is False

    energy_kj, forces_kj_ang = term.energy_forces(atoms)
    assert float(np.asarray(energy_kj)) == pytest.approx(
        ref_scf.total_energy * HARTREE_TO_KJ_PER_MOL,
        rel=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(forces_kj_ang, dtype=np.float64),
        np.asarray(ref_forces.forces, dtype=np.float64) * HARTREE_PER_BOHR_TO_KJ_PER_MOL_ANGSTROM,
        rtol=1e-4,
        atol=1e-3,
    )

    # Querying energy() and forces() at the exact same geometry reuses the cache.
    assert len(term.scf_history) == 1
    assert float(np.asarray(term.energy(atoms))) == pytest.approx(float(np.asarray(energy_kj)))
    np.testing.assert_allclose(np.asarray(term.forces(atoms)), np.asarray(forces_kj_ang))
    assert len(term.scf_history) == 1

    # Verify finite-difference force consistency directly in MD units (kJ/(mol*A)).
    disp_ang = 0.01
    pos_plus = np.asarray(pos_ang, dtype=np.float64).copy()
    pos_minus = np.asarray(pos_ang, dtype=np.float64).copy()
    pos_plus[0, 0] += disp_ang
    pos_minus[0, 0] -= disp_ang
    fd_term = PeriodicDFTForceTerm(
        pseudopotentials=pseudo,
        grid_shape=(8, 8, 8),
        cutoff_hartree=4.0,
        scf_config=cfg,
        cell=cell_ang,
    )
    e_plus = float(np.asarray(fd_term.energy(pos_plus)))
    e_minus = float(np.asarray(fd_term.energy(pos_minus)))
    fd_force_0x = -(e_plus - e_minus) / (2.0 * disp_ang)
    assert float(np.asarray(forces_kj_ang)[0, 0]) == pytest.approx(fd_force_0x, rel=2e-2, abs=1.0)


def test_bomd_nve_conserves_energy_and_warm_starts_scf():
    pseudo = _he_gth_pseudo()
    cell_ang = Cell(np.diag([6.0, 6.0, 6.0]) * BOHR_TO_ANGSTROM)
    positions_ang = mx.array(
        (np.array([[1.2, 1.5, 1.4], [3.9, 4.2, 4.0]]) * BOHR_TO_ANGSTROM).astype(np.float32)
    )
    velocities_ang_ps = mx.array([[1.5, -0.8, 0.4], [-1.5, 0.8, -0.4]], dtype=mx.float32)
    masses = mx.array([4.0026, 4.0026], dtype=mx.float32)

    term = PeriodicDFTForceTerm(
        pseudopotentials=pseudo,
        grid_shape=(8, 8, 8),
        cutoff_hartree=4.0,
        scf_config=_fast_scf_config(),
        extrapolation_order=2,
        reuse_coefficients=True,
    )
    config = SimulationConfig(
        dt=0.0005,
        steps=4,
        sample_interval=1,
        diagnostic_interval=1,
        kinetic_energy_scale=PRODUCTION_MD_UNITS.kinetic_energy_scale,
        force_to_acceleration_scale=PRODUCTION_MD_UNITS.force_to_acceleration_scale,
        boltzmann_constant=PRODUCTION_MD_UNITS.boltzmann_constant,
        pressure_diagnostics=False,
    )

    result = simulate_nve(
        positions_ang,
        velocities_ang_ps,
        masses=masses,
        cell=cell_ang,
        force_terms=term,
        config=config,
    )

    total_energy = np.asarray(result.total_energy, dtype=np.float64)
    assert total_energy.shape == (5,)
    assert np.isfinite(total_energy).all()
    max_drift = float(np.max(np.abs(total_energy - total_energy[0])))
    assert max_drift < 0.05  # kJ/mol (~2.5e-3 kJ/mol measured, near float32 ULP)

    # Verify warm-start progression and SCF iteration reduction after step 0.
    history = term.scf_history
    assert len(history) == 5
    assert history[0].warm_start_mode == "cold"
    assert history[1].warm_start_mode == "reuse"
    assert history[2].warm_start_mode == "linear"
    assert history[3].warm_start_mode == "quadratic"
    assert history[4].warm_start_mode == "quadratic"
    assert all(entry.used_coefficients for entry in history[1:])
    assert max(term.scf_iterations[1:]) < term.scf_iterations[0]


def test_bomd_extrapolation_history_resets_on_large_jump_not_pbc_wrap():
    pseudo = _he_gth_pseudo()
    box_len = 6.0 * BOHR_TO_ANGSTROM
    cell_ang = Cell.cubic(box_len)
    pos0 = np.array([[1.2, 1.5, 1.4], [3.9, 4.2, 4.0]], dtype=np.float64) * BOHR_TO_ANGSTROM

    term = PeriodicDFTForceTerm(
        pseudopotentials=pseudo,
        grid_shape=(8, 8, 8),
        cutoff_hartree=4.0,
        scf_config=_fast_scf_config(),
        max_extrapolation_displacement_angstrom=0.3,
    )

    term.energy_forces(pos0, cell=cell_ang)

    # Shift atom 0 by one full lattice vector + tiny 0.005 A motion (mimicking PBC wrap).
    pos_wrapped = pos0.copy()
    pos_wrapped[0, 0] += box_len + 0.005
    term.energy_forces(pos_wrapped, cell=cell_ang)
    assert term.scf_history[-1].reset_reason is None
    assert term.scf_history[-1].warm_start_mode == "reuse"

    # Large non-periodic jump (> 0.3 A) must reset extrapolation history cleanly.
    pos_jumped = pos0.copy()
    pos_jumped[0, 0] += 0.8
    term.energy_forces(pos_jumped, cell=cell_ang)
    assert term.scf_history[-1].reset_reason == "displacement_exceeded"
    assert term.scf_history[-1].warm_start_mode == "cold"
    assert term.scf_history[-1].used_coefficients is False


def test_bomd_composes_with_classical_harmonic_bond_in_simulate_nve():
    pseudo = _he_gth_pseudo()
    cell_ang = Cell(np.diag([6.0, 6.0, 6.0]) * BOHR_TO_ANGSTROM)
    positions_ang = mx.array(
        (np.array([[1.2, 1.5, 1.4], [3.9, 4.2, 4.0]]) * BOHR_TO_ANGSTROM).astype(np.float32)
    )
    velocities_ang_ps = mx.array([[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]], dtype=mx.float32)
    masses = mx.array([4.0026, 4.0026], dtype=mx.float32)

    dft_term = PeriodicDFTForceTerm(
        pseudopotentials=pseudo,
        grid_shape=(8, 8, 8),
        cutoff_hartree=4.0,
        scf_config=_fast_scf_config(),
    )
    bond_term = HarmonicBondPotential(bonds=[[0, 1]], k=250.0, length=2.4)

    result = simulate_nve(
        positions_ang,
        velocities_ang_ps,
        masses=masses,
        cell=cell_ang,
        force_terms=[dft_term, bond_term],
        config=SimulationConfig(
            dt=0.0005,
            steps=2,
            sample_interval=1,
            diagnostic_interval=1,
            kinetic_energy_scale=PRODUCTION_MD_UNITS.kinetic_energy_scale,
            force_to_acceleration_scale=PRODUCTION_MD_UNITS.force_to_acceleration_scale,
            boltzmann_constant=PRODUCTION_MD_UNITS.boltzmann_constant,
            pressure_diagnostics=False,
        ),
    )

    assert "periodic_dft" in result.potential_energy_by_term
    assert "bond" in result.potential_energy_by_term
    summed = (
        np.asarray(result.potential_energy_by_term["periodic_dft"], dtype=np.float64)
        + np.asarray(result.potential_energy_by_term["bond"], dtype=np.float64)
    )
    np.testing.assert_allclose(
        np.asarray(result.potential_energy, dtype=np.float64),
        summed,
        rtol=1e-5,
        atol=1e-4,
    )
    assert len(dft_term.scf_history) == 3
