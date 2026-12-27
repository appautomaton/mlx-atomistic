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
    PeriodicDavidsonConfig,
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


def test_bomd_invalidates_cache_and_warm_history_when_per_ion_assignment_changes(
    monkeypatch,
):
    from mlx_atomistic import bomd as bomd_module

    pseudo_a = PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.25,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )
    pseudo_b = PseudopotentialData(
        element="Li",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.45,
        gth_coefficients=(-1.2,),
        gth_channels=(GTHProjectorChannel(0, 0.45, ((0.35,),)),),
    )
    cell_ang = Cell(np.diag([6.0, 6.0, 6.0]) * BOHR_TO_ANGSTROM)
    pos0 = np.array([[1.4, 2.5, 2.8], [3.6, 3.1, 3.2]], dtype=np.float64) * BOHR_TO_ANGSTROM
    pos1 = pos0.copy()
    pos1[0, 0] += 0.02
    atoms_ab = Atoms.from_sequences(["H", "Li"], pos0, masses=[1.008, 6.94])
    atoms_ba = Atoms.from_sequences(["Li", "H"], pos0, masses=[6.94, 1.008])
    atoms_hh = Atoms.from_sequences(["H", "H"], pos0, masses=[1.008, 1.008])
    atoms_ab_moved = Atoms.from_sequences(["H", "Li"], pos1, masses=[1.008, 6.94])

    fp_calls = 0
    orig_fp = bomd_module._pseudopotential_fingerprint

    def counted_fp(value):
        nonlocal fp_calls
        fp_calls += 1
        return orig_fp(value)

    monkeypatch.setattr(bomd_module, "_pseudopotential_fingerprint", counted_fp)

    cfg = PeriodicSCFConfig(
        max_iterations=30,
        min_iterations=2,
        density_tolerance=1e-6,
        energy_tolerance=1e-7,
        orbital_tolerance=1e-6,
        mixing_beta=0.5,
        mixer="diis",
        davidson=PeriodicDavidsonConfig(
            max_iterations=30,
            tolerance=1e-6,
            max_subspace_size=16,
        ),
    )
    mapping = {"H": pseudo_a, "Li": pseudo_b}
    term = PeriodicDFTForceTerm(
        pseudopotentials=mapping,
        grid_shape=(8, 8, 8),
        cutoff_hartree=3.0,
        scf_config=cfg,
        cell=cell_ang,
        symbols=("H", "Li"),
    )
    # Fingerprints are computed once at construction and the caller mapping is snapshotted.
    assert fp_calls == 2
    mapping["H"] = pseudo_b

    e_ab, f_ab = term.energy_forces(atoms_ab)
    assert len(term.scf_history) == 1
    assert fp_calls == 2

    # Repeat queries at identical geometry and assignment (including raw array input
    # using default symbols) hit the exact cache without rehashing or rerunning SCF.
    assert np.array_equal(np.asarray(term.energy(atoms_ab)), np.asarray(e_ab))
    assert np.array_equal(np.asarray(term.forces(atoms_ab)), np.asarray(f_ab))
    e_raw_hit, f_raw_hit = term.energy_forces(pos0.astype(np.float32))
    assert np.array_equal(np.asarray(e_raw_hit), np.asarray(e_ab))
    assert np.array_equal(np.asarray(f_raw_hit), np.asarray(f_ab))
    assert len(term.scf_history) == 1
    assert fp_calls == 2

    # Swapping per-site symbols with identical positions, cell and electron count
    # must bypass the cache, reset warm history, and match a fresh cold force term.
    e_ba, f_ba = term.energy_forces(atoms_ba)
    assert len(term.scf_history) == 2
    assert term.scf_history[-1].reset_reason == "pseudopotential_assignment_changed"
    assert term.scf_history[-1].warm_start_mode == "cold"
    assert term.scf_history[-1].used_coefficients is False
    assert fp_calls == 2

    # Same-electron-count species replacement at identical positions also invalidates
    # cache and warm history with a large physical energy and force shift.
    e_hh, f_hh = term.energy_forces(atoms_hh)
    assert len(term.scf_history) == 3
    assert term.scf_history[-1].reset_reason == "pseudopotential_assignment_changed"
    assert term.scf_history[-1].warm_start_mode == "cold"
    assert term.scf_history[-1].used_coefficients is False
    assert abs(float(np.asarray(e_hh)) - float(np.asarray(e_ab))) > 10.0
    assert float(np.max(np.abs(np.asarray(f_hh) - np.asarray(f_ab)))) > 5.0
    assert fp_calls == 2

    # Small displacement with a symbol change also resets warm history cleanly.
    e_moved, f_moved = term.energy_forces(atoms_ab_moved)
    assert len(term.scf_history) == 4
    assert term.scf_history[-1].reset_reason == "pseudopotential_assignment_changed"
    assert term.scf_history[-1].warm_start_mode == "cold"
    assert term.scf_history[-1].used_coefficients is False
    assert fp_calls == 2

    # Moving back to pos0 with the same assignment reuses warm history, hits cache
    # on repeats, and agrees with the cold-start solution under tight SCF convergence.
    e_raw, f_raw = term.energy_forces(pos0.astype(np.float32))
    assert len(term.scf_history) == 5
    assert term.scf_history[-1].reset_reason is None
    assert term.scf_history[-1].warm_start_mode == "reuse"
    assert term.scf_history[-1].used_coefficients is True
    assert np.array_equal(
        np.asarray(term.energy(pos0.astype(np.float32))),
        np.asarray(e_raw),
    )
    assert np.array_equal(
        np.asarray(term.forces(pos0.astype(np.float32))),
        np.asarray(f_raw),
    )
    assert len(term.scf_history) == 5
    assert fp_calls == 2
    assert float(np.asarray(e_raw)) == pytest.approx(float(np.asarray(e_ab)), abs=1e-3)
    np.testing.assert_allclose(
        np.asarray(f_raw, dtype=np.float64),
        np.asarray(f_ab, dtype=np.float64),
        atol=1e-2,
    )

    fresh_mapping = {"H": pseudo_a, "Li": pseudo_b}
    fresh_ba = PeriodicDFTForceTerm(
        pseudopotentials=fresh_mapping,
        grid_shape=(8, 8, 8),
        cutoff_hartree=3.0,
        scf_config=cfg,
        cell=cell_ang,
    )
    ref_e_ba, ref_f_ba = fresh_ba.energy_forces(atoms_ba)
    assert float(np.asarray(e_ba)) == pytest.approx(float(np.asarray(ref_e_ba)), abs=1e-6)
    np.testing.assert_allclose(
        np.asarray(f_ba, dtype=np.float64),
        np.asarray(ref_f_ba, dtype=np.float64),
        atol=1e-5,
    )
    assert float(np.max(np.abs(np.asarray(f_ba) - np.asarray(f_ab)))) > 0.1

    fresh_moved = PeriodicDFTForceTerm(
        pseudopotentials=fresh_mapping,
        grid_shape=(8, 8, 8),
        cutoff_hartree=3.0,
        scf_config=cfg,
        cell=cell_ang,
    )
    ref_e_moved, ref_f_moved = fresh_moved.energy_forces(atoms_ab_moved)
    assert float(np.asarray(e_moved)) == pytest.approx(
        float(np.asarray(ref_e_moved)), abs=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(f_moved, dtype=np.float64),
        np.asarray(ref_f_moved, dtype=np.float64),
        atol=1e-5,
    )
