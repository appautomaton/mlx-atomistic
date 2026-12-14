from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.ase as ase_bridge
from mlx_atomistic.ase import (
    ASE_VELOCITY_TO_ANGSTROM_PER_PS,
    BOHR_TO_ANGSTROM,
    HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
    HARTREE_TO_EV,
    KJ_PER_MOL_TO_EV,
    MLXCalculator,
    atoms_from_ase,
    atoms_to_ase,
    cell_from_ase,
    charges_from_ase,
    evaluate_phonopy_supercells,
    periodic_dft_system_from_ase,
    trajectory_record_to_ase,
)
from mlx_atomistic.core import Atoms, Cell
from mlx_atomistic.dft import (
    GTHProjectorChannel,
    PeriodicCollinearSpinConfig,
    PeriodicFermiDiracSmearing,
    PeriodicSCFConfig,
    PseudopotentialData,
    PseudopotentialFormat,
)
from mlx_atomistic.io import TrajectoryRecord
from mlx_atomistic.lj import LennardJonesPotential
from mlx_atomistic.md import SimulationConfig, simulate_nve
from mlx_atomistic.units import DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL


def _he_gth_pseudo() -> PseudopotentialData:
    return PseudopotentialData(
        element="He",
        format=PseudopotentialFormat.GTH,
        valence_charge=2.0,
        gth_rloc=0.55,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.55, ((0.5,),)),),
    )


def test_missing_ase_raises_clear_import_error(monkeypatch):
    def fail_require():
        raise ImportError(ase_bridge._MISSING_ASE_MSG)

    monkeypatch.setattr(ase_bridge, "_require_ase", fail_require)
    atoms = Atoms.from_sequences(["He"], [[0.0, 0.0, 0.0]], masses=[4.0])

    with pytest.raises(ImportError, match="mlx-atomistic\\[viz\\]"):
        atoms_to_ase(atoms)
    with pytest.raises(ImportError, match="mlx-atomistic\\[viz\\]"):
        MLXCalculator.from_force_terms(LennardJonesPotential())


@pytest.mark.parametrize(
    "cell_matrix",
    [
        np.diag([8.0, 9.0, 10.0]),
        np.array([[8.0, 0.0, 0.0], [1.4, 7.5, 0.0], [0.6, -0.8, 8.2]]),
    ],
)
def test_atoms_and_cell_round_trip_with_ase(cell_matrix):
    pytest.importorskip("ase")
    cell = Cell(cell_matrix)
    velocities_ang_ps = np.array([[0.8, -0.3, 0.2], [-0.4, 0.5, -0.1]], dtype=np.float32)
    charges = np.array([0.25, -0.25], dtype=np.float32)
    source = Atoms.from_sequences(
        ["Ar", "Ne"],
        [[1.2, 2.3, 3.4], [4.1, 3.2, 2.1]],
        masses=[39.948, 20.1797],
        velocities=velocities_ang_ps,
    )

    ase_atoms = atoms_to_ase(source, cell=cell, charges=charges)
    round_tripped = atoms_from_ase(ase_atoms)
    recovered_cell = cell_from_ase(ase_atoms)
    recovered_charges = charges_from_ase(ase_atoms)

    assert round_tripped.symbols == source.symbols
    np.testing.assert_allclose(
        np.asarray(round_tripped.positions),
        np.asarray(source.positions),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(round_tripped.masses),
        np.asarray(source.masses),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(round_tripped.velocities),
        velocities_ang_ps,
        atol=1e-5,
    )
    assert recovered_cell is not None
    np.testing.assert_allclose(np.asarray(recovered_cell.matrix), cell_matrix, atol=1e-5)
    assert recovered_charges is not None
    np.testing.assert_allclose(np.asarray(recovered_charges), charges, atol=1e-6)

    # Verify kinetic-energy invariance between MLX (kJ/mol) and ASE (eV).
    ke_mlx_ev = (
        0.5
        * np.sum(
            np.asarray(source.masses, dtype=np.float64)[:, None]
            * np.asarray(source.velocities, dtype=np.float64) ** 2
        )
        * DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL
        * KJ_PER_MOL_TO_EV
    )
    assert ase_atoms.get_kinetic_energy() == pytest.approx(ke_mlx_ev, rel=1e-6)
    assert pytest.approx(98.2269475, rel=1e-6) == ASE_VELOCITY_TO_ANGSTROM_PER_PS


def test_cell_from_ase_handles_non_periodic_and_rejects_partial_pbc():
    ase = pytest.importorskip("ase")
    molecule = ase.Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], pbc=False)
    assert cell_from_ase(molecule) is None
    assert atoms_from_ase(molecule).velocities is None
    assert charges_from_ase(molecule) is None

    slab = ase.Atoms(
        "H",
        positions=[[0.0, 0.0, 0.0]],
        cell=[5.0, 5.0, 10.0],
        pbc=(True, True, False),
    )
    with pytest.raises(ValueError, match="full 3D periodicity"):
        cell_from_ase(slab)


def test_trajectory_record_to_ase_converts_record_and_nve_result():
    pytest.importorskip("ase")
    positions = np.array(
        [
            [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
            [[0.1, 0.0, 0.0], [1.4, 0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    velocities = np.array(
        [
            [[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]],
            [[0.4, 0.0, 0.0], [-0.4, 0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    cell_history = np.array(
        [
            np.diag([10.0, 10.0, 10.0]),
            np.diag([10.2, 10.2, 10.2]),
        ],
        dtype=np.float32,
    )
    record = TrajectoryRecord(
        sampled_positions=positions,
        sampled_velocities=velocities,
        sampled_steps=np.array([0, 5]),
        sampled_time=np.array([0.0, 0.01], dtype=np.float32),
        diagnostic_steps=np.array([0, 5]),
        diagnostic_time=np.array([0.0, 0.01], dtype=np.float32),
        potential_energy=np.zeros(2, dtype=np.float32),
        kinetic_energy=np.zeros(2, dtype=np.float32),
        total_energy=np.zeros(2, dtype=np.float32),
        potential_energy_by_term={},
        temperature=np.zeros(2, dtype=np.float32),
        pair_count=np.ones(2, dtype=np.int32),
        rebuild_count=np.zeros(2, dtype=np.int32),
        constraint_max_error=np.zeros(2, dtype=np.float32),
        symbols=("Ar", "Ar"),
        cell=None,
        metadata={},
        cell_history=cell_history,
    )
    frames = trajectory_record_to_ase(record)
    assert len(frames) == 2
    assert frames[0].info["step"] == 0
    assert frames[1].info["step"] == 5
    np.testing.assert_allclose(frames[1].cell.array, cell_history[1], atol=1e-6)
    np.testing.assert_allclose(frames[1].get_positions(), positions[1], atol=1e-6)

    # Also test live NVEResult with template_atoms.
    template = Atoms.from_sequences(
        ["Ar", "Ar"],
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]],
        masses=[39.948, 39.948],
    )
    nve = simulate_nve(
        template.positions,
        mx.zeros_like(template.positions),
        masses=template.masses,
        cell=Cell.cubic(8.0),
        force_terms=LennardJonesPotential(epsilon=1.0, sigma=1.1, cutoff=3.5),
        config=SimulationConfig(dt=0.001, steps=2, sample_interval=1, pressure_diagnostics=False),
    )
    nve_frames = trajectory_record_to_ase(nve, template_atoms=template, cell=Cell.cubic(8.0))
    assert len(nve_frames) == 3
    assert nve_frames[0].get_chemical_symbols() == ["Ar", "Ar"]


@pytest.mark.parametrize(
    "cell_matrix",
    [
        np.diag([6.0, 6.2, 6.4]),
        np.array([[6.0, 0.0, 0.0], [1.2, 5.6, 0.0], [0.5, 0.7, 5.9]]),
    ],
)
def test_force_terms_calculator_forces_stress_and_bfgs_relaxation(cell_matrix):
    ase = pytest.importorskip("ase")
    from ase.calculators.calculator import PropertyNotImplementedError
    from ase.calculators.fd import FiniteDifferenceCalculator
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS

    lj = LennardJonesPotential(epsilon=12.0, sigma=1.8, cutoff=4.2, shift=True, backend="mlx_dense")
    calc = MLXCalculator.from_force_terms(lj, stress_method="autograd")
    atoms = ase.Atoms(
        "Ar4",
        positions=[
            [0.3, 0.4, 0.5],
            [2.4, 0.6, 0.4],
            [0.7, 2.5, 0.8],
            [2.9, 2.7, 2.6],
        ],
        cell=cell_matrix,
        pbc=True,
    )
    atoms.calc = calc

    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    stress = atoms.get_stress()

    assert np.isfinite(energy)
    fd_calc = FiniteDifferenceCalculator(calc, eps_disp=1e-3, eps_strain=1e-3)
    fd_atoms = atoms.copy()
    fd_atoms.calc = fd_calc
    num_forces = fd_atoms.get_forces()
    np.testing.assert_allclose(forces, num_forces, atol=2e-3, rtol=1e-3)

    num_stress = fd_atoms.get_stress()
    assert np.linalg.norm(stress) > 1e-4
    np.testing.assert_allclose(stress, num_stress, atol=2e-3, rtol=2e-3)

    # Verify BFGS geometry relaxation lowers energy and converges forces.
    relax_atoms = atoms.copy()
    relax_atoms.calc = MLXCalculator.from_force_terms(lj)
    initial_energy = relax_atoms.get_potential_energy()
    opt = BFGS(relax_atoms, logfile=None)
    opt.run(fmax=0.05, steps=40)
    final_energy = relax_atoms.get_potential_energy()
    assert final_energy < initial_energy
    assert np.max(np.linalg.norm(relax_atoms.get_forces(), axis=1)) < 0.05

    # Verify variable-cell optimization via FrechetCellFilter lowers energy.
    cell_relax_atoms = relax_atoms.copy()
    cell_relax_atoms.calc = MLXCalculator.from_force_terms(lj, stress_method="autograd")
    cell_start_energy = cell_relax_atoms.get_potential_energy()
    cell_filter = FrechetCellFilter(cell_relax_atoms)
    cell_opt = BFGS(cell_filter, logfile=None)
    cell_opt.run(fmax=0.05, steps=8)
    assert cell_relax_atoms.get_potential_energy() <= cell_start_energy + 1e-6

    # Non-periodic stress fails closed.
    non_periodic = ase.Atoms("Ar2", positions=[[0.0, 0.0, 0.0], [2.2, 0.0, 0.0]], pbc=False)
    non_periodic.calc = MLXCalculator.from_force_terms(lj)
    assert np.isfinite(non_periodic.get_potential_energy())
    with pytest.raises(PropertyNotImplementedError):
        non_periodic.get_stress()


def test_periodic_dft_calculator_forces_stress_warm_start_and_phonopy():
    ase = pytest.importorskip("ase")
    from ase.calculators.calculator import PropertyNotImplementedError

    he_pseudo = _he_gth_pseudo()
    cell_ang = np.diag([6.0, 6.0, 6.0]) * BOHR_TO_ANGSTROM
    base_positions_ang = (
        np.array([[1.2, 1.5, 1.4], [3.9, 4.2, 4.0]], dtype=np.float64) * BOHR_TO_ANGSTROM
    )
    atoms = ase.Atoms(
        "He2",
        positions=base_positions_ang,
        cell=cell_ang,
        pbc=True,
    )

    dft_system = periodic_dft_system_from_ase(
        atoms,
        pseudopotentials={"He": he_pseudo},
        grid_shape=(8, 8, 8),
        cutoff_hartree=4.0,
    )
    np.testing.assert_allclose(
        np.asarray(dft_system.grid.cell.matrix),
        np.diag([6.0, 6.0, 6.0]),
        atol=1e-5,
    )

    scf_cfg = PeriodicSCFConfig(
        max_iterations=30,
        density_tolerance=1e-5,
        energy_tolerance=1e-6,
        orbital_tolerance=1e-5,
    )
    calc = MLXCalculator.from_periodic_dft(
        pseudopotentials={"He": he_pseudo},
        grid_shape=(8, 8, 8),
        cutoff_hartree=4.0,
        scf_config=scf_cfg,
        stress_backend="analytic",
    )
    atoms.calc = calc

    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    stress = atoms.get_stress()

    # Querying energy, forces, and stress on the unchanged geometry runs SCF once.
    assert calc.scf_evaluation_count == 1
    assert calc.last_scf_result is not None
    assert energy == pytest.approx(calc.last_scf_result.total_energy * HARTREE_TO_EV, rel=1e-12)
    assert np.isfinite(forces).all()
    assert stress.shape == (6,)
    assert np.isfinite(stress).all()

    # Verify Hellmann-Feynman force sign and magnitude against central FD on atom 0 x.
    disp_bohr = 0.02
    disp_ang = disp_bohr * BOHR_TO_ANGSTROM
    plus = atoms.copy()
    plus.positions[0, 0] += disp_ang
    plus.calc = calc
    e_plus = plus.get_potential_energy()
    assert calc.warm_start_count >= 1

    minus = atoms.copy()
    minus.positions[0, 0] -= disp_ang
    minus.calc = calc
    e_minus = minus.get_potential_energy()
    fd_force_0x = -(e_plus - e_minus) / (2.0 * disp_ang)
    assert forces[0, 0] == pytest.approx(fd_force_0x, abs=5e-3)

    # Verify ASE tension-positive stress sign and magnitude against central strain.
    strain_eps = 1e-3
    strained_plus = atoms.copy()
    strained_plus.set_cell(cell_ang * (1.0 + strain_eps), scale_atoms=True)
    strained_plus.calc = MLXCalculator.from_periodic_dft(
        pseudopotentials={"He": he_pseudo},
        grid_shape=(8, 8, 8),
        cutoff_hartree=4.0,
        scf_config=scf_cfg,
    )
    strained_minus = atoms.copy()
    strained_minus.set_cell(cell_ang * (1.0 - strain_eps), scale_atoms=True)
    strained_minus.calc = MLXCalculator.from_periodic_dft(
        pseudopotentials={"He": he_pseudo},
        grid_shape=(8, 8, 8),
        cutoff_hartree=4.0,
        scf_config=scf_cfg,
    )
    vol_ang3 = atoms.get_volume()
    fd_trace_stress = (
        strained_plus.get_potential_energy() - strained_minus.get_potential_energy()
    ) / (2.0 * strain_eps * vol_ang3)
    assert np.sum(stress[:3]) == pytest.approx(fd_trace_stress, rel=2e-2, abs=5e-3)

    # Verify Phonopy duck-typed supercell helper with both positions and scaled_positions.
    scaled = atoms.get_scaled_positions()
    duck_supercell_1 = SimpleNamespace(
        cell=cell_ang,
        positions=base_positions_ang,
        symbols=["He", "He"],
    )
    displaced_scaled = scaled.copy()
    displaced_scaled[0, 0] += 0.01
    duck_supercell_2 = SimpleNamespace(
        cell=cell_ang,
        scaled_positions=displaced_scaled,
        numbers=np.array([2, 2], dtype=np.int64),
    )
    force_sets = evaluate_phonopy_supercells([duck_supercell_1, duck_supercell_2], calc)
    assert len(force_sets) == 2
    assert force_sets[0].shape == (2, 3)
    assert force_sets[1].shape == (2, 3)
    np.testing.assert_allclose(force_sets[0], forces, atol=1e-3)
    delta_force = np.max(np.abs(force_sets[1] - force_sets[0]))
    assert delta_force > 1e-4 * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM

    # Also test factory callable form of evaluate_phonopy_supercells.
    lj = LennardJonesPotential(epsilon=1.0, sigma=1.2, cutoff=3.5, backend="mlx_dense")
    factory_forces = evaluate_phonopy_supercells(
        [atoms],
        lambda: MLXCalculator.from_force_terms(lj),
    )
    assert len(factory_forces) == 1
    assert factory_forces[0].shape == (2, 3)

    # Fail closed on non-periodic atoms and collinear-spin stress.
    non_periodic = ase.Atoms("He2", positions=base_positions_ang, pbc=False)
    non_periodic.calc = calc
    with pytest.raises(PropertyNotImplementedError):
        non_periodic.get_potential_energy()

    spin_calc = MLXCalculator.from_periodic_dft(
        pseudopotentials={"He": he_pseudo},
        grid_shape=(8, 8, 8),
        cutoff_hartree=4.0,
        n_bands=3,
        scf_config=PeriodicSCFConfig(
            max_iterations=25,
            smearing=PeriodicFermiDiracSmearing(0.01),
            spin=PeriodicCollinearSpinConfig(mode="fixed_magnetization", magnetization=0.0),
        ),
    )
    spin_atoms = atoms.copy()
    spin_atoms.calc = spin_calc
    assert np.isfinite(spin_atoms.get_potential_energy())
    with pytest.raises(PropertyNotImplementedError, match="collinear spin"):
        spin_atoms.get_stress()
