from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from scipy import stats

from mlx_atomistic._md_thermodynamics import (
    SpeedDistributionResult as ThermoSpeedDistributionResult,
)
from mlx_atomistic._md_thermodynamics import (
    maxwell_boltzmann_speed_distribution as thermo_maxwell_boltzmann_speed_distribution,
)
from mlx_atomistic.artifacts import build_mlx_system_from_artifact, load_prepared_mlx_artifact
from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.initialize import (
    SpeedDistributionResult,
    fcc_lattice,
    maxwell_boltzmann_speed_distribution,
    random_velocities,
    remove_center_of_mass_velocity,
    rescale_temperature,
    simple_cubic_lattice,
    thermal_velocities,
)
from mlx_atomistic.md import instantaneous_temperature
from mlx_atomistic.prep.io import save_prepared_system
from mlx_atomistic.prep.topology_import import import_amber_prmtop
from mlx_atomistic.units import (
    BOLTZMANN_CONSTANT_KJ_MOL_K,
    DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
)

AMBER_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "amber"
EXPLICIT_PRMTOP = AMBER_FIXTURES / "alanine-dipeptide-explicit.prmtop"
EXPLICIT_INPCRD = AMBER_FIXTURES / "alanine-dipeptide-explicit.inpcrd"


def test_lattice_helpers_return_positions_inside_cell():
    for builder in (simple_cubic_lattice, fcc_lattice):
        positions, cell = builder(10, density=0.8)
        positions_np = np.array(positions)
        lengths = np.array(cell.lengths)

        assert positions_np.shape == (10, 3)
        assert np.all(positions_np >= 0.0)
        assert np.all(positions_np < lengths)


def test_remove_center_of_mass_velocity():
    velocities = remove_center_of_mass_velocity([[1.0, 0.0, 0.0], [-2.0, 0.0, 0.0]], [1.0, 2.0])
    momentum = np.sum(np.array(velocities) * np.array([[1.0], [2.0]]), axis=0)

    np.testing.assert_allclose(momentum, np.zeros(3), atol=1e-6)


def test_thermal_velocities_reach_target_temperature():
    velocities = thermal_velocities(16, temperature=1.5, seed=3)
    velocities = rescale_temperature(velocities, temperature=1.5)
    temperature = float(np.array(instantaneous_temperature(velocities, np.ones(16))))

    np.testing.assert_allclose(temperature, 1.5, rtol=1e-5)


def test_random_velocities_physical_units_and_validation():
    n_per_species = 10_000
    masses = np.concatenate(
        [
            np.full(n_per_species, 1.008, dtype=np.float64),
            np.full(n_per_species, 15.999, dtype=np.float64),
        ]
    )
    velocities = np.asarray(
        random_velocities(
            masses.size,
            temperature=300.0,
            masses=masses,
            seed=23,
            boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
            kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        ),
        dtype=np.float64,
    )
    expected_var_h = (
        BOLTZMANN_CONSTANT_KJ_MOL_K * 300.0 / (DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL * 1.008)
    )
    expected_var_o = (
        BOLTZMANN_CONSTANT_KJ_MOL_K * 300.0 / (DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL * 15.999)
    )
    np.testing.assert_allclose(np.var(velocities[:n_per_species]), expected_var_h, rtol=0.03)
    np.testing.assert_allclose(np.var(velocities[n_per_species:]), expected_var_o, rtol=0.03)

    with pytest.raises(ValueError, match="boltzmann_constant"):
        random_velocities(4, boltzmann_constant=0.0)
    with pytest.raises(ValueError, match="kinetic_energy_scale"):
        random_velocities(4, kinetic_energy_scale=-1.0)
    with pytest.raises(ValueError, match="masses"):
        random_velocities(4, masses=[1.0, 0.0, 1.0, 1.0])


def test_thermal_velocities_physical_units_constrained_alanine_dipeptide(tmp_path):
    prepared = import_amber_prmtop(prmtop_path=EXPLICIT_PRMTOP, coords_path=EXPLICIT_INPCRD)
    save_prepared_system(prepared, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    system, _, constraints = build_mlx_system_from_artifact(artifact)
    assert constraints is not None
    assert system.cell is not None

    n_atoms = int(system.positions.shape[0])
    target_temperature = 300.0
    velocities = thermal_velocities(
        n_atoms,
        temperature=target_temperature,
        masses=system.masses,
        seed=19,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
        kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        positions=system.positions,
        cell=system.cell,
        constraints=constraints,
        remove_com=True,
    )

    n_constraints = int(constraints.pairs.shape[0])
    expected_dof = 3 * n_atoms - n_constraints - 3
    measured_temperature = float(
        np.array(
            instantaneous_temperature(
                velocities,
                system.masses,
                dof=expected_dof,
                kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
                boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
            )
        )
    )
    np.testing.assert_allclose(measured_temperature, target_temperature, rtol=1e-5)

    vel_np = np.asarray(velocities, dtype=np.float64)
    masses_np = np.asarray(system.masses, dtype=np.float64)
    com_velocity = np.sum(masses_np[:, None] * vel_np, axis=0) / np.sum(masses_np)
    assert float(np.linalg.norm(com_velocity)) <= 1e-6

    pairs_np = np.asarray(constraints.pairs, dtype=np.int64)
    left = pairs_np[:, 0]
    right = pairs_np[:, 1]
    displacements = np.asarray(
        system.cell.minimum_image(
            system.positions[constraints.pairs[:, 0]] - system.positions[constraints.pairs[:, 1]]
        ),
        dtype=np.float64,
    )
    unit_vectors = displacements / np.linalg.norm(displacements, axis=-1, keepdims=True)
    relative_vel = vel_np[left] - vel_np[right]
    pair_residuals = np.abs(np.sum(relative_vel * unit_vectors, axis=-1))
    pair_speed_scale = np.maximum(
        np.linalg.norm(vel_np[left], axis=-1) + np.linalg.norm(vel_np[right], axis=-1),
        1e-12,
    )
    # At 300 K, hydrogen speeds reach ~50 A/ps (1 FP32 ULP ~= 3.8e-6 A/ps).
    # Verify dimensionless projection orthogonality, RMS residual, and FP32 bound.
    assert float(np.max(pair_residuals / pair_speed_scale)) <= 1e-6
    assert float(np.sqrt(np.mean(pair_residuals**2))) <= 1e-6
    assert float(np.max(pair_residuals)) <= 1e-5

    # In reduced units (|v| ~ 1), the absolute residual stays below 1e-6 across all pairs.
    reduced_vel = np.asarray(
        thermal_velocities(
            n_atoms,
            temperature=1.0,
            masses=system.masses,
            seed=19,
            positions=system.positions,
            cell=system.cell,
            constraints=constraints,
            remove_com=True,
        ),
        dtype=np.float64,
    )
    reduced_residuals = np.abs(
        np.sum((reduced_vel[left] - reduced_vel[right]) * unit_vectors, axis=-1)
    )
    assert float(np.max(reduced_residuals)) <= 1e-6

    with pytest.raises(ValueError, match="positions are required"):
        thermal_velocities(
            n_atoms,
            temperature=target_temperature,
            masses=system.masses,
            constraints=constraints,
        )


def test_thermal_velocities_remove_com_false_zero_temp_and_single_particle():
    uncentered = thermal_velocities(12, temperature=2.0, seed=5, remove_com=False)
    temp_uncentered = float(np.array(instantaneous_temperature(uncentered, np.ones(12), dof=36)))
    np.testing.assert_allclose(temp_uncentered, 2.0, rtol=1e-5)

    zeros = thermal_velocities(8, temperature=0.0, seed=5)
    np.testing.assert_array_equal(np.asarray(zeros), np.zeros((8, 3), dtype=np.float32))

    single = thermal_velocities(1, temperature=2.5, seed=5, remove_com=True)
    temp_single = float(np.array(instantaneous_temperature(single, np.ones(1), dof=3)))
    np.testing.assert_allclose(temp_single, 2.5, rtol=1e-5)

    with pytest.raises(ValueError, match="dof must be a positive integer"):
        rescale_temperature(uncentered, temperature=2.0, dof=0)


def test_maxwell_boltzmann_speed_distribution_normalization_and_mixed_masses():
    assert SpeedDistributionResult is ThermoSpeedDistributionResult
    assert maxwell_boltzmann_speed_distribution is thermo_maxwell_boltzmann_speed_distribution

    n_each = 10_000
    masses = np.concatenate(
        [
            np.full(n_each, 1.008, dtype=np.float64),
            np.full(n_each, 15.999, dtype=np.float64),
        ]
    )
    temperature = 300.0
    velocities = random_velocities(
        masses.size,
        temperature=temperature,
        masses=masses,
        seed=101,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
        kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
    )

    mixed = maxwell_boltzmann_speed_distribution(
        velocities,
        masses,
        temperature=temperature,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
        kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        bins=80,
    )
    assert isinstance(mixed, SpeedDistributionResult)
    widths = np.diff(mixed.bin_edges)
    np.testing.assert_allclose(np.sum(mixed.analytic_pdf * widths), 1.0, atol=1e-3)
    np.testing.assert_allclose(np.sum(mixed.empirical_density * widths), 1.0, atol=1e-6)
    np.testing.assert_allclose(mixed.group_temperature, temperature, rtol=0.03)

    empirical_cdf = np.cumsum(mixed.empirical_density * widths)
    analytic_cdf = np.cumsum(mixed.analytic_pdf * widths)
    assert float(np.max(np.abs(empirical_cdf - analytic_cdf))) < 0.015

    vel_np = np.asarray(velocities, dtype=np.float64)
    speeds_np = np.linalg.norm(vel_np, axis=-1)
    for mass_value, mask in (
        (1.008, masses < 2.0),
        (15.999, masses > 10.0),
    ):
        sub = maxwell_boltzmann_speed_distribution(
            velocities,
            masses,
            temperature=temperature,
            boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
            kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
            atom_mask=mask,
            bins=60,
        )
        sub_widths = np.diff(sub.bin_edges)
        np.testing.assert_allclose(np.sum(sub.analytic_pdf * sub_widths), 1.0, atol=1e-3)
        np.testing.assert_allclose(sub.group_temperature, temperature, rtol=0.03)

        sigma = np.sqrt(
            BOLTZMANN_CONSTANT_KJ_MOL_K
            * temperature
            / (DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL * mass_value)
        )
        expected_mode = np.sqrt(2.0) * sigma
        observed_mode = float(sub.bin_centers[int(np.argmax(sub.analytic_pdf))])
        assert abs(observed_mode - expected_mode) <= float(sub_widths[0])

        ks_result = stats.kstest(speeds_np[mask], stats.maxwell(scale=sigma).cdf)
        assert ks_result.pvalue > 0.05

    stacked = np.stack([vel_np[:200], vel_np[200:400]], axis=0)
    multi_dof3 = maxwell_boltzmann_speed_distribution(
        stacked,
        masses[:200],
        temperature=temperature,
        bins=np.linspace(0.0, 100.0, 41),
        dof_per_atom=3.0,
    )
    multi_dof2 = maxwell_boltzmann_speed_distribution(
        stacked,
        masses[:200],
        temperature=temperature,
        bins=np.linspace(0.0, 100.0, 41),
        dof_per_atom=2.0,
    )
    np.testing.assert_allclose(multi_dof2.group_temperature, 1.5 * multi_dof3.group_temperature)

    with pytest.raises(ValueError, match="atom_mask"):
        maxwell_boltzmann_speed_distribution(
            vel_np[:4],
            masses[:4],
            temperature=temperature,
            atom_mask=np.zeros(4, dtype=bool),
        )
    with pytest.raises(ValueError, match="temperature"):
        maxwell_boltzmann_speed_distribution(vel_np[:4], masses[:4], temperature=0.0)


def test_speed_distribution_subrange_bins_are_unbiased_and_defined_in_initialize():
    assert SpeedDistributionResult.__module__ == "mlx_atomistic.initialize"
    assert maxwell_boltzmann_speed_distribution.__module__ == "mlx_atomistic.initialize"

    n_atoms = 20_000
    masses = np.full(n_atoms, 1.008, dtype=np.float64)
    temperature = 300.0
    velocities = random_velocities(
        n_atoms,
        temperature=temperature,
        masses=masses,
        seed=303,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
        kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
    )

    sub_edges = np.linspace(15.0, 30.0, 16)
    sub = maxwell_boltzmann_speed_distribution(
        velocities,
        masses,
        temperature=temperature,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
        kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        bins=sub_edges,
    )
    widths = np.diff(sub.bin_edges)
    empirical_mass = float(np.sum(sub.empirical_density * widths))
    analytic_mass = float(np.sum(sub.analytic_pdf * widths))
    assert 0.3 < analytic_mass < 0.7
    np.testing.assert_allclose(empirical_mass, analytic_mass, atol=0.02)
    np.testing.assert_allclose(sub.empirical_density, sub.analytic_pdf, atol=0.008)

    empty_tail = maxwell_boltzmann_speed_distribution(
        velocities,
        masses,
        temperature=temperature,
        bins=np.array([500.0, 510.0, 520.0]),
    )
    np.testing.assert_array_equal(empty_tail.empirical_density, np.zeros(2, dtype=np.float64))

    with pytest.raises(ValueError, match="computed speed bin range must be positive"):
        maxwell_boltzmann_speed_distribution(
            np.zeros((4, 3), dtype=np.float64),
            np.full(4, 1e308, dtype=np.float64),
            temperature=1e-308,
            boltzmann_constant=1e-308,
            kinetic_energy_scale=1.0,
        )


def test_rescale_and_thermal_finiteness_zero_temp_bools_and_overconstrained():
    zeros = mx.zeros((4, 3), dtype=mx.float32)
    rescaled_zero = rescale_temperature(zeros, temperature=0.0)
    np.testing.assert_array_equal(np.asarray(rescaled_zero), np.zeros((4, 3), dtype=np.float32))

    with pytest.raises(ValueError, match="zero instantaneous temperature"):
        rescale_temperature(zeros, temperature=1.0)

    bad_vel = np.array([[1.0, np.nan, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="velocities must be finite"):
        rescale_temperature(bad_vel, temperature=0.0)
    with pytest.raises(ValueError, match="velocities must be finite"):
        rescale_temperature(np.array([[np.inf, 0.0, 0.0]], dtype=np.float32), temperature=1.0)

    bad_pos = np.array([[0.0, 0.0, np.nan], [1.0, 0.0, 0.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="positions must be finite"):
        thermal_velocities(2, temperature=0.0, positions=bad_pos)

    for bad_kwargs in (
        {"n_particles": True},
        {"n_particles": 4, "temperature": True},
        {"n_particles": 4, "boltzmann_constant": True},
        {"n_particles": 4, "kinetic_energy_scale": np.array([1.0])},
        {"n_particles": 4, "masses": np.ones(4, dtype=bool)},
    ):
        with pytest.raises(ValueError):
            random_velocities(**bad_kwargs)

    valid_vel = np.ones((4, 3), dtype=np.float32)
    for bad_call in (
        lambda: rescale_temperature(valid_vel, temperature=False),
        lambda: rescale_temperature(valid_vel, boltzmann_constant=True),
        lambda: rescale_temperature(valid_vel, kinetic_energy_scale=np.array([1.0])),
        lambda: rescale_temperature(valid_vel, dof=True),
        lambda: rescale_temperature(np.ones((4, 3), dtype=bool), temperature=1.0),
        lambda: rescale_temperature(valid_vel, masses=np.ones(4, dtype=bool)),
        lambda: thermal_velocities(True),
        lambda: thermal_velocities(4, temperature=True),
        lambda: thermal_velocities(4, positions=np.ones((4, 3), dtype=bool)),
        lambda: maxwell_boltzmann_speed_distribution(valid_vel, np.ones(4), temperature=True),
        lambda: maxwell_boltzmann_speed_distribution(
            valid_vel, np.ones(4), temperature=300.0, dof_per_atom=True
        ),
        lambda: maxwell_boltzmann_speed_distribution(
            valid_vel, np.ones(4), temperature=300.0, bins=True
        ),
        lambda: maxwell_boltzmann_speed_distribution(
            valid_vel, np.ones(4), temperature=300.0, bins=np.array([False, True])
        ),
        lambda: maxwell_boltzmann_speed_distribution(
            np.ones((4, 3), dtype=bool), np.ones(4), temperature=300.0
        ),
        lambda: maxwell_boltzmann_speed_distribution(
            valid_vel, np.ones(4, dtype=bool), temperature=300.0
        ),
    ):
        with pytest.raises(ValueError):
            bad_call()

    two_pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="constraints must expose"):
        thermal_velocities(2, temperature=0.0, positions=two_pos, constraints=SimpleNamespace())

    out_of_range = DistanceConstraints(pairs=[[0, 5]], distances=[1.0])
    with pytest.raises(ValueError, match="constraint pair indices"):
        thermal_velocities(2, temperature=0.0, positions=two_pos, constraints=out_of_range)

    overconstrained = DistanceConstraints(
        pairs=[[0, 1], [0, 1], [0, 1]],
        distances=[1.0, 1.0, 1.0],
    )
    for temp in (0.0, 1.0):
        with pytest.raises(ValueError, match="constrained degrees of freedom must be positive"):
            thermal_velocities(
                2,
                temperature=temp,
                positions=two_pos,
                constraints=overconstrained,
                remove_com=True,
            )
