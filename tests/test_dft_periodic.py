from __future__ import annotations

import json
from math import pi

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.core import Cell
from mlx_atomistic.dft import (
    DiracExchange,
    GTHProjectorChannel,
    LDACorrelationPW92,
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicGTHNonlocalOperator,
    PeriodicKohnShamOperator,
    PeriodicSCFConfig,
    PlaneWaveBasis,
    ProductionPBEExchangeCorrelation,
    PseudopotentialData,
    PseudopotentialFormat,
    RealSpaceGrid,
    RuntimeObserver,
    gth_local_potential_grid,
    gth_local_reciprocal_coefficients,
    periodic_ewald_energy,
    periodic_ewald_forces,
    periodic_ewald_stress,
    periodic_gth_local_forces,
    periodic_scf_calculation_contract,
    read_gth,
    run_periodic_scf,
    solve_periodic_eigenproblem,
)
from mlx_atomistic.dft.kpoints import KPoint, KPointMesh
from mlx_atomistic.dft.runtime_state import serialize_periodic_scf_state


def _skew_cell_matrix() -> np.ndarray:
    return np.asarray(
        (
            (6.0, 0.0, 0.0),
            (1.0, 5.5, 0.0),
            (0.4, 0.7, 6.2),
        )
    )


def test_runtime_observer_is_available_from_public_dft_api():
    observer = RuntimeObserver(detail_events=False)

    assert observer.detail_events is False


def test_plane_wave_basis_mask_and_metadata_are_deterministic():
    grid = RealSpaceGrid((8, 8, 8), (8.0, 8.0, 8.0))
    basis = PlaneWaveBasis.from_reduced_kpoint(grid, 2.0, (0.25, 0.0, 0.0))
    shifted = np.asarray(basis.shifted_vectors)
    expected = np.count_nonzero(0.5 * np.sum(shifted * shifted, axis=-1) <= 2.0 + 1e-12)

    assert basis.active_count == expected
    assert basis.to_dict() == {
        "cutoff_hartree": 2.0,
        "cell_matrix_bohr": [
            [8.0, 0.0, 0.0],
            [0.0, 8.0, 0.0],
            [0.0, 0.0, 8.0],
        ],
        "kpoint_cartesian_bohr_inverse": [pi / 16.0, 0.0, 0.0],
        "fft_shape": [8, 8, 8],
        "active_count": expected,
        "normalization": "unit-coefficients__real-integral-unit",
    }


def test_nonorthogonal_reduced_kpoint_and_system_updates_preserve_cell_matrix():
    matrix = _skew_cell_matrix()
    cell = Cell.triclinic(matrix)
    grid = RealSpaceGrid((6, 6, 6), cell)
    reduced = np.asarray((0.25, -0.125, 0.375))
    basis = PlaneWaveBasis.from_reduced_kpoint(grid, 3.0, reduced)
    expected = reduced @ (2.0 * pi * np.linalg.inv(matrix).T)
    positions = np.asarray(((0.2, 0.3, 0.4),)) @ matrix
    system = PeriodicDFTSystem(cell, grid.shape, positions, _silicon_gth())
    moved = system.with_positions(positions + np.asarray((0.01, -0.02, 0.03)))

    np.testing.assert_allclose(basis.kpoint_cartesian, expected, atol=2e-8)
    np.testing.assert_array_equal(system.grid.cell.matrix, cell.matrix)
    np.testing.assert_array_equal(moved.grid.cell.matrix, cell.matrix)
    assert moved.fingerprint != system.fingerprint


def test_plane_wave_basis_transports_exact_integer_topology_across_cell_strain():
    matrix = _skew_cell_matrix()
    grid = RealSpaceGrid((8, 8, 8), matrix)
    reduced = (0.25, -0.125, 0.375)
    source = PlaneWaveBasis.from_reduced_kpoint(grid, 3.0, reduced)
    strained = RealSpaceGrid((8, 8, 8), matrix @ np.diag((1.02, 0.99, 1.01)))
    transported = PlaneWaveBasis.from_reduced_kpoint(
        strained,
        3.0,
        reduced,
        active_integer_g=np.asarray(source.active_integer_g),
    )

    np.testing.assert_array_equal(
        transported.active_integer_g,
        source.active_integer_g,
    )
    assert transported.active_count == source.active_count
    with pytest.raises(ValueError, match="not representable"):
        PlaneWaveBasis.from_reduced_kpoint(
            strained,
            3.0,
            reduced,
            active_integer_g=((5, 0, 0),),
        )


def test_plane_wave_round_trip_preserves_masked_coefficients_and_norm():
    grid = RealSpaceGrid((8, 8, 8), (8.0, 8.0, 8.0))
    basis = PlaneWaveBasis(grid, 3.0)
    rng = np.random.default_rng(42)
    coefficients = rng.normal(size=grid.shape) + 1j * rng.normal(size=grid.shape)
    coefficients = basis.normalize(mx.array(coefficients.astype(np.complex64)))

    orbitals = basis.to_real(coefficients)
    round_trip = basis.to_coefficients(orbitals)

    np.testing.assert_allclose(np.asarray(round_trip), np.asarray(coefficients), atol=2e-6)
    assert float(basis.coefficient_norms(coefficients)[0]) == pytest.approx(1.0, abs=2e-6)
    assert float(basis.real_norms(orbitals)[0]) == pytest.approx(1.0, abs=2e-6)
    inactive = ~np.asarray(basis.mask)
    assert np.count_nonzero(np.asarray(round_trip)[inactive]) == 0


def test_plane_wave_orthonormalization_and_overlap_use_active_basis_only():
    grid = RealSpaceGrid((8, 8, 8), (8.0, 8.0, 8.0))
    basis = PlaneWaveBasis(grid, 3.0)
    rng = np.random.default_rng(7)
    trial = rng.normal(size=(3, *grid.shape)) + 1j * rng.normal(size=(3, *grid.shape))

    orthonormal = basis.orthonormalize(mx.array(trial.astype(np.complex64)))
    overlap = np.asarray(basis.overlap_matrix(orthonormal))

    np.testing.assert_allclose(overlap, np.eye(3), atol=2e-5)
    assert np.count_nonzero(np.asarray(orthonormal)[:, ~np.asarray(basis.mask)]) == 0


def test_plane_wave_kinetic_and_constant_local_actions_are_exact():
    grid = RealSpaceGrid((8, 8, 8), (8.0, 8.0, 8.0))
    basis = PlaneWaveBasis(grid, 4.0)
    coefficients = np.zeros(grid.shape, dtype=np.complex64)
    coefficients[1, 0, 0] = 1.0
    kinetic = np.asarray(basis.apply_kinetic(mx.array(coefficients)))
    local = np.asarray(basis.apply_local(mx.array(coefficients), mx.full(grid.shape, 1.25)))

    expected_kinetic = 0.5 * (2.0 * pi / 8.0) ** 2
    assert kinetic[1, 0, 0].real == pytest.approx(expected_kinetic, rel=1e-6)
    np.testing.assert_allclose(local, 1.25 * coefficients, atol=2e-6)


def test_pw92_known_unpolarized_correlation_values():
    functional = LDACorrelationPW92()
    expected = {
        0.5: -0.07661873586910005,
        1.0: -0.05977368580724599,
        2.0: -0.04475949734441541,
        5.0: -0.02821623327462354,
    }

    for rs, expected_energy in expected.items():
        density = 3.0 / (4.0 * pi * rs**3)
        observed = float(functional.correlation_per_particle(mx.array(density)))
        assert observed == pytest.approx(expected_energy, abs=2e-7)


def test_production_pbe_uniform_density_reduces_to_dirac_plus_pw92():
    grid = RealSpaceGrid((4, 4, 4), (4.0, 4.0, 4.0))
    density = mx.full(grid.shape, 0.2)
    production = ProductionPBEExchangeCorrelation().evaluate(density, grid)
    exchange = DiracExchange().evaluate(density, grid)
    correlation = LDACorrelationPW92().evaluate(density, grid)

    assert production.name == "pbe-pw92-gga"
    assert float(production.total_energy) == pytest.approx(
        float(exchange.total_energy + correlation.total_energy),
        abs=2e-5,
    )
    np.testing.assert_allclose(
        np.asarray(production.potential),
        np.asarray(exchange.potential + correlation.potential),
        atol=2e-5,
    )


def test_production_pbe_potential_matches_total_energy_finite_difference():
    grid = RealSpaceGrid((3, 3, 3), (3.0, 3.0, 3.0))
    coordinates = np.asarray(grid.coordinates())
    density_np = 0.15 + 0.02 * np.cos(2.0 * pi * coordinates[..., 0] / 3.0)
    density = mx.array(density_np.astype(np.float32))
    functional = ProductionPBEExchangeCorrelation()
    result = functional.evaluate(density, grid)
    index = (1, 1, 1)
    step = 2e-4
    plus = density_np.copy()
    minus = density_np.copy()
    plus[index] += step
    minus[index] -= step
    e_plus = float(functional.evaluate(mx.array(plus.astype(np.float32)), grid).total_energy)
    e_minus = float(functional.evaluate(mx.array(minus.astype(np.float32)), grid).total_energy)
    finite_difference = (e_plus - e_minus) / (2.0 * step * grid.dv)

    assert float(result.potential[index]) == pytest.approx(finite_difference, abs=2e-3)


@pytest.mark.parametrize("low_density", [0.0, 1e-8])
def test_production_pbe_low_density_step_has_finite_energy_and_potential(
    low_density,
):
    grid = RealSpaceGrid((8, 8, 8), (10.0, 10.0, 10.0))
    density = np.full(grid.shape, low_density, dtype=np.float32)
    density[:4] = 0.03

    result = ProductionPBEExchangeCorrelation().evaluate(mx.array(density), grid)

    assert np.isfinite(np.asarray(result.energy_density)).all()
    assert np.isfinite(np.asarray(result.potential)).all()
    assert np.isfinite(float(result.total_energy))


def _silicon_gth() -> PseudopotentialData:
    return PseudopotentialData(
        element="Si",
        format=PseudopotentialFormat.GTH,
        valence_charge=4.0,
        gth_rloc=0.44,
        gth_coefficients=(-6.26928833,),
        gth_channels=(
            GTHProjectorChannel(
                0,
                0.43563383,
                ((8.9517415, -2.70627082), (-2.70627082, 3.4937806)),
            ),
            GTHProjectorChannel(1, 0.49794218, ((2.43127673,),)),
        ),
    )


def test_gth_channel_validation_and_standalone_parser_preserve_full_matrices(tmp_path):
    path = tmp_path / "Si-q4-pbe.gth"
    path.write_text(
        """Goedecker pseudopotential for Si
14 4 260716 zatom,zion,pspdat
10 11 1 2 2001 0 pspcod,pspxc,lmax,lloc,mmax,r2well
0.44 1 -6.26928833
2
0.43563383 2 8.9517415 -2.70627082
3.4937806
0.49794218 1 2.43127673
0
"""
    )

    parsed = read_gth(path, element="Si")

    assert parsed.metadata["functional"] == "PBE"
    assert parsed.gth_channels == _silicon_gth().gth_channels
    assert len(parsed.nonlocal_projectors) == 3
    with pytest.raises(ValueError, match="symmetric"):
        GTHProjectorChannel(0, 0.4, ((1.0, 2.0), (0.0, 1.0)))


def test_gth_local_reciprocal_formula_and_grid_are_real():
    grid = RealSpaceGrid((8, 8, 8), (8.0, 8.0, 8.0))
    basis = PlaneWaveBasis(grid, 4.0)
    pseudo = _silicon_gth()
    position = ((1.0, 2.0, 3.0),)

    coefficients = np.asarray(gth_local_reciprocal_coefficients(pseudo, basis, position))
    potential = np.asarray(gth_local_potential_grid(pseudo, basis, position))
    rloc = 0.44
    c1 = -6.26928833
    expected_zero = (2.0 * pi * rloc**2 * 4.0 + (2.0 * pi) ** 1.5 * rloc**3 * c1) / grid.volume
    g = 2.0 * pi / 8.0
    rq2 = g * g * rloc * rloc
    expected_g = (
        4.0
        * pi
        * np.exp(-0.5 * rq2)
        * (-4.0 / (g * g) + np.sqrt(pi / 2.0) * rloc**3 * c1)
        / grid.volume
        * np.exp(-1j * g * position[0][0])
    )

    assert coefficients[0, 0, 0].real == pytest.approx(expected_zero, rel=1e-6)
    assert coefficients[1, 0, 0] == pytest.approx(expected_g, rel=2e-6)
    assert np.max(np.abs(np.imag(np.fft.ifftn(coefficients) * grid.size))) < 2e-6
    assert np.isfinite(potential).all()


def test_periodic_gth_local_forces_match_fixed_density_energy_derivative():
    grid = RealSpaceGrid((8, 8, 8), (8.0, 8.0, 8.0))
    basis = PlaneWaveBasis(grid, 4.0)
    pseudo = _silicon_gth()
    positions = np.array(((1.0, 2.0, 3.0), (5.0, 4.0, 2.0)))
    coordinates = np.asarray(grid.coordinates())
    density = (
        0.02
        + 0.004 * np.cos(2.0 * pi * coordinates[..., 0] / 8.0)
        + 0.003 * np.sin(2.0 * pi * coordinates[..., 1] / 8.0)
        + 0.002 * np.cos(4.0 * pi * coordinates[..., 2] / 8.0)
    ).astype(np.float32)

    observed = np.asarray(
        periodic_gth_local_forces(
            mx.array(density),
            pseudo,
            basis,
            positions,
        )
    )
    reference = np.zeros_like(positions)
    displacement = 1e-2
    for ion_index in range(positions.shape[0]):
        for axis in range(3):
            plus = positions.copy()
            minus = positions.copy()
            plus[ion_index, axis] += displacement
            minus[ion_index, axis] -= displacement
            energy_plus = float(
                mx.sum(
                    mx.array(density)
                    * gth_local_potential_grid(pseudo, basis, plus)
                )
                * grid.dv
            )
            energy_minus = float(
                mx.sum(
                    mx.array(density)
                    * gth_local_potential_grid(pseudo, basis, minus)
                )
                * grid.dv
            )
            reference[ion_index, axis] = -(
                energy_plus - energy_minus
            ) / (2.0 * displacement)

    np.testing.assert_allclose(observed, reference, atol=5e-5, rtol=2e-4)


def test_periodic_gth_nonlocal_operator_is_hermitian_at_non_gamma_kpoint():
    grid = RealSpaceGrid((8, 8, 8), (8.0, 8.0, 8.0))
    basis = PlaneWaveBasis.from_reduced_kpoint(grid, 4.0, (0.25, 0.25, -0.25))
    operator = PeriodicGTHNonlocalOperator(_silicon_gth(), basis, ((1.0, 2.0, 3.0),))
    rng = np.random.default_rng(44)
    left = basis.normalize(
        mx.array(
            (rng.normal(size=grid.shape) + 1j * rng.normal(size=grid.shape)).astype(np.complex64)
        )
    )
    right = basis.normalize(
        mx.array(
            (rng.normal(size=grid.shape) + 1j * rng.normal(size=grid.shape)).astype(np.complex64)
        )
    )

    left_right = mx.sum(mx.conjugate(left) * operator.apply(right))
    right_left = mx.sum(mx.conjugate(right) * operator.apply(left))

    left_right_value = np.asarray(left_right).item()
    right_left_value = np.asarray(mx.conjugate(right_left)).item()
    assert left_right_value == pytest.approx(right_left_value, abs=2e-5)
    assert abs(float(operator.energy(mx.stack([left, right]), occupations=[1.0, 0.5]))) > 0.0
    assert operator.to_dict()["angular_projector_count_per_ion"] == 5


def test_periodic_gth_nonlocal_operator_is_cell_translation_invariant():
    grid = RealSpaceGrid((8, 8, 8), (8.0, 8.0, 8.0))
    basis = PlaneWaveBasis.from_reduced_kpoint(grid, 4.0, (0.25, 0.0, 0.0))
    rng = np.random.default_rng(10)
    orbital = basis.normalize(
        mx.array(
            (rng.normal(size=grid.shape) + 1j * rng.normal(size=grid.shape)).astype(np.complex64)
        )
    )
    first = PeriodicGTHNonlocalOperator(_silicon_gth(), basis, ((1.0, 2.0, 3.0),))
    shifted = PeriodicGTHNonlocalOperator(_silicon_gth(), basis, ((9.0, 2.0, 3.0),))

    first_energy = float(first.energy(orbital, occupations=[1.0]))
    shifted_energy = float(shifted.energy(orbital, occupations=[1.0]))

    assert shifted_energy == pytest.approx(first_energy, abs=2e-5)


def test_periodic_gth_nonlocal_force_can_defer_materialization(monkeypatch):
    grid = RealSpaceGrid((6, 6, 6), (6.0, 6.0, 6.0))
    basis = PlaneWaveBasis.from_reduced_kpoint(grid, 2.0, (0.25, 0.0, 0.0))
    coefficients = basis._state_from_compact(
        mx.eye(1, basis.active_count, dtype=mx.float32).astype(mx.complex64)
    )
    operator = PeriodicGTHNonlocalOperator(
        _silicon_gth(),
        basis,
        ((1.0, 2.0, 3.0),),
    )
    original_eval = mx.eval
    evaluations = []

    def record_eval(*values):
        evaluations.append(len(values))
        return original_eval(*values)

    monkeypatch.setattr(mx, "eval", record_eval)
    deferred = operator._forces_compact(
        coefficients,
        occupations=[2.0],
        evaluate=False,
    )

    assert evaluations == []
    eager = operator._forces_compact(coefficients, occupations=[2.0])
    assert evaluations == [1]
    np.testing.assert_array_equal(np.asarray(deferred), np.asarray(eager))


def test_periodic_gth_nonlocal_forces_match_fixed_orbital_energy_derivative():
    grid = RealSpaceGrid((8, 8, 8), (8.0, 8.0, 8.0))
    basis = PlaneWaveBasis.from_reduced_kpoint(
        grid,
        4.0,
        (0.25, 0.125, -0.25),
    )
    positions = np.array(((1.0, 2.0, 3.0), (5.0, 4.0, 2.0)))
    rng = np.random.default_rng(81)
    trial = rng.normal(size=(2, *grid.shape)) + 1j * rng.normal(
        size=(2, *grid.shape)
    )
    orbitals = basis.orthonormalize(
        mx.array(trial.astype(np.complex64))
    )
    occupations = [2.0, 0.75]

    operator = PeriodicGTHNonlocalOperator(
        _silicon_gth(),
        basis,
        positions,
    )
    observed = np.asarray(
        operator.forces(orbitals, occupations=occupations)
    )
    reference = np.zeros_like(positions)
    displacement = 2e-3
    for ion_index in range(positions.shape[0]):
        for axis in range(3):
            plus = positions.copy()
            minus = positions.copy()
            plus[ion_index, axis] += displacement
            minus[ion_index, axis] -= displacement
            energy_plus = float(
                PeriodicGTHNonlocalOperator(
                    _silicon_gth(),
                    basis,
                    plus,
                ).energy(orbitals, occupations=occupations)
            )
            energy_minus = float(
                PeriodicGTHNonlocalOperator(
                    _silicon_gth(),
                    basis,
                    minus,
                ).energy(orbitals, occupations=occupations)
            )
            reference[ion_index, axis] = -(
                energy_plus - energy_minus
            ) / (2.0 * displacement)

    np.testing.assert_allclose(observed, reference, atol=8e-5, rtol=4e-4)


def test_periodic_ewald_energy_translation_scaling_and_force_consistency():
    charges = [1.0, -1.0]
    positions = np.array([[1.0, 1.0, 1.0], [3.0, 3.0, 3.0]])
    lengths = np.array([6.0, 6.0, 6.0])
    energy = periodic_ewald_energy(charges, positions, lengths, tolerance=1e-8)
    translated = periodic_ewald_energy(
        charges,
        positions + np.array([6.0, 0.0, 0.0]),
        lengths,
        tolerance=1e-8,
    )
    scaled = periodic_ewald_energy(
        charges,
        2.0 * positions,
        2.0 * lengths,
        tolerance=1e-8,
    )
    forces = periodic_ewald_forces(
        charges,
        positions,
        lengths,
        tolerance=1e-8,
    )
    finite_difference_forces = periodic_ewald_forces(
        charges,
        positions,
        lengths,
        displacement=2e-4,
        tolerance=1e-8,
        method="finite_difference",
    )

    assert np.isfinite(energy)
    assert translated == pytest.approx(energy, abs=2e-9)
    assert scaled == pytest.approx(0.5 * energy, rel=2e-6)
    np.testing.assert_allclose(
        forces,
        finite_difference_forces,
        atol=2e-8,
        rtol=2e-7,
    )
    np.testing.assert_allclose(np.sum(forces, axis=0), 0.0, atol=2e-8)
    assert forces[0, 0] == pytest.approx(forces[0, 1], rel=2e-6)
    assert forces[0, 0] == pytest.approx(forces[0, 2], rel=2e-6)


def test_nonorthogonal_ewald_translation_and_force_consistency():
    charges = [1.0, -1.0]
    matrix = _skew_cell_matrix()
    cell = Cell.triclinic(matrix)
    equivalent_cell = Cell.triclinic(
        np.asarray(((1, 1, 0), (0, 1, 0), (0, 0, 1))) @ matrix
    )
    positions = np.asarray(((0.15, 0.2, 0.25), (0.62, 0.55, 0.48))) @ matrix
    energy = periodic_ewald_energy(charges, positions, cell, tolerance=1e-8)
    equivalent_energy = periodic_ewald_energy(
        charges,
        positions,
        equivalent_cell,
        tolerance=1e-8,
    )
    translated = periodic_ewald_energy(
        charges,
        positions + matrix[1],
        cell,
        tolerance=1e-8,
    )
    forces = periodic_ewald_forces(charges, positions, cell, tolerance=1e-8)
    equivalent_forces = periodic_ewald_forces(
        charges,
        positions,
        equivalent_cell,
        tolerance=1e-8,
    )
    finite_difference = periodic_ewald_forces(
        charges,
        positions,
        cell,
        displacement=2e-4,
        tolerance=1e-8,
        method="finite_difference",
    )

    assert translated == pytest.approx(energy, abs=2e-9)
    assert equivalent_energy == pytest.approx(energy, abs=2e-8)
    np.testing.assert_allclose(equivalent_forces, forces, atol=2e-8)
    np.testing.assert_allclose(forces, finite_difference, atol=3e-8, rtol=3e-7)
    np.testing.assert_allclose(np.sum(forces, axis=0), 0.0, atol=2e-8)


def test_nonorthogonal_ewald_stress_matches_cell_derivative():
    charges = [1.0, -1.0]
    matrix = _skew_cell_matrix()
    positions = np.asarray(((0.15, 0.2, 0.25), (0.62, 0.55, 0.48))) @ matrix
    volume = float(np.linalg.det(matrix))
    eta = 0.7
    step = 2.0e-3
    observed = periodic_ewald_stress(
        charges,
        positions,
        Cell.triclinic(matrix),
        eta=eta,
        tolerance=1.0e-10,
    )
    reference = np.zeros((3, 3), dtype=np.float64)
    for first, second in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)):
        strain = np.zeros((3, 3), dtype=np.float64)
        strain[first, second] = 1.0 if first == second else 0.5
        strain[second, first] = 1.0 if first == second else 0.5
        plus = np.eye(3) + step * strain
        minus = np.eye(3) - step * strain
        energy_plus = periodic_ewald_energy(
            charges,
            positions @ plus,
            Cell.triclinic(matrix @ plus),
            eta=eta,
            tolerance=1.0e-10,
        )
        energy_minus = periodic_ewald_energy(
            charges,
            positions @ minus,
            Cell.triclinic(matrix @ minus),
            eta=eta,
            tolerance=1.0e-10,
        )
        value = -(energy_plus - energy_minus) / (2.0 * step * volume)
        reference[first, second] = value
        reference[second, first] = value

    np.testing.assert_allclose(observed, reference, atol=2.0e-8, rtol=2.0e-7)


def test_ewald_stress_includes_charged_background_derivative():
    charges = [2.0]
    matrix = np.diag((6.0, 6.0, 6.0))
    positions = np.asarray(((0.2, 0.3, 0.4),)) @ matrix
    volume = float(np.linalg.det(matrix))
    eta = 0.7
    step = 2.0e-3
    observed = periodic_ewald_stress(
        charges,
        positions,
        Cell.triclinic(matrix),
        eta=eta,
        tolerance=1.0e-10,
    )
    plus = (1.0 + step) * np.eye(3)
    minus = (1.0 - step) * np.eye(3)
    energy_plus = periodic_ewald_energy(
        charges,
        positions @ plus,
        Cell.triclinic(matrix @ plus),
        eta=eta,
        tolerance=1.0e-10,
    )
    energy_minus = periodic_ewald_energy(
        charges,
        positions @ minus,
        Cell.triclinic(matrix @ minus),
        eta=eta,
        tolerance=1.0e-10,
    )
    pressure = -(energy_plus - energy_minus) / (6.0 * step * volume)

    np.testing.assert_allclose(observed, pressure * np.eye(3), atol=2.0e-8)


def test_nonorthogonal_gth_operators_preserve_lattice_translation():
    matrix = _skew_cell_matrix()
    grid = RealSpaceGrid((6, 6, 6), Cell.triclinic(matrix))
    basis = PlaneWaveBasis.from_reduced_kpoint(grid, 3.0, (0.25, 0.125, -0.25))
    positions = np.asarray(((0.15, 0.2, 0.25), (0.62, 0.55, 0.48))) @ matrix
    shifted_positions = positions + matrix[1]
    coordinates = np.asarray(grid.coordinates())
    reciprocal = np.asarray(basis.reciprocal_grid.basis_matrix)
    density = (
        0.02
        + 0.004 * np.cos(coordinates @ reciprocal[0])
        + 0.003 * np.sin(coordinates @ reciprocal[1])
    ).astype(np.float32)
    local = np.asarray(gth_local_potential_grid(_silicon_gth(), basis, positions))
    shifted_local = np.asarray(
        gth_local_potential_grid(_silicon_gth(), basis, shifted_positions)
    )
    local_forces = np.asarray(
        periodic_gth_local_forces(mx.array(density), _silicon_gth(), basis, positions)
    )
    rng = np.random.default_rng(203)
    orbital = basis.normalize(
        mx.array(
            (rng.normal(size=grid.shape) + 1j * rng.normal(size=grid.shape)).astype(
                np.complex64
            )
        )
    )
    operator = PeriodicGTHNonlocalOperator(_silicon_gth(), basis, positions)
    shifted_operator = PeriodicGTHNonlocalOperator(
        _silicon_gth(),
        basis,
        shifted_positions,
    )
    energy = float(operator.energy(orbital, occupations=[2.0]))
    shifted_energy = float(shifted_operator.energy(orbital, occupations=[2.0]))
    nonlocal_forces = np.asarray(operator.forces(orbital, occupations=[2.0]))
    shifted_nonlocal_forces = np.asarray(
        shifted_operator.forces(orbital, occupations=[2.0])
    )

    assert np.isfinite(local).all()
    assert np.isfinite(local_forces).all()
    assert np.isfinite(nonlocal_forces).all()
    np.testing.assert_allclose(shifted_local, local, atol=2e-6)
    assert shifted_energy == pytest.approx(energy, abs=2e-5)
    np.testing.assert_allclose(shifted_nonlocal_forces, nonlocal_forces, atol=2e-5)


def test_nonorthogonal_periodic_scf_and_state_metadata_preserve_cell_matrix():
    matrix = _skew_cell_matrix()
    positions = np.asarray(((0.25, 0.25, 0.25),)) @ matrix
    system = PeriodicDFTSystem(
        Cell.triclinic(matrix),
        (6, 6, 6),
        positions,
        _silicon_gth(),
    )
    mesh = KPointMesh(
        (KPoint((0.0, 0.0, 0.0), weight=1.0, coordinate_system="reduced"),)
    )
    config = PeriodicSCFConfig(
        max_iterations=2,
        min_iterations=2,
        density_tolerance=1e-8,
        energy_tolerance=1e-8,
        orbital_tolerance=5e-3,
        mixing_beta=0.5,
        mixer="linear",
        davidson=PeriodicDavidsonConfig(
            max_iterations=16,
            tolerance=5e-3,
            max_subspace_size=12,
        ),
    )
    contract = periodic_scf_calculation_contract(
        system,
        cutoff_hartree=2.5,
        kpoint_mesh=mesh,
        n_bands=2,
        config=config,
    )
    result = run_periodic_scf(
        system,
        cutoff_hartree=2.5,
        kpoint_mesh=mesh,
        n_bands=2,
        config=config,
    )
    metadata = json.loads(serialize_periodic_scf_state(result)["metadata.json"])

    assert result.status in {"converged", "max_iterations"}
    assert np.isfinite(result.total_energy)
    np.testing.assert_allclose(contract["system"]["cell_matrix_bohr"], matrix)
    np.testing.assert_allclose(metadata["cell_matrix_bohr"], matrix)
    np.testing.assert_allclose(result.kpoints[0].basis.to_dict()["cell_matrix_bohr"], matrix)


def test_periodic_davidson_matches_diagonal_kinetic_local_oracle():
    grid = RealSpaceGrid((6, 6, 6), (6.0, 6.0, 6.0))
    basis = PlaneWaveBasis.from_reduced_kpoint(grid, 3.0, (0.25, 0.0, 0.0))
    constant = 0.7
    operator = PeriodicKohnShamOperator(basis, mx.full(grid.shape, constant))

    result = solve_periodic_eigenproblem(
        operator,
        n_bands=3,
        config=PeriodicDavidsonConfig(
            max_iterations=12,
            tolerance=2e-5,
            max_subspace_size=12,
        ),
    )
    expected = np.sort(np.asarray(basis.kinetic_energies)[np.asarray(basis.mask)])[:3] + constant

    assert result.converged
    assert result.to_dict()["dense_full_hamiltonian"] is False
    np.testing.assert_allclose(np.asarray(result.eigenvalues), expected, atol=3e-5)
    assert result.orthonormality_error <= 2e-5


def test_weighted_periodic_scf_conserves_electrons_without_dense_fallback():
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
    mesh = KPointMesh(
        [
            KPoint((-0.25, 0.0, 0.0), weight=0.5, coordinate_system="reduced"),
            KPoint((0.25, 0.0, 0.0), weight=0.5, coordinate_system="reduced"),
        ]
    )
    result = run_periodic_scf(
        system,
        cutoff_hartree=2.5,
        kpoint_mesh=mesh,
        n_bands=1,
        config=PeriodicSCFConfig(
            max_iterations=6,
            min_iterations=2,
            density_tolerance=0.2,
            energy_tolerance=0.1,
            orbital_tolerance=2e-3,
            mixing_beta=0.5,
            mixer="linear",
            davidson=PeriodicDavidsonConfig(
                max_iterations=20,
                tolerance=2e-3,
                max_subspace_size=12,
            ),
        ),
    )

    assert result.converged
    assert result.electron_count == pytest.approx(2.0, abs=2e-5)
    assert len(result.kpoints) == 2
    assert all(item.eigen.to_dict()["dense_full_hamiltonian"] is False for item in result.kpoints)
    assert all(item.eigen.converged for item in result.kpoints)
    assert np.isfinite(result.total_energy)
    assert set(result.timings) == {"effective_potential", "eigensolver", "total"}
    assert 0.0 < result.timings["effective_potential"] <= result.timings["total"]


@pytest.mark.parametrize(
    "cell",
    [
        Cell.orthorhombic((6.5, 7.0, 7.5)),
        Cell.triclinic(_skew_cell_matrix()),
    ],
)
def test_periodic_ewald_is_invariant_under_multi_cell_lattice_translation(cell):
    charges = (4.0, 2.0, -6.0)
    direct = np.asarray(cell.matrix, dtype=np.float64)
    fractional = np.asarray(
        (
            (0.15, 0.25, 0.35),
            (0.55, 0.10, 0.70),
            (0.80, 0.65, 0.20),
        ),
        dtype=np.float64,
    )
    base_positions = fractional @ direct
    shifted_positions = base_positions.copy()
    shifted_positions[0] += 3.0 * direct[0]
    shifted_positions[1] -= 2.0 * direct[1] + 4.0 * direct[2]

    base_energy = periodic_ewald_energy(charges, base_positions, cell)
    shifted_energy = periodic_ewald_energy(charges, shifted_positions, cell)
    base_forces = periodic_ewald_forces(charges, base_positions, cell)
    shifted_forces = periodic_ewald_forces(charges, shifted_positions, cell)
    base_stress = periodic_ewald_stress(charges, base_positions, cell)
    shifted_stress = periodic_ewald_stress(charges, shifted_positions, cell)

    assert shifted_energy == pytest.approx(base_energy, abs=1.0e-11)
    np.testing.assert_allclose(shifted_forces, base_forces, atol=1.0e-11)
    np.testing.assert_allclose(shifted_stress, base_stress, atol=1.0e-11)


def test_float64_energy_reduction_achieves_tight_fd_force_consistency():
    from mlx_atomistic.dft import periodic_scf_forces

    pseudo = PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.25,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )
    base_positions = np.asarray(((2.2, 3.0, 3.0), (3.8, 3.0, 3.0)), dtype=np.float64)
    system = PeriodicDFTSystem((6.0, 6.0, 6.0), (12, 12, 12), base_positions, pseudo)
    mesh = KPointMesh(
        (KPoint((0.0, 0.0, 0.0), weight=1.0, coordinate_system="reduced"),)
    )
    config = PeriodicSCFConfig(
        max_iterations=60,
        min_iterations=2,
        density_tolerance=1.0e-6,
        energy_tolerance=1.0e-7,
        orbital_tolerance=5.0e-6,
        mixing_beta=0.35,
        mixer="diis",
        davidson=PeriodicDavidsonConfig(
            max_iterations=50,
            tolerance=2.0e-6,
            max_subspace_size=24,
        ),
    )
    base = run_periodic_scf(
        system,
        cutoff_hartree=8.0,
        kpoint_mesh=mesh,
        n_bands=1,
        config=config,
    )
    assert base.converged
    analytic_force = float(periodic_scf_forces(system, base).forces[0, 0])
    step = 0.01
    plus_pos = base_positions.copy()
    minus_pos = base_positions.copy()
    plus_pos[0, 0] += step
    minus_pos[0, 0] -= step
    energy_plus = run_periodic_scf(
        system.with_positions(plus_pos),
        cutoff_hartree=8.0,
        kpoint_mesh=mesh,
        n_bands=1,
        config=config,
        initial_density=base.density,
        initial_coefficients=base.continuation_coefficients,
    ).total_energy
    energy_minus = run_periodic_scf(
        system.with_positions(minus_pos),
        cutoff_hartree=8.0,
        kpoint_mesh=mesh,
        n_bands=1,
        config=config,
        initial_density=base.density,
        initial_coefficients=base.continuation_coefficients,
    ).total_energy
    fd_force = -(energy_plus - energy_minus) / (2.0 * step)

    assert abs(analytic_force - fd_force) < 5.0e-5


def test_recommend_fft_grid_returns_smooth_aliasing_free_shapes():
    from mlx_atomistic.dft.grids import recommend_fft_grid

    def is_five_smooth(value: int) -> bool:
        reduced = value
        for factor in (2, 3, 5):
            while reduced % factor == 0:
                reduced //= factor
        return reduced == 1

    cubic = Cell.orthorhombic((10.26, 10.26, 10.26))
    cubic_shape = recommend_fft_grid(cubic, 25.0)
    assert len(cubic_shape) == 3
    assert cubic_shape[0] == cubic_shape[1] == cubic_shape[2]
    assert all(is_five_smooth(dim) for dim in cubic_shape)

    # Check dual-grid bound and PlaneWaveBasis admission on a skewed cell.
    skew = Cell.triclinic(_skew_cell_matrix())
    skew_shape = recommend_fft_grid(skew, 12.0, density_factor=2.0)
    assert all(is_five_smooth(dim) for dim in skew_shape)
    basis = PlaneWaveBasis(RealSpaceGrid(skew_shape, skew), 12.0)
    assert basis.active_count > 0
    integer_g = np.asarray(basis.active_integer_g)
    for axis, count in enumerate(skew_shape):
        assert int(np.max(np.abs(integer_g[:, axis]))) * 2 < count

    tighter = recommend_fft_grid(cubic, 25.0, density_factor=1.5)
    assert tighter[0] <= cubic_shape[0]

    with pytest.raises(ValueError, match="cutoff_hartree"):
        recommend_fft_grid(cubic, 0.0)
    with pytest.raises(ValueError, match="cutoff_hartree"):
        recommend_fft_grid(cubic, True)
    with pytest.raises(ValueError, match="density_factor"):
        recommend_fft_grid(cubic, 25.0, density_factor=0.5)


def test_periodic_dft_system_from_fractional_handles_bohr_and_angstrom():
    from mlx_atomistic.dft._periodic_models import _ANGSTROM_TO_BOHR

    matrix_bohr = _skew_cell_matrix()
    fractional = np.asarray(((0.15, 0.25, 0.35), (0.65, 0.75, 0.85)), dtype=np.float64)
    pseudo = _silicon_gth()

    from_bohr = PeriodicDFTSystem.from_fractional(
        matrix_bohr,
        (8, 8, 8),
        fractional,
        pseudo,
        units="bohr",
    )
    direct = PeriodicDFTSystem(
        matrix_bohr,
        (8, 8, 8),
        fractional @ matrix_bohr,
        pseudo,
    )
    assert from_bohr.fingerprint == direct.fingerprint
    np.testing.assert_allclose(from_bohr.positions, fractional @ matrix_bohr, atol=1.0e-12)

    matrix_angstrom = matrix_bohr / _ANGSTROM_TO_BOHR
    from_angstrom = PeriodicDFTSystem.from_fractional(
        matrix_angstrom,
        (8, 8, 8),
        fractional,
        pseudopotentials=(pseudo, pseudo),
        units="angstrom",
    )
    np.testing.assert_allclose(
        np.asarray(from_angstrom.grid.cell.matrix, dtype=np.float64),
        matrix_bohr,
        atol=1.0e-11,
    )
    np.testing.assert_allclose(
        from_angstrom.positions,
        fractional @ matrix_bohr,
        atol=1.0e-11,
    )

    with pytest.raises(ValueError, match="units"):
        PeriodicDFTSystem.from_fractional(
            matrix_bohr,
            (8, 8, 8),
            fractional,
            pseudo,
            units="nm",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="fractional_positions"):
        PeriodicDFTSystem.from_fractional(
            matrix_bohr,
            (8, 8, 8),
            ((0.1, 0.2),),
            pseudo,
        )


@pytest.mark.parametrize(
    ("cell", "shape", "cutoff", "kpoints", "lane_capacity", "vector_capacity"),
    [
        (
            Cell.orthorhombic((10.0, 10.0, 10.0)),
            (24, 24, 24),
            6.0,
            ((0.0, 0.0, 0.0), (0.25, -0.125, 0.375)),
            3,
            4,
        ),
        (
            Cell.triclinic(
                np.asarray(
                    (
                        (10.0, 0.0, 0.0),
                        (1.6, 9.4, 0.0),
                        (0.7, 1.2, 10.3),
                    )
                )
            ),
            (24, 24, 24),
            6.0,
            ((0.0, 0.0, 0.0), (0.25, -0.25, 0.125)),
            None,
            None,
        ),
    ],
)
def test_rod_pruned_fft_matches_full_grid_for_orthorhombic_and_triclinic_cells(
    cell,
    shape,
    cutoff,
    kpoints,
    lane_capacity,
    vector_capacity,
):
    from mlx_atomistic.dft._compact import _CompactBatch
    from mlx_atomistic.dft._periodic_density import _density_from_kpoints
    from mlx_atomistic.dft.periodic_scf import PeriodicEigenResult, PeriodicKPointResult

    grid = RealSpaceGrid(shape, cell)
    bases = [
        PlaneWaveBasis.from_reduced_kpoint(
            grid,
            cutoff,
            kpoint,
            lane_label=f"rod:{index}",
        )
        for index, kpoint in enumerate(kpoints)
    ]
    rng = np.random.default_rng(20261214)
    states = []
    for index, basis in enumerate(bases):
        vectors = 2 if index == 0 else 3
        raw = (
            rng.normal(size=(vectors, basis.active_count))
            + 1j * rng.normal(size=(vectors, basis.active_count))
        ).astype(np.complex64)
        raw /= np.linalg.norm(raw, axis=1, keepdims=True)
        states.append(basis._state_from_compact(mx.array(raw)))

    batch = _CompactBatch.from_states(
        states,
        lane_capacity=lane_capacity,
        vector_capacity=vector_capacity,
    )
    plan = batch._rod_fft_plan()
    assert plan is not None
    assert plan.n_rods < shape[0] * shape[1]

    potential = mx.array(rng.normal(size=shape).astype(np.float32))
    scattered = batch.scatter()
    ref_real = batch.to_real(scattered=scattered)
    rod_real = batch.to_real()
    ref_local = batch.apply_local(potential, scattered=scattered)
    rod_local = batch.apply_local(potential)
    round_trip = batch.from_real(rod_real)
    operators = tuple(
        PeriodicKohnShamOperator._from_shared_potential(basis, potential)
        for basis in bases
    )
    hpsi = PeriodicKohnShamOperator._apply_compact_batch(
        operators,
        states,
        prepared_batch=batch,
        capture_orbital_densities=(True,) * len(bases),
    )
    mx.eval(ref_real, rod_real, ref_local, rod_local, round_trip)

    assert not hpsi.failures
    np.testing.assert_allclose(
        np.asarray(rod_real),
        np.asarray(ref_real),
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(rod_local),
        np.asarray(ref_local),
        atol=1.0e-6,
    )
    for expected_state, restored_state in zip(
        states,
        batch.unpad(round_trip),
        strict=True,
    ):
        np.testing.assert_allclose(
            np.asarray(restored_state.values),
            np.asarray(expected_state.values),
            atol=1.0e-6,
        )

    kp_results = []
    ref_total_density = mx.zeros(shape, dtype=mx.float32)
    weight = 1.0 / len(bases)
    for lane_index, (basis, state) in enumerate(zip(bases, states, strict=True)):
        ref_lane_density = mx.sum(
            mx.abs(ref_real[lane_index, : state.vector_count]) ** 2,
            axis=0,
        ).astype(mx.float32)
        captured_density = hpsi.orbital_density_for(lane_index)
        mx.eval(ref_lane_density, captured_density)
        np.testing.assert_allclose(
            np.asarray(captured_density),
            np.asarray(ref_lane_density),
            atol=1.0e-7,
        )
        ref_total_density = ref_total_density + (2.0 * weight) * ref_lane_density
        eigen = PeriodicEigenResult._from_compact(
            eigenvalues=mx.zeros((state.vector_count,), dtype=mx.float32),
            compact_coefficients=state,
            basis=basis,
            residuals=mx.zeros((state.vector_count,), dtype=mx.float32),
            orthonormality_error=0.0,
            iterations=1,
            converged=True,
            subspace_size=state.vector_count,
            restart_count=0,
        )
        kp_results.append(
            PeriodicKPointResult(
                reduced_kpoint=kpoints[lane_index],
                weight=weight,
                basis=basis,
                eigen=eigen,
            )
        )

    rod_total_density = _density_from_kpoints(kp_results, occupation=2.0)
    mx.eval(rod_total_density, ref_total_density)
    np.testing.assert_allclose(
        np.asarray(rod_total_density),
        np.asarray(ref_total_density),
        atol=1.0e-7,
    )


def test_batched_gga_and_spin_gga_fft_dispatch_and_reciprocal_cache(monkeypatch):
    from mlx_atomistic.dft import (
        ProductionSpinPBEExchangeCorrelation,
        ReciprocalGrid,
        hartree_potential,
    )
    from mlx_atomistic.dft.gga import density_gradient

    grid = RealSpaceGrid((12, 12, 12), (8.0, 8.5, 9.0))
    rng = np.random.default_rng(314)
    rho = mx.array((0.08 + 0.01 * rng.uniform(size=grid.shape)).astype(np.float32))
    mx.eval(rho)

    reciprocal = ReciprocalGrid.from_real_space(grid)
    rho_g = mx.fft.fftn(rho, axes=(-3, -2, -1))
    ref_grad = mx.stack(
        [
            mx.real(
                mx.fft.ifftn(
                    1j * reciprocal.vectors[..., axis] * rho_g,
                    axes=(-3, -2, -1),
                )
            )
            for axis in range(3)
        ],
        axis=0,
    )
    got_grad = density_gradient(rho, grid)
    mx.eval(ref_grad, got_grad)
    np.testing.assert_allclose(np.asarray(got_grad), np.asarray(ref_grad), atol=1.0e-7)

    # Second calls on the same grid must reuse the cached reciprocal data.
    _ = hartree_potential(rho, grid)
    builds = 0
    original_from_real = ReciprocalGrid.from_real_space

    def counted_from_real(cls, target_grid):
        nonlocal builds
        builds += 1
        return original_from_real(target_grid)

    monkeypatch.setattr(
        ReciprocalGrid,
        "from_real_space",
        classmethod(counted_from_real),
    )
    calls = {"fftn": 0, "ifftn": 0}
    original_fftn = mx.fft.fftn
    original_ifftn = mx.fft.ifftn

    def counted_fftn(*args, **kwargs):
        calls["fftn"] += 1
        return original_fftn(*args, **kwargs)

    def counted_ifftn(*args, **kwargs):
        calls["ifftn"] += 1
        return original_ifftn(*args, **kwargs)

    monkeypatch.setattr(mx.fft, "fftn", counted_fftn)
    monkeypatch.setattr(mx.fft, "ifftn", counted_ifftn)

    _ = hartree_potential(rho, grid)
    pbe = ProductionPBEExchangeCorrelation().evaluate(rho, grid)
    spin = ProductionSpinPBEExchangeCorrelation().evaluate(0.6 * rho, 0.4 * rho, grid)
    mx.eval(pbe.potential, spin.potentials)

    assert builds == 0
    assert calls == {"fftn": 3, "ifftn": 3}


def test_periodic_dft_system_and_ewald_reject_coincident_sites_but_keep_close_valid_pairs(
    monkeypatch,
):
    from mlx_atomistic.dft import (
        PeriodicDavidsonConfig,
        PeriodicSCFConfig,
        PeriodicStressConfig,
        periodic_analytic_stress,
        periodic_electrostatics,
        periodic_scf_forces,
        run_periodic_scf,
    )
    from mlx_atomistic.dft import _periodic_models as models_module

    pseudo = PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.25,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )
    cube = (6.0, 6.0, 6.0)
    non_dyadic_cube = (6.2, 6.2, 6.2)
    skew = _skew_cell_matrix()
    skew_cell = Cell.triclinic(skew)
    skew_direct = np.asarray(skew_cell.matrix, dtype=np.float64)

    # Exact duplicate, whole lattice vectors (dyadic and non-dyadic float64),
    # and triclinic periodic images under both raw float64 and float32 Cell.
    coincident_cases = (
        (cube, ((2.3, 3.0, 3.0), (2.3, 3.0, 3.0))),
        (cube, ((2.3, 3.0, 3.0), (8.3, 3.0, 3.0))),
        (non_dyadic_cube, ((1.0, 2.0, 3.0), (7.2, 2.0, 3.0))),
        (
            skew,
            (
                (1.1, 0.8, 0.9),
                tuple(
                    np.asarray((1.1, 0.8, 0.9), dtype=np.float64)
                    + skew[0]
                    - 2.0 * skew[1]
                    + skew[2]
                ),
            ),
        ),
        (
            skew_cell,
            (
                (1.1, 0.8, 0.9),
                tuple(
                    np.asarray((1.1, 0.8, 0.9), dtype=np.float64)
                    + skew_direct[0]
                    - 2.0 * skew_direct[1]
                    + skew_direct[2]
                ),
            ),
        ),
    )
    for cell_arg, positions in coincident_cases:
        with pytest.raises(ValueError, match="coincide"):
            PeriodicDFTSystem(cell_arg, (8, 8, 8), positions, pseudo)
        with pytest.raises(ValueError, match="coincide"):
            periodic_ewald_energy((1.0, 1.0), positions, cell_arg)
        with pytest.raises(ValueError, match="coincide"):
            periodic_ewald_forces((1.0, 1.0), positions, cell_arg)
        with pytest.raises(ValueError, match="coincide"):
            periodic_ewald_forces(
                (1.0, 1.0), positions, cell_arg, method="finite_difference"
            )
        with pytest.raises(ValueError, match="coincide"):
            periodic_ewald_stress((1.0, 1.0), positions, cell_arg)

    for frac_cell in (skew, skew_cell, non_dyadic_cube):
        with pytest.raises(ValueError, match="coincide"):
            PeriodicDFTSystem.from_fractional(
                frac_cell,
                (8, 8, 8),
                ((0.25, 0.5, 0.5), (1.25, 0.5, -0.5)),
                pseudo,
            )
    with pytest.raises(ValueError, match="coincide"):
        PeriodicDFTSystem.from_fractional(
            skew / 1.8897261246257702,
            (8, 8, 8),
            ((0.25, 0.5, 0.5), (1.25, 0.5, -0.5)),
            pseudo,
            units="angstrom",
        )

    # Valid short separations and boundary-adjacent positions are preserved.
    valid_cases = (
        (cube, ((2.3, 3.0, 3.0), (2.5, 3.0, 3.0))),
        (cube, ((2.3, 3.0, 3.0), (2.3 + 1.0e-4, 3.0, 3.0))),
        (cube, ((0.0, 3.0, 3.0), (5.9, 3.0, 3.0))),
        (cube, ((0.0, 3.0, 3.0), (6.0 - 1.0e-4, 3.0, 3.0))),
        (non_dyadic_cube, ((0.0, 3.0, 3.0), (6.2 - 1.0e-6, 3.0, 3.0))),
        (skew, ((0.0, 0.0, 0.0), tuple(0.99 * skew[0]))),
        (skew_cell, ((0.0, 0.0, 0.0), tuple(0.99 * skew_direct[0]))),
    )
    for cell_arg, positions in valid_cases:
        sys_ok = PeriodicDFTSystem(cell_arg, (8, 8, 8), positions, pseudo)
        assert sys_ok.ion_count == 2
        assert not sys_ok.positions.flags.writeable
        energy = periodic_ewald_energy((1.0, 1.0), positions, cell_arg)
        assert np.isfinite(energy)

    # Single-ion cells remain valid.
    single = PeriodicDFTSystem(cube, (8, 8, 8), ((0.0, 0.0, 0.0),), pseudo)
    assert single.ion_count == 1

    # Coincidence validation runs once at PeriodicDFTSystem construction and adds
    # zero extra scans inside SCF, forces, or analytic stress on an unchanged system.
    scan_calls = 0
    orig_scan = periodic_electrostatics._validate_non_coincident_periodic_sites

    def counted_scan(*args, **kwargs):
        nonlocal scan_calls
        scan_calls += 1
        return orig_scan(*args, **kwargs)

    monkeypatch.setattr(
        periodic_electrostatics,
        "_validate_non_coincident_periodic_sites",
        counted_scan,
    )
    monkeypatch.setattr(
        models_module,
        "_validate_non_coincident_periodic_sites",
        counted_scan,
    )
    h2 = PeriodicDFTSystem(
        cube, (8, 8, 8), ((2.3, 3.0, 3.0), (3.7, 3.0, 3.0)), pseudo
    )
    assert scan_calls == 1
    mesh = KPointMesh((KPoint((0.0, 0.0, 0.0), coordinate_system="reduced"),))
    cfg = PeriodicSCFConfig(
        max_iterations=20,
        min_iterations=2,
        density_tolerance=1.0e-4,
        energy_tolerance=1.0e-5,
        orbital_tolerance=1.0e-4,
        mixing_beta=0.5,
        mixer="diis",
        davidson=PeriodicDavidsonConfig(
            max_iterations=25, tolerance=5.0e-5, max_subspace_size=16
        ),
    )
    scf = run_periodic_scf(h2, cutoff_hartree=3.0, kpoint_mesh=mesh, n_bands=1, config=cfg)
    assert scf.converged
    _ = periodic_scf_forces(h2, scf)
    _ = periodic_analytic_stress(
        h2,
        cutoff_hartree=3.0,
        kpoint_mesh=mesh,
        n_bands=1,
        config=PeriodicStressConfig(mode="isotropic"),
        scf_config=cfg,
        base_result=scf,
    )
    assert scan_calls == 1
