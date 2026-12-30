"""Independent controls for the static q=0 response."""

from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.core import Cell
from mlx_atomistic.dft import (
    GTHProjectorChannel,
    KPoint,
    KPointMesh,
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicEigenResult,
    PeriodicGTHNonlocalOperator,
    PeriodicKohnShamOperator,
    PeriodicLinearResponse,
    PeriodicSCFConfig,
    ProductionPBEExchangeCorrelation,
    PseudopotentialData,
    PseudopotentialFormat,
    gth_local_potential_grid,
    hartree_potential,
    periodic_ewald_forces,
    periodic_linear_response,
    periodic_scf_forces,
    run_periodic_scf,
)
from mlx_atomistic.dft._sternheimer import _induced_potential
from mlx_atomistic.dft.periodic_electrostatics import _ewald_force_response
from tests.test_dft_periodic import _silicon_gth


def _settings(points, *, cutoff=6.0):
    mesh = KPointMesh(tuple(KPoint(q, weight=w, coordinate_system="reduced") for q, w in points))
    return {
        "cutoff_hartree": cutoff,
        "kpoint_mesh": mesh,
        "config": PeriodicSCFConfig(
            max_iterations=60,
            density_tolerance=5e-6,
            energy_tolerance=1e-6,
            orbital_tolerance=1e-5,
            davidson=PeriodicDavidsonConfig(
                tolerance=5e-6, max_iterations=50, max_subspace_size=40
            ),
        ),
    }


@pytest.fixture(scope="module")
def pair():
    hydrogen = PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.25,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )
    system = PeriodicDFTSystem((4.0,) * 3, (9,) * 3, ((0.0,) * 3, (2.0,) * 3), hydrogen)
    options = _settings([((0.0,) * 3, 1.0)])
    scf = run_periodic_scf(system, **options)
    assert scf.converged
    return system, options, scf


def _finite_difference(system, options, displacement, step):
    def sample(scale):
        moved = system.with_positions(system.positions + scale * displacement)
        scf = run_periodic_scf(moved, **options)
        assert scf.converged
        return (
            np.asarray(scf.density, dtype=float),
            np.asarray(periodic_scf_forces(moved, scf).forces, dtype=float),
        )

    plus, minus = sample(step), sample(-step)
    return [(a - b) / (2 * step) for a, b in zip(plus, minus, strict=True)]


def _probe(grid):
    i, j, k = np.indices(grid.shape) / np.reshape(grid.shape, (3, 1, 1, 1))
    return np.cos(2 * np.pi * i) + 0.4 * np.sin(2 * np.pi * (i + j)) + 0.1 * np.cos(4 * np.pi * k)


def test_null_and_gauge_invariance(pair):
    system, _, scf = pair
    original = np.array(scf.kpoints[0].eigen.coefficients)
    constant = np.full(system.grid.shape, 0.3)
    null = periodic_linear_response(system, scf, local_potential=constant)
    assert null.iterations == 0
    assert not np.any(null.density_derivative) and not np.any(null.force_derivative)
    field = _probe(system.grid)
    a = periodic_linear_response(system, scf, local_potential=field)
    b = periodic_linear_response(system, scf, local_potential=field + 91.0)
    assert isinstance(a, PeriodicLinearResponse) and a.screened
    assert a.relative_residual < 1e-5 and a.occupied_overlap < 1e-13
    assert a.sampled_gap_hartree > 0.9 and abs(a.electron_count_derivative) < 1e-6
    assert np.linalg.norm(a.induced_potential) > 1e-2
    np.testing.assert_allclose(a.density_derivative, b.density_derivative, atol=2e-7)
    np.testing.assert_array_equal(original, scf.kpoints[0].eigen.coefficients)
    for field in (a.density_derivative, a.force_derivative, *a.orbital_derivatives):
        assert not field.flags.writeable


def test_independent_particle_against_complete_band_sum(pair):
    system, _, scf = pair
    basis = scf.kpoints[0].basis
    probe = _probe(system.grid)
    response = periodic_linear_response(system, scf, local_potential=probe, screened=False)
    assert not response.screened and not np.any(response.induced_potential)
    # Build the complete tiny matrix in the test only. Evaluate the independent
    # density through every empty state rather than using a linear solver.
    ground = (
        gth_local_potential_grid(system.pseudopotentials, basis, system.positions)
        + hartree_potential(scf.density, system.grid)
        + ProductionPBEExchangeCorrelation().evaluate(scf.density, system.grid).potential
    )
    op = PeriodicKohnShamOperator(
        basis, ground, PeriodicGTHNonlocalOperator(system.pseudopotentials, basis, system.positions)
    )
    active = np.asarray(basis.active_flat_indices)
    n = len(active)
    coefficients = np.zeros((n, system.grid.size), dtype=np.complex64)
    coefficients[:, active] = np.eye(n)
    applied = op.apply(mx.array(coefficients.reshape(n, *system.grid.shape)))
    matrix = np.asarray(applied, dtype=complex).reshape(n, -1)[:, active].T
    levels, vectors = np.linalg.eigh((matrix + matrix.conj().T) / 2)
    grid = np.zeros((n, system.grid.size), dtype=complex)
    grid[:, active] = vectors.T
    real = np.fft.ifftn(grid.reshape(n, *system.grid.shape), axes=(-3, -2, -1), norm="forward")
    real /= np.sqrt(basis.volume)
    overlaps = real[1:].reshape(n - 1, -1).conj() @ (real[0] * probe).ravel() * system.grid.dv
    derivative = np.einsum("n,nijk->ijk", overlaps / (levels[0] - levels[1:]), real[1:])
    expected = 4.0 * (real[0].conj() * derivative).real
    assert np.max(abs(expected)) > 1e-2
    np.testing.assert_allclose(response.density_derivative, expected, atol=2e-6, rtol=0)


def test_hartree_pbe_kernel_derivative_and_reciprocity(pair):
    system, _, scf = pair
    grid = system.grid
    probe = 0.01 * _probe(grid)
    other = np.roll(probe, 1, axis=0)
    change = _induced_potential(grid, scf.density, probe)
    cross = _induced_potential(grid, scf.density, other)
    assert np.vdot(probe, cross) == pytest.approx(np.vdot(other, change), abs=3e-6)
    xc = ProductionPBEExchangeCorrelation()

    def potential(h):
        rho = scf.density + mx.array(h * probe, dtype=mx.float32)
        return np.asarray(
            hartree_potential(rho, grid) + xc.evaluate(rho, grid).potential, dtype=float
        )

    for h in (0.01, 0.005):
        fd = (potential(h) - potential(-h)) / (2 * h)
        np.testing.assert_allclose(change, fd, atol=5e-5, rtol=0)


def test_screened_column_against_two_independent_step_sizes(pair):
    system, options, scf = pair
    direction = np.zeros_like(system.positions)
    direction[0, 0] = 1.0
    response = periodic_linear_response(system, scf, displacements=direction)
    assert response.force_derivative[0, 0] < -0.015
    combined = periodic_linear_response(
        system, scf, displacements=direction, local_potential=np.full(system.grid.shape, 1e30)
    )
    np.testing.assert_allclose(combined.force_derivative, response.force_derivative, atol=1e-7)
    np.testing.assert_allclose(response.force_derivative.sum(axis=0), 0, atol=2e-6)
    for h in (0.02, 0.01):
        dn, df = _finite_difference(system, options, direction, h)
        np.testing.assert_allclose(response.density_derivative, dn, atol=2e-5, rtol=0)
        np.testing.assert_allclose(response.force_derivative, df, atol=6e-5, rtol=0)
    bare = periodic_linear_response(system, scf, displacements=direction, screened=False)
    assert np.max(abs(bare.force_derivative - response.force_derivative)) > 1e-3


def test_silicon_with_several_bands_and_time_reversed_partners():
    cell = Cell(np.array([[0.0, 5.15, 5.15], [5.15, 0.0, 5.15], [5.15, 5.15, 0.0]]))
    system = PeriodicDFTSystem(cell, (15,) * 3, ((0.0,) * 3, (2.6, 2.515, 2.563)), _silicon_gth())
    options = _settings(
        [((t, t / 2, t / 3), w) for t, w in ((0, 0.4), (0.14, 0.3), (-0.14, 0.3))], cutoff=5.0
    )
    scf = run_periodic_scf(system, **options)
    assert len(scf.owned_kpoints) == 2 and len(scf.kpoints) == 3
    direction = np.array([[0.6, -0.4, 0.5], [-0.3, 0.2, 0.015]])
    gamma, plus, minus = scf.kpoints
    swapped = replace(
        scf,
        kpoints=(
            gamma,
            replace(plus, basis=minus.basis, eigen=minus.eigen),
            replace(minus, basis=plus.basis, eigen=plus.eigen),
        ),
    )
    with pytest.raises(ValueError, match="different k point"):
        periodic_linear_response(system, swapped, displacements=direction)
    response = periodic_linear_response(system, scf, displacements=direction)
    assert len(response.orbital_derivatives) == 3
    for x, point in zip(response.orbital_derivatives, scf.kpoints, strict=True):
        assert x.shape == (4, point.basis.active_count)
    assert response.sampled_gap_hartree > 0.05 and response.occupied_overlap < 1e-12
    dn, df = _finite_difference(system, options, direction, 0.005)
    assert np.max(abs(df)) > 0.2
    np.testing.assert_allclose(response.density_derivative, dn, atol=2e-4, rtol=0)
    np.testing.assert_allclose(response.force_derivative, df, atol=1.1e-3, rtol=0)


def test_ion_force_derivative_in_a_skew_cell():
    cell = Cell(np.array([[6.0, 0.0, 0.0], [0.5, 5.5, 0.0], [-1.1, 0.2, 6.2]]))
    x = np.array([[0.2, 0.1, 0.0], [1.8, 2.4, 1.0], [4.2, 1.3, 2.5]])
    d = np.array([[1.0, -0.4, 0.2], [-0.5, 0.4, 0.1], [0.3, 0.2, -0.6]])
    charges = (1.0, 2.0, 3.0)
    h = 1e-4
    tangent = _ewald_force_response(charges, x, cell, d)
    fd = (
        periodic_ewald_forces(charges, x + h * d, cell)
        - periodic_ewald_forces(charges, x - h * d, cell)
    ) / (2 * h)
    np.testing.assert_allclose(tangent, fd, atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        _ewald_force_response(charges, x, cell, np.ones_like(d)), 0, atol=1e-12
    )


def test_phase_and_invalid_state(pair):
    system, _, scf = pair
    probe = _probe(system.grid)
    point = scf.kpoints[0]
    e = point.eigen

    def substituted(factor):
        eigen = PeriodicEigenResult(
            e.eigenvalues,
            factor * e.coefficients,
            e.residuals,
            e.orthonormality_error,
            e.iterations,
            e.converged,
            e.subspace_size,
            e.restart_count,
            basis=point.basis,
        )
        p = replace(point, eigen=eigen)
        return replace(scf, kpoints=(p,), _owned_kpoints=(p,))

    a = periodic_linear_response(system, scf, local_potential=probe)
    b = periodic_linear_response(system, substituted(1j), local_potential=probe)
    np.testing.assert_allclose(a.density_derivative, b.density_derivative, atol=2e-7)
    np.testing.assert_allclose(1j * a.orbital_derivatives[0], b.orbital_derivatives[0], atol=2e-6)
    with pytest.raises(ValueError, match="orthonormal"):
        periodic_linear_response(system, substituted(2.0), local_potential=probe)
    for broken in (
        replace(scf, smearing_width_hartree=0.01),
        replace(scf, converged=False),
        replace(scf, system_fingerprint="unrelated"),
        replace(scf, _xc_functional_name="lda"),
        replace(scf, point_group_symmetry_reduced=True),
        replace(scf, kpoints=(replace(point, occupations=(1.9,)),)),
    ):
        with pytest.raises(ValueError):
            periodic_linear_response(system, broken, local_potential=probe)
    with pytest.raises(RuntimeError, match="converge"):
        periodic_linear_response(system, scf, local_potential=probe, max_iterations=1)


def test_bad_inputs_or_refused_admission_stop_before_the_solve(pair, monkeypatch):
    system, _, scf = pair
    for bad in (
        {},
        {"displacements": np.ones((1, 3))},
        {"displacements": np.zeros((2, 3), complex)},
        {"local_potential": np.full(system.grid.shape, np.nan)},
        {"local_potential": np.ones(system.grid.shape), "tolerance": True},
        {"displacements": np.ones((2, 3)), "max_iterations": 0},
    ):
        with pytest.raises(ValueError):
            periodic_linear_response(system, scf, **bad)

    def refuse(*, additional_bytes):
        assert additional_bytes > 0
        raise MemoryError("refused at entry")

    monkeypatch.setattr(_admission, "admit", refuse)
    with pytest.raises(MemoryError, match="refused at entry"):
        periodic_linear_response(system, scf, local_potential=np.ones(system.grid.shape))


def test_screened_reciprocity_and_superposition(pair):
    """The mixed energy derivatives from external potential and motion must agree."""
    system, _, scf = pair
    grid = system.grid
    x = np.indices(grid.shape)[0] / grid.shape[0]
    potential = np.sin(2 * np.pi * x)
    motion = np.zeros_like(system.positions)
    motion[0, 0] = 1.0
    first = periodic_linear_response(system, scf, local_potential=potential)
    second = periodic_linear_response(system, scf, displacements=motion)
    lhs = -np.vdot(first.force_derivative, motion)
    rhs = grid.dv * np.vdot(potential, second.density_derivative)
    assert abs(lhs) > 1e-2
    assert lhs == pytest.approx(rhs, abs=3e-6)
    both = periodic_linear_response(system, scf, local_potential=potential, displacements=motion)
    for key in ("density_derivative", "force_derivative", "induced_potential"):
        np.testing.assert_allclose(
            getattr(both, key), getattr(first, key) + getattr(second, key), atol=4e-6
        )


def test_orbital_diagnostics_reject_mismatched_inputs(pair):
    system, _, scf = pair
    point = scf.kpoints[0]
    field = _probe(system.grid)
    shifted = np.roll(np.asarray(scf.density), 1, axis=0).copy()
    for bad in (
        replace(scf, density=mx.array(shifted)),
        replace(scf, kpoints=(replace(point, reduced_kpoint=(0.2, 0.0, 0.0)),)),
        replace(scf, kpoints=(replace(point, weight=0.5),)),
        replace(scf, density_residual=1e-2),
        replace(scf, time_reversal_ownership=None),
    ):
        with pytest.raises(ValueError):
            periodic_linear_response(system, bad, local_potential=field)


def test_degenerate_zone_boundary_refuses_even_a_converged_scf():
    # A smooth local potential leaves the two lowest free-electron levels
    # indistinguishable at half a reciprocal lattice vector.
    he = PseudopotentialData(
        element="He",
        format=PseudopotentialFormat.GTH,
        valence_charge=2.0,
        gth_rloc=4.0,
        gth_coefficients=(0.0,),
        gth_local_only=True,
    )
    system = PeriodicDFTSystem((4.0,) * 3, (9,) * 3, ((0.0,) * 3,), he)
    scf = run_periodic_scf(system, **_settings([((0.5, 0.0, 0.0), 1.0)]))
    assert scf.converged
    with pytest.raises(ValueError, match="insulating gap"):
        periodic_linear_response(system, scf, local_potential=_probe(system.grid))


def test_rescaling_before_fp32_preserves_small_directions(pair):
    system, _, scf = pair
    field = _probe(system.grid)
    a = periodic_linear_response(system, scf, local_potential=field)
    b = periodic_linear_response(system, scf, local_potential=1e-60 * field)
    assert b.iterations > 0
    np.testing.assert_allclose(b.density_derivative / 1e-60, a.density_derivative, atol=1e-7)
    np.testing.assert_allclose(b.induced_potential / 1e-60, a.induced_potential, atol=1e-6)
    np.testing.assert_allclose(b.force_derivative / 1e-60, a.force_derivative, atol=1e-6)


def test_pressure_stop_after_gap_check_on_a_null_direction(pair, monkeypatch):
    from mlx_atomistic.dft import periodic_response

    system, _, scf = pair
    real_admit = _admission.admit

    def deny_refresh(*args, **kwargs):
        if kwargs.get("refresh"):
            raise MemoryError("pressure during response")
        return real_admit(*args, **kwargs)

    ticks = iter((0.0, 1.1))
    monkeypatch.setattr(periodic_response, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(_admission, "admit", deny_refresh)
    with pytest.raises(MemoryError, match="pressure during response"):
        periodic_linear_response(system, scf, local_potential=np.ones(system.grid.shape))
