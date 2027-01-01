"""Local pseudopotential phases must not retain a grid per ion."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.dft import (
    KPoint,
    KPointMesh,
    PeriodicDFTSystem,
    PeriodicEigenResult,
    PeriodicKPointResult,
    PeriodicSCFResult,
    PlaneWaveBasis,
    PseudopotentialData,
    PseudopotentialFormat,
    RadialGrid,
    RealSpaceGrid,
    gth_local_potential_grid,
    gth_local_reciprocal_coefficients,
    periodic_forces,
    periodic_gth_local_forces,
    periodic_scf_forces,
    periodic_upf_local_forces,
    run_periodic_scf,
    upf_local_potential_grid,
    upf_local_reciprocal_coefficients,
)
from mlx_atomistic.dft import _periodic_pseudopotential as shared
from mlx_atomistic.dft import _periodic_pseudopotential_runtime as runtime
from mlx_atomistic.dft import _periodic_scf_engine as engine
from tests.helpers.metal import metal_device


def _gth(c1=-6.25):
    return PseudopotentialData(
        element="Si",
        format=PseudopotentialFormat.GTH,
        valence_charge=4.0,
        gth_rloc=0.44,
        gth_coefficients=(c1,),
        gth_local_only=True,
    )


def _upf(gth):
    radii = np.linspace(0, 12, 481)
    return PseudopotentialData(
        element=gth.element,
        format=PseudopotentialFormat.UPF,
        valence_charge=gth.valence_charge,
        local_grid=RadialGrid(
            radii,
            gth.local_potential(radii),
            integration_weights=np.full(radii.shape, radii[1]),
        ),
    )


def _inputs(n=50, shape=(9, 8, 7)):
    grid = RealSpaceGrid(shape, (9, 8, 7))
    rng = np.random.default_rng(5)
    positions = rng.random((n, 3)) * [9, 8, 7]
    density = (0.02 + 0.004 * rng.random(shape)).astype(np.float32)
    return PlaneWaveBasis(grid, 2.0), positions, density


def _reference(basis, positions, density, gth):
    """Independent double-precision transform of the Gaussian and Coulomb terms."""
    vectors = np.asarray(basis.reciprocal_vectors, dtype=np.float64).reshape(-1, 3)
    g2 = np.sum(vectors**2, axis=1)
    rho = np.fft.fftn(density.astype(np.float64)).conj().ravel()
    coefficients = np.zeros(len(g2), dtype=np.complex128)
    forces = []
    for r, pseudo in zip(positions, gth, strict=True):
        a, q = pseudo.gth_rloc, pseudo.valence_charge
        (c1,) = pseudo.gth_coefficients
        gaussian = np.exp(-0.5 * a**2 * g2)
        factor = c1 * (2 * np.pi) ** 1.5 * a**3 * gaussian
        nz = g2 > 0
        factor[nz] -= 4 * np.pi * q * gaussian[nz] / g2[nz]
        factor[~nz] += 2 * np.pi * q * a**2
        local = np.exp(-1j * (vectors @ r)) * factor / basis.volume
        coefficients += local
        forces.append(np.real((1j * rho * local) @ vectors) * basis.grid.dv)
    return coefficients.reshape(basis.grid.shape), np.array(forces)


def _check_local(kind, monkeypatch):
    basis, positions, density = _inputs()
    left, right = _gth(), _gth(-3.25)
    gth = tuple(left if i % 3 else right for i in range(len(positions)))
    expected, reference = _reference(basis, positions, density, gth)
    if kind == "upf":
        u, v = _upf(left), _upf(right)
        per_ion = tuple(u if p is left else v for p in gth)
        coefficients, forces = upf_local_reciprocal_coefficients, periodic_upf_local_forces
    else:
        per_ion = gth
        coefficients, forces = gth_local_reciprocal_coefficients, periodic_gth_local_forces
    fill = shared._fill_ion_phases
    matmul = mx.matmul
    device = mx.default_device()
    widths = []
    products = []

    def record(centers, vectors, real, values):
        assert real.dtype == np.float64 and values.dtype == np.complex128
        assert real.shape == values.shape == (16, basis.grid.size)
        widths.append(len(centers))
        return fill(centers, vectors, real, values)

    def product(phases, kernel):
        assert mx.default_device() == device
        assert phases.dtype == kernel.dtype == mx.complex64
        products.append(phases.shape[0])
        return matmul(phases, kernel)

    monkeypatch.setattr(shared, "_fill_ion_phases", record)
    monkeypatch.setattr(mx, "matmul", product)
    observed = coefficients(per_ion, basis, positions)
    force = forces(mx.array(density), per_ion, basis, positions)
    assert products == [16, 1, 16, 16, 1]
    assert widths == products * 2
    assert observed.shape == basis.grid.shape and observed.dtype == mx.complex64
    assert force.shape == positions.shape and force.dtype == mx.float32
    np.testing.assert_allclose(observed, expected, rtol=2e-5, atol=2e-7)
    np.testing.assert_allclose(force, reference, rtol=3e-5, atol=2e-7)


@pytest.mark.parametrize("kind", ["gth", "upf"])
def test_mixed_species_local_phases_match_analytic_transform(kind, monkeypatch):
    _check_local(kind, monkeypatch)


@pytest.mark.parametrize("shape", [(91,), (5, 8, 7)])
def test_structure_factor_keeps_double_precision_and_grid_shape(shape):
    rng = np.random.default_rng(81)
    vectors = rng.normal(size=(*shape, 3))
    centers = rng.uniform(-100, 100, (65, 3))
    exact = np.exp(-1j * np.einsum("...d,id->i...", vectors, centers)).sum(axis=0)
    actual = shared._periodic_structure_factor(vectors, centers)
    assert actual.dtype == np.complex128 and actual.shape == shape
    np.testing.assert_allclose(actual, exact, rtol=1e-13, atol=2e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["gth", "upf"])
def test_metal_local_phase_groups(kind, monkeypatch):
    with metal_device(monkeypatch):
        old = mx.set_cache_limit(64 << 20)
        try:
            _check_local(kind, monkeypatch)
            assert mx.default_device() == mx.gpu
        finally:
            mx.set_cache_limit(old)


@pytest.mark.parametrize("unique", [False, True])
def test_pending_phase_rows_are_bounded_across_species(monkeypatch, unique):
    basis, positions, density = _inputs(n=33)
    per_ion = tuple(_gth(-6.0 + 0.01 * i) for i in range(33)) if unique else _gth()
    matmul, evaluate = mx.matmul, mx.eval
    pending = 0
    batches = []

    def product(phases, kernel):
        nonlocal pending
        assert phases.dtype == mx.complex64 and kernel.shape == (basis.grid.size, 3)
        pending += phases.shape[0]
        assert pending <= 16
        return matmul(phases, kernel)

    def materialize(*arrays):
        nonlocal pending
        evaluate(*arrays)
        if pending:
            assert all(a.ndim == 2 and a.shape[1] == 3 for a in arrays)
            batches.append(pending)
            pending = 0

    monkeypatch.setattr(mx, "matmul", product)
    monkeypatch.setattr(mx, "eval", materialize)
    periodic_gth_local_forces(mx.array(density), per_ion, basis, positions)
    assert batches == [16, 16, 1]


def test_more_ions_do_not_retain_previous_force_phase_matrices():
    def peak(n):
        basis, centers, density = _inputs(n=n, shape=(16, 16, 16))
        values = mx.array(density)
        mx.eval(values, basis.reciprocal_vectors)
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        result = periodic_gth_local_forces(values, _gth(), basis, centers)
        assert result.shape == (n, 3)
        return mx.get_peak_memory() - before

    small, large = peak(17), peak(65)
    if small <= 0 and large <= 0:
        pytest.skip("MLX allocator counters are unavailable")
    # The extra 48 ions may retain force rows but not even one more full phase slab.
    assert large - small < 8 * 16 * 16**3


def test_admitted_dispatch_preserves_validation_and_avoids_nested_requests(monkeypatch):
    basis, centers, density = _inputs(n=33)
    per_ion = (_gth(),) * len(centers)
    expected = periodic_gth_local_forces(density, per_ion, basis, centers)
    potential = gth_local_potential_grid(per_ion, basis, centers)
    monkeypatch.setattr(_admission, "admit", lambda **_: pytest.fail("second request"))
    actual = runtime._periodic_local_forces(density, per_ion, basis, centers)
    grid = runtime._periodic_local_potential_grid(per_ion, basis, centers)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(grid, potential)
    with pytest.raises(ValueError, match="density shape"):
        runtime._periodic_local_forces(density[0], per_ion, basis, centers)
    with pytest.raises(ValueError, match="finite"):
        runtime._periodic_local_forces(density * np.nan, per_ion, basis, centers)
    with pytest.raises(ValueError, match="ion count"):
        runtime._periodic_local_forces(density, per_ion[:-1], basis, centers)


@pytest.mark.parametrize("kind", ["gth", "upf"])
def test_public_local_calls_refuse_before_grid_access(kind, monkeypatch):
    basis, centers, density = _inputs()
    pseudo = _gth() if kind == "gth" else _upf(_gth())
    operators = (
        (gth_local_reciprocal_coefficients, gth_local_potential_grid, periodic_gth_local_forces)
        if kind == "gth"
        else (
            upf_local_reciprocal_coefficients,
            upf_local_potential_grid,
            periodic_upf_local_forces,
        )
    )
    requests = []

    def deny(*, additional_bytes):
        requests.append(additional_bytes)
        raise MemoryError("local preflight")

    def forbid(*args):
        pytest.fail("read a reciprocal grid before admission")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(PlaneWaveBasis, "reciprocal_vectors", property(forbid))
    for function in operators[:2]:
        with pytest.raises(MemoryError, match="local preflight"):
            function(pseudo, basis, centers)
    with pytest.raises(MemoryError, match="local preflight"):
        operators[2](density, pseudo, basis, centers)
    per_ion = (pseudo,) * len(centers)
    setup = shared._local_workspace_bytes(basis.grid, per_ion)
    force = shared._local_workspace_bytes(basis.grid, per_ion, forces=True)
    assert requests == [setup, setup, force]
    assert setup >= 24 * 16 * basis.grid.size
    assert force >= 40 * 16 * basis.grid.size
    # Once the slab is full, extra ions only need coordinate and force storage.
    for forces in (False, True):
        before = shared._local_workspace_bytes(basis.grid, per_ion[:16], forces=forces)
        after = shared._local_workspace_bytes(basis.grid, per_ion, forces=forces)
        assert 0 <= after - before < 512 * (len(per_ion) - 16)


def test_scf_and_force_preflight_include_local_scratch(monkeypatch):
    basis, centers, _ = _inputs(n=17)
    system = PeriodicDFTSystem(basis.grid.cell, basis.grid.shape, centers, _gth())
    eigen = PeriodicEigenResult(
        mx.zeros(1),
        mx.zeros((1, *basis.grid.shape)),
        mx.zeros(1),
        0.0,
        1,
        True,
        1,
        0,
        basis=basis,
    )
    result = PeriodicSCFResult(
        converged=True,
        status="converged",
        iterations=1,
        total_energy=0.0,
        electron_count=system.electron_count,
        density_residual=0.0,
        energy_delta=0.0,
        density=mx.full(system.grid.shape, system.electron_count / system.grid.volume),
        kpoints=(PeriodicKPointResult((0.0, 0.0, 0.0), 1.0, basis, eigen),),
        energy_by_term={},
        history=(),
        timings={},
        system_fingerprint=system.fingerprint,
    )
    requests = []

    def deny(*, additional_bytes):
        requests.append(additional_bytes)
        raise MemoryError("phase budget")

    def forbid(*args, **kwargs):
        pytest.fail("ran numerical setup before admission")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(engine, "_get_or_build_fixed_cell_plan", forbid)
    monkeypatch.setattr(periodic_forces, "_validated_real_density_array", forbid)
    mesh = KPointMesh([KPoint((0.0, 0.0, 0.0), coordinate_system="reduced")])
    with pytest.raises(MemoryError, match="phase budget"):
        run_periodic_scf(system, cutoff_hartree=2.0, kpoint_mesh=mesh)
    with pytest.raises(MemoryError, match="phase budget"):
        periodic_scf_forces(system, result)
    assert len(requests) == 2
    assert requests[0] >= shared._local_workspace_bytes(
        system.grid, system.pseudopotentials, cache_species=True
    )
    assert requests[1] >= shared._local_workspace_bytes(
        system.grid, system.pseudopotentials, forces=True
    )
