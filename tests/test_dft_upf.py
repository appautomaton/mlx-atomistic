from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from math import pi, sqrt

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.dft.periodic_upf as periodic_upf
from mlx_atomistic.benchmarks._reference_inputs import resolve_reference_input
from mlx_atomistic.dft import (
    BandPath,
    KPoint,
    KPointMesh,
    NonlocalProjectorData,
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicKohnShamOperator,
    PeriodicSCFConfig,
    PeriodicUPFNonlocalOperator,
    PlaneWaveBasis,
    PseudopotentialData,
    PseudopotentialFormat,
    RadialGrid,
    RealSpaceGrid,
    RuntimeObserver,
    gth_local_reciprocal_coefficients,
    periodic_analytic_stress,
    periodic_finite_difference_stress,
    periodic_gth_local_forces,
    periodic_scf_calculation_contract,
    periodic_scf_forces,
    periodic_upf_local_forces,
    read_upf,
    run_periodic_band_structure,
    run_periodic_scf,
    upf_local_potential_grid,
    upf_local_reciprocal_coefficients,
)
from mlx_atomistic.dft._compact import _CompactBatch
from mlx_atomistic.dft._periodic_artifact_contracts import (
    _single_pseudopotential_payload,
)
from mlx_atomistic.dft._pseudopotential_identity import _pseudopotential_fingerprint


def _upf_text(*, dij: str = "2.0 0.4 0.4 4.0", weights: str = "0.01 0.09 0.9") -> str:
    return f"""<UPF version="2.0.1">
<PP_HEADER element="Mg" z_valence="2" pseudo_type="NC"
 relativistic="scalar" is_ultrasoft="F" is_paw="F" has_so="F"
 core_correction="F" functional="PBE"/>
<PP_MESH>
  <PP_R>0.01 0.1 1.0</PP_R>
  <PP_RAB>{weights}</PP_RAB>
</PP_MESH>
<PP_LOCAL>-2.0 -1.0 -0.2</PP_LOCAL>
<PP_NONLOCAL>
  <PP_BETA.1 index="1" angular_momentum="0" cutoff_radius="0.8">
    0.0 0.2 0.0
  </PP_BETA.1>
  <PP_BETA.2 index="2" angular_momentum="1" cutoff_radius="0.9">
    0.0 0.3 0.0
  </PP_BETA.2>
  <PP_DIJ>{dij}</PP_DIJ>
</PP_NONLOCAL>
</UPF>
"""


def test_upf_parser_preserves_radial_quadrature_and_full_dij(tmp_path):
    source = tmp_path / "Mg.nc.UPF"
    source.write_text(_upf_text())

    pseudo = read_upf(source)

    assert pseudo.format == PseudopotentialFormat.UPF
    assert pseudo.periodic_upf_compatible is True
    np.testing.assert_allclose(
        pseudo.local_grid.integration_weights,
        (0.01, 0.09, 0.9),
    )
    assert pseudo.nonlocal_coupling_matrix == ((1.0, 0.2), (0.2, 2.0))
    assert pseudo.nonlocal_projectors[0].coefficients == (1.0, 0.2)
    assert pseudo.nonlocal_projectors[1].coefficients == (0.2, 2.0)
    assert pseudo.nonlocal_projectors[0].coupling == pytest.approx(1.0)
    assert pseudo.nonlocal_projectors[1].coupling == pytest.approx(2.0)
    assert all(
        projector.metadata["radial_representation"] == "r_beta"
        for projector in pseudo.nonlocal_projectors
    )


@pytest.mark.parametrize(
    ("old", "new"),
    (
        ('pseudo_type="NC"', 'pseudo_type="US"'),
        ('relativistic="scalar"', 'relativistic="full"'),
        ('has_so="F"', 'has_so="T"'),
        ('core_correction="F"', 'core_correction="T"'),
    ),
)
def test_upf_periodic_boundary_rejects_unsupported_physics(tmp_path, old, new):
    source = tmp_path / "unsupported.UPF"
    source.write_text(_upf_text().replace(old, new))

    assert read_upf(source).periodic_upf_compatible is False


@pytest.mark.parametrize(
    ("dij", "message"),
    (
        ("2.0 0.4 4.0", "size must match"),
        ("2.0 0.3 0.4 4.0", "finite and symmetric"),
    ),
)
def test_upf_parser_rejects_invalid_dij(tmp_path, dij, message):
    source = tmp_path / "invalid-dij.UPF"
    source.write_text(_upf_text(dij=dij))

    with pytest.raises(ValueError, match=message):
        read_upf(source)


def test_upf_parser_rejects_mismatched_radial_quadrature(tmp_path):
    source = tmp_path / "invalid-grid.UPF"
    source.write_text(_upf_text(weights="0.01 0.99"))

    with pytest.raises(ValueError, match="sizes do not match"):
        read_upf(source)


def test_upf_parser_rejects_ambiguous_projector_order(tmp_path):
    source = tmp_path / "duplicate-projector.UPF"
    source.write_text(_upf_text().replace('PP_BETA.1 index="1"', 'PP_BETA.1 index="2"'))

    with pytest.raises(ValueError, match="unique and contiguous"):
        read_upf(source)


def _matched_gth_and_numerical_upf():
    gth = PseudopotentialData(
        element="Si",
        format=PseudopotentialFormat.GTH,
        valence_charge=4.0,
        gth_rloc=0.44,
        gth_coefficients=(-6.26928833,),
    )
    radii = np.linspace(0.0, 12.0, 6001, dtype=np.float64)
    spacing = float(radii[1] - radii[0])
    upf = PseudopotentialData(
        element="Si",
        format=PseudopotentialFormat.UPF,
        valence_charge=4.0,
        local_grid=RadialGrid(
            radii,
            gth.local_potential(radii),
            integration_weights=np.full(radii.shape, spacing),
        ),
    )
    return gth, upf


def _synthetic_periodic_upf() -> PseudopotentialData:
    _gth, local_upf = _matched_gth_and_numerical_upf()
    radii = local_upf.local_grid.radii

    def projector(l_value: int, alpha: float) -> NonlocalProjectorData:
        return NonlocalProjectorData(
            angular_momentum=l_value,
            values=tuple(radii ** (l_value + 1) * np.exp(-alpha * radii**2)),
            radial_grid=local_upf.local_grid,
            metadata={"radial_representation": "r_beta"},
        )

    return replace(
        local_upf,
        nonlocal_projectors=(
            projector(0, 0.65),
            projector(0, 1.10),
            projector(1, 0.80),
            projector(2, 0.95),
        ),
        nonlocal_coupling_matrix=(
            (1.20, -0.15, 0.0, 0.0),
            (-0.15, 0.85, 0.0, 0.0),
            (0.0, 0.0, 0.70, 0.0),
            (0.0, 0.0, 0.0, 0.45),
        ),
        metadata={
            "version": "synthetic-test-v1",
            "pseudo_type": "NC",
            "relativistic": "scalar",
            "functional": "PBE",
            "is_ultrasoft": False,
            "is_paw": False,
            "has_so": False,
            "core_correction": False,
        },
    )


def test_periodic_upf_local_transform_matches_qe_gth_oracle():
    gth, upf = _matched_gth_and_numerical_upf()
    grid = RealSpaceGrid((8, 8, 8), (8.0, 8.0, 8.0))
    basis = PlaneWaveBasis(grid, 4.0)
    position = ((1.1, 2.2, 3.3),)

    expected = np.asarray(
        gth_local_reciprocal_coefficients(gth, basis, position)
    )
    observed = np.asarray(
        upf_local_reciprocal_coefficients(upf, basis, position)
    )
    potential = np.asarray(upf_local_potential_grid(upf, basis, position))

    np.testing.assert_allclose(observed, expected, rtol=2.0e-5, atol=2.0e-7)
    assert np.isfinite(potential).all()


def test_periodic_upf_local_force_matches_qe_gth_oracle(monkeypatch):
    periodic_upf._clear_upf_spline_cache()
    gth, upf = _matched_gth_and_numerical_upf()
    grid = RealSpaceGrid((8, 8, 8), (8.0, 8.0, 8.0))
    basis = PlaneWaveBasis(grid, 4.0)
    positions = ((1.1, 2.2, 3.3), (5.0, 4.0, 2.0))
    coordinates = np.asarray(grid.coordinates())
    density = (
        0.02
        + 0.004 * np.cos(2.0 * np.pi * coordinates[..., 0] / 8.0)
        + 0.003 * np.sin(2.0 * np.pi * coordinates[..., 1] / 8.0)
    ).astype(np.float32)
    transform = periodic_upf._upf_local_short_range_radial_transform
    transform_calls = 0

    def observed_transform(*args, **kwargs):
        nonlocal transform_calls
        transform_calls += 1
        return transform(*args, **kwargs)

    monkeypatch.setattr(
        periodic_upf,
        "_upf_local_short_range_radial_transform",
        observed_transform,
    )

    expected = np.asarray(
        periodic_gth_local_forces(density, gth, basis, positions)
    )
    observed = np.asarray(
        periodic_upf_local_forces(density, upf, basis, positions)
    )

    np.testing.assert_allclose(observed, expected, rtol=3.0e-5, atol=2.0e-7)
    assert transform_calls == 1


def test_periodic_upf_identity_is_content_bound_and_path_independent(tmp_path):
    first_path = tmp_path / "first.UPF"
    second_path = tmp_path / "nested" / "second.UPF"
    changed_path = tmp_path / "changed.UPF"
    second_path.parent.mkdir()
    first_path.write_text(_upf_text())
    second_path.write_text(_upf_text())
    changed_path.write_text(_upf_text(dij="2.0 0.6 0.6 4.0"))

    def system(path):
        return PeriodicDFTSystem(
            (8.0, 8.0, 8.0),
            (8, 8, 8),
            ((1.0, 2.0, 3.0),),
            read_upf(path),
        )

    assert system(first_path).fingerprint == system(second_path).fingerprint
    assert system(first_path).fingerprint != system(changed_path).fingerprint


@pytest.mark.parametrize("angular_momentum", (0, 1, 2, 3))
def test_upf_nonlocal_radial_transform_matches_analytic_oracle(
    angular_momentum,
):
    alpha = 0.73
    radii = np.linspace(0.0, 12.0, 12001, dtype=np.float64)
    spacing = float(radii[1] - radii[0])
    stored_beta = radii ** (angular_momentum + 1) * np.exp(-alpha * radii**2)
    projector = NonlocalProjectorData(
        angular_momentum=angular_momentum,
        values=tuple(stored_beta),
        radial_grid=RadialGrid(
            radii,
            np.zeros_like(radii),
            integration_weights=np.full(radii.shape, spacing),
        ),
    )
    q = np.asarray((0.0, 0.37, 1.25), dtype=np.float64)
    volume = 91.0

    observed = periodic_upf._upf_projector_radial_transform(
        projector,
        q,
        volume=volume,
    )
    expected = (
        4.0
        * pi
        / sqrt(volume)
        * sqrt(pi)
        * q**angular_momentum
        / (2.0 ** (angular_momentum + 2) * alpha ** (angular_momentum + 1.5))
        * np.exp(-(q**2) / (4.0 * alpha))
    )

    np.testing.assert_allclose(observed, expected, rtol=2.0e-11, atol=2.0e-12)


def test_upf_radial_spline_table_matches_simpson_oracle_across_spdf_and_caches(
    monkeypatch,
):
    periodic_upf._clear_upf_spline_cache()
    _gth, local_upf = _matched_gth_and_numerical_upf()
    radii = local_upf.local_grid.radii
    projectors = tuple(
        NonlocalProjectorData(
            angular_momentum=l_value,
            values=tuple(radii ** (l_value + 1) * np.exp(-0.75 * radii**2)),
            radial_grid=local_upf.local_grid,
            metadata={"radial_representation": "r_beta"},
        )
        for l_value in (0, 1, 2, 3)
    )
    pseudo = replace(
        local_upf,
        nonlocal_projectors=projectors,
        nonlocal_coupling_matrix=tuple(
            tuple(0.8 if i == j else 0.0 for j in range(4)) for i in range(4)
        ),
        metadata={
            "version": "synthetic-spdf-v1",
            "pseudo_type": "NC",
            "relativistic": "scalar",
            "functional": "PBE",
            "is_ultrasoft": False,
            "is_paw": False,
            "has_so": False,
            "core_correction": False,
        },
    )
    assert pseudo.periodic_upf_compatible is True
    calls: list[int] = []
    original_spherical_jn = periodic_upf.spherical_jn

    def counted_spherical_jn(angular_momentum, values):
        calls.append(angular_momentum)
        return original_spherical_jn(angular_momentum, values)

    monkeypatch.setattr(periodic_upf, "spherical_jn", counted_spherical_jn)
    grid = RealSpaceGrid((8, 8, 8), (8.0, 8.0, 8.0))
    basis_a = PlaneWaveBasis.from_reduced_kpoint(grid, 4.0, (0.0, 0.0, 0.0))
    basis_b = PlaneWaveBasis.from_reduced_kpoint(grid, 4.0, (0.25, 0.125, -0.25))

    op_a = PeriodicUPFNonlocalOperator(pseudo, basis_a, ((1.0, 2.0, 3.0),))
    first_build_calls = list(calls)
    op_b = PeriodicUPFNonlocalOperator(pseudo, basis_b, ((1.0, 2.0, 3.0),))
    assert set(first_build_calls) == {0, 1, 2, 3}
    assert len(calls) == len(first_build_calls)

    # Verify float64 and float32 parity against direct Simpson oracles across s, p, d, f.
    q_test = np.linspace(0.0, 7.5, 509, dtype=np.float64)
    table = periodic_upf._get_upf_radial_spline_table(
        pseudo,
        7.5,
        need_local=True,
        need_nonlocal=True,
    )
    local_spline = table.evaluate_local_np(q_test, volume=grid.volume)
    local_oracle = periodic_upf._upf_local_radial_transform(
        pseudo,
        q_test,
        volume=grid.volume,
    )
    np.testing.assert_allclose(local_spline, local_oracle, atol=1.0e-8, rtol=1.0e-8)

    proj_spline = table.evaluate_projectors_np(q_test, volume=grid.volume)
    proj_oracle = periodic_upf._upf_projector_radial_transforms(
        projectors,
        q_test,
        volume=grid.volume,
    )
    for observed_p, expected_p in zip(proj_spline, proj_oracle, strict=True):
        np.testing.assert_allclose(observed_p, expected_p, atol=1.0e-8, rtol=1.0e-8)

    # Verify MLX evaluation and reverse-mode AD at q = 0 produce zero NaNs.
    q_mx = mx.array(q_test.astype(np.float32))
    proj_mx = table.evaluate_projectors_mx(q_mx, mx.array(grid.volume, dtype=mx.float32))
    local_mx = table.evaluate_local_mx(q_mx * q_mx, mx.array(grid.volume, dtype=mx.float32))
    mx.eval(proj_mx, local_mx)
    np.testing.assert_allclose(
        np.asarray(proj_mx, dtype=np.float64),
        np.asarray(proj_oracle, dtype=np.float64),
        atol=5.0e-7,
        rtol=5.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(local_mx, dtype=np.float64),
        local_oracle,
        atol=5.0e-7,
        rtol=5.0e-6,
    )
    grad_local = mx.grad(
        lambda g2: mx.sum(table.evaluate_local_mx(g2, mx.array(grid.volume, dtype=mx.float32)))
    )(mx.array([0.0, 0.25, 4.0], dtype=mx.float32))
    grad_proj = mx.grad(
        lambda q: mx.sum(table.evaluate_projectors_mx(q, mx.array(grid.volume, dtype=mx.float32)))
    )(mx.array([0.0, 0.5, 2.0], dtype=mx.float32))
    mx.eval(grad_local, grad_proj)
    assert np.isfinite(np.asarray(grad_local)).all()
    assert np.isfinite(np.asarray(grad_proj)).all()

    # Requesting a larger q_max automatically grows the cached spline table.
    grown = periodic_upf._get_upf_radial_spline_table(
        pseudo,
        table.q_max + 2.0,
        need_nonlocal=True,
    )
    assert grown.q_max >= table.q_max + 2.0
    assert len(calls) > len(first_build_calls)
    op_a.close()
    op_b.close()


def test_periodic_upf_nonlocal_is_hermitian_and_preserves_full_dij():
    grid = RealSpaceGrid((8, 8, 8), (8.0, 8.0, 8.0))
    basis = PlaneWaveBasis.from_reduced_kpoint(grid, 4.0, (0.25, 0.125, -0.25))
    pseudo = _synthetic_periodic_upf()
    operator = PeriodicUPFNonlocalOperator(pseudo, basis, ((1.0, 2.0, 3.0),))
    rng = np.random.default_rng(72)
    left = basis.normalize(
        mx.array(
            (rng.normal(size=grid.shape) + 1j * rng.normal(size=grid.shape)).astype(
                np.complex64
            )
        )
    )
    right = basis.normalize(
        mx.array(
            (rng.normal(size=grid.shape) + 1j * rng.normal(size=grid.shape)).astype(
                np.complex64
            )
        )
    )

    left_right = mx.sum(mx.conjugate(left) * operator.apply(right))
    right_left = mx.sum(mx.conjugate(right) * operator.apply(left))
    expected_coupling = np.zeros((10, 10), dtype=np.float32)
    expected_coupling[:2, :2] = ((1.20, -0.15), (-0.15, 0.85))
    expected_coupling[2:5, 2:5] = np.eye(3, dtype=np.float32) * 0.70
    expected_coupling[5:, 5:] = np.eye(5, dtype=np.float32) * 0.45

    np.testing.assert_allclose(
        np.asarray(left_right),
        np.asarray(mx.conjugate(right_left)),
        atol=2.0e-5,
    )
    np.testing.assert_allclose(
        np.asarray(operator._flattened_coupling),
        expected_coupling,
        atol=1.0e-7,
    )
    assert operator.to_dict()["angular_projector_count_per_ion"] == 10


def test_periodic_upf_nonlocal_forces_match_fixed_orbital_derivative():
    grid = RealSpaceGrid((8, 8, 8), (8.0, 8.0, 8.0))
    basis = PlaneWaveBasis.from_reduced_kpoint(grid, 4.0, (0.25, 0.125, -0.25))
    pseudo = _synthetic_periodic_upf()
    position = np.asarray(((1.0, 2.0, 3.0),), dtype=np.float64)
    rng = np.random.default_rng(81)
    trial = rng.normal(size=(2, *grid.shape)) + 1j * rng.normal(
        size=(2, *grid.shape)
    )
    orbitals = basis.orthonormalize(mx.array(trial.astype(np.complex64)))
    occupations = (2.0, 0.75)

    observed = np.asarray(
        PeriodicUPFNonlocalOperator(pseudo, basis, position).forces(
            orbitals,
            occupations=occupations,
        )
    )
    reference = np.zeros_like(position)
    displacement = 2.0e-3
    for axis in range(3):
        plus = position.copy()
        minus = position.copy()
        plus[0, axis] += displacement
        minus[0, axis] -= displacement
        energy_plus = float(
            PeriodicUPFNonlocalOperator(pseudo, basis, plus).energy(
                orbitals,
                occupations=occupations,
            )
        )
        energy_minus = float(
            PeriodicUPFNonlocalOperator(pseudo, basis, minus).energy(
                orbitals,
                occupations=occupations,
            )
        )
        reference[0, axis] = -(energy_plus - energy_minus) / (2.0 * displacement)

    np.testing.assert_allclose(observed, reference, atol=8.0e-5, rtol=5.0e-4)


def test_periodic_upf_nonlocal_uses_shared_kpoint_batch_path(monkeypatch):
    grid = RealSpaceGrid((8, 8, 8), (8.0, 8.0, 8.0))
    bases = (
        PlaneWaveBasis.from_reduced_kpoint(grid, 3.0, (0.0, 0.0, 0.0)),
        PlaneWaveBasis.from_reduced_kpoint(grid, 3.0, (0.25, 0.0, 0.0)),
    )
    pseudo = _synthetic_periodic_upf()
    rng = np.random.default_rng(91)
    states = tuple(
        basis._state_from_compact(
            mx.array(
                (
                    rng.normal(size=(2, basis.active_count))
                    + 1j * rng.normal(size=(2, basis.active_count))
                ).astype(np.complex64)
            )
        )
        for basis in bases
    )
    nonlocal_operators = tuple(
        PeriodicUPFNonlocalOperator(pseudo, basis, ((1.0, 2.0, 3.0),))
        for basis in bases
    )
    potential = mx.full(grid.shape, 0.2, dtype=mx.float32)
    operators = tuple(
        PeriodicKohnShamOperator(basis, potential, nonlocal_operator)
        for basis, nonlocal_operator in zip(bases, nonlocal_operators, strict=True)
    )
    expected = tuple(
        operator._apply_compact(state)
        for operator, state in zip(operators, states, strict=True)
    )
    matmul_calls = 0
    original_matmul = mx.matmul

    def counted_matmul(*args, **kwargs):
        nonlocal matmul_calls
        matmul_calls += 1
        return original_matmul(*args, **kwargs)

    monkeypatch.setattr(mx, "matmul", counted_matmul)
    outcome = PeriodicKohnShamOperator._apply_compact_batch(
        operators,
        states,
        prepared_batch=_CompactBatch.from_states(states),
    )

    assert not outcome.failures
    assert matmul_calls == 3
    for index, reference in enumerate(expected):
        np.testing.assert_allclose(
            np.asarray(outcome.action_for(index).values),
            np.asarray(reference.values),
            atol=3.0e-6,
        )


def test_periodic_upf_nonlocal_rejects_cross_angular_dij():
    pseudo = replace(
        _synthetic_periodic_upf(),
        nonlocal_coupling_matrix=(
            (1.20, -0.15, 0.10, 0.0),
            (-0.15, 0.85, 0.0, 0.0),
            (0.10, 0.0, 0.70, 0.0),
            (0.0, 0.0, 0.0, 0.45),
        ),
    )
    grid = RealSpaceGrid((6, 6, 6), (6.0, 6.0, 6.0))

    with pytest.raises(ValueError, match="cannot couple different angular"):
        PeriodicUPFNonlocalOperator(
            pseudo,
            PlaneWaveBasis(grid, 2.0),
            ((1.0, 2.0, 3.0),),
        )


def test_periodic_upf_executes_through_scf_and_records_projector_work():
    pseudo = _synthetic_periodic_upf()
    system = PeriodicDFTSystem(
        (6.0, 6.0, 6.0),
        (6, 6, 6),
        ((3.0, 3.0, 3.0),),
        pseudo,
    )
    mesh = KPointMesh(
        [KPoint((0.0, 0.0, 0.0), coordinate_system="reduced")]
    )
    observer = RuntimeObserver(detail_events=False)

    result = run_periodic_scf(
        system,
        cutoff_hartree=2.0,
        kpoint_mesh=mesh,
        n_bands=2,
        config=PeriodicSCFConfig(
            max_iterations=2,
            min_iterations=2,
            density_tolerance=1.0e6,
            energy_tolerance=1.0e6,
            orbital_tolerance=1.0e6,
            mixer="linear",
            davidson=PeriodicDavidsonConfig(
                max_iterations=12,
                tolerance=5.0e-3,
                max_subspace_size=12,
            ),
        ),
        observer=observer,
    )

    assert result.system_fingerprint == system.fingerprint
    assert result.converged
    assert np.isfinite(result.total_energy)
    work = observer.snapshot()["work_counters"]
    assert work["projector_elements_generated"] > 0
    assert work["projector_traffic_elements"] > 0
    forces = periodic_scf_forces(system, result)
    assert np.isfinite(np.asarray(forces.forces)).all()
    assert forces.provenance["pseudopotential_format"] == "upf"
    assert set(forces.to_dict()["force_by_term_hartree_per_bohr"]) == {
        "local_upf",
        "nonlocal_upf",
        "ion_ewald",
    }
    bands = run_periodic_band_structure(
        system,
        result,
        BandPath(
            [KPoint((0.0, 0.0, 0.0), coordinate_system="reduced")]
        ),
        n_bands=2,
        config=PeriodicDavidsonConfig(
            max_iterations=12,
            tolerance=5.0e-3,
            max_subspace_size=12,
        ),
    )
    assert np.isfinite(np.asarray(bands.eigenvalues)).all()


@pytest.mark.data
def test_qe_oncv_silicon_executes_periodic_upf_scf():
    source = resolve_reference_input("qe/7.5/Si_ONCV_PBE-1.1.upf")
    assert sha256(source.read_bytes()).hexdigest() == (
        "d66fa1bb73367f9a2fc34286ecd0876fa1c8c79b25f3b12b30b5b8dc2164148c"
    )
    pseudo = read_upf(source)
    assert pseudo.periodic_upf_compatible
    system = PeriodicDFTSystem(
        (10.26, 10.26, 10.26),
        (16, 16, 16),
        ((0.0, 0.0, 0.0), (5.13, 5.13, 5.13)),
        pseudo,
    )
    mesh = KPointMesh(
        [KPoint((0.0, 0.0, 0.0), coordinate_system="reduced")]
    )
    observer = RuntimeObserver(detail_events=False)

    result = run_periodic_scf(
        system,
        cutoff_hartree=4.0,
        kpoint_mesh=mesh,
        n_bands=4,
        config=PeriodicSCFConfig(
            max_iterations=1,
            min_iterations=1,
            density_tolerance=1.0,
            energy_tolerance=1.0,
            orbital_tolerance=1.0,
            mixer="linear",
            davidson=PeriodicDavidsonConfig(
                max_iterations=12,
                tolerance=5.0e-3,
                max_subspace_size=16,
            ),
        ),
        observer=observer,
    )

    assert result.system_fingerprint == system.fingerprint
    assert np.isfinite(result.total_energy)
    assert observer.snapshot()["work_counters"]["projector_elements_generated"] > 0


def test_periodic_scf_rejects_mixed_pseudopotential_formats_before_execution():
    upf = _synthetic_periodic_upf()
    gth, _local_upf = _matched_gth_and_numerical_upf()
    system = PeriodicDFTSystem(
        (6.0, 6.0, 6.0),
        (6, 6, 6),
        ((2.0, 3.0, 3.0), (4.0, 3.0, 3.0)),
        pseudopotentials=(upf, gth),
    )
    mesh = KPointMesh(
        [KPoint((0.0, 0.0, 0.0), coordinate_system="reduced")]
    )

    with pytest.raises(ValueError, match="one pseudopotential format"):
        run_periodic_scf(
            system,
            cutoff_hartree=2.0,
            kpoint_mesh=mesh,
            n_bands=4,
            config=PeriodicSCFConfig(max_iterations=1),
        )


def test_periodic_upf_analytic_and_fd_stress_agree_and_reject_unsupported_upf():
    from mlx_atomistic.core import Cell
    from mlx_atomistic.dft import PeriodicStressConfig

    pseudo = _synthetic_periodic_upf()
    cell = Cell.triclinic(
        (
            (6.0, 0.0, 0.0),
            (0.5, 5.8, 0.0),
            (0.2, 0.4, 6.2),
        )
    )
    positions = np.asarray(((0.2, 0.3, 0.4),), dtype=np.float64) @ np.asarray(
        cell.matrix, dtype=np.float64
    )
    system = PeriodicDFTSystem(cell, (6, 6, 6), positions, pseudo)
    mesh = KPointMesh(
        [KPoint((0.0, 0.0, 0.0), coordinate_system="reduced")]
    )
    scf_config = PeriodicSCFConfig(
        max_iterations=30,
        density_tolerance=2.0e-4,
        energy_tolerance=2.0e-5,
        orbital_tolerance=2.0e-4,
    )
    fd = periodic_finite_difference_stress(
        system,
        cutoff_hartree=2.0,
        kpoint_mesh=mesh,
        n_bands=2,
        config=PeriodicStressConfig(mode="symmetric"),
        scf_config=scf_config,
    )
    analytic = periodic_analytic_stress(
        system,
        cutoff_hartree=2.0,
        kpoint_mesh=mesh,
        n_bands=2,
        config=PeriodicStressConfig(mode="symmetric"),
        scf_config=scf_config,
        base_result=fd.base_scf,
    )

    assert analytic.method == "analytic"
    assert set(analytic.base_energy_by_term) == {
        "kinetic",
        "local_upf",
        "nonlocal_upf",
        "hartree",
        "xc",
        "ion_ewald",
        "entropy_correction",
        "stationary_reference_correction",
        "total",
    }
    np.testing.assert_allclose(analytic.stress, fd.stress, atol=1.0e-5, rtol=1.0e-3)
    assert analytic.pressure == pytest.approx(fd.pressure, abs=5.0e-6)

    unsupported = replace(
        pseudo,
        metadata={**pseudo.metadata, "is_paw": True},
    )
    bad_system = PeriodicDFTSystem((6.0, 6.0, 6.0), (6, 6, 6), ((3.0, 3.0, 3.0),), unsupported)
    for evaluator in (periodic_analytic_stress, periodic_finite_difference_stress):
        with pytest.raises(ValueError, match="scalar norm-conserving"):
            evaluator(
                bad_system,
                cutoff_hartree=2.0,
                kpoint_mesh=mesh,
                n_bands=2,
            )


def test_periodic_upf_collinear_spin_scf_and_forces():
    from mlx_atomistic.dft import PeriodicCollinearSpinConfig

    pseudo = _synthetic_periodic_upf()
    system = PeriodicDFTSystem(
        (6.0, 6.0, 6.0),
        (6, 6, 6),
        ((2.2, 3.0, 3.0), (3.8, 3.0, 3.0)),
        pseudo,
    )
    mesh = KPointMesh(
        [KPoint((0.0, 0.0, 0.0), coordinate_system="reduced")]
    )
    result = run_periodic_scf(
        system,
        cutoff_hartree=2.0,
        kpoint_mesh=mesh,
        n_bands=5,
        config=PeriodicSCFConfig(
            max_iterations=40,
            min_iterations=2,
            density_tolerance=5.0e-4,
            energy_tolerance=5.0e-4,
            orbital_tolerance=5.0e-4,
            mixing_beta=0.35,
            mixer="diis",
            spin=PeriodicCollinearSpinConfig(
                mode="fixed_magnetization",
                magnetization=2.0,
                # Mix the spin density at the charge rate. With the default
                # 0.2 damping this fixture can exhaust all 40 CPU iterations.
                magnetization_mixing_beta=0.35,
            ),
            davidson=PeriodicDavidsonConfig(
                max_iterations=25,
                tolerance=1.0e-4,
                max_subspace_size=20,
            ),
        ),
    )

    assert result.converged, result.history[-1]
    assert len(result.spin_channels) == 2
    assert result.electron_count == pytest.approx(8.0, abs=1.0e-4)
    assert result.integrated_magnetization == pytest.approx(2.0, abs=1.0e-4)
    forces = periodic_scf_forces(system, result)
    assert forces.provenance["pseudopotential_format"] == "upf"
    assert np.isfinite(np.asarray(forces.forces)).all()
    np.testing.assert_allclose(forces.net_force, (0.0, 0.0, 0.0), atol=5.0e-4)


def test_periodic_upf_checkpoint_contract_is_content_bound():
    pseudo = _synthetic_periodic_upf()
    changed_coupling = list(list(row) for row in pseudo.nonlocal_coupling_matrix)
    changed_coupling[0][0] += 0.01
    systems = tuple(
        PeriodicDFTSystem(
            (6.0, 6.0, 6.0),
            (6, 6, 6),
            ((3.0, 3.0, 3.0),),
            candidate,
        )
        for candidate in (
            pseudo,
            replace(
                pseudo,
                nonlocal_coupling_matrix=tuple(
                    tuple(row) for row in changed_coupling
                ),
            ),
        )
    )
    mesh = KPointMesh(
        [KPoint((0.0, 0.0, 0.0), coordinate_system="reduced")]
    )
    contracts = tuple(
        periodic_scf_calculation_contract(
            system,
            cutoff_hartree=2.0,
            kpoint_mesh=mesh,
            n_bands=2,
        )
        for system in systems
    )
    species = contracts[0]["system"]["pseudopotentials"]["species"][0]

    assert species["format"] == "upf"
    assert len(species["content_sha256"]) == 64
    assert species["dij_dimension"] == 4
    assert contracts[0] != contracts[1]


def test_upf_identity_and_spline_cache_distinguish_projector_radii_and_weights():
    def build_he(
        *,
        projector_radii: tuple[float, ...] = (0.0, 0.5, 1.0),
        projector_weights: tuple[float, ...] | None = (0.1, 0.4, 0.1),
        include_projector_grid: bool = True,
        share_local_grid: bool = False,
        extra_metadata: dict[str, str] | None = None,
    ) -> PseudopotentialData:
        local_weights = (0.1, 0.4, 0.1)
        local_grid = RadialGrid(
            (0.0, 0.5, 1.0),
            (-2.0, -1.5, -1.0),
            integration_weights=local_weights,
        )
        values = (0.0, 0.3, 0.1)
        if not include_projector_grid:
            projector_grid = None
        elif share_local_grid:
            projector_grid = local_grid
        else:
            projector_grid = RadialGrid(
                projector_radii,
                values,
                integration_weights=projector_weights,
            )
        metadata = {
            "pseudo_type": "NC",
            "relativistic": "scalar",
            "is_ultrasoft": False,
            "is_paw": False,
            "has_so": False,
            "core_correction": False,
            **(extra_metadata or {}),
        }
        return PseudopotentialData(
            element="He",
            format=PseudopotentialFormat.UPF,
            valence_charge=2.0,
            local_grid=local_grid,
            nonlocal_projectors=(NonlocalProjectorData(0, values, projector_grid, 1.0),),
            nonlocal_coupling_matrix=((0.5,),),
            metadata=metadata,
        )

    base = build_he()
    unchanged_copy = build_he(extra_metadata={"generated": "later"})
    shared_grid_copy = build_he(share_local_grid=True)
    changed_radius = build_he(projector_radii=(0.0, 0.6, 1.0))
    changed_weight = build_he(projector_weights=(0.1, 0.35, 0.1))
    no_weights = build_he(projector_weights=None)
    no_grid = build_he(include_projector_grid=False)

    # Unchanged copies keep identical native fingerprints and contract payloads,
    # including when a projector reuses local_grid directly vs a matching copy.
    assert _pseudopotential_fingerprint(base) == _pseudopotential_fingerprint(unchanged_copy)
    assert _pseudopotential_fingerprint(base) == _pseudopotential_fingerprint(shared_grid_copy)
    assert _single_pseudopotential_payload(base) == _single_pseudopotential_payload(unchanged_copy)
    assert _single_pseudopotential_payload(base) == _single_pseudopotential_payload(
        shared_grid_copy
    )

    # Changing projector radii, integration weights, or grid presence changes identity.
    distinct = (base, changed_radius, changed_weight, no_weights, no_grid)
    assert len({_pseudopotential_fingerprint(item) for item in distinct}) == len(distinct)
    assert _single_pseudopotential_payload(base) != _single_pseudopotential_payload(changed_radius)
    assert _single_pseudopotential_payload(base) != _single_pseudopotential_payload(changed_weight)
    assert _single_pseudopotential_payload(changed_radius) != _single_pseudopotential_payload(
        changed_weight
    )

    # Cold and warm spline evaluations must agree in both cache-population orders.
    q = np.array([0.25], dtype=np.float64)

    def eval_projector(pseudo: PseudopotentialData) -> float:
        table = periodic_upf._get_upf_radial_spline_table(
            pseudo,
            0.25,
            need_nonlocal=True,
        )
        return float(table.evaluate_projectors_np(q, volume=1.0)[0][0])

    def eval_cold(pseudo: PseudopotentialData) -> float:
        periodic_upf._clear_upf_spline_cache()
        return eval_projector(pseudo)

    cold_base = eval_cold(base)
    cold_radius = eval_cold(changed_radius)
    cold_weight = eval_cold(changed_weight)
    np.testing.assert_allclose(cold_base, 1.044146631, atol=1.0e-7, rtol=0.0)
    np.testing.assert_allclose(cold_radius, 1.243305703, atol=1.0e-7, rtol=0.0)
    np.testing.assert_allclose(cold_weight, 0.918809919, atol=1.0e-7, rtol=0.0)

    for variant, expected in ((changed_radius, cold_radius), (changed_weight, cold_weight)):
        periodic_upf._clear_upf_spline_cache()
        assert np.isclose(eval_projector(base), cold_base, atol=1.0e-12, rtol=0.0)
        assert np.isclose(eval_projector(variant), expected, atol=1.0e-12, rtol=0.0)

        periodic_upf._clear_upf_spline_cache()
        assert np.isclose(eval_projector(variant), expected, atol=1.0e-12, rtol=0.0)
        assert np.isclose(eval_projector(base), cold_base, atol=1.0e-12, rtol=0.0)


def test_upf_local_coefficients_reuse_cached_spline_without_precision_loss(
    tmp_path,
    monkeypatch,
):
    periodic_upf._clear_upf_spline_cache()
    path = tmp_path / "silicon.upf"
    path.write_text(_upf_text(), encoding="utf-8")
    pseudo = read_upf(path)
    grid = RealSpaceGrid((8, 8, 8), (6.0, 6.0, 6.0))
    basis = PlaneWaveBasis(grid, 2.5)
    vectors = np.asarray(basis.reciprocal_vectors, dtype=np.float64)
    q_full = np.sqrt(np.sum(vectors * vectors, axis=-1)).reshape(-1)
    reference = periodic_upf._upf_local_radial_transform(
        pseudo,
        q_full,
        volume=basis.volume,
    ).reshape(grid.shape)

    build_calls = 0
    original_transform = periodic_upf._upf_local_short_range_radial_transform

    def recording_transform(pseudopotential, q):
        nonlocal build_calls
        build_calls += 1
        return original_transform(pseudopotential, q)

    monkeypatch.setattr(
        periodic_upf,
        "_upf_local_short_range_radial_transform",
        recording_transform,
    )
    observed = periodic_upf._single_upf_local_coefficients(pseudo, basis, vectors)
    repeated = periodic_upf._single_upf_local_coefficients(pseudo, basis, vectors)

    assert build_calls == 1
    np.testing.assert_allclose(observed, reference, atol=1.0e-8, rtol=1.0e-8)
    np.testing.assert_array_equal(observed, repeated)


def test_periodic_upf_nonlocal_forces_reuse_cached_projectors_for_multiple_ions(
    monkeypatch,
):
    grid = RealSpaceGrid((8, 8, 8), (8.0, 8.0, 8.0))
    basis = PlaneWaveBasis.from_reduced_kpoint(grid, 3.5, (0.25, 0.125, -0.25))
    pseudo = _synthetic_periodic_upf()
    positions = np.asarray(
        ((1.0, 2.0, 3.0), (4.5, 5.2, 1.8)),
        dtype=np.float64,
    )
    rng = np.random.default_rng(181)
    trial = rng.normal(size=(2, *grid.shape)) + 1j * rng.normal(
        size=(2, *grid.shape)
    )
    orbitals = basis.orthonormalize(mx.array(trial.astype(np.complex64)))
    occupations = (2.0, 0.75)

    operator = PeriodicUPFNonlocalOperator(pseudo, basis, positions)
    # Prime the projector cache via apply().
    _ = operator.apply(orbitals)
    generate_calls = 0
    original_generate = PeriodicUPFNonlocalOperator._generate_flattened_projectors

    def counted_generate(self, vectors):
        nonlocal generate_calls
        generate_calls += 1
        return original_generate(self, vectors)

    monkeypatch.setattr(
        PeriodicUPFNonlocalOperator,
        "_generate_flattened_projectors",
        counted_generate,
    )
    observed = np.asarray(
        operator.forces(orbitals, occupations=occupations),
        dtype=np.float64,
    )
    assert generate_calls == 0

    reference = np.zeros_like(positions)
    displacement = 2.0e-3
    for ion_index in range(positions.shape[0]):
        for axis in range(3):
            plus = positions.copy()
            minus = positions.copy()
            plus[ion_index, axis] += displacement
            minus[ion_index, axis] -= displacement
            e_plus = float(
                PeriodicUPFNonlocalOperator(pseudo, basis, plus).energy(
                    orbitals,
                    occupations=occupations,
                )
            )
            e_minus = float(
                PeriodicUPFNonlocalOperator(pseudo, basis, minus).energy(
                    orbitals,
                    occupations=occupations,
                )
            )
            reference[ion_index, axis] = -(e_plus - e_minus) / (2.0 * displacement)

    np.testing.assert_allclose(observed, reference, atol=8.0e-5, rtol=5.0e-4)
    operator.close()
