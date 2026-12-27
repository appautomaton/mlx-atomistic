from __future__ import annotations

from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.dft import (
    BandPath,
    GTHProjectorChannel,
    KPoint,
    KPointMesh,
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicFrozenDensity,
    PeriodicSCFConfig,
    PlaneWaveBasis,
    PseudopotentialData,
    PseudopotentialFormat,
    RuntimeObserver,
    fold_band_path_to_supercell,
    run_periodic_band_structure,
    run_periodic_scf,
    unfold_periodic_band_structure,
)
from mlx_atomistic.dft import _periodic_band as band


def _hydrogen_gth() -> PseudopotentialData:
    return PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.25,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )


@pytest.fixture(scope="module")
def converged_gamma_scf():
    system = PeriodicDFTSystem(
        (6.0, 6.0, 6.0),
        (6, 6, 6),
        ((2.0, 3.0, 3.0), (4.0, 3.0, 3.0)),
        _hydrogen_gth(),
    )
    mesh = KPointMesh(
        [KPoint((0.0, 0.0, 0.0), coordinate_system="reduced")]
    )
    result = run_periodic_scf(
        system,
        cutoff_hartree=2.5,
        kpoint_mesh=mesh,
        n_bands=1,
        config=PeriodicSCFConfig(
            max_iterations=12,
            min_iterations=2,
            density_tolerance=2e-3,
            energy_tolerance=2e-3,
            orbital_tolerance=5e-4,
            mixing_beta=0.5,
            mixer="linear",
            davidson=PeriodicDavidsonConfig(
                max_iterations=24,
                tolerance=5e-4,
                max_subspace_size=16,
            ),
        ),
    )
    assert result.converged
    return system, result


def _solver_config() -> PeriodicDavidsonConfig:
    return PeriodicDavidsonConfig(
        max_iterations=30,
        tolerance=8e-4,
        max_subspace_size=20,
    )


def test_periodic_gamma_band_matches_converged_scf_eigenvalue(converged_gamma_scf):
    system, scf_result = converged_gamma_scf
    path = BandPath(
        [KPoint((0.0, 0.0, 0.0), label="Γ", coordinate_system="reduced")]
    )

    bands = run_periodic_band_structure(
        system,
        scf_result,
        path,
        n_bands=2,
        config=_solver_config(),
    )

    assert bands.eigenvalues.shape == (1, 2)
    assert bands.residuals.shape == (1, 2)
    assert bands.occupied_band_count == 1
    assert bands.density_source == "scf_result"
    assert bands.points[0].eigen.converged
    assert float(bands.eigenvalues[0, 0]) == pytest.approx(
        float(scf_result.kpoints[0].eigen.eigenvalues[0]),
        abs=5e-3,
    )
    assert bands.to_dict()["self_consistency_iterations"] == 0


def test_periodic_short_path_matches_portable_frozen_density(converged_gamma_scf):
    system, scf_result = converged_gamma_scf
    path = BandPath.line(
        (0.0, 0.0, 0.0),
        (0.2, 0.0, 0.0),
        count=3,
        start_label="Γ",
        end_label="Q",
        coordinate_system="reduced",
    )
    frozen = PeriodicFrozenDensity(
        density=scf_result.density,
        cutoff_hartree=2.5,
        electron_count=2.0,
    )

    from_result = run_periodic_band_structure(
        system,
        scf_result,
        path,
        n_bands=2,
        config=_solver_config(),
    )
    from_density = run_periodic_band_structure(
        system,
        frozen,
        path,
        n_bands=2,
        config=_solver_config(),
    )

    np.testing.assert_allclose(
        np.asarray(from_density.eigenvalues),
        np.asarray(from_result.eigenvalues),
        atol=2e-5,
    )
    assert from_density.density_source == "frozen_density"
    assert all(point.basis.active_count > 2 for point in from_density.points)
    assert all(point.eigen.converged for point in from_density.points)


def test_periodic_band_path_reuses_exact_kpoint_eigensolve(
    converged_gamma_scf,
    monkeypatch,
):
    from mlx_atomistic.dft import _periodic_band

    system, scf_result = converged_gamma_scf
    path = BandPath(
        [
            KPoint((0.0, 0.0, 0.0), label="first", coordinate_system="reduced"),
            KPoint((0.1, 0.0, 0.0), coordinate_system="reduced"),
            KPoint((0.0, 0.0, 0.0), label="repeat", coordinate_system="reduced"),
        ]
    )
    solved_lanes: list[tuple[str, ...]] = []
    original_solve = _periodic_band._DavidsonEngine.solve

    def counted_solve(self, requests):
        solved_lanes.append(tuple(request.lane_id for request in requests))
        return original_solve(self, requests)

    monkeypatch.setattr(_periodic_band._DavidsonEngine, "solve", counted_solve)
    events: list[dict[str, object]] = []
    bands = run_periodic_band_structure(
        system,
        scf_result,
        path,
        n_bands=2,
        config=_solver_config(),
        observer=RuntimeObserver(callback=events.append),
    )

    completed = [
        event
        for event in events
        if event["event"] == "band_kpoint" and event["status"] == "completed"
    ]
    assert sum(len(wave) for wave in solved_lanes) == 2
    assert len(solved_lanes) == 1
    assert bands.points[0].basis is bands.points[2].basis
    assert bands.points[0].eigen is bands.points[2].eigen
    assert bands.points[2].requested_kpoint.label == "repeat"
    assert len(completed) == 3
    assert completed[2]["reused_from_point_index"] == 0


def test_periodic_band_batched_waves_and_warm_start_match_serial_oracle(
    converged_gamma_scf,
):
    from mlx_atomistic.dft import (
        PeriodicKohnShamOperator,
        PlaneWaveBasis,
        ProductionPBEExchangeCorrelation,
        solve_periodic_eigenproblem,
    )
    from mlx_atomistic.dft.grids import ReciprocalGrid
    from mlx_atomistic.dft.periodic_gth import (
        PeriodicGTHNonlocalOperator,
        gth_local_potential_grid,
    )
    from mlx_atomistic.dft.potentials import hartree_potential

    system, scf_result = converged_gamma_scf
    # 11 unique k-points spans two waves (8 + 3) and exercises cross-wave warm-start.
    path = BandPath.line(
        (0.0, 0.0, 0.0),
        (0.4, 0.2, 0.0),
        count=11,
        coordinate_system="reduced",
    )
    solver_config = PeriodicDavidsonConfig(
        max_iterations=40,
        tolerance=1.0e-5,
        max_subspace_size=24,
    )
    bands = run_periodic_band_structure(
        system,
        scf_result,
        path,
        n_bands=2,
        config=solver_config,
    )
    reciprocal = ReciprocalGrid.from_real_space(system.grid)
    gamma_basis = PlaneWaveBasis(system.grid, 2.5, reciprocal_grid=reciprocal)
    local_pot = gth_local_potential_grid(
        system.pseudopotentials,
        gamma_basis,
        system.positions,
    )
    hartree = hartree_potential(scf_result.density, system.grid)
    xc = ProductionPBEExchangeCorrelation().evaluate(scf_result.density, system.grid)
    effective = mx.array(local_pot + hartree + xc.potential)
    serial_eigenvalues = []
    for point in path.points:
        basis = PlaneWaveBasis.from_reduced_kpoint(
            system.grid,
            2.5,
            point.vector,
            reciprocal_grid=reciprocal,
        )
        nonlocal_op = PeriodicGTHNonlocalOperator(
            system.pseudopotentials,
            basis,
            system.positions,
        )
        op = PeriodicKohnShamOperator(basis, effective, nonlocal_op)
        serial_eigenvalues.append(
            np.asarray(
                solve_periodic_eigenproblem(
                    op,
                    n_bands=2,
                    config=solver_config,
                ).eigenvalues,
                dtype=np.float64,
            )
        )

    np.testing.assert_allclose(
        np.asarray(bands.eigenvalues, dtype=np.float64),
        np.asarray(serial_eigenvalues, dtype=np.float64),
        atol=1.0e-6,
    )


def test_warm_start_keeps_the_first_of_two_equidistant_states(monkeypatch, converged_gamma_scf):
    system, _ = converged_gamma_scf

    def basis_at(x):
        return PlaneWaveBasis.from_reduced_kpoint(system.grid, 2.5, (x, 0.0, 0.0))

    def start(x, previous):
        point = KPoint((x, 0.0, 0.0), coordinate_system="reduced")
        return band._warm_start_trial_state(
            point, basis_at(x), previous, solved_bands=2, max_subspace_size=8
        )

    states = [
        (np.array([x, 0.0, 0.0]), band._initial_coefficients(basis_at(x), 2)) for x in (0.0, 0.1)
    ]
    used = []
    remap = band._remap_initial_coefficients
    monkeypatch.setattr(
        band, "_remap_initial_coefficients", lambda *args: used.append(args[0]) or remap(*args)
    )
    monkeypatch.setattr(
        type(states[0][1]), "__eq__", lambda *_args: pytest.fail("compared two states")
    )
    for previous in (states, states[::-1]):
        used.clear()
        start(0.05, previous)
        assert [state is previous[0][1] for state in used] == [True]
    # Both states are equally far from this point, and too far to help.
    used.clear()
    states[1] = (np.array([0.8, 0.0, 0.0]), states[1][1])
    distant = start(0.4, states)
    assert used == []
    np.testing.assert_array_equal(
        distant.values, band._initial_coefficients(basis_at(0.4), 2).values
    )


def test_a_band_path_may_reach_a_point_halfway_between_two_solved_points(converged_gamma_scf):
    system, scf = converged_gamma_scf
    # The ninth point starts the second group, and it ties with the first two.
    path, single = (
        BandPath([KPoint((x, 0.0, 0.0), coordinate_system="reduced") for x in values])
        for values in ((0.0, 0.1, 0.2, 0.3, 0.4, 0.5, -0.4, -0.3, 0.05), (0.05,))
    )
    bands, reference = (
        run_periodic_band_structure(system, scf, points, n_bands=1, config=_solver_config())
        for points in (path, single)
    )
    np.testing.assert_allclose(bands.eigenvalues[-1], reference.eigenvalues[0], atol=2.0e-6)


def test_periodic_guard_bands_are_solved_but_not_published(converged_gamma_scf):
    system, scf_result = converged_gamma_scf
    path = BandPath(
        [KPoint((0.0, 0.0, 0.0), coordinate_system="reduced")]
    )

    bands = run_periodic_band_structure(
        system,
        scf_result,
        path,
        n_bands=2,
        guard_bands=1,
        config=_solver_config(),
    )

    assert bands.eigenvalues.shape == (1, 2)
    assert bands.points[0].eigen.eigenvalues.shape == (2,)
    assert bands.guard_band_count == 1
    assert bands.to_dict()["guard_band_count"] == 1


def test_periodic_band_source_and_path_validation(converged_gamma_scf):
    system, scf_result = converged_gamma_scf
    reduced = BandPath(
        [KPoint((0.0, 0.0, 0.0), coordinate_system="reduced")]
    )
    cartesian = BandPath([KPoint.gamma()])

    with pytest.raises(ValueError, match="converged SCF"):
        run_periodic_band_structure(system, replace(scf_result, converged=False), reduced)
    with pytest.raises(ValueError, match="reduced-coordinate"):
        run_periodic_band_structure(system, scf_result, cartesian)
    with pytest.raises(ValueError, match="occupied band count"):
        run_periodic_band_structure(system, scf_result, reduced, n_bands=0)
    with pytest.raises(ValueError, match="guard_bands"):
        run_periodic_band_structure(system, scf_result, reduced, guard_bands=-1)
    mismatched_cell = PeriodicDFTSystem(
        (7.0, 7.0, 7.0),
        system.grid.shape,
        system.positions,
        system.pseudopotential,
    )
    with pytest.raises(ValueError, match="basis grid and cell"):
        run_periodic_band_structure(mismatched_cell, scf_result, reduced)
    with pytest.raises(ValueError, match="shape"):
        run_periodic_band_structure(
            system,
            PeriodicFrozenDensity(mx.ones((2, 2, 2)), 2.5, 2.0),
            reduced,
        )
    with pytest.raises(ValueError, match="electron count"):
        run_periodic_band_structure(
            system,
            PeriodicFrozenDensity(scf_result.density, 2.5, 4.0),
            reduced,
        )


def test_fcc_primitive_path_folds_into_conventional_silicon_cell():
    lattice = 10.0
    primitive = 0.5 * lattice * np.asarray(
        ((0.0, 1.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 0.0))
    )
    conventional = lattice * np.eye(3)
    path = BandPath(
        [
            KPoint((0.0, 0.0, 0.0), label="Γ", coordinate_system="reduced"),
            KPoint((0.5, 0.0, 0.5), label="X", coordinate_system="reduced"),
            KPoint((0.5, 0.25, 0.75), label="W", coordinate_system="reduced"),
        ]
    )

    folded = fold_band_path_to_supercell(primitive, conventional, path)

    assert folded.volume_ratio == 4
    np.testing.assert_array_equal(
        folded.supercell_transform,
        ((-1, 1, 1), (1, -1, 1), (1, 1, -1)),
    )
    np.testing.assert_allclose(
        [point.vector for point in folded.supercell_path.points],
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (-0.5, 0.0, 0.0)),
        atol=1e-12,
    )
    assert np.all(np.diff(folded.path_distances) > 0.0)


def test_unfolding_identity_cell_has_unit_spectral_weight(converged_gamma_scf):
    system, scf_result = converged_gamma_scf
    path = BandPath.line(
        (0.0, 0.0, 0.0),
        (0.2, 0.0, 0.0),
        count=2,
        coordinate_system="reduced",
    )
    cell = np.diag(np.asarray(system.grid.lengths, dtype=np.float64))
    folded = fold_band_path_to_supercell(cell, cell, path)
    bands = run_periodic_band_structure(
        system,
        scf_result,
        folded.supercell_path,
        n_bands=2,
        config=_solver_config(),
    )

    unfolded = unfold_periodic_band_structure(bands, folded)

    np.testing.assert_allclose(
        np.asarray(unfolded.spectral_weights),
        1.0,
        atol=2e-5,
    )
    assert unfolded.primitive_occupied_band_count == 1


def test_periodic_band_structure_enforces_bound_scf_xc_provenance_and_preserves_portable_density():
    from mlx_atomistic.dft import (
        LDAExchangeCorrelation,
        ProductionPBEExchangeCorrelation,
    )

    system = PeriodicDFTSystem(
        (6.0, 6.0, 6.0),
        (8, 8, 8),
        ((2.3, 3.0, 3.0), (3.7, 3.0, 3.0)),
        _hydrogen_gth(),
    )
    mesh = KPointMesh([KPoint((0.0, 0.0, 0.0), coordinate_system="reduced")])
    scf_cfg = PeriodicSCFConfig(
        max_iterations=25,
        min_iterations=2,
        density_tolerance=1e-4,
        energy_tolerance=1e-5,
        orbital_tolerance=1e-4,
        mixing_beta=0.5,
        mixer="diis",
        davidson=PeriodicDavidsonConfig(
            max_iterations=30,
            tolerance=2e-5,
            max_subspace_size=20,
        ),
    )
    lda = LDAExchangeCorrelation()
    pbe = ProductionPBEExchangeCorrelation()
    scf_lda = run_periodic_scf(
        system,
        cutoff_hartree=3.0,
        kpoint_mesh=mesh,
        n_bands=1,
        config=scf_cfg,
        xc_functional=lda,
    )
    assert scf_lda.converged
    assert scf_lda._xc_functional_name == lda.name
    path = BandPath([KPoint((0.0, 0.0, 0.0), label="Γ", coordinate_system="reduced")])

    # Omitting xc_functional (default PBE) on a bound LDA SCF must fail loudly.
    with pytest.raises(ValueError, match="does not match"):
        run_periodic_band_structure(system, scf_lda, path, n_bands=2, config=_solver_config())
    # Explicit mismatched functional on a bound SCF result is also refused.
    with pytest.raises(ValueError, match="does not match"):
        run_periodic_band_structure(
            system,
            scf_lda,
            path,
            n_bands=2,
            config=_solver_config(),
            xc_functional=pbe,
        )
    # Stripped provenance cannot be treated as verified SCF provenance.
    with pytest.raises(ValueError, match="verified XC functional provenance"):
        run_periodic_band_structure(
            system,
            replace(scf_lda, _xc_functional_name=None),
            path,
            n_bands=2,
            config=_solver_config(),
        )

    # Matching explicit LDA succeeds and agrees with the converged SCF eigenvalue.
    bands_lda = run_periodic_band_structure(
        system,
        scf_lda,
        path,
        n_bands=2,
        config=_solver_config(),
        xc_functional=lda,
    )
    assert float(bands_lda.eigenvalues[0, 0]) == pytest.approx(
        float(scf_lda.kpoints[0].eigen.eigenvalues[0]),
        abs=5e-4,
    )

    # Unbound PeriodicFrozenDensity preserves explicit cross-functional comparisons
    # and the documented PBE default without rerunning SCF.
    portable = PeriodicFrozenDensity(
        density=scf_lda.density,
        cutoff_hartree=3.0,
        electron_count=2.0,
        system_fingerprint=system.fingerprint,
    )
    bands_portable_default = run_periodic_band_structure(
        system,
        portable,
        path,
        n_bands=2,
        config=_solver_config(),
    )
    bands_portable_pbe = run_periodic_band_structure(
        system,
        portable,
        path,
        n_bands=2,
        config=_solver_config(),
        xc_functional=pbe,
    )
    bands_portable_lda = run_periodic_band_structure(
        system,
        portable,
        path,
        n_bands=2,
        config=_solver_config(),
        xc_functional=lda,
    )
    np.testing.assert_allclose(
        np.asarray(bands_portable_default.eigenvalues),
        np.asarray(bands_portable_pbe.eigenvalues),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(bands_portable_lda.eigenvalues),
        np.asarray(bands_lda.eigenvalues),
        atol=1e-6,
    )
    assert abs(
        float(bands_portable_default.eigenvalues[0, 0]) - float(bands_lda.eigenvalues[0, 0])
    ) > 1e-3
