from __future__ import annotations

import math

import pytest

from mlx_atomistic.dft import (
    PeriodicConvergenceCriterion,
    PeriodicConvergencePoint,
    compare_periodic_convergence,
)


def _point(
    parameter_value: float | tuple[float, ...],
    calculation_digit: str,
    observables: dict[str, float],
) -> PeriodicConvergencePoint:
    return PeriodicConvergencePoint(
        parameter_value=parameter_value,
        calculation_fingerprint=calculation_digit * 64,
        source_fingerprint="a" * 64,
        runtime_fingerprint="b" * 64,
        observables=observables,
    )


def test_periodic_convergence_reports_signed_absolute_and_relative_differences():
    report = compare_periodic_convergence(
        "cutoff_hartree",
        _point(100.0, "1", {"energy_hartree_per_atom": -4.0, "force": 0.02}),
        _point(150.0, "2", {"energy_hartree_per_atom": -4.001, "force": 0.019}),
        (
            PeriodicConvergenceCriterion("energy_hartree_per_atom", 0.002),
            PeriodicConvergenceCriterion("force", 0.0, 0.1),
        ),
    )

    assert report.passed is True
    assert report.metrics[0].signed_difference == pytest.approx(-0.001)
    assert report.metrics[0].absolute_difference == pytest.approx(0.001)
    assert report.metrics[1].relative_difference == pytest.approx(0.05)
    assert report.to_dict()["baseline"]["source_fingerprint"] == "a" * 64


def test_periodic_convergence_reuses_one_contract_for_kpoint_and_smearing_axes():
    criterion = (PeriodicConvergenceCriterion("free_energy_hartree", 5.0e-4),)
    kpoint = compare_periodic_convergence(
        "kpoint_mesh",
        _point((4, 4, 4), "3", {"free_energy_hartree": -3.0}),
        _point((6, 6, 6), "4", {"free_energy_hartree": -2.999}),
        criterion,
    )
    smearing = compare_periodic_convergence(
        "smearing_width_hartree",
        _point(0.01, "5", {"free_energy_hartree": -3.0}),
        _point(0.005, "6", {"free_energy_hartree": -3.0002}),
        criterion,
    )

    assert kpoint.passed is False
    assert kpoint.baseline.parameter_value == (4.0, 4.0, 4.0)
    assert smearing.passed is True
    assert smearing.axis == "smearing_width_hartree"


def test_periodic_convergence_fails_closed_on_invalid_or_missing_evidence():
    baseline = _point(100.0, "7", {"energy": -1.0})
    check = _point(150.0, "8", {"other": -1.0})

    with pytest.raises(ValueError, match="missing"):
        compare_periodic_convergence(
            "cutoff_hartree",
            baseline,
            check,
            (PeriodicConvergenceCriterion("energy", 0.1),),
        )
    with pytest.raises(ValueError, match="distinct"):
        compare_periodic_convergence(
            "cutoff_hartree",
            baseline,
            _point(150.0, "7", {"energy": -1.0}),
            (PeriodicConvergenceCriterion("energy", 0.1),),
        )
    with pytest.raises(ValueError, match="finite"):
        _point(100.0, "9", {"energy": math.nan})
    with pytest.raises(ValueError, match="unique"):
        compare_periodic_convergence(
            "cutoff_hartree",
            baseline,
            _point(150.0, "0", {"energy": -1.0}),
            (
                PeriodicConvergenceCriterion("energy", 0.1),
                PeriodicConvergenceCriterion("energy", 0.2),
            ),
        )


def _brute_force_sphere_counts(
    grid_shape: tuple[int, int, int],
    cell_matrix,
    cutoff_hartree: float,
    reduced_kpoint: tuple[float, float, float],
) -> tuple[int, int]:
    """Return (total_integer_sphere_waves, in_grid_waves) for small validation cells."""

    import numpy as np

    direct = np.asarray(cell_matrix, dtype=np.float64)
    recip = 2.0 * math.pi * np.linalg.inv(direct).T
    kappa = np.asarray(reduced_kpoint, dtype=np.float64)
    radius = math.sqrt(2.0 * (cutoff_hartree + 1.0e-12))
    bounds = [
        int(math.ceil(radius * float(np.linalg.norm(direct[a])) / (2.0 * math.pi) + abs(kappa[a])))
        + 1
        for a in range(3)
    ]
    axes = [np.arange(-b, b + 1, dtype=np.int64) for b in bounds]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    shifted = (mesh + kappa[None, :]) @ recip
    kinetic = 0.5 * np.sum(shifted * shifted, axis=1)
    inside = mesh[kinetic <= cutoff_hartree + 1.0e-12]
    m_min = np.asarray([-(n // 2) for n in grid_shape], dtype=np.int64)
    m_max = np.asarray([(n - 1) // 2 for n in grid_shape], dtype=np.int64)
    in_grid = np.all((inside >= m_min[None, :]) & (inside <= m_max[None, :]), axis=1)
    return int(inside.shape[0]), int(np.sum(in_grid))


def test_clipped_plane_wave_detection_covers_7cube_shifted_skew_nyquist_and_fast_o1(
    monkeypatch,
):
    import numpy as np

    from mlx_atomistic.dft import _compact

    cube = np.diag([6.0, 6.0, 6.0])

    # 1. Exact 7^3 repro: 8 Ha is complete (251/251 waves) and exits via the O(1) fast path,
    #    whereas 14 Ha (335/515) and 18 Ha (343/751) clip (4, 0, 0) at ~8.773 Ha.
    assert _brute_force_sphere_counts((7, 7, 7), cube, 8.0, (0.0, 0.0, 0.0)) == (251, 251)
    assert _brute_force_sphere_counts((7, 7, 7), cube, 14.0, (0.0, 0.0, 0.0)) == (515, 335)
    assert _brute_force_sphere_counts((7, 7, 7), cube, 18.0, (0.0, 0.0, 0.0)) == (751, 343)

    with monkeypatch.context() as scoped:
        scoped.setattr(
            _compact,
            "_reduce_2d_lattice",
            lambda *_a, **_kw: pytest.fail("admissible interior must exit in O(1)"),
        )
        assert _compact._find_clipped_plane_wave((7, 7, 7), cube, 8.0, (0.0, 0.0, 0.0)) is None

    for clipped_cut in (14.0, 18.0, 1.0e6):
        hit = _compact._find_clipped_plane_wave((7, 7, 7), cube, clipped_cut, (0.0, 0.0, 0.0))
        assert hit is not None
        miller, kinetic = hit
        assert max(abs(idx) for idx in miller) == 4
        assert kinetic == pytest.approx(8.0 * math.pi**2 / 9.0, rel=1.0e-12)
        assert kinetic <= clipped_cut + 1.0e-12

    # 2. Shifted-k near-miss vs clip: continuous ellipsoid crosses m_0 = +/-4 at 8.85 Ha,
    #    but discrete k=(0, 0.5, 0) pushes the closest integer on m_0=+/-4 to 8.9099 Ha.
    total_885, in_885 = _brute_force_sphere_counts((7, 9, 7), cube, 8.85, (0.0, 0.5, 0.0))
    assert total_885 == in_885 and total_885 > 0
    assert _compact._find_clipped_plane_wave((7, 9, 7), cube, 8.85, (0.0, 0.5, 0.0)) is None
    total_892, in_892 = _brute_force_sphere_counts((7, 9, 7), cube, 8.92, (0.0, 0.5, 0.0))
    assert total_892 > in_892
    hit_shift = _compact._find_clipped_plane_wave((7, 9, 7), cube, 8.92, (0.0, 0.5, 0.0))
    assert hit_shift is not None and abs(hit_shift[0][0]) == 4 and hit_shift[1] <= 8.92

    # 3. Signed Nyquist edge on even grid N=8 (represented m in [-4, +3]; +4 is missing).
    assert _compact._find_clipped_plane_wave((8, 9, 9), cube, 9.5, (0.25, 0.0, 0.0)) is None
    hit_neg_k = _compact._find_clipped_plane_wave((8, 9, 9), cube, 8.0, (-0.25, 0.0, 0.0))
    assert hit_neg_k is not None and hit_neg_k[0] == (4, 0, 0) and hit_neg_k[1] <= 8.0
    assert _compact._find_clipped_plane_wave((8, 8, 8), cube, 8.76, (0.0, 0.0, 0.0)) is None
    hit_nyq = _compact._find_clipped_plane_wave((8, 8, 8), cube, 8.78, (0.0, 0.0, 0.0))
    assert hit_nyq is not None and hit_nyq[0] == (4, 0, 0)

    # 4. Skew triclinic cell near-miss vs clip: a0.a1/|a0|^2 = 3/8 puts the continuous
    #    minimizer on m_0=4 at half-integer m_1* = 1.5, raising discrete min to ~8.955 Ha.
    skew = np.asarray(
        [[6.0, 0.0, 0.0], [2.25, 5.2, 0.0], [0.0, 0.0, 5.5]],
        dtype=np.float64,
    )
    total_near, in_near = _brute_force_sphere_counts((7, 9, 9), skew, 8.85, (0.0, 0.0, 0.0))
    assert total_near == in_near
    assert _compact._find_clipped_plane_wave((7, 9, 9), skew, 8.85, (0.0, 0.0, 0.0)) is None
    total_over, in_over = _brute_force_sphere_counts((7, 9, 9), skew, 9.00, (0.0, 0.0, 0.0))
    assert total_over > in_over
    hit_skew = _compact._find_clipped_plane_wave((7, 9, 9), skew, 9.00, (0.0, 0.0, 0.0))
    assert hit_skew is not None and abs(hit_skew[0][0]) == 4 and hit_skew[1] <= 9.00

    # 5. Independent exhaustive signed-G oracle across adversarial skew cells,
    #    even and odd mixed grids, shifted and noncentral k-points, checking both
    #    sides of the last FFT index (m_min and m_max).
    def exhaustive_first_outside_kinetic(
        grid_shape: tuple[int, int, int],
        cell_matrix: np.ndarray,
        reduced_kpoint: tuple[float, float, float],
    ) -> tuple[tuple[int, int, int], float]:
        direct = np.asarray(cell_matrix, dtype=np.float64)
        recip = 2.0 * math.pi * np.linalg.inv(direct).T
        kappa = np.asarray(reduced_kpoint, dtype=np.float64)
        m_min = np.asarray([-(n // 2) for n in grid_shape], dtype=np.int64)
        m_max = np.asarray([(n - 1) // 2 for n in grid_shape], dtype=np.int64)
        # Upper bound from nearest point just outside each face along axis 0.
        probe_candidates = [
            np.asarray([m_max[0] + 1, int(round(-kappa[1])), int(round(-kappa[2]))]),
            np.asarray([m_min[0] - 1, int(round(-kappa[1])), int(round(-kappa[2]))]),
        ]
        upper_e = min(
            0.5 * float(np.sum(((cand + kappa) @ recip) ** 2))
            for cand in probe_candidates
        )
        radius = math.sqrt(2.0 * upper_e)
        lengths = np.linalg.norm(direct, axis=1)
        axes = [
            np.arange(
                int(math.floor(-kappa[a] - radius * lengths[a] / (2.0 * math.pi))) - 1,
                int(math.ceil(-kappa[a] + radius * lengths[a] / (2.0 * math.pi))) + 2,
                dtype=np.int64,
            )
            for a in range(3)
        ]
        mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        outside = np.any((mesh < m_min[None, :]) | (mesh > m_max[None, :]), axis=1)
        out_mesh = mesh[outside]
        shifted = (out_mesh + kappa[None, :]) @ recip
        kinetics = 0.5 * np.sum(shifted * shifted, axis=1)
        idx = int(np.argmin(kinetics))
        return tuple(int(v) for v in out_mesh[idx]), float(kinetics[idx])

    adversarial_cells = (
        np.asarray([[6.0, 0.0, 0.0], [3.1, 4.8, 0.0], [-1.7, 2.3, 5.1]], dtype=np.float64),
        np.asarray([[9.0, 0.0, 0.0], [4.2, 3.2, 0.0], [2.4, -1.5, 4.4]], dtype=np.float64),
    )
    oracle_cases = (
        ((6, 7, 8), adversarial_cells[0], (0.0, 0.0, 0.0)),
        ((6, 7, 8), adversarial_cells[0], (-0.25, 0.375, -0.5)),
        ((8, 6, 7), adversarial_cells[0], (0.75, -0.625, 0.25)),
        ((8, 6, 7), adversarial_cells[0], (1.25, 0.625, 0.375)),
        ((8, 8, 8), adversarial_cells[1], (0.25, -0.25, 0.5)),
        ((6, 7, 8), adversarial_cells[1], (0.375, 0.25, 0.125)),
        ((7, 7, 7), adversarial_cells[1], (-1.25, 0.5, 0.375)),
    )
    saw_below_min = False
    saw_above_max = False
    for shape, cell_mat, kpt in oracle_cases:
        _, e_out = exhaustive_first_outside_kinetic(shape, cell_mat, kpt)
        below = e_out * (1.0 - 1.0e-5)
        above = e_out * (1.0 + 1.0e-5)
        tot_b, in_b = _brute_force_sphere_counts(shape, cell_mat, below, kpt)
        assert tot_b == in_b
        assert _compact._find_clipped_plane_wave(shape, cell_mat, below, kpt) is None

        tot_a, in_a = _brute_force_sphere_counts(shape, cell_mat, above, kpt)
        assert tot_a > in_a
        hit = _compact._find_clipped_plane_wave(shape, cell_mat, above, kpt)
        assert hit is not None
        miller, kinetic = hit
        m_min = tuple(-(n // 2) for n in shape)
        m_max = tuple((n - 1) // 2 for n in shape)
        assert any(miller[a] < m_min[a] or miller[a] > m_max[a] for a in range(3))
        if any(miller[a] < m_min[a] for a in range(3)):
            saw_below_min = True
        if any(miller[a] > m_max[a] for a in range(3)):
            saw_above_max = True
        assert kinetic == pytest.approx(e_out, rel=1.0e-10)
    assert saw_below_min and saw_above_max


def test_cutoff_ladder_scf_and_bands_refuse_clipped_basis_and_preserve_transported_strain(
    monkeypatch,
):
    from mlx_atomistic import _admission
    from mlx_atomistic.dft import (
        BandPath,
        GTHProjectorChannel,
        KPoint,
        KPointMesh,
        PeriodicDavidsonConfig,
        PeriodicDFTSystem,
        PeriodicSCFConfig,
        PeriodicStressConfig,
        PlaneWaveBasis,
        PseudopotentialData,
        PseudopotentialFormat,
        RealSpaceGrid,
        periodic_convergence,
        periodic_finite_difference_stress,
        run_periodic_band_structure,
        run_periodic_scf,
    )
    from mlx_atomistic.dft.periodic_convergence import run_cutoff_convergence_ladder

    h_pseudo = PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.25,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )
    sys_7 = PeriodicDFTSystem(
        (6.0, 6.0, 6.0),
        (7, 7, 7),
        ((2.3, 3.0, 3.0), (3.7, 3.0, 3.0)),
        h_pseudo,
    )
    gamma = KPointMesh((KPoint((0.0, 0.0, 0.0), coordinate_system="reduced"),))
    shifted_x = KPointMesh((KPoint((0.5, 0.0, 0.0), coordinate_system="reduced"),))

    # 1. Clipped cutoff ladder refuses upfront before running any SCF.
    with monkeypatch.context() as scoped:
        scoped.setattr(
            periodic_convergence,
            "run_periodic_scf",
            lambda *_a, **_kw: pytest.fail("clipped ladder must refuse before first SCF"),
        )
        with pytest.raises(ValueError, match="clips the plane-wave wavefunction basis"):
            run_cutoff_convergence_ladder(
                sys_7,
                cutoffs_hartree=(8.0, 14.0, 18.0),
                kpoint_mesh=gamma,
            )

    # 2. Clipped SCF (including an obviously huge 1e9 Ha cutoff and shifted X)
    #    refuses before admission or PlaneWaveBasis allocation with tiny memory footprint.
    import tracemalloc

    from mlx_atomistic.dft import _periodic_scf_engine

    with monkeypatch.context() as scoped:
        scoped.setattr(
            _admission,
            "admit",
            lambda **_kw: pytest.fail("clipped SCF must refuse before memory admission"),
        )
        scoped.setattr(
            PlaneWaveBasis,
            "__init__",
            lambda *_a, **_kw: pytest.fail("clipped SCF must refuse before basis build"),
        )
        with pytest.raises(ValueError, match="clips the plane-wave wavefunction basis"):
            run_periodic_scf(sys_7, cutoff_hartree=14.0, kpoint_mesh=gamma, n_bands=1)
        with pytest.raises(ValueError, match="clips the plane-wave wavefunction basis"):
            run_periodic_scf(sys_7, cutoff_hartree=8.0, kpoint_mesh=shifted_x, n_bands=1)
        tracemalloc.start()
        try:
            with pytest.raises(ValueError, match="clips the plane-wave wavefunction basis"):
                run_periodic_scf(sys_7, cutoff_hartree=1.0e9, kpoint_mesh=gamma, n_bands=1)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak_bytes < 256 * 1024

    # 3. 8 Ha on 7^3 at Gamma has complete 251-wave wavefunction sphere (distinct from 2x density
    #    quadrature) and validates coverage once (never repeated per SCF iteration), while a
    #    band path visiting X=(0.5,0,0) is refused.
    cfg = PeriodicSCFConfig(
        max_iterations=25,
        min_iterations=2,
        density_tolerance=1.0e-4,
        energy_tolerance=1.0e-5,
        orbital_tolerance=1.0e-4,
        mixing_beta=0.5,
        mixer="diis",
        davidson=PeriodicDavidsonConfig(
            max_iterations=30,
            tolerance=5.0e-5,
            max_subspace_size=20,
        ),
    )
    validate_calls = 0
    orig_validate = _periodic_scf_engine._validate_kpoints_cutoff_grid_coverage

    def counted_validate(*args, **kwargs):
        nonlocal validate_calls
        validate_calls += 1
        return orig_validate(*args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(
            _periodic_scf_engine,
            "_validate_kpoints_cutoff_grid_coverage",
            counted_validate,
        )
        scf_8 = run_periodic_scf(
            sys_7, cutoff_hartree=8.0, kpoint_mesh=gamma, n_bands=1, config=cfg
        )
    assert scf_8.converged
    assert scf_8.iterations >= 3
    assert validate_calls == 1
    assert scf_8.kpoints[0].basis.active_count == 251

    with pytest.raises(ValueError, match="clips the plane-wave wavefunction basis"):
        run_periodic_band_structure(
            sys_7,
            scf_8,
            BandPath((KPoint((0.5, 0.0, 0.0), coordinate_system="reduced"),)),
            n_bands=2,
        )

    # 4. Deliberate transported fixed-integer strain succeeds without re-running coverage
    #    validation even when expansive strain lowers T(4, 0, 0) below the nominal cutoff.
    import numpy as np

    from mlx_atomistic.dft.periodic_scf import _run_periodic_scf_fixed_topology

    expanded = sys_7.with_cell((6.3, 6.3, 6.3), scale_positions=True)
    with pytest.raises(ValueError, match="clips the plane-wave wavefunction basis"):
        run_periodic_scf(expanded, cutoff_hartree=8.0, kpoint_mesh=gamma, n_bands=1, config=cfg)
    validate_calls = 0
    with monkeypatch.context() as scoped:
        scoped.setattr(
            _periodic_scf_engine,
            "_validate_kpoints_cutoff_grid_coverage",
            counted_validate,
        )
        transported = _run_periodic_scf_fixed_topology(
            expanded,
            cutoff_hartree=8.0,
            kpoint_mesh=gamma,
            n_bands=1,
            config=cfg,
            basis_integer_g=(
                np.asarray(scf_8.kpoints[0].basis.active_integer_g, dtype=np.int32),
            ),
        )
    assert validate_calls == 0
    assert transported.converged
    assert transported.kpoints[0].basis.active_count == 251

    scf_edge = run_periodic_scf(
        sys_7, cutoff_hartree=8.75, kpoint_mesh=gamma, n_bands=1, config=cfg
    )
    assert scf_edge.converged
    fd_stress = periodic_finite_difference_stress(
        sys_7,
        cutoff_hartree=8.75,
        kpoint_mesh=gamma,
        n_bands=1,
        config=PeriodicStressConfig(
            mode="isotropic",
            strain_step=0.002,
            stress_consistency_tolerance=1.0e-3,
        ),
        scf_config=cfg,
        base_result=scf_edge,
    )
    assert math.isfinite(fd_stress.pressure)
    assert fd_stress.scf_evaluations == 0

    # 5. Low-level deliberately prescribed PlaneWaveBasis remains directly usable.
    prescribed = PlaneWaveBasis(RealSpaceGrid((5, 5, 5), (8.0, 8.0, 8.0)), 8.0)
    assert prescribed.active_count == 125
