from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.core import Cell
from mlx_atomistic.dft import (
    GTHProjectorChannel,
    KPoint,
    KPointMesh,
    PeriodicDFTSystem,
    PeriodicSCFConfig,
    PeriodicSCFResult,
    PeriodicStressConfig,
    PseudopotentialData,
    PseudopotentialFormat,
    periodic_analytic_stress,
    periodic_finite_difference_stress,
)


def _system() -> PeriodicDFTSystem:
    pseudo = PseudopotentialData(
        element="He",
        format=PseudopotentialFormat.GTH,
        valence_charge=2.0,
        gth_rloc=0.3,
        gth_coefficients=(-1.0,),
    )
    cell = Cell.triclinic(
        (
            (6.0, 0.0, 0.0),
            (0.8, 5.5, 0.0),
            (0.3, 0.6, 6.2),
        )
    )
    fractional = np.asarray(((0.2, 0.3, 0.4),))
    return PeriodicDFTSystem(
        cell,
        (4, 4, 4),
        fractional @ np.asarray(cell.matrix),
        pseudo,
    )


def _small_silicon_system() -> PeriodicDFTSystem:
    pseudo = PseudopotentialData(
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
    return PeriodicDFTSystem(
        (6.0, 6.0, 6.0),
        (4, 4, 4),
        ((1.2, 1.8, 2.4),),
        pseudo,
    )
def _mesh() -> KPointMesh:
    return KPointMesh(
        (KPoint((0.0, 0.0, 0.0), coordinate_system="reduced"),)
    )


def _mock_elastic_scf(
    monkeypatch,
    source,
    target_stress,
    *,
    drift_topology=False,
    topology_safe_below=None,
):
    import mlx_atomistic.dft.periodic_stress as module

    reference = np.asarray(source.grid.cell.matrix, dtype=np.float64)
    reference_volume = float(np.linalg.det(reference))
    calls = []

    def run_scf(system, **kwargs):
        matrix = np.asarray(system.grid.cell.matrix, dtype=np.float64)
        deformation = np.linalg.inv(reference) @ matrix
        strain = 0.5 * (deformation + deformation.T) - np.eye(3)
        energy = -reference_volume * float(np.sum(target_stress * strain))
        integer_g = np.asarray(((0, 0, 0), (1, 0, 0)), dtype=np.int32)
        relative_strain = matrix[0, 0] / reference[0, 0] - 1.0
        if (
            drift_topology
            and relative_strain > 0.0
            and (topology_safe_below is None or relative_strain > topology_safe_below)
        ):
            integer_g[1, 0] = 2
        basis = SimpleNamespace(
            cutoff_hartree=kwargs["cutoff_hartree"],
            active_integer_g=integer_g,
            active_count=integer_g.shape[0],
        )
        calls.append(kwargs.get("initial_density"))
        return PeriodicSCFResult(
            converged=True,
            status="converged",
            iterations=2,
            total_energy=energy,
            electron_count=system.electron_count,
            density_residual=0.0,
            energy_delta=0.0,
            density=mx.full(system.grid.shape, system.electron_count / system.grid.volume),
            kpoints=(
                SimpleNamespace(
                    basis=basis,
                    reduced_kpoint=(0.0, 0.0, 0.0),
                    weight=1.0,
                    eigen=SimpleNamespace(_compact_coefficients=object(), eigenvalues=np.zeros(1)),
                ),
            ),
            energy_by_term={"total": energy},
            history=(),
            timings={"total": 0.1},
            system_fingerprint=system.fingerprint,
        )

    monkeypatch.setattr(module, "run_periodic_scf", run_scf)
    monkeypatch.setattr(module, "_run_periodic_scf_fixed_topology", run_scf)
    return calls


def _mock_volume_only_scf(monkeypatch, pressure):
    import mlx_atomistic.dft.periodic_stress as module

    def run_scf(system, **_kwargs):
        volume = float(system.grid.volume)
        energy = -pressure * volume
        basis = SimpleNamespace(
            cutoff_hartree=_kwargs["cutoff_hartree"],
            active_integer_g=np.asarray(((0, 0, 0),), dtype=np.int32),
            active_count=1,
        )
        return PeriodicSCFResult(
            converged=True,
            status="converged",
            iterations=2,
            total_energy=energy,
            electron_count=system.electron_count,
            density_residual=0.0,
            energy_delta=0.0,
            density=mx.full(system.grid.shape, system.electron_count / volume),
            kpoints=(
                SimpleNamespace(
                    basis=basis,
                    reduced_kpoint=(0.0, 0.0, 0.0),
                    weight=1.0,
                    eigen=SimpleNamespace(_compact_coefficients=object(), eigenvalues=np.zeros(1)),
                ),
            ),
            energy_by_term={"total": energy},
            history=(),
            timings={"total": 0.1},
            system_fingerprint=system.fingerprint,
        )

    monkeypatch.setattr(module, "run_periodic_scf", run_scf)
    monkeypatch.setattr(module, "_run_periodic_scf_fixed_topology", run_scf)


@pytest.mark.parametrize("entry", ["analytic", "finite_difference", "davidson"])
def test_periodic_entry_guards_work_and_restores_allocator_on_failure(monkeypatch, entry):
    from mlx_atomistic.dft import _memory, _periodic_davidson, periodic_stress

    # Simulate only the allocator API. No actual device or global MLX limit changes.
    limits = {"memory": 1000, "cache": 120}

    def set_limit(name, value):
        previous = limits[name]
        limits[name] = value
        return previous

    monkeypatch.setattr(_memory, "_effective_dft_allocator_limits", lambda: (800, 100))
    monkeypatch.setattr(
        _memory,
        "mx",
        SimpleNamespace(
            default_device=lambda: "gpu",
            get_active_memory=lambda: 0,
            set_memory_limit=lambda value: set_limit("memory", value),
            set_cache_limit=lambda value: set_limit("cache", value),
        ),
    )

    def fail_inside_guard(*args, **kwargs):
        assert limits == {"memory": 800, "cache": 100}
        raise RuntimeError("injected failure inside periodic operation")

    with pytest.raises(RuntimeError, match="injected failure"):
        if entry == "davidson":
            monkeypatch.setattr(_periodic_davidson, "_initial_trial", fail_inside_guard)
            basis = SimpleNamespace(active_count=1, grid=SimpleNamespace(size=1))
            operator = SimpleNamespace(observer=None, basis=basis)
            _periodic_davidson.solve_periodic_eigenproblem(operator, n_bands=1)
        else:
            monkeypatch.setattr(periodic_stress, "run_periodic_scf", fail_inside_guard)
            stress = (
                periodic_analytic_stress
                if entry == "analytic"
                else periodic_finite_difference_stress
            )
            stress(_system(), cutoff_hartree=2.0, kpoint_mesh=_mesh())
    assert limits == {"memory": 1000, "cache": 120}


@pytest.mark.parametrize("stress", [periodic_analytic_stress, periodic_finite_difference_stress])
def test_stress_rejects_mismatched_supplied_basis_before_computing(monkeypatch, stress):
    import mlx_atomistic.dft.periodic_stress as module

    system = _system()
    calls = _mock_elastic_scf(monkeypatch, system, np.eye(3))
    source = module.run_periodic_scf(system, cutoff_hartree=2.0)

    def unexpected(*args, **kwargs):
        pytest.fail("mismatched state reached a frozen calculation")

    monkeypatch.setattr(module, "_evaluate_periodic_frozen_energy", unexpected)
    controls = dict(cutoff_hartree=2.0, kpoint_mesh=_mesh(), n_bands=1)
    other_mesh = KPointMesh([KPoint((0.25, 0.0, 0.0), coordinate_system="reduced")])
    for override, error in (
        ({"cutoff_hartree": 2.5}, "cutoff_hartree"),
        ({"kpoint_mesh": other_mesh}, "k-point"),
        ({"n_bands": 2}, "band count"),
    ):
        with pytest.raises(ValueError, match=error):
            stress(system, base_result=source, **(controls | override))
    source.kpoints[0].weight = np.nextafter(1.0, 0.0)
    module._validate_scf_state(system, source, label="base_result", **controls)
    source.kpoints[0].weight = 0.5
    with pytest.raises(ValueError, match="weights"):
        stress(system, base_result=source, **controls)
    assert calls == [None]


def test_periodic_stress_modes_recover_compression_positive_elastic_oracle(monkeypatch):
    system = _system()
    target = np.asarray(
        (
            (0.01, 0.002, -0.003),
            (0.002, 0.02, 0.004),
            (-0.003, 0.004, 0.03),
        )
    )
    calls = _mock_elastic_scf(monkeypatch, system, target)

    isotropic = periodic_finite_difference_stress(
        system,
        cutoff_hartree=2.0,
        kpoint_mesh=_mesh(),
        n_bands=1,
        config=PeriodicStressConfig(
            mode="isotropic",
            electronic_response="reconverged",
        ),
    )
    diagonal = periodic_finite_difference_stress(
        system,
        cutoff_hartree=2.0,
        kpoint_mesh=_mesh(),
        n_bands=1,
        config=PeriodicStressConfig(
            mode="diagonal",
            electronic_response="reconverged",
        ),
    )
    symmetric = periodic_finite_difference_stress(
        system,
        cutoff_hartree=2.0,
        kpoint_mesh=_mesh(),
        n_bands=1,
        config=PeriodicStressConfig(
            mode="symmetric",
            electronic_response="reconverged",
        ),
    )

    expected_pressure = float(np.trace(target) / 3.0)
    np.testing.assert_allclose(
        isotropic.stress,
        np.eye(3) * expected_pressure,
        atol=1e-6,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        np.diag(diagonal.stress),
        np.diag(target),
        atol=1e-6,
        rtol=0.0,
    )
    np.testing.assert_allclose(symmetric.stress, target, atol=1e-6, rtol=0.0)
    assert symmetric.pressure == pytest.approx(expected_pressure, abs=1e-6)
    assert isotropic.scf_evaluations == 3
    assert diagonal.scf_evaluations == 7
    assert symmetric.scf_evaluations == 13
    assert isotropic.continuation_density_uses == 2
    assert all(value is None for value in (calls[0], calls[3], calls[10]))
    assert symmetric.to_dict()["sign_convention"] == "compression-positive"


def test_periodic_stress_rejects_active_plane_wave_topology_crossing(monkeypatch):
    system = _system()
    _mock_elastic_scf(monkeypatch, system, np.eye(3), drift_topology=True)

    with pytest.raises(ValueError, match="fixed integer-G topology"):
        periodic_finite_difference_stress(
            system,
            cutoff_hartree=2.0,
            kpoint_mesh=_mesh(),
            n_bands=1,
            config=PeriodicStressConfig(
                mode="isotropic",
                electronic_response="reconverged",
            ),
        )


def test_periodic_stress_is_invariant_to_translation_and_equivalent_cell_basis(
    monkeypatch,
):
    system = _system()
    pressure = 0.015
    _mock_volume_only_scf(monkeypatch, pressure)
    matrix = np.asarray(system.grid.cell.matrix, dtype=np.float64)
    translated = system.with_positions(np.asarray(system.positions) + matrix[0])
    unimodular = np.asarray(((1.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
    equivalent = system.with_cell(unimodular @ matrix, scale_positions=False)
    config = PeriodicStressConfig(
        mode="symmetric",
        electronic_response="reconverged",
    )

    reports = [
        periodic_finite_difference_stress(
            candidate,
            cutoff_hartree=2.0,
            kpoint_mesh=_mesh(),
            n_bands=1,
            config=config,
        )
        for candidate in (system, translated, equivalent)
    ]

    for report in reports:
        np.testing.assert_allclose(
            report.stress,
            pressure * np.eye(3),
            atol=2.0e-6,
            rtol=0.0,
        )


def test_periodic_system_cell_update_preserves_fractional_or_cartesian_positions():
    system = _system()
    original_cell = np.asarray(system.grid.cell.matrix, dtype=np.float64)
    fractional = np.asarray(system.positions) @ np.linalg.inv(original_cell)
    replacement = original_cell @ np.diag((1.1, 0.9, 1.05))

    scaled = system.with_cell(replacement)
    fixed = system.with_cell(replacement, scale_positions=False)

    np.testing.assert_allclose(
        np.asarray(scaled.positions) @ np.linalg.inv(replacement),
        fractional,
        atol=1e-12,
    )
    np.testing.assert_array_equal(fixed.positions, system.positions)
    assert scaled.grid.shape == system.grid.shape
    assert scaled.pseudopotentials == system.pseudopotentials
    with pytest.raises(ValueError, match="scale_positions"):
        system.with_cell(replacement, scale_positions=1)  # type: ignore[arg-type]


def test_periodic_stress_config_fails_closed():
    with pytest.raises(ValueError, match="stress mode"):
        PeriodicStressConfig(mode="cell")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strain_step"):
        PeriodicStressConfig(strain_step=0.0)
    with pytest.raises(ValueError, match="reuse_scf_state"):
        PeriodicStressConfig(reuse_scf_state=1)  # type: ignore[arg-type]


def test_frozen_variational_stress_uses_one_real_base_scf(monkeypatch):
    from mlx_atomistic.dft import (
        PeriodicGTHNonlocalOperator,
        _periodic_analytic_stress,
        _periodic_frozen_energy,
    )
    from mlx_atomistic.dft._periodic_analytic_stress import (
        _PeriodicAnalyticStressGraph,
    )
    from mlx_atomistic.dft.gga import ProductionPBEExchangeCorrelation

    system = _small_silicon_system()
    mesh = _mesh()
    scf_config = PeriodicSCFConfig(
        max_iterations=30,
        density_tolerance=2.0e-4,
        energy_tolerance=2.0e-5,
        orbital_tolerance=2.0e-4,
    )
    report = periodic_finite_difference_stress(
        system,
        cutoff_hartree=2.0,
        kpoint_mesh=mesh,
        n_bands=2,
        config=PeriodicStressConfig(mode="isotropic"),
        scf_config=scf_config,
    )
    density_calls = []
    density_from_kpoints = _periodic_frozen_energy._density_from_kpoints

    def build_density(*args, **kwargs):
        density_calls.append(1)
        return density_from_kpoints(*args, **kwargs)

    def unexpected(*args, **kwargs):
        pytest.fail("base stress rebuilt an existing immutable input")

    cache = report.base_scf._retained_projector_cache
    assert cache is not None and cache.current_bytes > 0
    retained_bytes = cache.current_bytes
    with monkeypatch.context() as patch:
        patch.setattr(_periodic_frozen_energy, "_density_from_kpoints", build_density)
        patch.setattr(_periodic_analytic_stress, "_density_from_kpoints", unexpected)
        patch.setattr(_periodic_analytic_stress, "periodic_ewald_energy", unexpected)
        patch.setattr(PeriodicGTHNonlocalOperator, "_generate_flattened_projectors", unexpected)
        analytic = periodic_analytic_stress(
            system,
            cutoff_hartree=2.0,
            kpoint_mesh=mesh,
            n_bands=2,
            config=PeriodicStressConfig(mode="isotropic"),
            scf_config=scf_config,
            base_result=report.base_scf,
        )

    assert density_calls == [1]
    assert cache.current_bytes == retained_bytes and not cache._closed
    assert np.isfinite(report.pressure)
    assert report.scf_evaluations == 1
    assert report.base_variational_energy_error is not None
    assert report.base_variational_energy_error <= report.config.variational_energy_tolerance
    assert all(sample.scf_iterations is None for sample in report.samples)
    assert analytic.method == "analytic"
    assert analytic.scf_evaluations == 0
    assert analytic.base_variational_energy_error is not None
    assert analytic.base_variational_energy_error <= analytic.config.variational_energy_tolerance
    assert analytic.pressure == pytest.approx(report.pressure, abs=2.0e-6)
    assert set(analytic.base_energy_by_term) == {
        "kinetic",
        "local_gth",
        "nonlocal_gth",
        "hartree",
        "xc",
        "ion_ewald",
        "entropy_correction",
        "stationary_reference_correction",
        "total",
    }

    graph = _PeriodicAnalyticStressGraph(
        system,
        report.base_scf,
        ProductionPBEExchangeCorrelation(),
    )
    zero = mx.zeros((3, 3), dtype=mx.float32)
    step = 2.0e-3
    shear = mx.zeros((3, 3), dtype=mx.float32)
    shear = shear.at[0, 1].add(0.5)
    shear = shear.at[1, 0].add(0.5)
    derivatives = [
        mx.grad(
            lambda strain, component=index: graph.energy_terms(strain)[component]
        )(zero)
        for index in range(len(graph.energy_terms(zero)))
    ]
    mx.eval(*derivatives)
    for direction in (mx.eye(3, dtype=mx.float32), shear):
        plus = graph.energy_terms(step * direction)
        minus = graph.energy_terms(-step * direction)
        mx.eval(*plus, *minus)
        for derivative, plus_term, minus_term in zip(
            derivatives,
            plus,
            minus,
            strict=True,
        ):
            analytic_directional = float(mx.sum(derivative * direction))
            central_directional = (
                float(plus_term) - float(minus_term)
            ) / (2.0 * step)
            assert analytic_directional == pytest.approx(
                central_directional,
                abs=3.0e-4,
            )


def test_periodic_stress_fails_closed_on_collinear_spin_config_and_state():
    from mlx_atomistic.dft import PeriodicCollinearSpinConfig, PeriodicSpinChannelResult

    system = _small_silicon_system()
    mesh = _mesh()
    spin_scf = PeriodicSCFConfig(
        spin=PeriodicCollinearSpinConfig(
            mode="fixed_magnetization",
            magnetization=0.0,
        )
    )

    with pytest.raises(ValueError, match="collinear spin"):
        periodic_analytic_stress(
            system,
            cutoff_hartree=2.0,
            kpoint_mesh=mesh,
            scf_config=spin_scf,
        )
    with pytest.raises(ValueError, match="collinear spin"):
        periodic_finite_difference_stress(
            system,
            cutoff_hartree=2.0,
            kpoint_mesh=mesh,
            scf_config=spin_scf,
        )

    density = mx.full(
        system.grid.shape,
        system.electron_count / system.grid.volume,
        dtype=mx.float32,
    )
    spin_result = PeriodicSCFResult(
        converged=True,
        status="converged",
        iterations=1,
        total_energy=-1.0,
        electron_count=system.electron_count,
        density_residual=1.0e-7,
        energy_delta=1.0e-8,
        density=density,
        kpoints=(),
        energy_by_term={"total": -1.0},
        history=(),
        timings={},
        system_fingerprint=system.fingerprint,
        spin_channels=(
            PeriodicSpinChannelResult("up", 2.0, 0.5 * density, (), None),
            PeriodicSpinChannelResult("down", 2.0, 0.5 * density, (), None),
        ),
    )
    with pytest.raises(ValueError, match="spin-polarized"):
        periodic_analytic_stress(
            system,
            cutoff_hartree=2.0,
            kpoint_mesh=mesh,
            base_result=spin_result,
        )
    with pytest.raises(ValueError, match="spin-polarized"):
        periodic_finite_difference_stress(
            system,
            cutoff_hartree=2.0,
            kpoint_mesh=mesh,
            base_result=spin_result,
        )


def test_periodic_analytic_stress_chunked_kpoints_and_upf_match_oracles():
    from mlx_atomistic.dft import (
        MonkhorstPackGrid,
        NonlocalProjectorData,
        RadialGrid,
        run_periodic_scf,
    )
    from mlx_atomistic.dft._periodic_analytic_stress import (
        _PeriodicAnalyticStressGraph,
    )
    from mlx_atomistic.dft.gga import ProductionPBEExchangeCorrelation

    # Verify chunked k-point AD matches unchunked graph across >8 owned k-points.
    system = _small_silicon_system()
    # 3x3x2 = 18 k-points -> 9 owned representatives with time-reversal (> chunk size 8).
    mesh = MonkhorstPackGrid((3, 3, 2))
    scf_config = PeriodicSCFConfig(
        max_iterations=25,
        density_tolerance=2.0e-4,
        energy_tolerance=2.0e-5,
        orbital_tolerance=2.0e-4,
    )
    base_scf = run_periodic_scf(
        system,
        cutoff_hartree=2.0,
        kpoint_mesh=mesh,
        n_bands=2,
        config=scf_config,
    )
    assert base_scf.converged
    assert len(base_scf.owned_kpoints) > 8
    analytic = periodic_analytic_stress(
        system,
        cutoff_hartree=2.0,
        kpoint_mesh=mesh,
        n_bands=2,
        config=PeriodicStressConfig(mode="symmetric"),
        scf_config=scf_config,
        base_result=base_scf,
    )
    graph = _PeriodicAnalyticStressGraph(
        system,
        base_scf,
        ProductionPBEExchangeCorrelation(),
    )
    zero = mx.zeros((3, 3), dtype=mx.float32)
    unchunked_grad = mx.grad(lambda s: graph.energy_terms(s).total)(zero)
    mx.eval(unchunked_grad)
    from mlx_atomistic.dft.periodic_electrostatics import periodic_ewald_stress

    raw = -np.asarray(unchunked_grad, dtype=np.float64) / graph.base_volume
    raw += periodic_ewald_stress(system.charges, system.positions, system.grid.cell)
    expected_stress = 0.5 * (raw + raw.T)
    np.testing.assert_allclose(analytic.stress, expected_stress, atol=2.0e-6)

    # Verify analytic UPF stress matches frozen-variational FD stress.
    gth = system.pseudopotential
    radii = np.linspace(0.0, 12.0, 4001, dtype=np.float64)
    dr = float(radii[1] - radii[0])
    local_grid = RadialGrid(
        radii,
        gth.local_potential(radii),
        integration_weights=np.full(radii.shape, dr),
    )
    upf = PseudopotentialData(
        element="Si",
        format=PseudopotentialFormat.UPF,
        valence_charge=4.0,
        local_grid=local_grid,
        nonlocal_projectors=(
            NonlocalProjectorData(
                angular_momentum=0,
                values=tuple(radii * np.exp(-0.75 * radii**2)),
                radial_grid=local_grid,
                metadata={"radial_representation": "r_beta"},
            ),
            NonlocalProjectorData(
                angular_momentum=1,
                values=tuple(radii**2 * np.exp(-0.85 * radii**2)),
                radial_grid=local_grid,
                metadata={"radial_representation": "r_beta"},
            ),
        ),
        nonlocal_coupling_matrix=((1.1, 0.0), (0.0, 0.6)),
        metadata={
            "version": "stress-test-upf",
            "pseudo_type": "NC",
            "relativistic": "scalar",
            "functional": "PBE",
            "is_ultrasoft": False,
            "is_paw": False,
            "has_so": False,
            "core_correction": False,
        },
    )
    upf_system = PeriodicDFTSystem(
        (6.0, 6.0, 6.0),
        (6, 6, 6),
        ((1.2, 1.8, 2.4),),
        upf,
    )
    upf_fd = periodic_finite_difference_stress(
        upf_system,
        cutoff_hartree=2.0,
        kpoint_mesh=_mesh(),
        n_bands=2,
        config=PeriodicStressConfig(mode="isotropic"),
        scf_config=scf_config,
    )
    upf_analytic = periodic_analytic_stress(
        upf_system,
        cutoff_hartree=2.0,
        kpoint_mesh=_mesh(),
        n_bands=2,
        config=PeriodicStressConfig(mode="isotropic"),
        scf_config=scf_config,
        base_result=upf_fd.base_scf,
    )
    assert upf_analytic.pressure == pytest.approx(upf_fd.pressure, abs=5.0e-6)
