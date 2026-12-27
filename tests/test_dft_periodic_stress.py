from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission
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
from tests.helpers.metal import metal_device
from tests.test_dft_spin_frozen_stress import _smooth_upf_pseudo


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
            config=PeriodicStressConfig(electronic_response="reconverged"),
            scf_config=spin_scf,
        )
    with pytest.raises(ValueError, match="collinear spin"):
        periodic_finite_difference_stress(
            system,
            cutoff_hartree=2.0,
            kpoint_mesh=mesh,
            config=PeriodicStressConfig(electronic_response="reconverged"),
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
    # The 4^3 fixture omits (+2, 0, 0) at 1.61828 Ha for shifted MP k=(-1/3, -1/3, -1/4),
    # so keep it as a refusal control and use the smallest complete grid (5, 5, 5).
    clipped_system = _small_silicon_system()
    # 3x3x2 = 18 k-points -> 9 owned representatives with time-reversal (> chunk size 8).
    mesh = MonkhorstPackGrid((3, 3, 2))
    scf_config = PeriodicSCFConfig(
        max_iterations=25,
        density_tolerance=2.0e-4,
        energy_tolerance=2.0e-5,
        orbital_tolerance=2.0e-4,
    )
    with pytest.raises(ValueError, match="clips the plane-wave wavefunction basis"):
        run_periodic_scf(
            clipped_system,
            cutoff_hartree=2.0,
            kpoint_mesh=mesh,
            n_bands=2,
            config=scf_config,
        )
    system = PeriodicDFTSystem(
        clipped_system.grid.cell,
        (5, 5, 5),
        clipped_system.positions,
        clipped_system.pseudopotential,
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


def test_analytic_stress_grid_reductions_match_float64_oracle_and_strain():
    from math import pi, sqrt

    from mlx_atomistic.dft import _periodic_analytic_stress as mod
    from mlx_atomistic.dft.gga import ProductionPBEExchangeCorrelation

    # Compact deterministic grid with a dominant G=0 / core peak and a long tail.
    shape = (24, 24, 24)
    grid_size = int(np.prod(shape))
    cell = np.diag([9.3, 9.3, 10.2])
    base_vol = float(np.linalg.det(cell))
    recip_cell = 2.0 * np.pi * np.linalg.inv(cell).T
    freqs = [np.fft.fftfreq(n, d=1.0 / n) for n in shape]
    gx, gy, gz = np.meshgrid(*freqs, indexing="ij")
    g_vecs_np = (np.stack([gx, gy, gz], axis=-1) @ recip_cell).astype(np.float32)

    r_grid = (
        np.stack(
            np.meshgrid(*[np.linspace(0, 1, n, endpoint=False) for n in shape], indexing="ij"),
            axis=-1,
        )
        @ cell
    )
    centers = (np.array([2.0, 2.0, 2.0]), np.array([5.0, 5.0, 5.0]))
    rho_r = np.full(shape, 48.0 / base_vol, dtype=np.float64)
    for center in centers:
        dr = r_grid - center
        dr -= np.round(dr @ np.linalg.inv(cell)) @ cell
        rho_r += 6.0 * np.exp(-np.sum(dr**2, axis=-1) / 0.25)
    rho_r *= 48.0 / (np.sum(rho_r) * base_vol / grid_size)
    rho_f32 = mx.array(rho_r.astype(np.float32))
    rho_g_mx = mx.fft.fftn(rho_f32)
    mx.eval(rho_g_mx)
    rho_g_np = np.asarray(rho_g_mx, dtype=np.complex64)

    pseudo = PseudopotentialData(
        element="O",
        format=PseudopotentialFormat.GTH,
        valence_charge=6.0,
        gth_rloc=0.25,
        gth_coefficients=(-16.0, 2.4),
    )
    phase_np = sum(
        np.exp(-1j * (g_vecs_np.astype(np.float64) @ center)) for center in centers
    ).astype(np.complex64)
    phase_mx = mx.array(phase_np)
    g_vecs_mx = mx.array(g_vecs_np)
    zero = mx.zeros((3, 3), dtype=mx.float32)

    # 1. Local Parseval: float64 forward energy, volume derivative, and full strain trace.
    def np_local_f64(iso_eps: float) -> float:
        vscale = (1.0 + iso_eps) ** 3
        vol = base_vol * vscale
        g_scaled = g_vecs_np.astype(np.float64) / (1.0 + iso_eps)
        g2 = np.sum(g_scaled**2, axis=-1)
        rloc, c1, c2, zion = 0.25, -16.0, 2.4, 6.0
        rq2 = g2 * rloc * rloc
        poly = c1 + c2 * (3.0 - rq2)
        safe_g2 = np.where(g2 > 1e-14, g2, 1.0)
        nz = (
            4.0
            * pi
            * np.exp(-0.5 * rq2)
            * (-zion / safe_g2 + sqrt(pi / 2.0) * rloc**3 * poly)
            / vol
        )
        z0 = (2.0 * pi * rloc**2 * zion + (2.0 * pi) ** 1.5 * rloc**3 * (c1 + 3.0 * c2)) / vol
        single = np.where(g2 > 1e-14, nz, z0)
        dg = rho_g_np.astype(np.complex128) / vscale
        real_terms = dg.real * (single * phase_np.real.astype(np.float64)) + dg.imag * (
            single * phase_np.imag.astype(np.float64)
        )
        return float(np.sum(real_terms, dtype=np.float64) * vol / grid_size)

    def local_energy(strain: mx.array) -> mx.array:
        deform = mx.eye(3, dtype=mx.float64) + strain.astype(mx.float64)
        vol_scale = mod._determinant_3x3(deform)
        vol = base_vol * vol_scale
        rv64 = mod._apply_3x3(g_vecs_mx.astype(mx.float64), mx.transpose(mod._inverse_3x3(deform)))
        g2 = mx.sum(rv64 * rv64, axis=-1).astype(mx.float32)
        return mod._local_energy_parseval(
            rho_g_mx,
            g2,
            vol,
            vol_scale,
            base_vol,
            grid_size,
            pseudopotential_format=PseudopotentialFormat.GTH,
            species_pseudopotentials=(pseudo,),
            species_phases=(phase_mx,),
            species_upf_tables=(),
        )

    h = 1.0e-6
    ref_e_loc = np_local_f64(0.0)
    ref_tr_loc = (np_local_f64(h) - np_local_f64(-h)) / (2.0 * h)
    loc_val, loc_grad = mx.value_and_grad(local_energy)(zero)
    g2_fixed = mx.sum(g_vecs_mx * g_vecs_mx, axis=-1)
    loc_dvs = mx.grad(
        lambda vs: mod._local_energy_parseval(
            rho_g_mx,
            g2_fixed,
            base_vol * vs,
            vs,
            base_vol,
            grid_size,
            pseudopotential_format=PseudopotentialFormat.GTH,
            species_pseudopotentials=(pseudo,),
            species_phases=(phase_mx,),
            species_upf_tables=(),
        )
    )(mx.array(1.0, dtype=mx.float32))
    mx.eval(loc_val, loc_grad, loc_dvs)
    assert float(loc_val) == pytest.approx(ref_e_loc, abs=2.0e-5)
    assert float(loc_dvs) == pytest.approx(-ref_e_loc, abs=2.0e-5)
    assert float(np.trace(np.asarray(loc_grad, dtype=np.float64))) == pytest.approx(
        ref_tr_loc, abs=5.0e-5
    )

    # 2. Hartree Parseval: float64 forward sum and exact virial trace tr(dE_H/dstrain) == -E_H.
    g2_zero = np.sum(g_vecs_np.astype(np.float64) ** 2, axis=-1)
    safe_g2_zero = np.where(g2_zero > 1e-14, g2_zero, 1.0)
    h_terms_np = np.where(
        g2_zero > 1e-14,
        (rho_g_np.real.astype(np.float64) ** 2 + rho_g_np.imag.astype(np.float64) ** 2)
        / safe_g2_zero,
        0.0,
    )
    ref_e_hartree = float(
        (2.0 * pi * base_vol / (grid_size * grid_size)) * np.sum(h_terms_np, dtype=np.float64)
    )

    def hartree_energy(strain: mx.array) -> mx.array:
        deform = mx.eye(3, dtype=mx.float64) + strain.astype(mx.float64)
        vol_scale = mod._determinant_3x3(deform)
        vol = base_vol * vol_scale
        rv64 = mod._apply_3x3(g_vecs_mx.astype(mx.float64), mx.transpose(mod._inverse_3x3(deform)))
        g2 = mx.sum(rv64 * rv64, axis=-1).astype(mx.float32)
        return mod._hartree_energy_parseval(rho_g_mx, g2, vol, vol_scale, grid_size)

    h_val, h_grad = mx.value_and_grad(hartree_energy)(zero)
    mx.eval(h_val, h_grad)
    assert float(h_val) == pytest.approx(ref_e_hartree, rel=1.0e-6)
    assert float(np.trace(np.asarray(h_grad, dtype=np.float64))) == pytest.approx(
        -ref_e_hartree, rel=1.0e-6
    )

    # 3. XC grid reduction: matches float64 sum of identical energy_density with live gradient.
    xc_fn = ProductionPBEExchangeCorrelation()
    grad_zero = mx.stack(
        [mx.real(mx.fft.ifftn(1j * g_vecs_mx[..., ax] * rho_g_mx)) for ax in range(3)],
        axis=0,
    )
    ed_zero = xc_fn._energy_density_from_gradient(rho_f32, grad_zero, 1.0e-12)
    mx.eval(ed_zero)
    ref_e_xc = float(np.sum(np.asarray(ed_zero, dtype=np.float64)) * base_vol / grid_size)

    def xc_energy(strain: mx.array) -> mx.array:
        deform = mx.eye(3, dtype=mx.float64) + strain.astype(mx.float64)
        vol_scale = mod._determinant_3x3(deform)
        vol = base_vol * vol_scale
        rv = mod._apply_3x3(
            g_vecs_mx.astype(mx.float64), mx.transpose(mod._inverse_3x3(deform))
        ).astype(mx.float32)
        dens = mod._scale_real_by_inv_volume(rho_f32, vol_scale)
        dg = mod._scale_complex_by_inv_volume(rho_g_mx, vol_scale)
        return mod._xc_energy_from_density_g(xc_fn, dens, dg, rv, vol, grid_size)

    xc_val, xc_grad = mx.value_and_grad(xc_energy)(zero)
    xc_h = 1.0e-3
    xc_p = xc_energy(mx.eye(3, dtype=mx.float32) * xc_h)
    xc_m = xc_energy(mx.eye(3, dtype=mx.float32) * (-xc_h))
    mx.eval(xc_val, xc_grad, xc_p, xc_m)
    assert float(xc_val) == pytest.approx(ref_e_xc, abs=2.0e-5)
    assert float(np.trace(np.asarray(xc_grad, dtype=np.float64))) == pytest.approx(
        (float(xc_p) - float(xc_m)) / (2.0 * xc_h), abs=5.0e-3
    )


def test_analytic_stress_graph_requests_no_memory_and_non_cpu_stays_f32(
    monkeypatch: pytest.MonkeyPatch,
):
    from mlx_atomistic.dft import _periodic_analytic_stress as mod
    from mlx_atomistic.dft import run_periodic_scf
    from mlx_atomistic.dft.gga import ProductionPBEExchangeCorrelation

    system = _small_silicon_system()
    scf_config = PeriodicSCFConfig(
        max_iterations=25,
        density_tolerance=2.0e-4,
        energy_tolerance=2.0e-5,
        orbital_tolerance=2.0e-4,
    )
    base_scf = run_periodic_scf(
        system,
        cutoff_hartree=2.0,
        kpoint_mesh=_mesh(),
        n_bands=2,
        config=scf_config,
    )
    # The public stress function has reserved the whole working set before this point.
    monkeypatch.setattr(_admission, "admit", lambda **_kw: pytest.fail("second request"))
    graph = mod._PeriodicAnalyticStressGraph(
        system,
        base_scf,
        ProductionPBEExchangeCorrelation(),
    )
    zero = mx.zeros((3, 3), dtype=mx.float32)
    (grid_total, _terms), grid_grad = mx.value_and_grad(graph._grid_terms)(zero)
    mx.eval(grid_total, grid_grad)

    # Non-CPU route stays on float32 without float64 casts.
    monkeypatch.setattr(mod, "_is_cpu_device", lambda: False)
    graph_non_cpu = mod._PeriodicAnalyticStressGraph(
        system,
        base_scf,
        ProductionPBEExchangeCorrelation(),
    )
    sample = mx.array([1.0, 2.0, 3.0], dtype=mx.float32)
    reduced = mod._stable_scaled_real_sum(sample, mx.array(2.0, dtype=mx.float32), factor=0.5)
    mx.eval(reduced)
    assert reduced.dtype == mx.float32
    assert float(reduced) == pytest.approx(6.0, abs=1.0e-6)
    (grid_non_cpu, _), grad_non_cpu = mx.value_and_grad(graph_non_cpu._grid_terms)(zero)
    mx.eval(grid_non_cpu, grad_non_cpu)
    assert grid_non_cpu.dtype == mx.float32
    assert grad_non_cpu.dtype == mx.float32


@pytest.fixture(scope="module")
def _unpolarized_stress_sources():
    """Return converged GTH, UPF, and UPF core-correction states on grids that need memory."""

    from mlx_atomistic.dft import run_periodic_scf

    silicon = _small_silicon_system()
    upf_positions = ((1.2, 1.8, 2.4), (3.9, 2.0, 4.1))
    systems = {
        "gth": PeriodicDFTSystem(
            silicon.grid.cell, (20, 20, 20), silicon.positions, silicon.pseudopotential
        ),
        "upf": PeriodicDFTSystem(
            (7.0, 7.0, 7.0), (16, 16, 16), upf_positions, _smooth_upf_pseudo(core_amplitude=None)
        ),
        "nlcc": PeriodicDFTSystem(
            (7.0, 7.0, 7.0), (16, 16, 16), upf_positions, _smooth_upf_pseudo(core_amplitude=0.046)
        ),
    }
    scf_config = PeriodicSCFConfig(
        max_iterations=40,
        density_tolerance=1.0e-5,
        energy_tolerance=1.0e-6,
        orbital_tolerance=1.0e-5,
    )
    sources = {}
    for kind, system in systems.items():
        controls = {
            "cutoff_hartree": 2.0,
            "kpoint_mesh": _mesh(),
            "n_bands": int(system.electron_count) // 2,
        }
        result = run_periodic_scf(system, config=scf_config, **controls)
        assert result.converged
        sources[kind] = (system, {**controls, "scf_config": scf_config, "base_result": result})
    return sources


@pytest.mark.parametrize("kind", ["gth", "upf", "nlcc"])
@pytest.mark.parametrize("entry", ["analytic", "finite_difference"])
def test_unpolarized_stress_requests_its_whole_workspace_before_any_work(
    _unpolarized_stress_sources, monkeypatch, entry, kind
):
    """Verify one request covers the measured peak, and a limit just below it stops all work."""

    from mlx_atomistic.dft import _periodic_analytic_stress as analytic_module
    from mlx_atomistic.dft import periodic_stress as module
    from mlx_atomistic.dft import periodic_upf

    system, controls = _unpolarized_stress_sources[kind]
    stress = {
        "analytic": periodic_analytic_stress,
        "finite_difference": periodic_finite_difference_stress,
    }[entry]
    config = PeriodicStressConfig(mode="isotropic")
    reserve = _admission.admit
    requests: list[int] = []

    def limited(limit):
        def admit(planned_bytes=0, *, additional_bytes=0, **options):
            requests.append(additional_bytes)
            if limit is not None and additional_bytes > limit:
                raise MemoryError("compute admission denied")
            return reserve(planned_bytes, additional_bytes=additional_bytes, **options)

        return admit

    # A cold spline cache, as in the first stress call of a process.
    periodic_upf._clear_upf_spline_cache()
    monkeypatch.setattr(_admission, "admit", limited(None))
    mx.clear_cache()
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    accepted = stress(system, config=config, **controls)
    peak = mx.get_peak_memory() - before
    assert len(requests) == 1
    assert requests[0] >= peak

    periodic_upf._clear_upf_spline_cache()
    monkeypatch.setattr(_admission, "admit", limited(requests[0]))
    at_limit = stress(system, config=config, **controls)
    np.testing.assert_array_equal(at_limit.stress, accepted.stress)

    def forbidden(*_args, **_kwargs):
        pytest.fail("the calculation started before its memory was reserved")

    monkeypatch.setattr(_admission, "admit", limited(requests[0] - 1))
    monkeypatch.setattr(module, "_evaluate_periodic_frozen_energy", forbidden)
    monkeypatch.setattr(module, "_evaluate_periodic_analytic_stress", forbidden)
    monkeypatch.setattr(periodic_upf, "_get_upf_radial_spline_table", forbidden)
    monkeypatch.setattr(analytic_module, "_get_upf_radial_spline_table", forbidden)
    with pytest.raises(MemoryError, match="denied"):
        stress(system, config=config, **controls)


def _eight_silicon_atoms() -> PeriodicDFTSystem:
    """Return a cell where bands and projectors need more memory than the grid fields."""

    length = 10.26
    sites = np.array(
        [(0, 0, 0), (0, 2, 2), (2, 0, 2), (2, 2, 0), (1, 1, 1), (1, 3, 3), (3, 1, 3), (3, 3, 1)]
    )
    return PeriodicDFTSystem(
        (length,) * 3,
        (18, 18, 18),
        length * (sites / 4.0 + 0.01),
        _small_silicon_system().pseudopotential,
    )


def test_analytic_request_covers_the_projectors_of_one_kpoint():
    """Verify the k-point stage of a cell where projectors need more memory than the grid."""

    from mlx_atomistic.dft import _periodic_analytic_stress as mod
    from mlx_atomistic.dft import run_periodic_scf
    from mlx_atomistic.dft.gga import ProductionPBEExchangeCorrelation

    system = _eight_silicon_atoms()
    # Only the shapes matter here, so one SCF iteration is enough.
    source = run_periodic_scf(
        system,
        cutoff_hartree=5.0,
        kpoint_mesh=_mesh(),
        n_bands=16,
        config=PeriodicSCFConfig(max_iterations=1),
    )
    graph = mod._PeriodicAnalyticStressGraph(system, source, ProductionPBEExchangeCorrelation())
    zero = mx.zeros((3, 3), dtype=mx.float32)
    phases = graph._chunk_phases(0, 1)
    mx.eval(phases)
    mx.clear_cache()
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    value, grad = mx.value_and_grad(
        lambda strain: graph._kpoint_chunk_terms(strain, 0, 1, chunk_phases=phases)[0]
    )(zero)
    mx.eval(value, grad)
    peak = mx.get_peak_memory() - before
    # Leave out the grid derivative and the retained grids to compare this stage alone.
    estimate = mod._analytic_graph_bytes(
        system,
        (int(source.kpoints[0].basis.active_count),),
        channels=1,
        density_fields=1,
        grid_ad_bytes=0,
        band_count=16,
    )
    assert estimate - 61 * system.grid.size >= peak


@pytest.mark.gpu
@pytest.mark.parametrize("mesh_shape", [(1, 1, 1), (2, 2, 2)])
def test_unpolarized_stress_request_covers_the_metal_peak_of_many_bands(monkeypatch, mesh_shape):
    """Verify the band stage on Metal. It once kept the whole PBE derivative alive as well."""

    from mlx_atomistic.dft import MonkhorstPackGrid, run_periodic_scf
    from mlx_atomistic.dft import periodic_stress as module

    system = _eight_silicon_atoms()
    controls = {
        "cutoff_hartree": 5.0,
        "kpoint_mesh": MonkhorstPackGrid(mesh_shape),
        "n_bands": 16,
    }
    scf_config = PeriodicSCFConfig(
        max_iterations=40,
        density_tolerance=1.0e-4,
        energy_tolerance=1.0e-5,
        orbital_tolerance=1.0e-4,
    )
    requests: list[int] = []
    reserve = _admission.admit

    def recorded(planned_bytes=0, *, additional_bytes=0, **options):
        requests.append(additional_bytes)
        return reserve(planned_bytes, additional_bytes=additional_bytes, **options)

    evaluate = module._evaluate_periodic_frozen_energy
    devices = []

    def on_device(*args, **options):
        result = evaluate(*args, **options)
        devices.append(mx.default_device().type)
        return result

    pressures = []
    with metal_device(monkeypatch):
        base = run_periodic_scf(system, config=scf_config, **controls)
        assert base.converged
        monkeypatch.setattr(_admission, "admit", recorded)
        monkeypatch.setattr(module, "_evaluate_periodic_frozen_energy", on_device)
        for stress in (periodic_analytic_stress, periodic_finite_difference_stress):
            requests.clear()
            mx.clear_cache()
            before = mx.get_active_memory()
            mx.reset_peak_memory()
            result = stress(
                system,
                config=PeriodicStressConfig(mode="isotropic"),
                scf_config=scf_config,
                base_result=base,
                **controls,
            )
            assert len(requests) == 1
            assert requests[0] >= mx.get_peak_memory() - before
            pressures.append(result.pressure)
    # One analytic evaluation, then the base and four strained cells.
    assert devices == [mx.DeviceType.gpu] * 6
    assert pressures[0] == pytest.approx(pressures[1], abs=2.0e-6)


@pytest.mark.gpu
def test_analytic_stress_metal_route_matches_cpu():
    from mlx_atomistic.dft import run_periodic_scf

    if not mx.metal.is_available():
        pytest.skip("Metal backend unavailable")
    system = _small_silicon_system()
    scf_config = PeriodicSCFConfig(
        max_iterations=30,
        density_tolerance=2.0e-4,
        energy_tolerance=2.0e-5,
        orbital_tolerance=2.0e-4,
    )
    previous = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        base_cpu = run_periodic_scf(
            system,
            cutoff_hartree=2.0,
            kpoint_mesh=_mesh(),
            n_bands=2,
            config=scf_config,
        )
        stress_cpu = periodic_analytic_stress(
            system,
            cutoff_hartree=2.0,
            kpoint_mesh=_mesh(),
            n_bands=2,
            config=PeriodicStressConfig(mode="symmetric"),
            scf_config=scf_config,
            base_result=base_cpu,
        )

        mx.set_default_device(mx.gpu)
        assert mx.default_device() == mx.gpu
        base_gpu = run_periodic_scf(
            system,
            cutoff_hartree=2.0,
            kpoint_mesh=_mesh(),
            n_bands=2,
            config=scf_config,
        )
        stress_gpu = periodic_analytic_stress(
            system,
            cutoff_hartree=2.0,
            kpoint_mesh=_mesh(),
            n_bands=2,
            config=PeriodicStressConfig(mode="symmetric"),
            scf_config=scf_config,
            base_result=base_gpu,
        )
    finally:
        mx.set_default_device(previous)

    np.testing.assert_allclose(stress_gpu.stress, stress_cpu.stress, atol=5.0e-6, rtol=0.0)
    assert stress_gpu.pressure == pytest.approx(stress_cpu.pressure, abs=5.0e-6)


@pytest.fixture(scope="module")
def _electronic_source_stress_fixture():
    from mlx_atomistic.dft import (
        GammaCenteredGrid,
        LDAExchangeCorrelation,
        PeriodicDavidsonConfig,
        PeriodicFermiDiracSmearing,
        run_periodic_scf,
    )

    h_pseudo = PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.25,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )
    h1_sys = PeriodicDFTSystem((6.0, 6.0, 6.0), (6, 6, 6), ((3.0, 3.0, 3.0),), h_pseudo)
    h2_sys = PeriodicDFTSystem(
        (6.0, 6.0, 6.0), (6, 6, 6), ((2.0, 3.0, 3.0), (4.0, 3.0, 3.0)), h_pseudo
    )
    mesh = GammaCenteredGrid((1, 1, 1))

    def make_cfg(width: float | None) -> PeriodicSCFConfig:
        return PeriodicSCFConfig(
            max_iterations=36,
            mixer="diis",
            mixing_beta=0.45,
            density_tolerance=1.0e-5,
            energy_tolerance=1.0e-6,
            orbital_tolerance=1.0e-5,
            smearing=None if width is None else PeriodicFermiDiracSmearing(width),
            davidson=PeriodicDavidsonConfig(
                max_iterations=40,
                tolerance=8.0e-6,
                max_subspace_size=16,
            ),
        )

    scf_01 = run_periodic_scf(
        h1_sys, cutoff_hartree=2.5, kpoint_mesh=mesh, n_bands=2, config=make_cfg(0.01)
    )
    scf_lda = run_periodic_scf(
        h1_sys,
        cutoff_hartree=2.5,
        kpoint_mesh=mesh,
        n_bands=2,
        config=make_cfg(0.01),
        xc_functional=LDAExchangeCorrelation(),
    )
    scf_fixed = run_periodic_scf(
        h2_sys, cutoff_hartree=2.5, kpoint_mesh=mesh, n_bands=1, config=make_cfg(None)
    )
    assert scf_01.converged and scf_lda.converged and scf_fixed.converged
    return {
        "h1_sys": h1_sys,
        "h2_sys": h2_sys,
        "mesh": mesh,
        "make_cfg": make_cfg,
        "scf_01": scf_01,
        "scf_lda": scf_lda,
        "scf_fixed": scf_fixed,
    }


@pytest.mark.parametrize(
    ("route", "response"),
    [
        ("analytic", "frozen_variational"),
        ("finite_difference", "frozen_variational"),
        ("finite_difference", "reconverged"),
    ],
)
def test_stress_rejects_electronic_source_conflicts_before_work(
    _electronic_source_stress_fixture,
    monkeypatch,
    route,
    response,
):
    from dataclasses import replace

    import mlx_atomistic.dft.periodic_stress as module
    from mlx_atomistic.dft import (
        LDAExchangeCorrelation,
        ProductionPBEExchangeCorrelation,
    )

    fx = _electronic_source_stress_fixture
    h1_sys, h2_sys, mesh = fx["h1_sys"], fx["h2_sys"], fx["mesh"]
    make_cfg = fx["make_cfg"]
    scf_01, scf_lda, scf_fixed = fx["scf_01"], fx["scf_lda"], fx["scf_fixed"]
    stress_fn = (
        periodic_analytic_stress if route == "analytic" else periodic_finite_difference_stress
    )
    stress_cfg = PeriodicStressConfig(mode="isotropic", electronic_response=response)

    def _forbid(*_args, **_kwargs):
        pytest.fail("conflicting electronic source reached frozen, seed, or SCF work")

    monkeypatch.setattr(module, "_evaluate_periodic_frozen_energy", _forbid)
    monkeypatch.setattr(module, "_active_integer_sets", _forbid)
    monkeypatch.setattr(module, "run_periodic_scf", _forbid)
    monkeypatch.setattr(module, "_run_periodic_scf_fixed_topology", _forbid)

    # 1. Conflicting explicit smearing widths (0.01 source vs 0.20 request).
    with pytest.raises(ValueError, match="smearing width"):
        stress_fn(
            h1_sys,
            cutoff_hartree=2.5,
            kpoint_mesh=mesh,
            n_bands=2,
            config=stress_cfg,
            scf_config=make_cfg(0.20),
            base_result=scf_01,
        )

    # 2. Smeared source with explicit fixed-occupation scf_config (no silent inheritance).
    with pytest.raises(ValueError, match="fixed-occupation scf_config"):
        stress_fn(
            h1_sys,
            cutoff_hartree=2.5,
            kpoint_mesh=mesh,
            n_bands=2,
            config=stress_cfg,
            scf_config=make_cfg(None),
            base_result=scf_01,
        )

    # 3. Fixed-occupation source with explicit smeared scf_config.
    with pytest.raises(ValueError, match="conflicts with requested smearing"):
        stress_fn(
            h2_sys,
            cutoff_hartree=2.5,
            kpoint_mesh=mesh,
            n_bands=1,
            config=stress_cfg,
            scf_config=make_cfg(0.01),
            base_result=scf_fixed,
        )

    # 4. Demonstrable XC functional conflicts (default PBE vs LDA, and PBE vs LDA).
    for base, xc_arg in (
        (scf_lda, None),
        (scf_lda, ProductionPBEExchangeCorrelation()),
        (scf_01, LDAExchangeCorrelation()),
    ):
        with pytest.raises(ValueError, match="XC functional"):
            stress_fn(
                h1_sys,
                cutoff_hartree=2.5,
                kpoint_mesh=mesh,
                n_bands=2,
                config=stress_cfg,
                scf_config=make_cfg(0.01),
                xc_functional=xc_arg,
                base_result=base,
            )

    # 5. Stored k-point band counts must agree even when n_bands is omitted.
    pt0 = scf_01.kpoints[0]
    two_k_mesh = KPointMesh(
        [
            KPoint((0.0, 0.0, 0.0), weight=0.5, coordinate_system="reduced"),
            KPoint((0.25, 0.0, 0.0), weight=0.5, coordinate_system="reduced"),
        ]
    )
    short_eigen = SimpleNamespace(eigenvalues=np.zeros(1, dtype=np.float32))
    inconsistent = replace(
        scf_01,
        kpoints=(
            replace(pt0, reduced_kpoint=(0.0, 0.0, 0.0), weight=0.5),
            replace(pt0, reduced_kpoint=(0.25, 0.0, 0.0), weight=0.5, eigen=short_eigen),
        ),
    )
    with pytest.raises(ValueError, match="inconsistent band counts"):
        stress_fn(
            h1_sys,
            cutoff_hartree=2.5,
            kpoint_mesh=two_k_mesh,
            n_bands=None,
            config=stress_cfg,
            scf_config=None,
            base_result=inconsistent,
        )


def test_stress_electronic_source_matched_calls_and_omissions(
    _electronic_source_stress_fixture,
):
    import mlx_atomistic.dft.periodic_stress as module
    from mlx_atomistic.dft import LDAExchangeCorrelation

    fx = _electronic_source_stress_fixture
    h1_sys, mesh, make_cfg = fx["h1_sys"], fx["mesh"], fx["make_cfg"]
    scf_01, scf_lda = fx["scf_01"], fx["scf_lda"]
    iso_fv = PeriodicStressConfig(mode="isotropic", electronic_response="frozen_variational")
    iso_rc = PeriodicStressConfig(mode="isotropic", electronic_response="reconverged")

    # Matched explicit controls agree tightly across all three routes.
    an_explicit = periodic_analytic_stress(
        h1_sys,
        cutoff_hartree=2.5,
        kpoint_mesh=mesh,
        n_bands=2,
        config=iso_fv,
        scf_config=make_cfg(0.01),
        base_result=scf_01,
    )
    fv_explicit = periodic_finite_difference_stress(
        h1_sys,
        cutoff_hartree=2.5,
        kpoint_mesh=mesh,
        n_bands=2,
        config=iso_fv,
        scf_config=make_cfg(0.01),
        base_result=scf_01,
    )
    rc_explicit = periodic_finite_difference_stress(
        h1_sys,
        cutoff_hartree=2.5,
        kpoint_mesh=mesh,
        n_bands=2,
        config=iso_rc,
        scf_config=make_cfg(0.01),
        base_result=scf_01,
    )
    assert an_explicit.pressure == pytest.approx(fv_explicit.pressure, abs=5.0e-7)
    assert an_explicit.pressure == pytest.approx(rc_explicit.pressure, abs=5.0e-7)

    # Omitting scf_config and n_bands inherits source Fermi width and band count.
    an_omit = periodic_analytic_stress(
        h1_sys, cutoff_hartree=2.5, kpoint_mesh=mesh, config=iso_fv, base_result=scf_01
    )
    fv_omit = periodic_finite_difference_stress(
        h1_sys, cutoff_hartree=2.5, kpoint_mesh=mesh, config=iso_fv, base_result=scf_01
    )
    rc_omit = periodic_finite_difference_stress(
        h1_sys, cutoff_hartree=2.5, kpoint_mesh=mesh, config=iso_rc, base_result=scf_01
    )
    assert an_omit.pressure == pytest.approx(an_explicit.pressure, abs=1.0e-8)
    assert fv_omit.pressure == pytest.approx(fv_explicit.pressure, abs=1.0e-8)
    assert rc_omit.pressure == pytest.approx(rc_explicit.pressure, abs=5.0e-7)

    # Matched non-PBE XC remains valid on frozen and reconverged routes.
    lda_fv = periodic_finite_difference_stress(
        h1_sys,
        cutoff_hartree=2.5,
        kpoint_mesh=mesh,
        config=iso_fv,
        scf_config=make_cfg(0.01),
        xc_functional=LDAExchangeCorrelation(),
        base_result=scf_lda,
    )
    lda_rc = periodic_finite_difference_stress(
        h1_sys,
        cutoff_hartree=2.5,
        kpoint_mesh=mesh,
        config=iso_rc,
        scf_config=make_cfg(0.01),
        xc_functional=LDAExchangeCorrelation(),
        base_result=scf_lda,
    )
    assert lda_fv.pressure == pytest.approx(lda_rc.pressure, abs=5.0e-7)

    # Arbitrary XC callables without an explicit name are not inferred by class.
    unnamed_xc = SimpleNamespace(evaluate=lambda *_a, **_kw: None)
    module._validate_xc_match(scf_01, unnamed_xc, label="base_result")
