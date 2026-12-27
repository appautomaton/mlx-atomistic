"""Compact CPU tests for collinear spin frozen and analytic GTH stress."""

from __future__ import annotations

import copy
import math
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.dft import (
    GammaCenteredGrid,
    GTHProjectorChannel,
    LDAExchangeCorrelation,
    NonlocalProjectorData,
    PeriodicCollinearSpinConfig,
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicFermiDiracSmearing,
    PeriodicKohnShamOperator,
    PeriodicSCFConfig,
    PeriodicStressConfig,
    PlaneWaveBasis,
    ProductionPBEExchangeCorrelation,
    ProductionSpinPBEExchangeCorrelation,
    PseudopotentialData,
    PseudopotentialFormat,
    RadialGrid,
    cubic_reciprocal_symmetry_operations,
    optimize_periodic_cell,
    periodic_analytic_stress,
    periodic_finite_difference_stress,
    reduce_kpoint_mesh_by_symmetry,
    run_periodic_scf,
)
from mlx_atomistic.dft import _compact as compact_module
from mlx_atomistic.dft import _periodic_analytic_stress as analytic_module
from mlx_atomistic.dft import _periodic_frozen_energy as frozen_module
from mlx_atomistic.dft import _periodic_hamiltonian as hamiltonian_module
from mlx_atomistic.dft import periodic_cell_optimization as cell_opt_module
from mlx_atomistic.dft import periodic_stress as stress_module
from mlx_atomistic.dft import periodic_upf as upf_module


def _spy_compact_batch_lanes(scoped) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    density_lanes: list[tuple[int, int]] = []
    hpsi_lanes: list[tuple[int, int]] = []
    orig_to_real = compact_module._CompactBatch._to_unscaled_real
    orig_prep_batch = hamiltonian_module._CompactHamiltonianExecutor._prepare_batch

    def spied_to_real(self, *args, **kwargs):
        out = orig_to_real(self, *args, **kwargs)
        density_lanes.append((int(out.shape[0]), self.lane_capacity))
        return out

    def spied_prep_batch(self, ready_states):
        batch = orig_prep_batch(self, ready_states)
        hpsi_lanes.append((int(batch.values.shape[0]), batch.lane_capacity))
        return batch

    scoped.setattr(compact_module._CompactBatch, "_to_unscaled_real", spied_to_real)
    scoped.setattr(
        hamiltonian_module._CompactHamiltonianExecutor, "_prepare_batch", spied_prep_batch
    )
    return density_lanes, hpsi_lanes


def _local_h_gth() -> PseudopotentialData:
    return PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.25,
        gth_coefficients=(-1.0,),
        gth_channels=(),
        gth_local_only=True,
    )


def _proj_h_gth() -> PseudopotentialData:
    return PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.GTH,
        valence_charge=1.0,
        gth_rloc=0.25,
        gth_coefficients=(-1.0,),
        gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
    )


def _spin_cfg(
    magnetization: float = 1.0,
    *,
    max_iterations: int = 40,
    mixer: str = "spin_diis",
) -> PeriodicSCFConfig:
    return PeriodicSCFConfig(
        max_iterations=max_iterations,
        min_iterations=2,
        density_tolerance=1.0e-5,
        energy_tolerance=1.0e-6,
        orbital_tolerance=1.0e-5,
        mixing_beta=0.6,
        mixer=mixer,
        spin=PeriodicCollinearSpinConfig(
            mode="fixed_magnetization",
            magnetization=magnetization,
            magnetization_mixing_beta=0.2,
        ),
        davidson=PeriodicDavidsonConfig(
            max_iterations=50,
            tolerance=1.0e-5,
            max_subspace_size=20,
        ),
    )


def _skew_3ion_system() -> PeriodicDFTSystem:
    cell = ((5.0, 0.0, 0.0), (0.5, 4.8, 0.0), (0.2, 0.4, 5.1))
    positions = ((0.9, 1.1, 0.8), (2.4, 1.5, 1.3), (3.1, 3.2, 3.0))
    return PeriodicDFTSystem(
        cell,
        (7, 7, 7),
        positions,
        pseudopotentials=(_local_h_gth(), _proj_h_gth(), _local_h_gth()),
    )


def _skew_2ion_system() -> PeriodicDFTSystem:
    cell = ((5.0, 0.0, 0.0), (0.4, 4.9, 0.0), (0.1, 0.3, 5.0))
    positions = ((1.2, 2.0, 2.1), (3.4, 2.6, 2.8))
    return PeriodicDFTSystem(cell, (7, 7, 7), positions, _proj_h_gth())


def _minimal_upf_pseudo(*, with_core: bool) -> PseudopotentialData:
    r = np.linspace(0.0, 6.0, 121, dtype=np.float64)
    rab = np.full_like(r, 0.05)
    rab[0] = rab[-1] = 0.025
    local = -np.exp(-0.5 * r * r)
    beta = r * np.exp(-0.8 * r * r)
    core = (
        RadialGrid(r, 0.05 * np.exp(-0.5 * r * r), integration_weights=rab) if with_core else None
    )
    return PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.UPF,
        valence_charge=1.0,
        local_grid=RadialGrid(r, local, integration_weights=rab),
        nonlocal_projectors=(
            NonlocalProjectorData(
                angular_momentum=0,
                values=tuple(float(v) for v in beta),
                radial_grid=RadialGrid(r, beta, integration_weights=rab),
                cutoff_radius=6.0,
                coupling=0.3,
            ),
        ),
        nonlocal_coupling_matrix=((0.3,),),
        core_charge_grid=core,
        metadata={
            "pseudo_type": "NC",
            "relativistic": "scalar",
            "is_ultrasoft": False,
            "is_paw": False,
            "has_so": False,
            "core_correction": with_core,
            "mesh_size": int(r.size),
        },
    )


@pytest.fixture(scope="module")
def _spin_stress_fixtures():
    mesh_g = GammaCenteredGrid((1, 1, 1))
    sys3 = _skew_3ion_system()
    cfg_pos = _spin_cfg(1.0)
    cfg_neg = _spin_cfg(-1.0)
    scf_pos = run_periodic_scf(
        sys3, cutoff_hartree=3.0, kpoint_mesh=mesh_g, n_bands=3, config=cfg_pos
    )
    scf_neg = run_periodic_scf(
        sys3, cutoff_hartree=3.0, kpoint_mesh=mesh_g, n_bands=3, config=cfg_neg
    )
    assert scf_pos.converged and scf_neg.converged

    # 3-kpoint mesh with time-reversal pair (+1/3, -1/3) -> 2 owned, 1 partner view.
    mesh_tr = GammaCenteredGrid((3, 1, 1))
    sys1 = PeriodicDFTSystem((4.5, 4.5, 4.5), (6, 6, 6), ((2.25, 2.25, 2.25),), _proj_h_gth())
    scf_empty_tr = run_periodic_scf(
        sys1, cutoff_hartree=2.0, kpoint_mesh=mesh_tr, n_bands=2, config=cfg_pos
    )
    assert scf_empty_tr.converged
    return {
        "sys3": sys3,
        "mesh_g": mesh_g,
        "cfg_pos": cfg_pos,
        "cfg_neg": cfg_neg,
        "scf_pos": scf_pos,
        "scf_neg": scf_neg,
        "sys1": sys1,
        "mesh_tr": mesh_tr,
        "scf_empty_tr": scf_empty_tr,
    }


def test_spin_frozen_stress_skew_shear_reversal_and_no_reserves(
    _spin_stress_fixtures,
    monkeypatch,
):
    fx = _spin_stress_fixtures
    sys3, mesh_g = fx["sys3"], fx["mesh_g"]
    cfg_pos, cfg_neg = fx["cfg_pos"], fx["cfg_neg"]
    scf_pos, scf_neg = fx["scf_pos"], fx["scf_neg"]
    sym_cfg = PeriodicStressConfig(
        mode="symmetric",
        strain_step=1.0e-3,
        electronic_response="frozen_variational",
    )

    admit_calls = 0
    orig_admit = _admission.admit

    def counted_admit(*args, **kwargs):
        nonlocal admit_calls
        admit_calls += 1
        return orig_admit(*args, **kwargs)

    def _forbid_scf(*_args, **_kwargs):
        pytest.fail("frozen spin stress must not start any new SCF when base_result is supplied")

    with monkeypatch.context() as scoped:
        scoped.setattr(_admission, "admit", counted_admit)
        scoped.setattr(stress_module, "run_periodic_scf", _forbid_scf)
        scoped.setattr(stress_module, "_run_periodic_scf_fixed_topology", _forbid_scf)
        res_pos = periodic_finite_difference_stress(
            sys3,
            cutoff_hartree=3.0,
            kpoint_mesh=mesh_g,
            n_bands=3,
            config=sym_cfg,
            scf_config=cfg_pos,
            base_result=scf_pos,
        )
        res_neg = periodic_finite_difference_stress(
            sys3,
            cutoff_hartree=3.0,
            kpoint_mesh=mesh_g,
            n_bands=3,
            config=sym_cfg,
            scf_config=cfg_neg,
            xc_functional=ProductionSpinPBEExchangeCorrelation(),
            base_result=scf_neg,
        )

    assert admit_calls == 2
    assert res_pos.scf_evaluations == 0 and res_pos.continuation_density_uses == 0
    assert len(res_pos.samples) == 24
    assert res_pos.base_variational_energy_error is not None
    assert res_pos.base_variational_energy_error <= sym_cfg.variational_energy_tolerance
    assert res_pos.to_dict()["energy_convention"] == "total_energy"
    assert "entropy_correction" not in res_pos.base_energy_by_term

    # Nonzero shear components and exact symmetry of the tensor.
    np.testing.assert_allclose(res_pos.stress, res_pos.stress.T, atol=1.0e-12)
    offdiag = np.array([res_pos.stress[0, 1], res_pos.stress[0, 2], res_pos.stress[1, 2]])
    assert float(np.max(np.abs(offdiag))) > 1.0e-5

    # Channel reversal M -> -M preserves the full 6-component stress tensor.
    np.testing.assert_allclose(res_pos.stress, res_neg.stress, atol=2.0e-6)
    assert res_pos.pressure == pytest.approx(res_neg.pressure, abs=2.0e-6)

    # Analytic spin stress matches the frozen tensor, channel reversal, and modes with
    # one admission, zero density/Ewald rebuilds in the graph, owner-bounded density
    # and Hpsi batch lanes, and shared GTH projectors.
    an_admit_calls = 0
    an_proj_calls = 0
    orig_proj = analytic_module._nonlocal_gth_projectors

    def counted_an_admit(*args, **kwargs):
        nonlocal an_admit_calls
        an_admit_calls += 1
        return orig_admit(*args, **kwargs)

    def counted_proj(*args, **kwargs):
        nonlocal an_proj_calls
        an_proj_calls += 1
        return orig_proj(*args, **kwargs)

    def _forbid_rebuild(*_args, **_kwargs):
        pytest.fail("analytic spin stress rebuilt zero-strain densities or Ewald energy")

    with monkeypatch.context() as scoped:
        scoped.setattr(_admission, "admit", counted_an_admit)
        scoped.setattr(stress_module, "run_periodic_scf", _forbid_scf)
        scoped.setattr(analytic_module, "_density_from_kpoints", _forbid_rebuild)
        scoped.setattr(analytic_module, "periodic_ewald_energy", _forbid_rebuild)
        scoped.setattr(analytic_module, "_nonlocal_gth_projectors", counted_proj)
        density_lanes, hpsi_lanes = _spy_compact_batch_lanes(scoped)
        an_pos = periodic_analytic_stress(
            sys3,
            cutoff_hartree=3.0,
            kpoint_mesh=mesh_g,
            n_bands=3,
            config=sym_cfg,
            scf_config=cfg_pos,
            base_result=scf_pos,
        )
        an_neg = periodic_analytic_stress(
            sys3,
            cutoff_hartree=3.0,
            kpoint_mesh=mesh_g,
            n_bands=3,
            config=sym_cfg,
            scf_config=cfg_neg,
            xc_functional=ProductionSpinPBEExchangeCorrelation(),
            base_result=scf_neg,
        )

    assert an_admit_calls == 2
    assert an_proj_calls == 2
    assert density_lanes == [(1, 1), (1, 1), (1, 1), (1, 1)]
    assert hpsi_lanes == [(1, 1), (1, 1), (1, 1), (1, 1)]
    assert an_pos.method == "analytic" and an_pos.samples == ()
    assert an_pos.scf_evaluations == 0 and an_pos.continuation_density_uses == 0
    assert an_pos.to_dict()["energy_convention"] == "total_energy"
    assert an_pos.base_energy_by_term["entropy_correction"] == 0.0
    np.testing.assert_allclose(an_pos.stress, res_pos.stress, atol=3.0e-6)
    np.testing.assert_allclose(an_pos.stress, an_neg.stress, atol=2.0e-6)

    an_iso = periodic_analytic_stress(
        sys3,
        cutoff_hartree=3.0,
        kpoint_mesh=mesh_g,
        n_bands=3,
        config=PeriodicStressConfig(mode="isotropic"),
        scf_config=cfg_pos,
        base_result=scf_pos,
    )
    an_diag = periodic_analytic_stress(
        sys3,
        cutoff_hartree=3.0,
        kpoint_mesh=mesh_g,
        n_bands=3,
        config=PeriodicStressConfig(mode="diagonal"),
        scf_config=cfg_pos,
        base_result=scf_pos,
    )
    np.testing.assert_allclose(an_iso.stress, np.eye(3) * an_pos.pressure, atol=1.0e-12)
    np.testing.assert_allclose(an_diag.stress, np.diag(np.diag(an_pos.stress)), atol=1.0e-12)


def test_spin_frozen_stress_empty_minority_time_reversal_and_base_scf(
    _spin_stress_fixtures,
    monkeypatch,
):
    fx = _spin_stress_fixtures
    sys1, mesh_tr = fx["sys1"], fx["mesh_tr"]
    cfg_pos, cfg_neg = fx["cfg_pos"], fx["cfg_neg"]
    scf_empty = fx["scf_empty_tr"]
    iso_cfg = PeriodicStressConfig(
        mode="isotropic",
        strain_step=1.0e-3,
        electronic_response="frozen_variational",
    )

    # Structural counter: only the 2 owned TR k-points build basis layouts and apply
    # per cell (10 applied lanes and 10 PlaneWaveBasis constructions across 1 base +
    # 4 strained cells, never 15 and no extra Gamma local-potential layout), and empty
    # minority runs zero Hpsi calls.
    total_applied_lanes = 0
    basis_init_calls = 0
    orig_batch = PeriodicKohnShamOperator._apply_compact_batch
    orig_basis_init = PlaneWaveBasis.__init__

    def counted_batch(operators, states, *args, **kwargs):
        nonlocal total_applied_lanes
        total_applied_lanes += len(operators)
        return orig_batch(operators, states, *args, **kwargs)

    def counted_basis_init(self, *args, **kwargs):
        nonlocal basis_init_calls
        basis_init_calls += 1
        return orig_basis_init(self, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(
            PeriodicKohnShamOperator, "_apply_compact_batch", staticmethod(counted_batch)
        )
        scoped.setattr(PlaneWaveBasis, "__init__", counted_basis_init)
        res_tr = periodic_finite_difference_stress(
            sys1,
            cutoff_hartree=2.0,
            kpoint_mesh=mesh_tr,
            n_bands=2,
            config=iso_cfg,
            scf_config=cfg_pos,
            base_result=scf_empty,
        )

    assert res_tr.scf_evaluations == 0
    assert total_applied_lanes == 10
    assert basis_init_calls == 10
    owned_up = tuple(
        pt for pt in scf_empty.spin_channels[0].kpoints if not pt.eigen.is_time_reversal_view
    )
    budget = frozen_module._spin_frozen_energy_workspace_bytes(
        sys1, scf_empty, owned_up, band_count=2, config=cfg_pos
    )
    owned_active = sum(int(pt.basis.active_count) for pt in owned_up)
    assert budget >= 56 * owned_active + 2 * 8 * owned_active * 2
    assert all(sample.active_counts == res_tr.samples[0].active_counts for sample in res_tr.samples)
    assert len(res_tr.samples[0].active_counts) == 3

    # Reversed sign via base_result=None runs exactly one ordinary base SCF and matches.
    res_neg = periodic_finite_difference_stress(
        sys1,
        cutoff_hartree=2.0,
        kpoint_mesh=mesh_tr,
        n_bands=2,
        config=iso_cfg,
        scf_config=cfg_neg,
    )
    assert res_neg.scf_evaluations == 1
    np.testing.assert_allclose(res_tr.stress, res_neg.stress, atol=2.0e-6)

    # Analytic spin stress on the same TR empty-minority mesh evaluates projectors and
    # overlaps only for the 2 owned points of the occupied channel (never partner or down),
    # sizes each density batch by its own capacity group, and makes one admission.
    proj_calls = 0
    overlap_calls = 0
    tr_admit_calls = 0
    orig_proj = analytic_module._nonlocal_gth_projectors
    orig_overlaps = analytic_module._compensated_projector_overlaps
    orig_admit = _admission.admit

    def counted_proj(*args, **kwargs):
        nonlocal proj_calls
        proj_calls += 1
        return orig_proj(*args, **kwargs)

    def counted_overlaps(*args, **kwargs):
        nonlocal overlap_calls
        overlap_calls += 1
        return orig_overlaps(*args, **kwargs)

    def counted_tr_admit(*args, **kwargs):
        nonlocal tr_admit_calls
        tr_admit_calls += 1
        return orig_admit(*args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(_admission, "admit", counted_tr_admit)
        scoped.setattr(analytic_module, "_nonlocal_gth_projectors", counted_proj)
        scoped.setattr(analytic_module, "_compensated_projector_overlaps", counted_overlaps)
        tr_density_lanes, tr_hpsi_lanes = _spy_compact_batch_lanes(scoped)
        an_tr = periodic_analytic_stress(
            sys1,
            cutoff_hartree=2.0,
            kpoint_mesh=mesh_tr,
            n_bands=2,
            config=iso_cfg,
            scf_config=cfg_pos,
            base_result=scf_empty,
        )
    assert an_tr.scf_evaluations == 0
    assert proj_calls == 2
    assert overlap_calls == 2
    # Two capacity groups (11 vs 19 active waves) hold one k-point each, so the density
    # and Hpsi batches both use exactly one lane per group.
    assert tr_density_lanes == [(1, 1), (1, 1)]
    assert tr_hpsi_lanes == [(1, 1), (1, 1)]
    assert tr_admit_calls == 1
    np.testing.assert_allclose(an_tr.stress, res_tr.stress, atol=3.0e-6)

    an_neg = periodic_analytic_stress(
        sys1,
        cutoff_hartree=2.0,
        kpoint_mesh=mesh_tr,
        n_bands=2,
        config=iso_cfg,
        scf_config=cfg_neg,
    )
    assert an_neg.scf_evaluations == 1
    np.testing.assert_allclose(an_tr.stress, an_neg.stress, atol=2.0e-6)


def test_spin_frozen_stress_matches_scalar_at_equal_filling():
    sys2 = _skew_2ion_system()
    mesh = GammaCenteredGrid((1, 1, 1))
    sym_cfg = PeriodicStressConfig(
        mode="symmetric",
        strain_step=1.0e-3,
        electronic_response="frozen_variational",
    )
    spin_cfg = _spin_cfg(0.0)
    scalar_cfg = PeriodicSCFConfig(
        max_iterations=40,
        min_iterations=2,
        density_tolerance=1.0e-5,
        energy_tolerance=1.0e-6,
        orbital_tolerance=1.0e-5,
        davidson=PeriodicDavidsonConfig(max_iterations=50, tolerance=1.0e-5, max_subspace_size=20),
    )
    scf_spin = run_periodic_scf(
        sys2, cutoff_hartree=3.0, kpoint_mesh=mesh, n_bands=2, config=spin_cfg
    )
    scf_scalar = run_periodic_scf(
        sys2, cutoff_hartree=3.0, kpoint_mesh=mesh, n_bands=1, config=scalar_cfg
    )
    assert scf_spin.converged and scf_scalar.converged

    stress_spin = periodic_finite_difference_stress(
        sys2,
        cutoff_hartree=3.0,
        kpoint_mesh=mesh,
        config=sym_cfg,
        scf_config=spin_cfg,
        base_result=scf_spin,
    )
    stress_scalar = periodic_finite_difference_stress(
        sys2,
        cutoff_hartree=3.0,
        kpoint_mesh=mesh,
        config=sym_cfg,
        scf_config=scalar_cfg,
        base_result=scf_scalar,
    )
    stress_analytic = periodic_analytic_stress(
        sys2,
        cutoff_hartree=3.0,
        kpoint_mesh=mesh,
        config=sym_cfg,
        scf_config=scalar_cfg,
        base_result=scf_scalar,
    )
    stress_spin_an = periodic_analytic_stress(
        sys2,
        cutoff_hartree=3.0,
        kpoint_mesh=mesh,
        config=sym_cfg,
        scf_config=spin_cfg,
        base_result=scf_spin,
    )
    np.testing.assert_allclose(stress_spin.stress, stress_scalar.stress, atol=5.0e-6)
    np.testing.assert_allclose(stress_spin.stress, stress_analytic.stress, atol=5.0e-6)
    np.testing.assert_allclose(stress_spin_an.stress, stress_analytic.stress, atol=5.0e-6)
    np.testing.assert_allclose(stress_spin_an.stress, stress_spin.stress, atol=3.0e-6)


def test_spin_analytic_xc_strained_gradient_and_empty_minority_floor(
    _spin_stress_fixtures,
    monkeypatch,
):
    fx = _spin_stress_fixtures
    spin_xc = ProductionSpinPBEExchangeCorrelation()
    h = 1.0e-3
    orig_graph_cls = analytic_module._PeriodicAnalyticStressGraph
    orig_forecast = stress_module._spin_analytic_stress_workspace_bytes
    orig_admit = _admission.admit

    with pytest.raises(ValueError, match="validated spin metadata"):
        orig_graph_cls(fx["sys3"], fx["scf_pos"], spin_xc)

    captured: list[analytic_module._PeriodicAnalyticStressGraph] = []
    admit_calls = 0
    forecast_calls = 0

    def capture_graph(*args, **kwargs):
        graph = orig_graph_cls(*args, **kwargs)
        captured.append(graph)
        return graph

    def counted_forecast(*args, **kwargs):
        nonlocal forecast_calls
        forecast_calls += 1
        return orig_forecast(*args, **kwargs)

    def counted_admit(*args, **kwargs):
        nonlocal admit_calls
        admit_calls += 1
        return orig_admit(*args, **kwargs)

    for system, scf, mesh, cutoff, n_bands in (
        (fx["sys3"], fx["scf_pos"], fx["mesh_g"], 3.0, 3),
        (fx["sys1"], fx["scf_empty_tr"], fx["mesh_tr"], 2.0, 2),
    ):
        captured.clear()
        admit_calls = 0
        forecast_calls = 0

        with monkeypatch.context() as scoped:
            scoped.setattr(analytic_module, "_PeriodicAnalyticStressGraph", capture_graph)
            scoped.setattr(
                stress_module, "_spin_analytic_stress_workspace_bytes", counted_forecast
            )
            scoped.setattr(_admission, "admit", counted_admit)
            periodic_analytic_stress(
                system,
                cutoff_hartree=cutoff,
                kpoint_mesh=mesh,
                n_bands=n_bands,
                config=PeriodicStressConfig(mode="isotropic"),
                scf_config=fx["cfg_pos"],
                base_result=scf,
            )

        assert admit_calls == 1 and forecast_calls == 1 and len(captured) == 1
        graph = captured[0]
        assert graph.base_spin_densities is not None
        up0, dn0 = graph.base_spin_densities
        base_cell = np.asarray(system.grid.cell.matrix, dtype=np.float64)
        base_vol = float(system.grid.volume)

        _val, grad = mx.value_and_grad(
            lambda strain, g=graph: g._grid_terms(strain)[1][2]
        )(mx.zeros((3, 3), dtype=mx.float32))
        mx.eval(_val, grad)
        an_xc_stress = -0.5 * (
            np.asarray(grad, dtype=np.float64) + np.asarray(grad, dtype=np.float64).T
        ) / base_vol
        for i, j in ((2, 2), (0, 1)):
            d = np.zeros((3, 3), dtype=np.float64)
            d[i, j] = d[j, i] = 1.0 if i == j else 0.5
            energies = []
            for sign in (1.0, -1.0):
                deform = np.eye(3) + sign * h * d
                v_scale = float(np.linalg.det(deform))
                strained = system.with_cell(base_cell @ deform, scale_positions=True)
                xc_res = spin_xc.evaluate(up0 / v_scale, dn0 / v_scale, strained.grid)
                energies.append(float(xc_res.total_energy_float64(strained.grid.dv)))
            fd_xc = -(energies[0] - energies[1]) / (2.0 * h * base_vol)
            assert an_xc_stress[i, j] == pytest.approx(fd_xc, abs=2.0e-6)


def _tampered_spin_source(fx: dict[str, object], case: str):
    sys3, scf = fx["sys3"], fx["scf_pos"]
    up_ch, dn_ch = scf.spin_channels
    up_pt, dn_pt = up_ch.kpoints[0], dn_ch.kpoints[0]
    if case == "paused_forged":
        return replace(scf, status="paused", numerical_status="paused", continuation=object())
    if case == "v1_xc_rev":
        return replace(scf, _spin_xc_revision="production-spin-pbe-v1")
    if case == "unconstrained_mode":
        return replace(scf, _spin_mode="unconstrained")
    if case == "compensated_source":
        return replace(scf, _hpsi_precision="compensated")
    if case == "point_group_source":
        return replace(scf, point_group_symmetry_reduced=True)
    if case == "smeared_source":
        return replace(scf, smearing_width_hartree=0.01)
    if case == "discarded_coeffs":
        no_coeff = copy.copy(up_pt.eigen)
        object.__setattr__(no_coeff, "_compact_coefficients", None)
        return replace(
            scf, spin_channels=(replace(up_ch, kpoints=(replace(up_pt, eigen=no_coeff),)), dn_ch)
        )
    if case == "nan_coeffs":
        bad_eig = copy.copy(up_pt.eigen)
        compact = up_pt.eigen._compact_coefficients
        nan_state = up_pt.basis._state_from_compact(
            compact.values + mx.array(np.nan, dtype=mx.float32)
        )
        object.__setattr__(bad_eig, "_compact_coefficients", nan_state)
        return replace(
            scf, spin_channels=(replace(up_ch, kpoints=(replace(up_pt, eigen=bad_eig),)), dn_ch)
        )
    if case == "bad_explicit_index":
        return replace(
            scf,
            spin_channels=(
                replace(up_ch, kpoints=(replace(up_pt, explicit_index=1),)),
                replace(dn_ch, kpoints=(replace(dn_pt, explicit_index=1),)),
            ),
        )
    if case == "non_prefix_occ":
        return replace(
            scf,
            spin_channels=(
                replace(up_ch, kpoints=(replace(up_pt, occupations=(1.0, 0.0, 1.0)),)),
                dn_ch,
            ),
        )
    if case == "wrong_cutoff":
        other = PlaneWaveBasis(sys3.grid, 2.5)
        return replace(
            scf,
            spin_channels=(
                replace(up_ch, kpoints=(replace(up_pt, basis=other),)),
                replace(dn_ch, kpoints=(replace(dn_pt, basis=other),)),
            ),
        )
    if case == "cross_channel_tr_owner":
        scf_tr = fx["scf_empty_tr"]
        tr_up, tr_dn = scf_tr.spin_channels
        bad_view = copy.copy(tr_dn.kpoints[2].eigen)
        object.__setattr__(bad_view, "_time_reversal_owner", tr_up.kpoints[1].eigen)
        bad_dn = replace(
            tr_dn,
            kpoints=(tr_dn.kpoints[0], tr_dn.kpoints[1], replace(tr_dn.kpoints[2], eigen=bad_view)),
        )
        return replace(scf_tr, spin_channels=(tr_up, bad_dn))
    raise AssertionError(f"unknown case {case}")


@pytest.mark.parametrize(
    "stress_fn",
    [periodic_finite_difference_stress, periodic_analytic_stress],
)
@pytest.mark.parametrize(
    ("case", "pattern"),
    [
        ("paused_forged", "converged SCF"),
        ("v1_xc_rev", "ProductionSpinPBEExchangeCorrelation"),
        ("unconstrained_mode", "fixed_magnetization"),
        ("compensated_source", "standard Hpsi precision"),
        ("point_group_source", "point-group-reduced"),
        ("smeared_source", "without smearing"),
        ("discarded_coeffs", "compact occupied k-point states"),
        ("nan_coeffs", "non-finite"),
        ("bad_explicit_index", "explicit indices"),
        ("non_prefix_occ", "fixed integer channel occupations"),
        ("wrong_cutoff", "cutoff_hartree"),
        ("cross_channel_tr_owner", "same spin channel"),
    ],
)
def test_spin_frozen_stress_rejects_invalid_sources_before_strain(
    _spin_stress_fixtures,
    monkeypatch,
    stress_fn,
    case,
    pattern,
):
    fx = _spin_stress_fixtures
    use_tr = case == "cross_channel_tr_owner"
    system = fx["sys1"] if use_tr else fx["sys3"]
    mesh = fx["mesh_tr"] if use_tr else fx["mesh_g"]
    cutoff = 2.0 if use_tr else 3.0
    n_bands = 2 if use_tr else 3

    def _forbid(*_args, **_kwargs):
        pytest.fail("invalid spin source reached frozen evaluation, analytic graph, or SCF")

    monkeypatch.setattr(stress_module, "_evaluate_periodic_spin_frozen_energy", _forbid)
    monkeypatch.setattr(stress_module, "_evaluate_periodic_analytic_stress", _forbid)
    monkeypatch.setattr(stress_module, "run_periodic_scf", _forbid)
    with pytest.raises(ValueError, match=pattern):
        stress_fn(
            system,
            cutoff_hartree=cutoff,
            kpoint_mesh=mesh,
            n_bands=n_bands,
            config=PeriodicStressConfig(mode="isotropic"),
            scf_config=fx["cfg_pos"],
            base_result=_tampered_spin_source(fx, case),
        )


@pytest.mark.parametrize(
    "stress_fn",
    [periodic_finite_difference_stress, periodic_analytic_stress],
)
def test_spin_frozen_stress_rejects_substituted_channel_and_closed_routes(
    _spin_stress_fixtures,
    monkeypatch,
    stress_fn,
):
    fx = _spin_stress_fixtures
    sys3, mesh_g, cfg_pos, scf_pos = fx["sys3"], fx["mesh_g"], fx["cfg_pos"], fx["scf_pos"]
    iso_cfg = PeriodicStressConfig(mode="isotropic")

    # 1a. Direct channel eigen substitution fails at metadata validation before frozen energy.
    up_ch, dn_ch = scf_pos.spin_channels
    up_pt, dn_pt = up_ch.kpoints[0], dn_ch.kpoints[0]
    direct_swap = replace(
        scf_pos,
        spin_channels=(replace(up_ch, kpoints=(replace(up_pt, eigen=dn_pt.eigen),)), dn_ch),
    )
    eval_calls = 0
    orig_eval = frozen_module._evaluate_periodic_spin_frozen_energy

    def counted_eval(target_sys, *args, **kwargs):
        nonlocal eval_calls
        eval_calls += 1
        if eval_calls > 1:
            pytest.fail("substituted channel reached a strained cell")
        return orig_eval(target_sys, *args, **kwargs)

    def _forbid_analytic(*_args, **_kwargs):
        pytest.fail("substituted channel reached analytic stress differentiation")

    with monkeypatch.context() as scoped:
        scoped.setattr(stress_module, "_evaluate_periodic_spin_frozen_energy", counted_eval)
        scoped.setattr(stress_module, "_evaluate_periodic_analytic_stress", _forbid_analytic)
        with pytest.raises(ValueError, match="lane basis identity"):
            stress_fn(
                sys3,
                cutoff_hartree=3.0,
                kpoint_mesh=mesh_g,
                n_bands=3,
                config=iso_cfg,
                scf_config=cfg_pos,
                base_result=direct_swap,
            )
    assert eval_calls == 0

    # 1b. Forged-layout orbital substitution (down values wrapped in up layout) is caught on
    # the unstrained base cell before any strained cell or analytic differentiation runs.
    forged_eig = copy.copy(up_pt.eigen)
    forged_state = up_pt.basis._state_from_compact(dn_pt.eigen._compact_coefficients.values)
    object.__setattr__(forged_eig, "_compact_coefficients", forged_state)
    forged_swap = replace(
        scf_pos,
        spin_channels=(replace(up_ch, kpoints=(replace(up_pt, eigen=forged_eig),)), dn_ch),
    )
    with monkeypatch.context() as scoped:
        scoped.setattr(stress_module, "_evaluate_periodic_spin_frozen_energy", counted_eval)
        scoped.setattr(stress_module, "_evaluate_periodic_analytic_stress", _forbid_analytic)
        with pytest.raises(ValueError, match="do not match the stored channel density"):
            stress_fn(
                sys3,
                cutoff_hartree=3.0,
                kpoint_mesh=mesh_g,
                n_bands=3,
                config=iso_cfg,
                scf_config=cfg_pos,
                base_result=forged_swap,
            )
    assert eval_calls == 1

    # 2. All out-of-scope routes fail before frozen energy, analytic graph, or SCF.
    def _forbid(*_args, **_kwargs):
        pytest.fail("closed route reached frozen evaluation, analytic graph, or SCF")

    with monkeypatch.context() as scoped:
        scoped.setattr(stress_module, "_evaluate_periodic_spin_frozen_energy", _forbid)
        scoped.setattr(stress_module, "_evaluate_periodic_analytic_stress", _forbid)
        scoped.setattr(stress_module, "run_periodic_scf", _forbid)
        scoped.setattr(cell_opt_module, "run_periodic_scf", _forbid)

        # Cell optimization stays closed for collinear spin before any SCF.
        with pytest.raises(ValueError, match="collinear spin"):
            optimize_periodic_cell(
                sys3,
                cutoff_hartree=3.0,
                kpoint_mesh=mesh_g,
                n_bands=3,
                scf_config=cfg_pos,
            )
        # Reconverged spin stress stays closed.
        with pytest.raises(ValueError, match="frozen_variational response only"):
            stress_fn(
                sys3,
                cutoff_hartree=3.0,
                kpoint_mesh=mesh_g,
                config=PeriodicStressConfig(mode="isotropic", electronic_response="reconverged"),
                scf_config=cfg_pos,
                base_result=scf_pos,
            )
        # Missing explicit spin scf_config stays refused.
        with pytest.raises(ValueError, match="spin-polarized"):
            stress_fn(sys3, cutoff_hartree=3.0, kpoint_mesh=mesh_g, base_result=scf_pos)
        # Mismatched magnetization between config and source.
        with pytest.raises(ValueError, match="magnetization"):
            stress_fn(
                sys3,
                cutoff_hartree=3.0,
                kpoint_mesh=mesh_g,
                n_bands=3,
                config=iso_cfg,
                scf_config=fx["cfg_neg"],
                base_result=scf_pos,
            )
        # Unconstrained spin mode and smearing stay closed.
        unconstrained = PeriodicSCFConfig(
            smearing=PeriodicFermiDiracSmearing(0.02),
            spin=PeriodicCollinearSpinConfig(
                mode="unconstrained",
                magnetization=None,
                initial_magnetization=1.0,
            ),
        )
        with pytest.raises(ValueError, match="fixed_magnetization"):
            stress_fn(
                sys3, cutoff_hartree=3.0, kpoint_mesh=mesh_g, n_bands=3, scf_config=unconstrained
            )
        smeared_fixed = PeriodicSCFConfig(
            smearing=PeriodicFermiDiracSmearing(0.02),
            spin=PeriodicCollinearSpinConfig(mode="fixed_magnetization", magnetization=1.0),
        )
        with pytest.raises(ValueError, match="without smearing"):
            stress_fn(
                sys3, cutoff_hartree=3.0, kpoint_mesh=mesh_g, n_bands=3, scf_config=smeared_fixed
            )
        # Compensated precision stays closed.
        comp_cfg = replace(cfg_pos, hpsi_precision="compensated")
        with pytest.raises(ValueError, match="standard Hpsi precision"):
            stress_fn(sys3, cutoff_hartree=3.0, kpoint_mesh=mesh_g, n_bands=3, scf_config=comp_cfg)
        # Mixed GTH and UPF formats and unsupported UPF variants (US/PAW/SOC) stay closed.
        upf_plain = _minimal_upf_pseudo(with_core=False)
        mixed_sys = PeriodicDFTSystem(
            (5.0, 5.0, 5.0),
            (6, 6, 6),
            ((1.5, 2.5, 2.5), (3.5, 2.5, 2.5)),
            pseudopotentials=(_proj_h_gth(), upf_plain),
        )
        with pytest.raises(ValueError, match="one pseudopotential format"):
            stress_fn(
                mixed_sys, cutoff_hartree=2.0, kpoint_mesh=mesh_g, n_bands=2, scf_config=cfg_pos
            )
        for bad_meta in (
            {"pseudo_type": "US", "is_ultrasoft": True},
            {"pseudo_type": "PAW", "is_paw": True},
            {"relativistic": "full", "has_so": True},
        ):
            bad_upf = replace(upf_plain, metadata={**upf_plain.metadata, **bad_meta})
            bad_sys = PeriodicDFTSystem((5.0, 5.0, 5.0), (6, 6, 6), ((2.5, 2.5, 2.5),), bad_upf)
            with pytest.raises(ValueError, match="scalar norm-conserving"):
                stress_fn(
                    bad_sys, cutoff_hartree=2.0, kpoint_mesh=mesh_g, n_bands=2, scf_config=cfg_pos
                )
        # Non-spin-PBE XC stays closed.
        for bad_xc in (LDAExchangeCorrelation(), ProductionPBEExchangeCorrelation()):
            with pytest.raises(ValueError, match="ProductionSpinPBEExchangeCorrelation only"):
                stress_fn(
                    sys3,
                    cutoff_hartree=3.0,
                    kpoint_mesh=mesh_g,
                    n_bands=3,
                    scf_config=cfg_pos,
                    xc_functional=bad_xc,
                    base_result=scf_pos,
                )
        # Point-group-reduced mesh stays closed.
        pg_mesh = reduce_kpoint_mesh_by_symmetry(
            GammaCenteredGrid((2, 2, 2)),
            cubic_reciprocal_symmetry_operations(),
        )
        with pytest.raises(ValueError, match="point-group-reduced"):
            stress_fn(sys3, cutoff_hartree=3.0, kpoint_mesh=pg_mesh, n_bands=3, scf_config=cfg_pos)

    # 3. Denied memory admission fails before compact-array finiteness scan or frozen/analytic work.
    isfinite_scans = 0
    orig_isfinite = mx.isfinite

    def counted_isfinite(array, *args, **kwargs):
        nonlocal isfinite_scans
        isfinite_scans += 1
        return orig_isfinite(array, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(
            _admission, "admit", lambda **_kw: (_ for _ in ()).throw(MemoryError("denied"))
        )
        scoped.setattr(mx, "isfinite", counted_isfinite)
        scoped.setattr(stress_module, "_evaluate_periodic_spin_frozen_energy", _forbid)
        scoped.setattr(stress_module, "_evaluate_periodic_analytic_stress", _forbid)
        with pytest.raises(MemoryError, match="denied"):
            stress_fn(
                sys3,
                cutoff_hartree=3.0,
                kpoint_mesh=mesh_g,
                n_bands=3,
                config=iso_cfg,
                scf_config=cfg_pos,
                base_result=scf_pos,
            )
    assert isfinite_scans == 0


def _smooth_upf_pseudo(*, core_amplitude: float | None) -> PseudopotentialData:
    r = np.linspace(0.0, 10.0, 501, dtype=np.float64)
    rab = np.full_like(r, 0.02)
    safe_r = np.where(r > 1.0e-12, r, 1.0)
    local = np.where(
        r > 1.0e-12,
        -np.vectorize(math.erf)(r) / safe_r,
        -2.0 / np.sqrt(np.pi),
    )
    beta = r * np.exp(-0.8 * r * r)
    has_core = core_amplitude is not None
    core = (
        RadialGrid(r, float(core_amplitude) * np.exp(-0.38 * r * r), integration_weights=rab)
        if has_core
        else None
    )
    return PseudopotentialData(
        element="H",
        format=PseudopotentialFormat.UPF,
        valence_charge=1.0,
        local_grid=RadialGrid(r, local, integration_weights=rab),
        nonlocal_projectors=(
            NonlocalProjectorData(
                angular_momentum=0,
                values=tuple(float(v) for v in beta),
                radial_grid=RadialGrid(r, beta, integration_weights=rab),
                cutoff_radius=10.0,
                coupling=0.3,
            ),
        ),
        nonlocal_coupling_matrix=((0.3,),),
        core_charge_grid=core,
        metadata={
            "pseudo_type": "NC",
            "relativistic": "scalar",
            "is_ultrasoft": False,
            "is_paw": False,
            "has_so": False,
            "core_correction": has_core,
            "mesh_size": int(r.size),
        },
    )


@pytest.fixture(scope="module")
def _spin_upf_stress_fixtures():
    cell = ((4.2, 0.0, 0.0), (0.6, 4.1, 0.0), (0.3, -0.4, 4.3))
    positions = ((0.6, 0.8, 0.4), (2.1, 1.7, 1.8), (2.9, 0.7, 2.7))
    p_core = _smooth_upf_pseudo(core_amplitude=0.046)
    p_zero = _smooth_upf_pseudo(core_amplitude=0.0)
    p_plain = _smooth_upf_pseudo(core_amplitude=None)
    mesh_g = GammaCenteredGrid((1, 1, 1))
    sys_mixed = PeriodicDFTSystem(
        cell, (7, 7, 7), positions, pseudopotentials=(p_core, p_plain, p_plain)
    )
    sys_plain = PeriodicDFTSystem(
        cell, (7, 7, 7), positions, pseudopotentials=(p_plain, p_plain, p_plain)
    )
    sys_zero = PeriodicDFTSystem(
        cell, (7, 7, 7), positions, pseudopotentials=(p_zero, p_plain, p_plain)
    )
    cfg_pos = _spin_cfg(1.0, max_iterations=70)
    cfg_neg = _spin_cfg(-1.0, max_iterations=70)
    scf_mixed_pos = run_periodic_scf(
        sys_mixed, cutoff_hartree=3.0, kpoint_mesh=mesh_g, n_bands=4, config=cfg_pos
    )
    scf_mixed_neg = run_periodic_scf(
        sys_mixed, cutoff_hartree=3.0, kpoint_mesh=mesh_g, n_bands=4, config=cfg_neg
    )
    scf_plain = run_periodic_scf(
        sys_plain, cutoff_hartree=3.0, kpoint_mesh=mesh_g, n_bands=4, config=cfg_pos
    )
    scf_zero = run_periodic_scf(
        sys_zero, cutoff_hartree=3.0, kpoint_mesh=mesh_g, n_bands=4, config=cfg_pos
    )
    assert (
        scf_mixed_pos.converged
        and scf_mixed_neg.converged
        and scf_plain.converged
        and scf_zero.converged
    )
    return {
        "mesh_g": mesh_g,
        "cfg_pos": cfg_pos,
        "cfg_neg": cfg_neg,
        "sys_mixed": sys_mixed,
        "sys_plain": sys_plain,
        "sys_zero": sys_zero,
        "scf_mixed_pos": scf_mixed_pos,
        "scf_mixed_neg": scf_mixed_neg,
        "scf_plain": scf_plain,
        "scf_zero": scf_zero,
    }


def test_spin_upf_nlcc_stress_frozen_analytic_parity_zero_core_and_core_discriminators(
    _spin_upf_stress_fixtures,
    monkeypatch,
):
    fx = _spin_upf_stress_fixtures
    mesh_g, cfg_pos, cfg_neg = fx["mesh_g"], fx["cfg_pos"], fx["cfg_neg"]
    sys_mixed, sys_plain, sys_zero = fx["sys_mixed"], fx["sys_plain"], fx["sys_zero"]
    scf_pos, scf_neg = fx["scf_mixed_pos"], fx["scf_mixed_neg"]
    scf_plain, scf_zero = fx["scf_plain"], fx["scf_zero"]
    sym_cfg = PeriodicStressConfig(
        mode="symmetric", strain_step=1.0e-3, electronic_response="frozen_variational"
    )

    # 1. Mixed NLCC+plain UPF: 1 admission each, 0 base core rebuilds in analytic,
    # exact 24 strained core builds in FD (never reusing base core on deformed cells),
    # nonzero core-sensitive shear, channel reversal parity, and analytic == FD.
    an_admits = 0
    fd_admits = 0
    an_core_builds = 0
    fd_core_builds = 0
    captured_graphs: list[analytic_module._PeriodicAnalyticStressGraph] = []
    orig_admit = _admission.admit
    orig_core_build = upf_module._upf_core_charge_density_grid_impl
    orig_graph_cls = analytic_module._PeriodicAnalyticStressGraph

    def _forbid_scf(*_args, **_kwargs):
        pytest.fail("UPF spin stress must not launch SCF when base_result is supplied")

    def capture_graph(*args, **kwargs):
        graph = orig_graph_cls(*args, **kwargs)
        captured_graphs.append(graph)
        return graph

    with monkeypatch.context() as scoped:
        scoped.setattr(stress_module, "run_periodic_scf", _forbid_scf)
        scoped.setattr(analytic_module, "_PeriodicAnalyticStressGraph", capture_graph)

        def count_an_admit(*a, **kw):
            nonlocal an_admits
            an_admits += 1
            return orig_admit(*a, **kw)

        def count_an_core(*a, **kw):
            nonlocal an_core_builds
            an_core_builds += 1
            return orig_core_build(*a, **kw)

        scoped.setattr(_admission, "admit", count_an_admit)
        scoped.setattr(upf_module, "_upf_core_charge_density_grid_impl", count_an_core)
        an_pos = periodic_analytic_stress(
            sys_mixed,
            cutoff_hartree=3.0,
            kpoint_mesh=mesh_g,
            n_bands=4,
            config=sym_cfg,
            scf_config=cfg_pos,
            base_result=scf_pos,
        )
        an_neg = periodic_analytic_stress(
            sys_mixed,
            cutoff_hartree=3.0,
            kpoint_mesh=mesh_g,
            n_bands=4,
            config=sym_cfg,
            scf_config=cfg_neg,
            base_result=scf_neg,
        )

        def count_fd_admit(*a, **kw):
            nonlocal fd_admits
            fd_admits += 1
            return orig_admit(*a, **kw)

        def count_fd_core(*a, **kw):
            nonlocal fd_core_builds
            fd_core_builds += 1
            return orig_core_build(*a, **kw)

        scoped.setattr(_admission, "admit", count_fd_admit)
        scoped.setattr(upf_module, "_upf_core_charge_density_grid_impl", count_fd_core)
        fd_pos = periodic_finite_difference_stress(
            sys_mixed,
            cutoff_hartree=3.0,
            kpoint_mesh=mesh_g,
            n_bands=4,
            config=sym_cfg,
            scf_config=cfg_pos,
            base_result=scf_pos,
        )

    assert an_admits == 2 and an_core_builds == 0
    assert fd_admits == 1 and fd_core_builds == 24
    assert len(fd_pos.samples) == 24 and an_pos.scf_evaluations == 0 and fd_pos.scf_evaluations == 0
    np.testing.assert_allclose(an_pos.stress, an_pos.stress.T, atol=1.0e-12)
    np.testing.assert_allclose(an_pos.stress, fd_pos.stress, atol=3.0e-6)
    np.testing.assert_allclose(an_pos.stress, an_neg.stress, atol=2.0e-6)

    # 2. Zero-core NLCC matches plain UPF on both analytic and frozen routes, while
    # nonzero core produces a clear core-sensitive shear difference.
    an_plain = periodic_analytic_stress(
        sys_plain,
        cutoff_hartree=3.0,
        kpoint_mesh=mesh_g,
        n_bands=4,
        config=sym_cfg,
        scf_config=cfg_pos,
        base_result=scf_plain,
    )
    an_zero = periodic_analytic_stress(
        sys_zero,
        cutoff_hartree=3.0,
        kpoint_mesh=mesh_g,
        n_bands=4,
        config=sym_cfg,
        scf_config=cfg_pos,
        base_result=scf_zero,
    )
    fd_plain = periodic_finite_difference_stress(
        sys_plain,
        cutoff_hartree=3.0,
        kpoint_mesh=mesh_g,
        n_bands=4,
        config=sym_cfg,
        scf_config=cfg_pos,
        base_result=scf_plain,
    )
    fd_zero = periodic_finite_difference_stress(
        sys_zero,
        cutoff_hartree=3.0,
        kpoint_mesh=mesh_g,
        n_bands=4,
        config=sym_cfg,
        scf_config=cfg_pos,
        base_result=scf_zero,
    )
    np.testing.assert_allclose(an_zero.stress, an_plain.stress, atol=1.0e-6)
    np.testing.assert_allclose(fd_zero.stress, fd_plain.stress, atol=1.0e-6)
    np.testing.assert_allclose(an_plain.stress, fd_plain.stress, atol=3.0e-6)
    offdiag_mask = ~np.eye(3, dtype=bool)
    assert float(np.max(np.abs((an_pos.stress - an_plain.stress)[offdiag_mask]))) > 1.0e-5

    # 3. Discriminator: reusing the unstrained core on deformed cells visibly shifts FD stress.
    frozen_core = scf_pos._retained_nlcc_core
    assert frozen_core is not None
    with monkeypatch.context() as scoped:
        scoped.setattr(
            frozen_module,
            "_frozen_nlcc_core_for_system",
            lambda _sys, _src, _basis, admitted=False: frozen_core,
        )
        fd_wrong_core = periodic_finite_difference_stress(
            sys_mixed,
            cutoff_hartree=3.0,
            kpoint_mesh=mesh_g,
            n_bands=4,
            config=PeriodicStressConfig(
                mode="diagonal", strain_step=1.0e-3, electronic_response="frozen_variational"
            ),
            scf_config=cfg_pos,
            base_result=scf_pos,
        )
    assert float(np.max(np.abs(np.diag(fd_wrong_core.stress - fd_pos.stress)))) > 1.0e-3

    # 4. Discriminator: valence-only electrostatics + isolated XC derivative on captured graph
    # match finite differences of the exact XC energy (including core radial response).
    graph = captured_graphs[0]
    assert graph.base_spin_densities is not None
    up0, dn0 = graph.base_spin_densities
    _v, xc_grad = mx.value_and_grad(lambda strain: graph._grid_terms(strain)[1][2])(
        mx.zeros((3, 3), dtype=mx.float32)
    )
    mx.eval(_v, xc_grad)
    xc_raw = -np.asarray(xc_grad, dtype=np.float64) / graph.base_volume
    xc_an = 0.5 * (xc_raw + xc_raw.T)
    base_cell = np.asarray(sys_mixed.grid.cell.matrix, dtype=np.float64)
    spin_xc = ProductionSpinPBEExchangeCorrelation()
    h = 1.0e-3
    for i, j in ((1, 1), (0, 1)):
        direction = np.zeros((3, 3), dtype=np.float64)
        direction[i, j] = direction[j, i] = 1.0 if i == j else 0.5
        energies = []
        for sign in (1.0, -1.0):
            deform = np.eye(3) + sign * h * direction
            v_scale = float(np.linalg.det(deform))
            strained = sys_mixed.with_cell(base_cell @ deform, scale_positions=True)
            basis = PlaneWaveBasis(strained.grid, 3.0)
            core_s = upf_module._build_frozen_nlcc_core(
                strained.pseudopotentials, basis, strained.positions
            )
            half_c = (0.5 * core_s.core_density_f32).astype(mx.float32)
            xc_res = spin_xc.evaluate(
                up0 / v_scale + half_c, dn0 / v_scale + half_c, strained.grid
            )
            energies.append(float(xc_res.total_energy_float64(strained.grid.dv)))
        fd_xc = -(energies[0] - energies[1]) / (2.0 * h * graph.base_volume)
        assert xc_an[i, j] == pytest.approx(fd_xc, abs=2.0e-6)

    # 5. Forecast metadata checks: no _upf_angular_blocks call before admission, projector
    # radial_grid lengths are counted in cold spline scratch, and persistent spline tables
    # are charged once across perturbations (never multiplied by 24).
    def _forbid_blocks(*_args, **_kwargs):
        pytest.fail("_spin_analytic_stress_workspace_bytes must not build angular blocks")

    with monkeypatch.context() as scoped:
        scoped.setattr(analytic_module, "_upf_angular_blocks", _forbid_blocks)
        owned_up = tuple(
            pt for pt in scf_plain.spin_channels[0].kpoints if not pt.eigen.is_time_reversal_view
        )
        small_proj = sys_plain.pseudopotentials[0].nonlocal_projectors[0]
        r_big = np.linspace(0.0, 10.0, 2001, dtype=np.float64)
        big_grid = RadialGrid(
            r_big,
            np.zeros_like(r_big),
            integration_weights=np.full_like(r_big, 0.005),
        )
        big_proj_pseudo = replace(
            sys_plain.pseudopotentials[0],
            nonlocal_projectors=(replace(small_proj, radial_grid=big_grid),),
        )
        big_sys = PeriodicDFTSystem(
            sys_plain.grid.cell.matrix,
            sys_plain.grid.shape,
            sys_plain.positions,
            pseudopotentials=(
                big_proj_pseudo,
                sys_plain.pseudopotentials[1],
                sys_plain.pseudopotentials[2],
            ),
        )
        base_an_b = analytic_module._spin_analytic_stress_workspace_bytes(
            sys_plain, owned_up, band_count=4
        )
        big_an_b = analytic_module._spin_analytic_stress_workspace_bytes(
            big_sys, owned_up, band_count=4
        )
        base_fd_b = frozen_module._spin_frozen_energy_workspace_bytes(
            sys_plain, scf_plain, owned_up, band_count=4, config=cfg_pos
        )
        big_fd_b = frozen_module._spin_frozen_energy_workspace_bytes(
            big_sys, scf_plain, owned_up, band_count=4, config=cfg_pos
        )
    assert big_an_b > base_an_b + 64 * 1024 * 1000
    assert big_fd_b > base_fd_b + 64 * 1024 * 1000
    # Cold spline build on plain UPF (no NLCC) after cache eviction still uses one admission.
    upf_module._clear_upf_spline_cache()
    cold_admits = 0

    def count_cold_admit(*a, **kw):
        nonlocal cold_admits
        cold_admits += 1
        return orig_admit(*a, **kw)

    with monkeypatch.context() as scoped:
        scoped.setattr(_admission, "admit", count_cold_admit)
        periodic_finite_difference_stress(
            sys_plain,
            cutoff_hartree=3.0,
            kpoint_mesh=mesh_g,
            n_bands=4,
            config=PeriodicStressConfig(mode="isotropic", strain_step=1.0e-3),
            scf_config=cfg_pos,
            base_result=scf_plain,
        )
    assert cold_admits == 1


@pytest.mark.gpu
def test_spin_upf_nlcc_stress_metal_matches_cpu_and_restores_cache_limit(
    _spin_upf_stress_fixtures,
    monkeypatch,
):
    if not mx.metal.is_available():
        pytest.skip("Metal backend unavailable")

    fx = _spin_upf_stress_fixtures
    sys_mixed, mesh_g, cfg_pos = fx["sys_mixed"], fx["mesh_g"], fx["cfg_pos"]
    scf_cpu = fx["scf_mixed_pos"]
    sym_cfg = PeriodicStressConfig(
        mode="symmetric", strain_step=1.0e-3, electronic_response="frozen_variational"
    )
    iso_cfg = PeriodicStressConfig(
        mode="isotropic", strain_step=1.0e-3, electronic_response="frozen_variational"
    )
    previous_device = mx.default_device()
    strict_cache_limit = 32 << 20
    old_cache_limit = mx.set_cache_limit(strict_cache_limit)
    try:
        mx.set_default_device(mx.cpu)
        cpu_an = periodic_analytic_stress(
            sys_mixed,
            cutoff_hartree=3.0,
            kpoint_mesh=mesh_g,
            n_bands=4,
            config=sym_cfg,
            scf_config=cfg_pos,
            base_result=scf_cpu,
        )
        cpu_fd_iso = periodic_finite_difference_stress(
            sys_mixed,
            cutoff_hartree=3.0,
            kpoint_mesh=mesh_g,
            n_bands=4,
            config=iso_cfg,
            scf_config=cfg_pos,
            base_result=scf_cpu,
        )

        monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
        mx.set_default_device(mx.gpu)
        assert mx.default_device() == mx.gpu
        scf_gpu = run_periodic_scf(
            sys_mixed, cutoff_hartree=3.0, kpoint_mesh=mesh_g, n_bands=4, config=cfg_pos
        )
        assert scf_gpu.converged

        counts = {"xc": 0, "hpsi": 0, "core_mx": 0, "df_scale": 0, "df_sum": 0, "admit": 0}
        orig_admit = _admission.admit

        def _gpu_spy(key: str, fn):
            def wrapped(*args, **kwargs):
                assert mx.default_device().type == mx.DeviceType.gpu
                assert mx.default_stream(mx.default_device()).device.type == mx.DeviceType.gpu
                counts[key] += 1
                return fn(*args, **kwargs)

            return wrapped

        def spy_admit(*args, **kwargs):
            counts["admit"] += 1
            return orig_admit(*args, **kwargs)

        def _forbid_scf(*_args, **_kwargs):
            pytest.fail("Metal UPF spin stress must not launch SCF when base_result is supplied")

        with monkeypatch.context() as scoped:
            scoped.setattr(
                ProductionSpinPBEExchangeCorrelation,
                "evaluate",
                _gpu_spy("xc", ProductionSpinPBEExchangeCorrelation.evaluate),
            )
            scoped.setattr(
                PeriodicKohnShamOperator,
                "_apply_compact_batch",
                staticmethod(_gpu_spy("hpsi", PeriodicKohnShamOperator._apply_compact_batch)),
            )
            scoped.setattr(
                upf_module._UPFRadialSplineTable,
                "evaluate_core_mx",
                _gpu_spy("core_mx", upf_module._UPFRadialSplineTable.evaluate_core_mx),
            )
            scoped.setattr(
                analytic_module,
                "_df_scale_real_by_inv_volume_metal",
                _gpu_spy("df_scale", analytic_module._df_scale_real_by_inv_volume_metal),
            )
            scoped.setattr(
                analytic_module,
                "_df_sum_metal",
                _gpu_spy("df_sum", analytic_module._df_sum_metal),
            )
            scoped.setattr(_admission, "admit", spy_admit)
            scoped.setattr(stress_module, "run_periodic_scf", _forbid_scf)
            scoped.setattr(stress_module, "_run_periodic_scf_fixed_topology", _forbid_scf)

            gpu_an = periodic_analytic_stress(
                sys_mixed,
                cutoff_hartree=3.0,
                kpoint_mesh=mesh_g,
                n_bands=4,
                config=sym_cfg,
                scf_config=cfg_pos,
                base_result=scf_gpu,
            )
            assert mx.set_cache_limit(strict_cache_limit) == strict_cache_limit

            gpu_fd_iso = periodic_finite_difference_stress(
                sys_mixed,
                cutoff_hartree=3.0,
                kpoint_mesh=mesh_g,
                n_bands=4,
                config=iso_cfg,
                scf_config=cfg_pos,
                base_result=scf_gpu,
            )
            assert mx.set_cache_limit(strict_cache_limit) == strict_cache_limit

            def fail_grid(self, _strain):
                raise RuntimeError("injected Metal UPF spin stress failure")

            scoped.setattr(analytic_module._PeriodicAnalyticStressGraph, "_grid_terms", fail_grid)
            with pytest.raises(RuntimeError, match="injected Metal UPF spin stress failure"):
                periodic_analytic_stress(
                    sys_mixed,
                    cutoff_hartree=3.0,
                    kpoint_mesh=mesh_g,
                    n_bands=4,
                    config=sym_cfg,
                    scf_config=cfg_pos,
                    base_result=scf_gpu,
                )
            assert mx.set_cache_limit(strict_cache_limit) == strict_cache_limit

        assert counts["admit"] == 3
        assert counts["xc"] >= 6
        assert counts["hpsi"] >= 12
        assert counts["core_mx"] >= 1
        assert counts["df_scale"] >= 3
        assert counts["df_sum"] >= 3
        assert gpu_an.scf_evaluations == 0 and gpu_fd_iso.scf_evaluations == 0
        np.testing.assert_allclose(gpu_an.stress, cpu_an.stress, atol=2.0e-6, rtol=0.0)
        np.testing.assert_allclose(gpu_fd_iso.stress, cpu_fd_iso.stress, atol=3.0e-6, rtol=0.0)
        assert gpu_an.pressure == pytest.approx(gpu_fd_iso.pressure, abs=3.0e-6)
    finally:
        mx.set_cache_limit(old_cache_limit)
        mx.set_default_device(previous_device)


@pytest.mark.gpu
def test_spin_gth_stress_metal_matches_cpu_and_restores_cache_limit(
    _spin_stress_fixtures,
    monkeypatch,
):
    if not mx.metal.is_available():
        pytest.skip("Metal backend unavailable")

    fx = _spin_stress_fixtures
    sys3, mesh_g, cfg_pos, scf_cpu = fx["sys3"], fx["mesh_g"], fx["cfg_pos"], fx["scf_pos"]
    sym_cfg = PeriodicStressConfig(
        mode="symmetric",
        strain_step=1.0e-3,
        electronic_response="frozen_variational",
    )
    iso_cfg = PeriodicStressConfig(
        mode="isotropic",
        strain_step=1.0e-3,
        electronic_response="frozen_variational",
    )

    previous_device = mx.default_device()
    strict_cache_limit = 32 << 20
    old_cache_limit = mx.set_cache_limit(strict_cache_limit)
    try:
        mx.set_default_device(mx.cpu)
        cpu_an = periodic_analytic_stress(
            sys3,
            cutoff_hartree=3.0,
            kpoint_mesh=mesh_g,
            n_bands=3,
            config=sym_cfg,
            scf_config=cfg_pos,
            base_result=scf_cpu,
        )
        cpu_fd_iso = periodic_finite_difference_stress(
            sys3,
            cutoff_hartree=3.0,
            kpoint_mesh=mesh_g,
            n_bands=3,
            config=iso_cfg,
            scf_config=cfg_pos,
            base_result=scf_cpu,
        )

        monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
        mx.set_default_device(mx.gpu)
        assert mx.default_device() == mx.gpu
        scf_gpu = run_periodic_scf(
            sys3, cutoff_hartree=3.0, kpoint_mesh=mesh_g, n_bands=3, config=cfg_pos
        )
        assert scf_gpu.converged

        counts = {"xc": 0, "hpsi": 0, "df_apply": 0, "df_scale": 0, "df_sum": 0, "admit": 0}
        orig_admit = _admission.admit

        def _gpu_spy(key: str, fn):
            def wrapped(*args, **kwargs):
                assert mx.default_device().type == mx.DeviceType.gpu
                assert mx.default_stream(mx.default_device()).device.type == mx.DeviceType.gpu
                counts[key] += 1
                return fn(*args, **kwargs)

            return wrapped

        def spy_admit(*args, **kwargs):
            counts["admit"] += 1
            return orig_admit(*args, **kwargs)

        def _forbid_scf(*_args, **_kwargs):
            pytest.fail("Metal spin stress must not launch SCF when base_result is supplied")

        with monkeypatch.context() as scoped:
            scoped.setattr(
                ProductionSpinPBEExchangeCorrelation,
                "evaluate",
                _gpu_spy("xc", ProductionSpinPBEExchangeCorrelation.evaluate),
            )
            scoped.setattr(
                PeriodicKohnShamOperator,
                "_apply_compact_batch",
                staticmethod(_gpu_spy("hpsi", PeriodicKohnShamOperator._apply_compact_batch)),
            )
            for key, attr in (
                ("df_apply", "_df_apply_3x3_metal"),
                ("df_scale", "_df_scale_real_by_inv_volume_metal"),
                ("df_sum", "_df_sum_metal"),
            ):
                scoped.setattr(analytic_module, attr, _gpu_spy(key, getattr(analytic_module, attr)))
            scoped.setattr(_admission, "admit", spy_admit)
            scoped.setattr(stress_module, "run_periodic_scf", _forbid_scf)
            scoped.setattr(stress_module, "_run_periodic_scf_fixed_topology", _forbid_scf)

            gpu_an = periodic_analytic_stress(
                sys3,
                cutoff_hartree=3.0,
                kpoint_mesh=mesh_g,
                n_bands=3,
                config=sym_cfg,
                scf_config=cfg_pos,
                base_result=scf_gpu,
            )
            assert mx.set_cache_limit(strict_cache_limit) == strict_cache_limit

            gpu_fd_iso = periodic_finite_difference_stress(
                sys3,
                cutoff_hartree=3.0,
                kpoint_mesh=mesh_g,
                n_bands=3,
                config=iso_cfg,
                scf_config=cfg_pos,
                base_result=scf_gpu,
            )
            assert mx.set_cache_limit(strict_cache_limit) == strict_cache_limit

            # Outer cache cap is also preserved after an injected Metal failure.
            def fail_grid(self, _strain):
                raise RuntimeError("injected Metal spin stress failure")

            scoped.setattr(analytic_module._PeriodicAnalyticStressGraph, "_grid_terms", fail_grid)
            with pytest.raises(RuntimeError, match="injected Metal spin stress failure"):
                periodic_analytic_stress(
                    sys3,
                    cutoff_hartree=3.0,
                    kpoint_mesh=mesh_g,
                    n_bands=3,
                    config=sym_cfg,
                    scf_config=cfg_pos,
                    base_result=scf_gpu,
                )
            assert mx.set_cache_limit(strict_cache_limit) == strict_cache_limit

        assert counts["admit"] == 3
        assert counts["xc"] >= 6
        assert counts["hpsi"] >= 12
        assert counts["df_apply"] >= 2
        assert counts["df_scale"] >= 2
        assert counts["df_sum"] >= 3
        assert gpu_an.scf_evaluations == 0 and gpu_fd_iso.scf_evaluations == 0
        np.testing.assert_allclose(gpu_an.stress, cpu_an.stress, atol=2.0e-6, rtol=0.0)
        np.testing.assert_allclose(gpu_fd_iso.stress, cpu_fd_iso.stress, atol=3.0e-6, rtol=0.0)
        assert gpu_an.pressure == pytest.approx(gpu_fd_iso.pressure, abs=3.0e-6)
    finally:
        mx.set_cache_limit(old_cache_limit)
        mx.set_default_device(previous_device)
