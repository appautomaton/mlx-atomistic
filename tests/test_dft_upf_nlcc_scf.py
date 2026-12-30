"""End-to-end periodic SCF, force, stress, and consumer tests for UPF NLCC."""

from __future__ import annotations

from dataclasses import replace
from math import pi
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from scipy.special import erf

from mlx_atomistic import _admission
from mlx_atomistic.bomd import (
    HARTREE_PER_BOHR_TO_KJ_PER_MOL_ANGSTROM,
    HARTREE_TO_KJ_PER_MOL,
    PeriodicDFTForceTerm,
)
from mlx_atomistic.core import Cell
from mlx_atomistic.dft import (
    BandPath,
    GammaCenteredGrid,
    KPoint,
    LDAExchangeCorrelation,
    PBEExchangeCorrelation,
    PeriodicCollinearSpinConfig,
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicFermiDiracSmearing,
    PeriodicFrozenDensity,
    PeriodicKohnShamOperator,
    PeriodicSCFConfig,
    PeriodicStressConfig,
    PeriodicUPFNonlocalOperator,
    PlaneWaveBasis,
    ProductionPBEExchangeCorrelation,
    ProductionSpinPBEExchangeCorrelation,
    PseudopotentialData,
    PseudopotentialFormat,
    _memory,
    _periodic_band,
    evaluate_periodic_phonon_sample,
    hartree_potential,
    optimize_periodic_cell,
    optimize_periodic_geometry,
    periodic_analytic_stress,
    periodic_density_volume,
    periodic_ewald_energy,
    periodic_finite_difference_stress,
    periodic_scf_calculation_contract,
    periodic_scf_forces,
    periodic_upf,
    plan_periodic_phonon_displacements,
    read_upf,
    run_periodic_band_structure,
    run_periodic_scf,
)
from mlx_atomistic.dft._periodic_analytic_stress import (
    _apply_3x3,
    _PeriodicAnalyticStressGraph,
    _scale_complex_by_inv_volume,
    _scale_real_by_inv_volume,
    _stable_scaled_real_sum,
    _xc_energy_from_density_g,
)
from mlx_atomistic.dft._periodic_frozen_energy import _evaluate_periodic_frozen_energy
from mlx_atomistic.dft._pseudopotential_identity import _pseudopotential_fingerprint
from mlx_atomistic.dft._runtime_observer import RuntimeObserver
from mlx_atomistic.dft.kpoints import (
    cubic_reciprocal_symmetry_operations,
    reduce_kpoint_mesh_by_symmetry,
)
from mlx_atomistic.dft.xc import _float64_grid_dot
from tests.helpers.metal import metal_device

# Predeclared physical verification tolerances for the small asymmetric case.
_FORCE_ABS_TOL_HA_PER_BOHR = 1.0e-4
_METAL_ENERGY_TOL_HA = 5.0e-5
_METAL_FORCE_TOL_HA_PER_BOHR = 1.0e-4
_STRESS_DIAG_TOL_HA_PER_BOHR3 = 5.0e-6
_STRESS_SHEAR_TOL_HA_PER_BOHR3 = 5.0e-6
_BASE_ENERGY_RECONCILIATION_TOL_HA = 5.0e-6

_BOHR_TO_ANGSTROM = 0.529177210903


def _fmt(values: np.ndarray) -> str:
    return " ".join(f"{v:.16e}" for v in values)


def _build_smooth_upf(
    path: Path,
    *,
    nlcc_amplitude: float | None,
    nlcc_alpha: float = 0.55,
    element: str = "X",
    z_valence: float = 2.0,
    n_points: int = 401,
    r_max: float = 8.0,
    pseudo_type: str = "NC",
    relativistic: str = "scalar",
    is_ultrasoft: str = "F",
    is_paw: str = "F",
    has_so: str = "F",
    core_correction_override: str | None = None,
) -> PseudopotentialData:
    """Write and parse a smooth scalar NC UPF with optional Gaussian PP_NLCC."""

    radii = np.linspace(0.0, r_max, n_points, dtype=np.float64)
    rab = np.full_like(radii, radii[1] - radii[0])
    rloc = 0.70
    safe_r = np.where(radii > 1.0e-12, radii, 1.0)
    vloc_ha = np.where(
        radii > 1.0e-12,
        -z_valence * erf(safe_r / (np.sqrt(2.0) * rloc)) / safe_r,
        -z_valence * np.sqrt(2.0 / pi) / rloc,
    ) - 1.2 * np.exp(-0.5 * (radii / rloc) ** 2)
    vloc_ry = 2.0 * vloc_ha
    beta0 = radii * np.exp(-0.8 * radii * radii)
    beta1 = (radii * radii) * np.exp(-0.7 * radii * radii)

    nlcc_block = ""
    if nlcc_amplitude is not None:
        rho_c = nlcc_amplitude * np.exp(-nlcc_alpha * radii * radii)
        nlcc_block = (
            f'  <PP_NLCC type="real" size="{rho_c.size}">\n'
            f"    {_fmt(rho_c)}\n"
            "  </PP_NLCC>\n"
        )
    flag = (
        ("T" if nlcc_amplitude is not None else "F")
        if core_correction_override is None
        else core_correction_override
    )
    xml = (
        '<UPF version="2.0.1">\n'
        "  <PP_INFO>synthetic-nlcc-scf-test</PP_INFO>\n"
        "  <PP_HEADER\n"
        f'    element="{element}"\n'
        f'    pseudo_type="{pseudo_type}"\n'
        f'    relativistic="{relativistic}"\n'
        f'    is_ultrasoft="{is_ultrasoft}"\n'
        f'    is_paw="{is_paw}"\n'
        f'    has_so="{has_so}"\n'
        f'    core_correction="{flag}"\n'
        '    functional="PBE"\n'
        f'    z_valence="{z_valence}"\n'
        f'    mesh_size="{radii.size}"\n'
        '    number_of_proj="2"\n'
        "  />\n"
        "  <PP_MESH>\n"
        f'    <PP_R type="real" size="{radii.size}">{_fmt(radii)}</PP_R>\n'
        f'    <PP_RAB type="real" size="{rab.size}">{_fmt(rab)}</PP_RAB>\n'
        "  </PP_MESH>\n"
        f"{nlcc_block}"
        f'  <PP_LOCAL type="real" size="{radii.size}">{_fmt(vloc_ry)}</PP_LOCAL>\n'
        "  <PP_NONLOCAL>\n"
        f'    <PP_BETA.1 index="1" angular_momentum="0" size="{radii.size}">'
        f"{_fmt(beta0)}</PP_BETA.1>\n"
        f'    <PP_BETA.2 index="2" angular_momentum="1" size="{radii.size}">'
        f"{_fmt(beta1)}</PP_BETA.2>\n"
        '    <PP_DIJ type="real" size="4">1.0 0.0 0.0 0.6</PP_DIJ>\n'
        "  </PP_NONLOCAL>\n"
        "</UPF>\n"
    )
    path.write_text(xml, encoding="utf-8")
    return read_upf(path)


def _asymmetric_triclinic_case(
    tmp_path: Path,
    *,
    nlcc_amplitude: float | None = 0.25,
    grid_shape: tuple[int, int, int] = (16, 16, 16),
    name: str = "x_nlcc.upf",
) -> tuple[PeriodicDFTSystem, PseudopotentialData]:
    pseudo = _build_smooth_upf(tmp_path / name, nlcc_amplitude=nlcc_amplitude)
    cell = np.array(
        [[6.8, 0.7, 0.2], [0.3, 7.1, 0.6], [0.1, 0.4, 7.4]],
        dtype=np.float64,
    )
    fractional = np.array(
        [[0.18, 0.21, 0.16], [0.47, 0.49, 0.41]],
        dtype=np.float64,
    )
    system = PeriodicDFTSystem.from_fractional(cell, grid_shape, fractional, pseudo)
    return system, pseudo


def _tight_scf_config() -> PeriodicSCFConfig:
    return PeriodicSCFConfig(
        max_iterations=50,
        density_tolerance=1.0e-6,
        energy_tolerance=5.0e-7,
        orbital_tolerance=1.0e-6,
        davidson=PeriodicDavidsonConfig(tolerance=1.0e-6, max_iterations=40),
    )


def _make_gth_pseudo() -> PseudopotentialData:
    return PseudopotentialData(
        element="X",
        format=PseudopotentialFormat.GTH,
        valence_charge=2.0,
        gth_rloc=0.70,
        gth_coefficients=(-1.2,),
    )


def _point_group_reduced_gamma_mesh():
    return reduce_kpoint_mesh_by_symmetry(
        GammaCenteredGrid((2, 2, 2)),
        cubic_reciprocal_symmetry_operations(),
    )


def test_nlcc_scf_refuses_unsupported_routes_and_preallocation_denial(
    tmp_path: Path, monkeypatch
):
    system, pseudo = _asymmetric_triclinic_case(tmp_path, grid_shape=(10, 10, 10))
    mesh = GammaCenteredGrid((1, 1, 1))
    basis = PlaneWaveBasis(system.grid, 4.0)

    # Guard against accidental large allocations during route refusal.
    orig_radial = periodic_upf._upf_core_charge_radial_transform
    radial_calls = 0

    def spy_radial(*args, **kwargs):
        nonlocal radial_calls
        radial_calls += 1
        return orig_radial(*args, **kwargs)

    monkeypatch.setattr(periodic_upf, "_upf_core_charge_radial_transform", spy_radial)

    # 1. Unsupported spin.
    with pytest.raises(ValueError, match="fixed_magnetization mode only"):
        run_periodic_scf(
            system,
            cutoff_hartree=4.0,
            kpoint_mesh=mesh,
            n_bands=3,
            config=PeriodicSCFConfig(
                spin=PeriodicCollinearSpinConfig(
                    mode="unconstrained",
                    magnetization=None,
                ),
                smearing=PeriodicFermiDiracSmearing(width_hartree=0.01),
            ),
        )

    # 2. Unsupported smearing.
    with pytest.raises(ValueError, match="fixed occupations"):
        run_periodic_scf(
            system,
            cutoff_hartree=4.0,
            kpoint_mesh=mesh,
            n_bands=3,
            config=PeriodicSCFConfig(
                smearing=PeriodicFermiDiracSmearing(width_hartree=0.01)
            ),
        )

    # 3. Unsupported functionals (LDA, alpha PZ81 PBE, custom subclass).
    class _CustomPBE(ProductionPBEExchangeCorrelation):
        pass

    for bad_xc in (
        LDAExchangeCorrelation(),
        PBEExchangeCorrelation(),
        _CustomPBE(),
    ):
        with pytest.raises(ValueError, match="ProductionPBEExchangeCorrelation only"):
            run_periodic_scf(
                system,
                cutoff_hartree=4.0,
                kpoint_mesh=mesh,
                xc_functional=bad_xc,
            )
        with pytest.raises(ValueError, match="ProductionPBEExchangeCorrelation only"):
            periodic_analytic_stress(
                system,
                cutoff_hartree=4.0,
                kpoint_mesh=mesh,
                xc_functional=bad_xc,
            )
        with pytest.raises(ValueError, match="ProductionPBEExchangeCorrelation only"):
            periodic_finite_difference_stress(
                system,
                cutoff_hartree=4.0,
                kpoint_mesh=mesh,
                xc_functional=bad_xc,
            )

    # 4. Point-group-reduced k-point mesh.
    with pytest.raises(ValueError, match="point-group-reduced"):
        run_periodic_scf(
            system,
            cutoff_hartree=4.0,
            kpoint_mesh=_point_group_reduced_gamma_mesh(),
        )

    # 5. Mixed GTH + UPF preserves the single-format rejection error.
    mixed_format = PeriodicDFTSystem(
        system.grid.cell,
        system.grid.shape,
        system.positions,
        pseudopotentials=(pseudo, _make_gth_pseudo()),
    )
    with pytest.raises(ValueError, match="one pseudopotential format per system"):
        run_periodic_scf(mixed_format, cutoff_hartree=4.0, kpoint_mesh=mesh)

    # 6. Unsupported UPF physics (US, PAW, SOC, full-rel, missing PP_NLCC).
    bad_variants = (
        {"is_ultrasoft": "T", "pseudo_type": "US"},
        {"is_paw": "T", "pseudo_type": "PAW"},
        {"has_so": "T"},
        {"relativistic": "full", "has_so": "T"},
        {"nlcc_amplitude": None, "core_correction_override": "T"},
    )
    for index, overrides in enumerate(bad_variants):
        params = {"nlcc_amplitude": 0.2}
        params.update(overrides)
        bad_pseudo = _build_smooth_upf(tmp_path / f"bad_{index}.upf", **params)
        bad_sys = PeriodicDFTSystem(
            system.grid.cell,
            system.grid.shape,
            system.positions,
            bad_pseudo,
        )
        with pytest.raises(ValueError, match="scalar norm-conserving"):
            run_periodic_scf(bad_sys, cutoff_hartree=4.0, kpoint_mesh=mesh)
        with pytest.raises(ValueError, match="scalar norm-conserving"):
            PeriodicUPFNonlocalOperator(bad_pseudo, basis, system.positions)

    # 7. Simulated Metal keeps unverified routes and unsupported physics closed.
    gpu_device = mx.Device(mx.DeviceType.gpu, 0)
    monkeypatch.setattr(mx, "default_device", lambda: gpu_device)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    with pytest.raises(ValueError, match="standard Hpsi precision"):
        run_periodic_scf(
            system,
            cutoff_hartree=4.0,
            kpoint_mesh=mesh,
            config=PeriodicSCFConfig(hpsi_precision="compensated"),
        )
    with pytest.raises(ValueError, match="standard Hpsi precision"):
        periodic_analytic_stress(
            system,
            cutoff_hartree=4.0,
            kpoint_mesh=mesh,
            scf_config=PeriodicSCFConfig(hpsi_precision="compensated"),
        )
    with pytest.raises(ValueError, match="standard Hpsi precision"):
        periodic_finite_difference_stress(
            system,
            cutoff_hartree=4.0,
            kpoint_mesh=mesh,
            scf_config=PeriodicSCFConfig(hpsi_precision="compensated"),
        )
    with pytest.raises(ValueError, match="ProductionPBEExchangeCorrelation only"):
        periodic_analytic_stress(
            system,
            cutoff_hartree=4.0,
            kpoint_mesh=mesh,
            xc_functional=LDAExchangeCorrelation(),
        )
    with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
        optimize_periodic_geometry(system, cutoff_hartree=4.0, kpoint_mesh=mesh)
    with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
        optimize_periodic_cell(system, cutoff_hartree=4.0, kpoint_mesh=mesh)
    with pytest.raises(ValueError, match="fixed_magnetization mode only"):
        run_periodic_scf(
            system,
            cutoff_hartree=4.0,
            kpoint_mesh=mesh,
            n_bands=3,
            config=PeriodicSCFConfig(
                spin=PeriodicCollinearSpinConfig(
                    mode="unconstrained",
                    magnetization=None,
                ),
                smearing=PeriodicFermiDiracSmearing(width_hartree=0.01),
            ),
        )
    with pytest.raises(ValueError, match="fixed occupations"):
        run_periodic_scf(
            system,
            cutoff_hartree=4.0,
            kpoint_mesh=mesh,
            n_bands=3,
            config=PeriodicSCFConfig(
                smearing=PeriodicFermiDiracSmearing(width_hartree=0.01)
            ),
        )
    with pytest.raises(ValueError, match="ProductionPBEExchangeCorrelation only"):
        run_periodic_scf(
            system,
            cutoff_hartree=4.0,
            kpoint_mesh=mesh,
            xc_functional=LDAExchangeCorrelation(),
        )
    with pytest.raises(ValueError, match="point-group-reduced"):
        run_periodic_scf(
            system,
            cutoff_hartree=4.0,
            kpoint_mesh=_point_group_reduced_gamma_mesh(),
        )
    with pytest.raises(ValueError, match="ProductionPBEExchangeCorrelation only"):
        run_periodic_scf(
            system,
            cutoff_hartree=4.0,
            kpoint_mesh=mesh,
            xc_functional=LDAExchangeCorrelation(),
            pause_after_iteration=1,
        )
    with pytest.raises(ValueError, match="point-group-reduced"):
        run_periodic_scf(
            system,
            cutoff_hartree=4.0,
            kpoint_mesh=_point_group_reduced_gamma_mesh(),
            pause_after_iteration=1,
        )
    with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
        periodic_scf_calculation_contract(system, cutoff_hartree=4.0, kpoint_mesh=mesh)
    with pytest.raises(ValueError, match="one pseudopotential format per system"):
        run_periodic_scf(mixed_format, cutoff_hartree=4.0, kpoint_mesh=mesh)

    assert radial_calls == 0

    # 8. Pre-allocation admission refusal happens before building large grids or cores
    #    on both CPU and simulated Metal.
    huge_sys = PeriodicDFTSystem(
        system.grid.cell,
        (256, 256, 256),
        system.positions,
        pseudo,
    )
    admit_requests: list[int] = []

    def deny(*, additional_bytes: int) -> int:
        admit_requests.append(additional_bytes)
        raise MemoryError("budget exhausted")

    orig_zeros = np.zeros
    orig_empty = np.empty

    def forbid_large_zeros(shape, *args, **kwargs):
        if int(np.prod(shape)) > 4096:
            pytest.fail(f"allocated large zeros {shape} before admission")
        return orig_zeros(shape, *args, **kwargs)

    def forbid_large_empty(shape, *args, **kwargs):
        if int(np.prod(shape)) > 4096:
            pytest.fail(f"allocated large empty {shape} before admission")
        return orig_empty(shape, *args, **kwargs)

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(np, "zeros", forbid_large_zeros)
    monkeypatch.setattr(np, "empty", forbid_large_empty)

    for dev in (mx.Device(mx.DeviceType.cpu, 0), gpu_device):
        admit_requests.clear()
        monkeypatch.setattr(mx, "default_device", lambda dev=dev: dev)
        with pytest.raises(MemoryError, match="budget exhausted"):
            run_periodic_scf(huge_sys, cutoff_hartree=4.0, kpoint_mesh=mesh)
        assert len(admit_requests) == 1
        assert admit_requests[0] > 1 << 30
        assert radial_calls == 0


def test_nlcc_scf_zero_core_regression_and_valence_only_accounting(tmp_path: Path):
    assert mx.default_device().type == mx.DeviceType.cpu
    sys_plain, _ = _asymmetric_triclinic_case(
        tmp_path, nlcc_amplitude=None, grid_shape=(12, 12, 12), name="plain.upf"
    )
    sys_zero, p_zero = _asymmetric_triclinic_case(
        tmp_path, nlcc_amplitude=0.0, grid_shape=(12, 12, 12), name="zero.upf"
    )
    sys_nlcc, p_nlcc = _asymmetric_triclinic_case(
        tmp_path, nlcc_amplitude=0.25, grid_shape=(12, 12, 12), name="nlcc.upf"
    )
    assert p_zero.periodic_upf_nlcc_compatible is True
    assert p_zero.periodic_upf_compatible is False
    assert p_nlcc.periodic_upf_nlcc_compatible is True

    mesh = GammaCenteredGrid((1, 1, 1))
    cfg = _tight_scf_config()

    res_plain = run_periodic_scf(sys_plain, cutoff_hartree=5.0, kpoint_mesh=mesh, config=cfg)
    res_zero = run_periodic_scf(sys_zero, cutoff_hartree=5.0, kpoint_mesh=mesh, config=cfg)
    res_nlcc = run_periodic_scf(sys_nlcc, cutoff_hartree=5.0, kpoint_mesh=mesh, config=cfg)
    assert res_plain.converged and res_zero.converged and res_nlcc.converged

    # Zero-core NLCC matches plain UPF across SCF, forces, stress, and bands.
    assert res_zero.total_energy == pytest.approx(res_plain.total_energy, abs=1.0e-12)
    for key in ("band", "hartree", "xc", "density_xc_potential", "ion_ewald", "total"):
        assert res_zero.energy_by_term[key] == pytest.approx(
            res_plain.energy_by_term[key], abs=1.0e-12
        )
    np.testing.assert_allclose(
        np.asarray(res_zero.density), np.asarray(res_plain.density), atol=1.0e-7
    )

    f_plain = periodic_scf_forces(sys_plain, res_plain)
    f_zero = periodic_scf_forces(sys_zero, res_zero)
    assert f_plain.nlcc is None
    assert "nlcc_upf" not in f_plain.to_dict()["force_by_term_hartree_per_bohr"]
    assert f_zero.nlcc is not None
    np.testing.assert_array_equal(np.asarray(f_zero.nlcc), np.zeros((2, 3), dtype=np.float32))
    np.testing.assert_allclose(
        np.asarray(f_zero.forces), np.asarray(f_plain.forces), atol=1.0e-7
    )

    s_plain = periodic_analytic_stress(
        sys_plain,
        cutoff_hartree=5.0,
        kpoint_mesh=mesh,
        config=PeriodicStressConfig(mode="symmetric"),
        scf_config=cfg,
        base_result=res_plain,
    )
    s_zero = periodic_analytic_stress(
        sys_zero,
        cutoff_hartree=5.0,
        kpoint_mesh=mesh,
        config=PeriodicStressConfig(mode="symmetric"),
        scf_config=cfg,
        base_result=res_zero,
    )
    np.testing.assert_allclose(s_zero.stress, s_plain.stress, atol=1.0e-7)

    # Nonzero core: valence alone supplies electron count, Hartree, Ewald, and v_xc subtraction.
    core = res_nlcc._retained_nlcc_core
    assert core is not None
    assert core.core_electron_count > 1.0
    dv = float(sys_nlcc.grid.dv)
    rho_v = res_nlcc.density
    rho_tot = (rho_v + core.core_density_f32).astype(mx.float32)

    assert res_nlcc.electron_count == pytest.approx(sys_nlcc.electron_count, abs=1.0e-5)
    assert float(np.sum(np.asarray(rho_v, dtype=np.float64)) * dv) == pytest.approx(
        sys_nlcc.electron_count, abs=1.0e-5
    )

    ewald_val = periodic_ewald_energy(
        sys_nlcc.charges, sys_nlcc.positions, sys_nlcc.grid.cell
    )
    assert res_nlcc.energy_by_term["ion_ewald"] == pytest.approx(ewald_val, abs=1.0e-12)
    assert res_nlcc.energy_by_term["ion_ewald"] == pytest.approx(
        res_plain.energy_by_term["ion_ewald"], abs=1.0e-12
    )

    vh_val = hartree_potential(rho_v, sys_nlcc.grid)
    vh_tot = hartree_potential(rho_tot, sys_nlcc.grid)
    e_h_val = 0.5 * _float64_grid_dot(rho_v, vh_val, dv)
    e_h_tot = 0.5 * _float64_grid_dot(rho_tot, vh_tot, dv)
    assert res_nlcc.energy_by_term["hartree"] == pytest.approx(e_h_val, abs=2.0e-5)
    assert abs(e_h_tot - e_h_val) > 0.1

    xc = ProductionPBEExchangeCorrelation()
    xc_tot = xc.evaluate(rho_tot, sys_nlcc.grid)
    xc_val_only = xc.evaluate(rho_v, sys_nlcc.grid)
    e_xc_tot = xc_tot.total_energy_float64(dv)
    e_xc_val_only = xc_val_only.total_energy_float64(dv)
    vxc_sub_val = _float64_grid_dot(rho_v, xc_tot.potential, dv)
    vxc_sub_tot = _float64_grid_dot(rho_tot, xc_tot.potential, dv)
    assert res_nlcc.energy_by_term["xc"] == pytest.approx(e_xc_tot, abs=2.0e-5)
    assert abs(e_xc_tot - e_xc_val_only) > 0.5
    assert res_nlcc.energy_by_term["density_xc_potential"] == pytest.approx(
        vxc_sub_val, abs=2.0e-5
    )
    assert abs(vxc_sub_tot - vxc_sub_val) > 0.5

    rebuilt_total = (
        res_nlcc.energy_by_term["band"]
        - res_nlcc.energy_by_term["hartree"]
        + res_nlcc.energy_by_term["xc"]
        - res_nlcc.energy_by_term["density_xc_potential"]
        + res_nlcc.energy_by_term["ion_ewald"]
    )
    assert res_nlcc.energy_by_term["total"] == pytest.approx(rebuilt_total, abs=1.0e-12)


def test_nlcc_core_reuse_no_per_iteration_transforms_and_identity_binding(
    tmp_path: Path, monkeypatch
):
    system, pseudo = _asymmetric_triclinic_case(
        tmp_path, nlcc_amplitude=0.25, grid_shape=(12, 12, 12), name="core_a.upf"
    )
    # Identical path, labels, element, local, and nonlocal data, changed core density only.
    pseudo_b = _build_smooth_upf(
        tmp_path / "core_a.upf", nlcc_amplitude=0.33, element=pseudo.element
    )
    assert pseudo_b.element == pseudo.element
    assert pseudo_b.metadata == pseudo.metadata
    assert _pseudopotential_fingerprint(pseudo_b) != _pseudopotential_fingerprint(pseudo)
    sys_b = PeriodicDFTSystem(
        system.grid.cell, system.grid.shape, system.positions, pseudo_b
    )
    assert sys_b.fingerprint != system.fingerprint

    mesh = GammaCenteredGrid((1, 1, 1))
    cfg = _tight_scf_config()

    events: list[str] = []
    orig_density_impl = periodic_upf._upf_core_charge_density_grid_impl
    orig_radial = periodic_upf._upf_core_charge_radial_transform
    orig_admit = _admission.admit
    orig_clear_cache = mx.clear_cache

    def record_density(*args, **kwargs):
        events.append("core_density_build")
        return orig_density_impl(*args, **kwargs)

    def record_radial(*args, **kwargs):
        events.append("core_radial_transform")
        return orig_radial(*args, **kwargs)

    def record_admit(*args, **kwargs):
        events.append("admit")
        return orig_admit(*args, **kwargs)

    def forbid_clear_cache():
        events.append("clear_cache")
        return orig_clear_cache()

    class _IterationTracker(RuntimeObserver):
        def emit(self, event: str, **fields):
            if event == "scf_iteration" and fields.get("status") == "started":
                events.append(f"iter:{fields['iteration']}")
            return super().emit(event, **fields)

    monkeypatch.setattr(periodic_upf, "_upf_core_charge_density_grid_impl", record_density)
    monkeypatch.setattr(periodic_upf, "_upf_core_charge_radial_transform", record_radial)
    monkeypatch.setattr(_admission, "admit", record_admit)
    monkeypatch.setattr("mlx_atomistic.dft._periodic_scf_engine.monotonic", lambda: 0.0)
    monkeypatch.setattr(mx, "clear_cache", forbid_clear_cache)

    res = run_periodic_scf(
        system,
        cutoff_hartree=5.0,
        kpoint_mesh=mesh,
        config=cfg,
        observer=_IterationTracker(detail_events=False),
    )
    assert res.converged and res.iterations >= 4
    first_iter_idx = events.index("iter:1")
    setup_events = events[:first_iter_idx]
    loop_events = events[first_iter_idx:]
    assert setup_events.count("core_density_build") == 1
    assert setup_events.count("core_radial_transform") == 1
    assert "core_density_build" not in loop_events
    assert "core_radial_transform" not in loop_events
    assert "admit" not in loop_events
    assert "clear_cache" not in events

    # Downstream consumers on the identical system reuse the retained frozen core.
    events.clear()
    f_reused = periodic_scf_forces(system, res)
    assert "core_density_build" not in events
    assert events.count("admit") <= 1

    events.clear()
    frozen_observer = RuntimeObserver(detail_events=False)
    frozen = _evaluate_periodic_frozen_energy(
        system,
        res,
        cutoff_hartree=5.0,
        kpoint_mesh=mesh,
        config=cfg,
        xc_functional=ProductionPBEExchangeCorrelation(),
        observer=frozen_observer,
    )
    work = frozen_observer.snapshot()["work_counters"]
    assert work["cpu_bridge_calls"] == 2
    assert work["cpu_bridge_elements"] == 2 * res.kpoints[0].eigen._compact_coefficients.values.size
    assert abs(frozen.total_energy - res.total_energy) < _BASE_ENERGY_RECONCILIATION_TOL_HA
    assert "core_density_build" not in events

    events.clear()
    path = BandPath((KPoint((0.0, 0.0, 0.0), coordinate_system="reduced"),))
    bands = run_periodic_band_structure(system, res, path, n_bands=2)
    assert "core_density_build" not in events
    np.testing.assert_allclose(
        np.asarray(bands.eigenvalues[0]),
        np.asarray(res.kpoints[0].eigen.eigenvalues),
        atol=2.0e-5,
    )

    # Identity binding rejects changed core content, positions, cell, and grid shape.
    core = res._retained_nlcc_core
    assert core is not None
    base_cell = np.asarray(system.grid.cell.matrix, dtype=np.float64)
    assert core.matches(
        system.pseudopotentials,
        cell_matrix=base_cell,
        grid_shape=system.grid.shape,
        positions=system.positions,
    )
    assert not core.matches(
        sys_b.pseudopotentials,
        cell_matrix=base_cell,
        grid_shape=system.grid.shape,
        positions=system.positions,
    )
    assert not core.matches(
        system.pseudopotentials,
        cell_matrix=base_cell,
        grid_shape=system.grid.shape,
        positions=system.positions + np.array([[0.05, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    )
    assert not core.matches(
        system.pseudopotentials,
        cell_matrix=base_cell * 1.01,
        grid_shape=system.grid.shape,
        positions=system.positions,
    )
    assert not core.matches(
        system.pseudopotentials,
        cell_matrix=base_cell,
        grid_shape=(14, 12, 12),
        positions=system.positions,
    )

    # Releasing caches drops the retained core, and forces rebuild cleanly with identical values.
    res.release_runtime_caches()
    assert res._retained_nlcc_core is None
    events.clear()
    f_rebuilt = periodic_scf_forces(system, res)
    assert events.count("core_density_build") == 1
    np.testing.assert_allclose(
        np.asarray(f_rebuilt.forces), np.asarray(f_reused.forces), atol=1.0e-7
    )

    # Changed core with identical labels produces a distinct SCF energy and rejects old state.
    with pytest.raises(ValueError, match="does not match"):
        periodic_scf_forces(sys_b, res)
    res_b = run_periodic_scf(sys_b, cutoff_hartree=5.0, kpoint_mesh=mesh, config=cfg)
    assert res_b.converged
    assert abs(res_b.total_energy - res.total_energy) > 0.1


def test_nlcc_scf_analytic_forces_match_fresh_total_energy_fd_and_discriminate(
    tmp_path: Path,
):
    assert mx.default_device().type == mx.DeviceType.cpu
    system, p_nlcc = _asymmetric_triclinic_case(tmp_path, nlcc_amplitude=0.25)
    mesh = GammaCenteredGrid((1, 1, 1))
    cfg = _tight_scf_config()
    cutoff = 6.0

    base = run_periodic_scf(system, cutoff_hartree=cutoff, kpoint_mesh=mesh, config=cfg)
    assert base.converged
    force_res = periodic_scf_forces(system, base)
    assert force_res.nlcc is not None
    assert force_res.provenance["nlcc_device"] == "cpu"
    assert force_res.provenance["nlcc_xc_device"] == "cpu"
    assert force_res.provenance["nlcc_xc_precision"] == "float32"
    assert force_res.provenance["nlcc_core_device"] == "cpu"
    assert force_res.provenance["nlcc_core_precision"] == "float64"
    assert force_res.provenance["nlcc_xc_functional"] == ProductionPBEExchangeCorrelation.name
    assert "nlcc_upf" in force_res.to_dict()["force_by_term_hartree_per_bohr"]

    f_analytic = np.asarray(force_res.forces, dtype=np.float64)
    f_nlcc = np.asarray(force_res.nlcc, dtype=np.float64)
    assert float(np.linalg.norm(np.sum(f_analytic, axis=0))) < _FORCE_ABS_TOL_HA_PER_BOHR

    # Fresh converged SCF total-energy central differences on both ions, all 3 axes.
    h = 5.0e-3
    f_fd = np.zeros_like(system.positions)
    for ion_index in range(system.ion_count):
        for axis in range(3):
            delta = np.zeros_like(system.positions)
            delta[ion_index, axis] = h
            plus = run_periodic_scf(
                system.with_positions(system.positions + delta),
                cutoff_hartree=cutoff,
                kpoint_mesh=mesh,
                config=cfg,
            )
            minus = run_periodic_scf(
                system.with_positions(system.positions - delta),
                cutoff_hartree=cutoff,
                kpoint_mesh=mesh,
                config=cfg,
            )
            assert plus.converged and minus.converged
            f_fd[ion_index, axis] = -(plus.total_energy - minus.total_energy) / (2.0 * h)

    max_err = float(np.max(np.abs(f_analytic - f_fd)))
    err_missing_core = float(np.max(np.abs((f_analytic - f_nlcc) - f_fd)))
    err_wrong_sign = float(np.max(np.abs((f_analytic - 2.0 * f_nlcc) - f_fd)))
    assert max_err < _FORCE_ABS_TOL_HA_PER_BOHR
    assert float(np.max(np.abs(f_nlcc))) > 1.0e-2
    assert err_missing_core > 100.0 * _FORCE_ABS_TOL_HA_PER_BOHR
    assert err_wrong_sign > 200.0 * _FORCE_ABS_TOL_HA_PER_BOHR

    # Same-format mixed species: ion 0 carries NLCC, ion 1 is a plain scalar NC UPF.
    p_plain = _build_smooth_upf(tmp_path / "plain_partner.upf", nlcc_amplitude=None)
    mixed_sys = PeriodicDFTSystem(
        system.grid.cell,
        (12, 12, 12),
        system.positions,
        pseudopotentials=(p_nlcc, p_plain),
    )
    mixed_res = run_periodic_scf(mixed_sys, cutoff_hartree=5.0, kpoint_mesh=mesh, config=cfg)
    assert mixed_res.converged
    mixed_f = periodic_scf_forces(mixed_sys, mixed_res)
    assert mixed_f.nlcc is not None
    mixed_nlcc_np = np.asarray(mixed_f.nlcc, dtype=np.float64)
    mixed_an_np = np.asarray(mixed_f.forces, dtype=np.float64)
    np.testing.assert_array_equal(mixed_nlcc_np[1], np.zeros(3, dtype=np.float64))
    assert float(np.max(np.abs(mixed_nlcc_np[0]))) > 1.0e-3
    # Verify both ions (NLCC ion 0 and non-NLCC ion 1) against fresh SCF FD along x.
    for ion_index in (0, 1):
        delta = np.zeros_like(mixed_sys.positions)
        delta[ion_index, 0] = h
        plus = run_periodic_scf(
            mixed_sys.with_positions(mixed_sys.positions + delta),
            cutoff_hartree=5.0,
            kpoint_mesh=mesh,
            config=cfg,
        )
        minus = run_periodic_scf(
            mixed_sys.with_positions(mixed_sys.positions - delta),
            cutoff_hartree=5.0,
            kpoint_mesh=mesh,
            config=cfg,
        )
        assert plus.converged and minus.converged
        fd_x = -(plus.total_energy - minus.total_energy) / (2.0 * h)
        assert abs(mixed_an_np[ion_index, 0] - fd_x) < _FORCE_ABS_TOL_HA_PER_BOHR

    # Same-format mixed species analytic stress matches frozen-variational FD.
    mixed_s_an = periodic_analytic_stress(
        mixed_sys,
        cutoff_hartree=5.0,
        kpoint_mesh=mesh,
        config=PeriodicStressConfig(mode="symmetric"),
        scf_config=cfg,
        base_result=mixed_res,
    )
    mixed_s_fv = periodic_finite_difference_stress(
        mixed_sys,
        cutoff_hartree=5.0,
        kpoint_mesh=mesh,
        config=PeriodicStressConfig(
            mode="symmetric",
            strain_step=1.0e-3,
            electronic_response="frozen_variational",
        ),
        scf_config=cfg,
        base_result=mixed_res,
    )
    assert (
        float(np.max(np.abs(mixed_s_an.stress - mixed_s_fv.stress)))
        < _STRESS_DIAG_TOL_HA_PER_BOHR3
    )


def test_nlcc_scf_analytic_stress_diagonal_shear_reconciliation_and_discriminators(
    tmp_path: Path,
):
    assert mx.default_device().type == mx.DeviceType.cpu
    system, _ = _asymmetric_triclinic_case(tmp_path, nlcc_amplitude=0.25)
    mesh = GammaCenteredGrid((1, 1, 1))
    cfg = _tight_scf_config()
    cutoff = 6.0

    base = run_periodic_scf(system, cutoff_hartree=cutoff, kpoint_mesh=mesh, config=cfg)
    assert base.converged

    analytic = periodic_analytic_stress(
        system,
        cutoff_hartree=cutoff,
        kpoint_mesh=mesh,
        config=PeriodicStressConfig(mode="symmetric"),
        scf_config=cfg,
        base_result=base,
    )
    frozen_fd = periodic_finite_difference_stress(
        system,
        cutoff_hartree=cutoff,
        kpoint_mesh=mesh,
        config=PeriodicStressConfig(
            mode="symmetric",
            strain_step=1.0e-3,
            electronic_response="frozen_variational",
        ),
        scf_config=cfg,
        base_result=base,
    )
    reconverged_fd = periodic_finite_difference_stress(
        system,
        cutoff_hartree=cutoff,
        kpoint_mesh=mesh,
        config=PeriodicStressConfig(
            mode="symmetric",
            strain_step=1.0e-3,
            electronic_response="reconverged",
            reuse_scf_state=False,
        ),
        scf_config=cfg,
        base_result=base,
    )

    assert analytic.base_variational_energy_error is not None
    assert frozen_fd.base_variational_energy_error is not None
    assert analytic.base_variational_energy_error < _BASE_ENERGY_RECONCILIATION_TOL_HA
    assert frozen_fd.base_variational_energy_error < _BASE_ENERGY_RECONCILIATION_TOL_HA

    shear_mask = ~np.eye(3, dtype=bool)
    for reference in (frozen_fd.stress, reconverged_fd.stress):
        diag_err = float(np.max(np.abs(np.diag(analytic.stress - reference))))
        shear_err = float(np.max(np.abs((analytic.stress - reference)[shear_mask])))
        assert diag_err < _STRESS_DIAG_TOL_HA_PER_BOHR3
        assert shear_err < _STRESS_SHEAR_TOL_HA_PER_BOHR3

    # Discriminators: missing core, wrong sign, missing volume normalization,
    # missing radial response, and frozen core GGA gradient strain all fail loudly.
    graph = _PeriodicAnalyticStressGraph(
        system, base, ProductionPBEExchangeCorrelation()
    )
    zero = mx.zeros((3, 3), dtype=mx.float32)
    _, full_grid_grad = mx.value_and_grad(graph._grid_terms)(zero)
    graph.has_nlcc = False
    _, no_core_grid_grad = mx.value_and_grad(graph._grid_terms)(zero)
    graph.has_nlcc = True
    mx.eval(full_grid_grad, no_core_grid_grad)

    core_stress = -(
        np.asarray(full_grid_grad, dtype=np.float64)
        - np.asarray(no_core_grid_grad, dtype=np.float64)
    ) / graph.base_volume
    core_stress = 0.5 * (core_stress + core_stress.T)

    missing_core_stress = analytic.stress - core_stress
    wrong_sign_stress = analytic.stress - 2.0 * core_stress
    assert (
        float(np.max(np.abs(np.diag(missing_core_stress - reconverged_fd.stress))))
        > 50.0 * _STRESS_DIAG_TOL_HA_PER_BOHR3
    )
    assert (
        float(np.max(np.abs((missing_core_stress - reconverged_fd.stress)[shear_mask])))
        > 20.0 * _STRESS_SHEAR_TOL_HA_PER_BOHR3
    )
    assert (
        float(np.max(np.abs(np.diag(wrong_sign_stress - reconverged_fd.stress))))
        > 100.0 * _STRESS_DIAG_TOL_HA_PER_BOHR3
    )
    assert (
        float(np.max(np.abs((wrong_sign_stress - reconverged_fd.stress)[shear_mask])))
        > 40.0 * _STRESS_SHEAR_TOL_HA_PER_BOHR3
    )

    def xc_stress_ablation(mode: str) -> np.ndarray:
        def energy(strain: mx.array) -> mx.array:
            volume_scale, volume, reciprocal_deformation = graph._strain_geometry(strain)
            rv = _apply_3x3(graph.base_reciprocal_vectors, reciprocal_deformation)
            g2 = mx.sum(rv * rv, axis=-1)
            density = graph.base_density / volume_scale
            density_g = graph.base_density_g / volume_scale
            vol_arg = mx.stop_gradient(volume) if mode == "no_vol" else volume
            g2_arg = mx.stop_gradient(g2) if mode == "no_radial" else g2
            core_coeff = mx.zeros(g2.shape, dtype=mx.complex64)
            for table, phase in zip(
                graph.species_upf_tables, graph.species_phases, strict=True
            ):
                if table.has_core:
                    core_coeff = core_coeff + table.evaluate_core_mx(g2_arg, vol_arg) * phase
            core_density = mx.real(mx.fft.ifftn(core_coeff * float(graph.grid_size)))
            xc_density = density + core_density
            if mode == "freeze_core_gga_grad":
                grad_v = mx.stack(
                    [mx.real(mx.fft.ifftn(1j * rv[..., a] * density_g)) for a in range(3)],
                    axis=0,
                )
                core_g_frozen = mx.stop_gradient(mx.fft.fftn(core_density))
                grad_c = mx.stack(
                    [
                        mx.real(
                            mx.fft.ifftn(
                                1j * graph.base_reciprocal_vectors[..., a] * core_g_frozen
                            )
                        )
                        for a in range(3)
                    ],
                    axis=0,
                )
                ed = graph.functional._energy_density_from_gradient(
                    xc_density, grad_v + grad_c, 1.0e-12
                )
                return mx.sum(ed) * volume / graph.grid_size
            xc_density_g = mx.fft.fftn(xc_density)
            return _xc_energy_from_density_g(
                graph.functional, xc_density, xc_density_g, rv, volume, graph.grid_size
            )

        _, grad = mx.value_and_grad(energy)(zero)
        mx.eval(grad)
        tensor = -np.asarray(grad, dtype=np.float64) / graph.base_volume
        return 0.5 * (tensor + tensor.T)

    full_xc = xc_stress_ablation("full")
    no_vol_diff = full_xc - xc_stress_ablation("no_vol")
    no_radial_diff = full_xc - xc_stress_ablation("no_radial")
    frozen_grad_diff = full_xc - xc_stress_ablation("freeze_core_gga_grad")
    assert float(np.max(np.abs(np.diag(no_vol_diff)))) > 1.0e-3
    assert float(np.max(np.abs(np.diag(no_radial_diff)))) > 1.0e-3
    assert float(np.max(np.abs(no_radial_diff[shear_mask]))) > 5.0e-5
    assert float(np.max(np.abs(np.diag(frozen_grad_diff)))) > 1.0e-4
    assert float(np.max(np.abs(frozen_grad_diff[shear_mask]))) > 1.0e-5

    # Multi-k-point mesh (with time-reversal reduction) matches frozen-variational FD.
    sys_k, _ = _asymmetric_triclinic_case(
        tmp_path, nlcc_amplitude=0.25, grid_shape=(12, 12, 12), name="k_nlcc.upf"
    )
    kmesh = GammaCenteredGrid((2, 1, 1))
    res_k = run_periodic_scf(sys_k, cutoff_hartree=5.0, kpoint_mesh=kmesh, config=cfg)
    assert res_k.converged
    s_k_an = periodic_analytic_stress(
        sys_k,
        cutoff_hartree=5.0,
        kpoint_mesh=kmesh,
        config=PeriodicStressConfig(mode="symmetric"),
        scf_config=cfg,
        base_result=res_k,
    )
    s_k_fv = periodic_finite_difference_stress(
        sys_k,
        cutoff_hartree=5.0,
        kpoint_mesh=kmesh,
        config=PeriodicStressConfig(
            mode="symmetric",
            strain_step=1.0e-3,
            electronic_response="frozen_variational",
        ),
        scf_config=cfg,
        base_result=res_k,
    )
    assert float(np.max(np.abs(s_k_an.stress - s_k_fv.stress))) < _STRESS_DIAG_TOL_HA_PER_BOHR3


def test_nlcc_consumers_bands_continuation_artifacts_and_force_term(
    tmp_path: Path, monkeypatch
):
    assert mx.default_device().type == mx.DeviceType.cpu
    system, pseudo = _asymmetric_triclinic_case(
        tmp_path, nlcc_amplitude=0.25, grid_shape=(12, 12, 12), name="cons_a.upf"
    )
    pseudo_b = _build_smooth_upf(
        tmp_path / "cons_b.upf", nlcc_amplitude=0.33, element=pseudo.element
    )
    sys_b = PeriodicDFTSystem(
        system.grid.cell, system.grid.shape, system.positions, pseudo_b
    )
    mesh = GammaCenteredGrid((1, 1, 1))
    cfg = _tight_scf_config()

    res = run_periodic_scf(system, cutoff_hartree=5.0, kpoint_mesh=mesh, config=cfg)
    assert res.converged
    path = BandPath((KPoint((0.0, 0.0, 0.0), coordinate_system="reduced"),))

    # 1. Bands: pinned frozen density matches SCF, unpinned or mismatched fails.
    pinned = PeriodicFrozenDensity(
        density=res.density,
        cutoff_hartree=5.0,
        electron_count=res.electron_count,
        system_fingerprint=system.fingerprint,
    )
    bands_pinned = run_periodic_band_structure(system, pinned, path, n_bands=2)
    np.testing.assert_allclose(
        np.asarray(bands_pinned.eigenvalues[0]),
        np.asarray(res.kpoints[0].eigen.eigenvalues),
        atol=2.0e-5,
    )

    unpinned = PeriodicFrozenDensity(
        density=res.density,
        cutoff_hartree=5.0,
        electron_count=res.electron_count,
        system_fingerprint=None,
    )
    with pytest.raises(ValueError, match="exact system_fingerprint"):
        run_periodic_band_structure(system, unpinned, path, n_bands=2)
    with pytest.raises(ValueError, match="must match the periodic system"):
        run_periodic_band_structure(sys_b, pinned, path, n_bands=2)
    with pytest.raises(ValueError, match="ProductionPBEExchangeCorrelation only"):
        run_periodic_band_structure(
            system, res, path, n_bands=2, xc_functional=LDAExchangeCorrelation()
        )

    # 2. Warm-start continuation across a geometry move shares the validated path.
    displaced = system.with_positions(
        system.positions + np.array([[0.03, -0.02, 0.01], [0.0, 0.0, 0.0]])
    )
    cold_disp = run_periodic_scf(displaced, cutoff_hartree=5.0, kpoint_mesh=mesh, config=cfg)
    warm_disp = run_periodic_scf(
        displaced,
        cutoff_hartree=5.0,
        kpoint_mesh=mesh,
        config=cfg,
        initial_density=res.density,
        initial_coefficients=res.continuation_coefficients,
    )
    assert cold_disp.converged and warm_disp.converged
    assert warm_disp.total_energy == pytest.approx(cold_disp.total_energy, abs=5.0e-6)
    np.testing.assert_allclose(
        np.asarray(warm_disp.density), np.asarray(cold_disp.density), atol=1.0e-5
    )
    assert float(warm_disp.history[0]["density_residual"]) < float(
        cold_disp.history[0]["density_residual"]
    )

    # 3. Durable checkpoints and optimization stay explicitly closed (not broadened).
    with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
        periodic_scf_calculation_contract(system, cutoff_hartree=5.0, kpoint_mesh=mesh)
    with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
        optimize_periodic_geometry(system, cutoff_hartree=5.0, kpoint_mesh=mesh)
    with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
        optimize_periodic_cell(system, cutoff_hartree=5.0, kpoint_mesh=mesh)

    # 4. Portable density volume binds the core-inclusive fingerprint and valence count.
    volume = periodic_density_volume(system, res)
    assert volume.system_fingerprint == system.fingerprint
    assert volume.electron_count == pytest.approx(system.electron_count, abs=1.0e-5)
    with pytest.raises(ValueError, match="fingerprint differs"):
        periodic_density_volume(sys_b, res)

    # 5. PeriodicDFTForceTerm shares the validated NLCC path and rejects unsupported routes.
    cell_ang = Cell(np.asarray(system.grid.cell.matrix, dtype=np.float64) * _BOHR_TO_ANGSTROM)
    pos_ang = mx.array((system.positions * _BOHR_TO_ANGSTROM).astype(np.float32))
    term = PeriodicDFTForceTerm(
        pseudopotentials=pseudo,
        grid_shape=system.grid.shape,
        cutoff_hartree=5.0,
        cell=cell_ang,
        kpoint_mesh=mesh,
        scf_config=cfg,
    )
    energy_md, forces_md = term.energy_forces(pos_ang, cell=cell_ang)
    direct_forces = periodic_scf_forces(system, res)
    assert float(energy_md) == pytest.approx(
        res.total_energy * HARTREE_TO_KJ_PER_MOL, rel=1.0e-5
    )
    np.testing.assert_allclose(
        np.asarray(forces_md, dtype=np.float64),
        np.asarray(direct_forces.forces, dtype=np.float64)
        * HARTREE_PER_BOHR_TO_KJ_PER_MOL_ANGSTROM,
        rtol=2.0e-3,
        atol=5.0e-2,
    )
    bad_term = PeriodicDFTForceTerm(
        pseudopotentials=pseudo,
        grid_shape=system.grid.shape,
        cutoff_hartree=5.0,
        cell=cell_ang,
        kpoint_mesh=mesh,
        scf_config=cfg,
        xc_functional=LDAExchangeCorrelation(),
    )
    with pytest.raises(ValueError, match="ProductionPBEExchangeCorrelation only"):
        bad_term.energy_forces(pos_ang, cell=cell_ang)

    # 6. Forces reject unverified XC metadata and refuse admission before local/nonlocal work.
    unverified_xc = replace(res, _xc_functional_name=None)
    with pytest.raises(ValueError, match="ProductionPBEExchangeCorrelation only"):
        periodic_scf_forces(system, unverified_xc)
    wrong_xc = replace(res, _xc_functional_name="lda-xc-pz81")
    with pytest.raises(ValueError, match="ProductionPBEExchangeCorrelation only"):
        periodic_scf_forces(system, wrong_xc)

    def forbid_local_forces(*args, **kwargs):
        pytest.fail("ran local forces before NLCC admission")

    def deny_admission(*, additional_bytes: int) -> int:
        raise MemoryError("denied")

    with monkeypatch.context() as scoped:
        scoped.setattr(_admission, "admit", deny_admission)
        scoped.setattr(periodic_upf, "periodic_upf_local_forces", forbid_local_forces)
        with pytest.raises(MemoryError, match="denied"):
            periodic_scf_forces(system, res)

    # 7. Unverified derivative routes stay CPU-only on Metal while forces and
    #    bands enforce XC metadata, identity, shape, snapshot isolation, real
    #    dtype, and admission guards before density copies, core builds, or work.
    assert pinned.density is not res.density
    snap_src = mx.array([[[0.5, 0.5]]], dtype=mx.float32)
    mx.eval(snap_src)
    snap_frozen = PeriodicFrozenDensity(
        density=snap_src,
        cutoff_hartree=5.0,
        electron_count=1.0,
        system_fingerprint=system.fingerprint,
    )
    mx.eval(snap_frozen.density)
    snap_src[0, 0, 0] = 0.25
    snap_src[0, 0, 1] = 0.75
    mx.eval(snap_src, snap_frozen.density)
    np.testing.assert_allclose(
        np.asarray(snap_frozen.density, dtype=np.float32),
        np.array([[[0.5, 0.5]]], dtype=np.float32),
        atol=0.0,
        rtol=0.0,
    )

    mutable_density = mx.array(np.asarray(res.density, dtype=np.float32))
    mx.eval(mutable_density)
    isolated_frozen = PeriodicFrozenDensity(
        density=mutable_density,
        cutoff_hartree=5.0,
        electron_count=res.electron_count,
        system_fingerprint=system.fingerprint,
    )
    mx.eval(isolated_frozen.density)
    mutable_density[0, 0, 0] = float(mutable_density[0, 0, 0]) + 1.0
    mutable_density[0, 0, 1] = max(0.0, float(mutable_density[0, 0, 1]) - 1.0)
    mx.eval(mutable_density, isolated_frozen.density)
    np.testing.assert_allclose(
        np.asarray(isolated_frozen.density, dtype=np.float32),
        np.asarray(res.density, dtype=np.float32),
        atol=0.0,
        rtol=0.0,
    )
    bands_isolated = run_periodic_band_structure(system, isolated_frozen, path, n_bands=2)
    np.testing.assert_allclose(
        np.asarray(bands_isolated.eigenvalues, dtype=np.float64),
        np.asarray(bands_pinned.eigenvalues, dtype=np.float64),
        atol=1.0e-6,
        rtol=0.0,
    )

    for bad_complex in (
        mx.array([[[0.5 + 4.0j, 0.5 - 4.0j]]], dtype=mx.complex64),
        mx.array([[[0.5 + float("nan") * 1j, 0.5]]], dtype=mx.complex64),
        np.array([[[0.5 + 4.0j, 0.5 - 4.0j]]], dtype=np.complex128),
        [[[0.5 + 4.0j, 0.5 - 4.0j]]],
    ):
        with pytest.raises(ValueError, match="real-valued"):
            PeriodicFrozenDensity(
                density=bad_complex,
                cutoff_hartree=5.0,
                electron_count=1.0,
                system_fingerprint=system.fingerprint,
            )

    complex_scf = replace(
        res,
        density=res.density.astype(mx.complex64) + mx.array(1j, dtype=mx.complex64),
    )
    with monkeypatch.context() as scoped:
        scoped.setattr(
            _admission,
            "admit",
            lambda **kwargs: pytest.fail("admit ran on complex density"),
        )
        with pytest.raises(ValueError, match="real-valued"):
            run_periodic_band_structure(system, complex_scf, path, n_bands=2)

    gpu_device = mx.Device(mx.DeviceType.gpu, 0)
    monkeypatch.setattr(mx, "default_device", lambda: gpu_device)
    with pytest.raises(ValueError, match="ProductionPBEExchangeCorrelation only"):
        _evaluate_periodic_frozen_energy(
            system,
            unverified_xc,
            cutoff_hartree=5.0,
            kpoint_mesh=mesh,
            config=cfg,
            xc_functional=ProductionPBEExchangeCorrelation(),
            observer=None,
        )
    with pytest.raises(ValueError, match="ProductionPBEExchangeCorrelation only"):
        periodic_analytic_stress(
            system,
            cutoff_hartree=5.0,
            kpoint_mesh=mesh,
            scf_config=cfg,
            base_result=unverified_xc,
        )
    with pytest.raises(ValueError, match="ProductionPBEExchangeCorrelation only"):
        periodic_finite_difference_stress(
            system,
            cutoff_hartree=5.0,
            kpoint_mesh=mesh,
            scf_config=cfg,
            base_result=unverified_xc,
        )
    with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
        optimize_periodic_geometry(system, cutoff_hartree=5.0, kpoint_mesh=mesh)
    with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
        optimize_periodic_cell(system, cutoff_hartree=5.0, kpoint_mesh=mesh)
    with pytest.raises(ValueError, match="ProductionPBEExchangeCorrelation only"):
        periodic_scf_forces(system, unverified_xc)
    with pytest.raises(ValueError, match="ProductionPBEExchangeCorrelation only"):
        run_periodic_band_structure(system, unverified_xc, path, n_bands=2)
    with pytest.raises(ValueError, match="exact system_fingerprint"):
        run_periodic_band_structure(system, unpinned, path, n_bands=2)
    with pytest.raises(ValueError, match="must match the periodic system"):
        run_periodic_band_structure(sys_b, pinned, path, n_bands=2)
    with monkeypatch.context() as scoped:
        scoped.setattr(_admission, "admit", deny_admission)
        scoped.setattr(periodic_upf, "periodic_upf_local_forces", forbid_local_forces)
        with pytest.raises(MemoryError, match="denied"):
            periodic_scf_forces(system, res)

    def forbid_band_work(*args, **kwargs):
        pytest.fail("band work ran before metadata or admission guard")

    bad_shape_frozen = PeriodicFrozenDensity(
        density=mx.ones((2, 2, 2), dtype=mx.float32),
        cutoff_hartree=5.0,
        electron_count=res.electron_count,
        system_fingerprint=system.fingerprint,
    )
    with monkeypatch.context() as scoped:
        scoped.setattr(_admission, "admit", forbid_band_work)
        scoped.setattr(_periodic_band, "_validated_band_density_array", forbid_band_work)
        scoped.setattr(
            periodic_upf, "_upf_core_charge_radial_transform", forbid_band_work
        )
        with pytest.raises(ValueError, match="shape"):
            run_periodic_band_structure(system, bad_shape_frozen, path, n_bands=2)

    with monkeypatch.context() as scoped:
        scoped.setattr(_admission, "admit", deny_admission)
        scoped.setattr(_periodic_band, "_validated_band_density_array", forbid_band_work)
        scoped.setattr(
            _periodic_band._PeriodicBandController,
            "_build_effective_potential",
            forbid_band_work,
        )
        scoped.setattr(
            periodic_upf, "_upf_core_charge_radial_transform", forbid_band_work
        )
        with pytest.raises(MemoryError, match="denied"):
            run_periodic_band_structure(system, pinned, path, n_bands=2)


@pytest.mark.parametrize(
    ("initial_limits", "expected_inside"),
    [
        ({"memory": 600, "cache": 40}, {"memory": 600, "cache": 40}),
        ({"memory": 1000, "cache": 120}, {"memory": 800, "cache": 100}),
    ],
)
def test_nlcc_metal_allocator_limit_preservation_and_restore_on_failure(
    tmp_path: Path,
    monkeypatch,
    initial_limits: dict[str, int],
    expected_inside: dict[str, int],
):
    """Verify allocator limit policy wraps NLCC SCF and force XC stages and restores on error."""

    base_sys, p_nlcc = _asymmetric_triclinic_case(
        tmp_path, nlcc_amplitude=0.25, grid_shape=(8, 8, 8), name="alloc_nlcc.upf"
    )
    p_plain = _build_smooth_upf(tmp_path / "alloc_plain.upf", nlcc_amplitude=None)
    system = PeriodicDFTSystem(
        base_sys.grid.cell,
        base_sys.grid.shape,
        base_sys.positions,
        pseudopotentials=(p_nlcc, p_plain),
    )
    mesh = GammaCenteredGrid((1, 1, 1))
    cfg = _tight_scf_config()

    limits = dict(initial_limits)
    observed_xc_limits: list[dict[str, int]] = []
    fail_next = False

    def set_limit(name: str, value: int) -> int:
        previous = limits[name]
        limits[name] = value
        return previous

    orig_eval = ProductionPBEExchangeCorrelation.evaluate

    def spy_xc_eval(self, density, grid, *args, **kwargs):
        observed_xc_limits.append(dict(limits))
        if fail_next:
            raise RuntimeError("injected NLCC XC failure")
        return orig_eval(self, density, grid, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(_memory, "_effective_dft_allocator_limits", lambda: (800, 100))
        scoped.setattr(
            _memory,
            "mx",
            SimpleNamespace(
                default_device=lambda: "gpu",
                get_active_memory=lambda: 0,
                set_memory_limit=lambda value: set_limit("memory", value),
                set_cache_limit=lambda value: set_limit("cache", value),
            ),
        )
        scoped.setattr(ProductionPBEExchangeCorrelation, "evaluate", spy_xc_eval)

        res = run_periodic_scf(system, cutoff_hartree=4.0, kpoint_mesh=mesh, config=cfg)
        assert res.converged
        assert limits == initial_limits
        scf_xc_calls = len(observed_xc_limits)
        assert scf_xc_calls >= res.iterations
        assert all(row == expected_inside for row in observed_xc_limits)

        forces = periodic_scf_forces(system, res)
        assert limits == initial_limits
        assert len(observed_xc_limits) == scf_xc_calls + 1
        assert observed_xc_limits[-1] == expected_inside
        assert forces.nlcc is not None

        band_path = BandPath((KPoint((0.0, 0.0, 0.0), coordinate_system="reduced"),))
        bands = run_periodic_band_structure(system, res, band_path, n_bands=3)
        assert limits == initial_limits
        assert len(observed_xc_limits) == scf_xc_calls + 2
        assert observed_xc_limits[-1] == expected_inside
        assert bands.eigenvalues.shape == (1, 3)

        frozen = _evaluate_periodic_frozen_energy(
            system,
            res,
            cutoff_hartree=4.0,
            kpoint_mesh=mesh,
            config=cfg,
            xc_functional=ProductionPBEExchangeCorrelation(),
            observer=None,
        )
        assert limits == initial_limits
        assert len(observed_xc_limits) == scf_xc_calls + 3
        assert observed_xc_limits[-1] == expected_inside
        assert abs(frozen.total_energy - res.total_energy) < 5.0e-5

        stress = periodic_analytic_stress(
            system,
            cutoff_hartree=4.0,
            kpoint_mesh=mesh,
            config=PeriodicStressConfig(mode="symmetric"),
            scf_config=cfg,
            base_result=res,
        )
        assert limits == initial_limits
        assert len(observed_xc_limits) == scf_xc_calls + 4
        assert observed_xc_limits[-1] == expected_inside
        assert stress.scf_evaluations == 0

        # Failure inside NLCC SCF, force, band, and stress XC stages must restore caller limits.
        fail_next = True
        with pytest.raises(RuntimeError, match="injected NLCC XC failure"):
            run_periodic_scf(system, cutoff_hartree=4.0, kpoint_mesh=mesh, config=cfg)
        assert limits == initial_limits
        with pytest.raises(RuntimeError, match="injected NLCC XC failure"):
            periodic_scf_forces(system, res)
        assert limits == initial_limits
        with pytest.raises(RuntimeError, match="injected NLCC XC failure"):
            run_periodic_band_structure(system, res, band_path, n_bands=3)
        assert limits == initial_limits
        with pytest.raises(RuntimeError, match="injected NLCC XC failure"):
            periodic_analytic_stress(
                system,
                cutoff_hartree=4.0,
                kpoint_mesh=mesh,
                config=PeriodicStressConfig(mode="symmetric"),
                scf_config=cfg,
                base_result=res,
            )
        assert limits == initial_limits


@pytest.mark.gpu
def test_nlcc_metal_mixed_scf_and_forces_parity_against_cpu(
    tmp_path: Path, monkeypatch
):
    """Verify genuine Metal execution and CPU parity for mixed NLCC SCF and forces."""

    base_sys, p_nlcc = _asymmetric_triclinic_case(
        tmp_path, nlcc_amplitude=0.25, name="metal_nlcc.upf"
    )
    p_zero = _build_smooth_upf(tmp_path / "metal_zero.upf", nlcc_amplitude=0.0)
    p_plain = _build_smooth_upf(tmp_path / "metal_plain.upf", nlcc_amplitude=None)
    mixed_sys = PeriodicDFTSystem(
        base_sys.grid.cell,
        base_sys.grid.shape,
        base_sys.positions,
        pseudopotentials=(p_nlcc, p_plain),
    )
    zero_sys = PeriodicDFTSystem(
        base_sys.grid.cell,
        base_sys.grid.shape,
        base_sys.positions,
        pseudopotentials=(p_zero, p_plain),
    )
    plain_sys = PeriodicDFTSystem(
        base_sys.grid.cell,
        base_sys.grid.shape,
        base_sys.positions,
        pseudopotentials=(p_plain, p_plain),
    )
    mesh = GammaCenteredGrid((2, 1, 1))
    cfg = _tight_scf_config()
    cutoff = 6.0

    # 1. Converged CPU reference.
    scf_cpu = run_periodic_scf(
        mixed_sys, cutoff_hartree=cutoff, kpoint_mesh=mesh, config=cfg
    )
    forces_cpu = periodic_scf_forces(mixed_sys, scf_cpu)
    assert scf_cpu.converged
    assert all(kp.eigen.converged for kp in scf_cpu.kpoints)
    assert forces_cpu.nlcc is not None
    assert forces_cpu.provenance["nlcc_device"] == "cpu"
    assert forces_cpu.provenance["nlcc_xc_device"] == "cpu"
    assert forces_cpu.provenance["nlcc_xc_precision"] == "float32"
    assert forces_cpu.provenance["nlcc_core_device"] == "cpu"
    assert forces_cpu.provenance["nlcc_core_precision"] == "float64"

    # 2. Serialized real Metal solve and forces with device and structural spies.
    strict_cache_limit = 32 * 1024 * 1024
    with metal_device(monkeypatch):
        assert mx.default_device().type == mx.DeviceType.gpu
        previous_cache_limit = mx.set_cache_limit(strict_cache_limit)
        try:
            events: list[str] = []
            xc_devices: list[mx.DeviceType] = []
            hpsi_devices: list[mx.DeviceType] = []
            xc_cache_limits: list[int] = []
            orig_xc_eval = ProductionPBEExchangeCorrelation.evaluate
            orig_hpsi = PeriodicKohnShamOperator._apply_compact_batch
            orig_density_impl = periodic_upf._upf_core_charge_density_grid_impl
            orig_radial = periodic_upf._upf_core_charge_radial_transform
            orig_admit = _admission.admit
            orig_clear_cache = mx.clear_cache

            def spy_xc(self, density, grid, *args, **kwargs):
                active_dev = mx.default_device().type
                stream_dev = mx.default_stream(mx.default_device()).device.type
                assert active_dev == mx.DeviceType.gpu
                assert stream_dev == mx.DeviceType.gpu
                xc_devices.append(active_dev)
                current_cache = mx.set_cache_limit(strict_cache_limit)
                mx.set_cache_limit(current_cache)
                xc_cache_limits.append(current_cache)
                return orig_xc_eval(self, density, grid, *args, **kwargs)

            def spy_hpsi(*args, **kwargs):
                active_dev = mx.default_device().type
                stream_dev = mx.default_stream(mx.default_device()).device.type
                assert active_dev == mx.DeviceType.gpu
                assert stream_dev == mx.DeviceType.gpu
                hpsi_devices.append(active_dev)
                return orig_hpsi(*args, **kwargs)

            def spy_density(*args, **kwargs):
                events.append("core_density_build")
                return orig_density_impl(*args, **kwargs)

            def spy_radial(*args, **kwargs):
                events.append("core_radial_transform")
                return orig_radial(*args, **kwargs)

            def spy_admit(*args, **kwargs):
                events.append("admit")
                return orig_admit(*args, **kwargs)

            def spy_clear_cache():
                events.append("clear_cache")
                return orig_clear_cache()

            class _IterObserver(RuntimeObserver):
                def emit(self, event: str, **fields):
                    if event == "scf_iteration" and fields.get("status") == "started":
                        events.append(f"iter:{fields['iteration']}")
                    return super().emit(event, **fields)

            with monkeypatch.context() as scoped:
                scoped.setattr(ProductionPBEExchangeCorrelation, "evaluate", spy_xc)
                scoped.setattr(
                    PeriodicKohnShamOperator,
                    "_apply_compact_batch",
                    staticmethod(spy_hpsi),
                )
                scoped.setattr(
                    periodic_upf, "_upf_core_charge_density_grid_impl", spy_density
                )
                scoped.setattr(
                    periodic_upf, "_upf_core_charge_radial_transform", spy_radial
                )
                scoped.setattr(_admission, "admit", spy_admit)
                scoped.setattr(mx, "clear_cache", spy_clear_cache)
                scoped.setattr("mlx_atomistic.dft._periodic_scf_engine.monotonic", lambda: 0.0)

                mx.reset_peak_memory()
                scf_gpu = run_periodic_scf(
                    mixed_sys,
                    cutoff_hartree=cutoff,
                    kpoint_mesh=mesh,
                    config=cfg,
                    observer=_IterObserver(detail_events=False),
                )
                scf_peak_bytes = mx.get_peak_memory()

                assert scf_gpu.converged and scf_gpu.iterations >= 3
                assert scf_peak_bytes > 0
                assert len(scf_gpu.kpoints) == 2
                assert all(kp.eigen.converged for kp in scf_gpu.kpoints)
                assert scf_gpu.density_residual < 1.0e-5
                assert scf_gpu.energy_delta is not None and abs(scf_gpu.energy_delta) < 1.0e-6
                max_orb_res = max(
                    float(np.max(np.asarray(kp.eigen.residuals))) for kp in scf_gpu.kpoints
                )
                assert max_orb_res < 1.0e-5
                assert scf_gpu.electron_count == pytest.approx(
                    mixed_sys.electron_count, abs=1.0e-4
                )

                first_iter = events.index("iter:1")
                assert events[:first_iter].count("core_density_build") == 1
                assert events[:first_iter].count("core_radial_transform") == 1
                assert "core_density_build" not in events[first_iter:]
                assert "core_radial_transform" not in events[first_iter:]
                assert "admit" not in events[first_iter:]
                assert "clear_cache" not in events
                assert len(xc_devices) >= scf_gpu.iterations
                assert len(hpsi_devices) >= scf_gpu.iterations

                events.clear()
                xc_before_forces = len(xc_devices)
                mx.reset_peak_memory()
                forces_gpu = periodic_scf_forces(mixed_sys, scf_gpu)
                force_peak_bytes = mx.get_peak_memory()

                assert force_peak_bytes > 0
                assert "core_density_build" not in events
                assert events.count("core_radial_transform") == 1
                assert "clear_cache" not in events
                assert len(xc_devices) == xc_before_forces + 1
                assert all(limit <= strict_cache_limit for limit in xc_cache_limits)

                # Verify restored cache limit after normal exit and after forced failure.
                restored_after_ok = mx.set_cache_limit(strict_cache_limit)
                assert restored_after_ok == strict_cache_limit

                def fail_xc(self, density, grid, *args, **kwargs):
                    raise RuntimeError("injected GPU force XC failure")

                scoped.setattr(ProductionPBEExchangeCorrelation, "evaluate", fail_xc)
                with pytest.raises(RuntimeError, match="injected GPU force XC failure"):
                    periodic_scf_forces(mixed_sys, scf_gpu)
                restored_after_err = mx.set_cache_limit(strict_cache_limit)
                assert restored_after_err == strict_cache_limit

            # 3. Quantitative Metal vs CPU parity and core-removal detectability.
            assert abs(scf_gpu.total_energy - scf_cpu.total_energy) <= _METAL_ENERGY_TOL_HA
            assert forces_gpu.nlcc is not None
            f_cpu = np.asarray(forces_cpu.forces, dtype=np.float64)
            f_gpu = np.asarray(forces_gpu.forces, dtype=np.float64)
            fnlcc_cpu = np.asarray(forces_cpu.nlcc, dtype=np.float64)
            fnlcc_gpu = np.asarray(forces_gpu.nlcc, dtype=np.float64)
            assert float(np.max(np.abs(f_gpu - f_cpu))) <= _METAL_FORCE_TOL_HA_PER_BOHR
            assert float(np.max(np.abs(fnlcc_gpu - fnlcc_cpu))) <= _METAL_FORCE_TOL_HA_PER_BOHR
            assert float(np.max(np.abs(fnlcc_gpu[0]))) > 1.0e-2
            np.testing.assert_array_equal(fnlcc_gpu[1], np.zeros(3, dtype=np.float64))
            assert float(np.linalg.norm(np.sum(f_gpu, axis=0))) < _METAL_FORCE_TOL_HA_PER_BOHR

            assert forces_gpu.provenance["nlcc_device"] == "gpu-xc-cpu-core"
            assert forces_gpu.provenance["nlcc_xc_device"] == "gpu"
            assert forces_gpu.provenance["nlcc_xc_precision"] == "float32"
            assert forces_gpu.provenance["nlcc_core_device"] == "cpu"
            assert forces_gpu.provenance["nlcc_core_precision"] == "float64"
            assert (
                forces_gpu.provenance["nlcc_xc_functional"]
                == ProductionPBEExchangeCorrelation.name
            )

            # 4. Zero-core regression vs plain UPF on Metal and energy detectability.
            plain_scf_gpu = run_periodic_scf(
                plain_sys, cutoff_hartree=cutoff, kpoint_mesh=mesh, config=cfg
            )
            zero_scf_gpu = run_periodic_scf(
                zero_sys, cutoff_hartree=cutoff, kpoint_mesh=mesh, config=cfg
            )
            assert plain_scf_gpu.converged and zero_scf_gpu.converged
            assert abs(scf_gpu.total_energy - plain_scf_gpu.total_energy) > 0.1
            assert abs(zero_scf_gpu.total_energy - plain_scf_gpu.total_energy) <= 1.0e-6
            plain_forces_gpu = periodic_scf_forces(plain_sys, plain_scf_gpu)
            zero_forces_gpu = periodic_scf_forces(zero_sys, zero_scf_gpu)
            assert zero_forces_gpu.nlcc is not None
            np.testing.assert_array_equal(
                np.asarray(zero_forces_gpu.nlcc), np.zeros((2, 3), dtype=np.float32)
            )
            np.testing.assert_allclose(
                np.asarray(zero_forces_gpu.forces, dtype=np.float64),
                np.asarray(plain_forces_gpu.forces, dtype=np.float64),
                atol=1.0e-5,
                rtol=0.0,
            )

            # 5. Unverified optimization, checkpoint, and compensated Hpsi routes stay closed.
            with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
                optimize_periodic_geometry(mixed_sys, cutoff_hartree=cutoff, kpoint_mesh=mesh)
            with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
                optimize_periodic_cell(mixed_sys, cutoff_hartree=cutoff, kpoint_mesh=mesh)
            with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
                periodic_scf_calculation_contract(
                    mixed_sys, cutoff_hartree=cutoff, kpoint_mesh=mesh
                )
            with pytest.raises(ValueError, match="standard Hpsi precision"):
                run_periodic_scf(
                    mixed_sys,
                    cutoff_hartree=cutoff,
                    kpoint_mesh=mesh,
                    config=PeriodicSCFConfig(hpsi_precision="compensated"),
                )
        finally:
            mx.set_cache_limit(previous_cache_limit)


@pytest.mark.gpu
def test_nlcc_metal_mixed_bands_parity_against_cpu(
    tmp_path: Path, monkeypatch
):
    """Verify fixed-density mixed NLCC bands on Metal match CPU at the same density."""

    base_sys, p_nlcc = _asymmetric_triclinic_case(
        tmp_path, nlcc_amplitude=0.25, name="metal_band_nlcc.upf"
    )
    p_changed = _build_smooth_upf(
        tmp_path / "metal_band_nlcc_changed.upf", nlcc_amplitude=0.33
    )
    p_plain = _build_smooth_upf(tmp_path / "metal_band_plain.upf", nlcc_amplitude=None)
    mixed_sys = PeriodicDFTSystem(
        base_sys.grid.cell,
        base_sys.grid.shape,
        base_sys.positions,
        pseudopotentials=(p_nlcc, p_plain),
    )
    changed_sys = PeriodicDFTSystem(
        base_sys.grid.cell,
        base_sys.grid.shape,
        base_sys.positions,
        pseudopotentials=(p_changed, p_plain),
    )
    plain_sys = PeriodicDFTSystem(
        base_sys.grid.cell,
        base_sys.grid.shape,
        base_sys.positions,
        pseudopotentials=(p_plain, p_plain),
    )
    mesh = GammaCenteredGrid((1, 1, 1))
    cfg = _tight_scf_config()
    cutoff = 6.0
    band_path = BandPath(
        (
            KPoint((0.0, 0.0, 0.0), label="G", coordinate_system="reduced"),
            KPoint((0.25, 0.125, -0.125), label="Q", coordinate_system="reduced"),
            KPoint((0.0, 0.0, 0.0), label="G_rep", coordinate_system="reduced"),
        )
    )
    band_cfg = PeriodicDavidsonConfig(
        tolerance=1.0e-6,
        max_iterations=48,
        max_subspace_size=32,
    )

    # 1. Converge one Gamma ground state on Metal and reuse it across band checks.
    with metal_device(monkeypatch):
        scf_gpu = run_periodic_scf(
            mixed_sys, cutoff_hartree=cutoff, kpoint_mesh=mesh, config=cfg
        )
        assert scf_gpu.converged and scf_gpu.kpoints[0].eigen.converged

    # 2. Same-density CPU band reference (occupied + empty states, guard bands).
    bands_cpu = run_periodic_band_structure(
        mixed_sys,
        scf_gpu,
        band_path,
        n_bands=5,
        guard_bands=2,
        config=band_cfg,
    )
    assert all(pt.eigen.converged for pt in bands_cpu.points)

    # 3. Serialized real Metal bands from SCF result and from pinned frozen density.
    strict_cache_limit = 32 * 1024 * 1024
    with metal_device(monkeypatch):
        previous_cache_limit = mx.set_cache_limit(strict_cache_limit)
        try:
            events: list[str] = []
            reused_sources: list[tuple[int, int]] = []
            xc_devices: list[mx.DeviceType] = []
            hpsi_devices: list[mx.DeviceType] = []
            orig_xc_eval = ProductionPBEExchangeCorrelation.evaluate
            orig_hpsi = PeriodicKohnShamOperator._apply_compact_batch
            orig_density_impl = periodic_upf._upf_core_charge_density_grid_impl
            orig_radial = periodic_upf._upf_core_charge_radial_transform
            orig_admit = _admission.admit
            orig_clear_cache = mx.clear_cache

            def spy_xc(self, density, grid, *args, **kwargs):
                active_dev = mx.default_device().type
                stream_dev = mx.default_stream(mx.default_device()).device.type
                assert active_dev == mx.DeviceType.gpu
                assert stream_dev == mx.DeviceType.gpu
                xc_devices.append(active_dev)
                current_cache = mx.set_cache_limit(strict_cache_limit)
                mx.set_cache_limit(current_cache)
                assert current_cache <= strict_cache_limit
                return orig_xc_eval(self, density, grid, *args, **kwargs)

            def spy_hpsi(*args, **kwargs):
                active_dev = mx.default_device().type
                stream_dev = mx.default_stream(mx.default_device()).device.type
                assert active_dev == mx.DeviceType.gpu
                assert stream_dev == mx.DeviceType.gpu
                hpsi_devices.append(active_dev)
                return orig_hpsi(*args, **kwargs)

            def spy_density(*args, **kwargs):
                events.append("core_density_build")
                return orig_density_impl(*args, **kwargs)

            def spy_radial(*args, **kwargs):
                events.append("core_radial_transform")
                return orig_radial(*args, **kwargs)

            def spy_admit(*args, **kwargs):
                events.append("admit")
                return orig_admit(*args, **kwargs)

            def spy_clear_cache():
                events.append("clear_cache")
                return orig_clear_cache()

            def forbid_scf(*args, **kwargs):
                pytest.fail("run_periodic_band_structure must not trigger SCF")

            class _BandObserver(RuntimeObserver):
                def emit(self, event: str, **fields):
                    if (
                        event == "band_kpoint"
                        and fields.get("status") == "completed"
                        and "reused_from_point_index" in fields
                    ):
                        reused_sources.append(
                            (
                                int(fields["point_index"]),
                                int(fields["reused_from_point_index"]),
                            )
                        )
                    return super().emit(event, **fields)

            with monkeypatch.context() as scoped:
                scoped.setattr(ProductionPBEExchangeCorrelation, "evaluate", spy_xc)
                scoped.setattr(
                    PeriodicKohnShamOperator,
                    "_apply_compact_batch",
                    staticmethod(spy_hpsi),
                )
                scoped.setattr(
                    periodic_upf, "_upf_core_charge_density_grid_impl", spy_density
                )
                scoped.setattr(
                    periodic_upf, "_upf_core_charge_radial_transform", spy_radial
                )
                scoped.setattr(_admission, "admit", spy_admit)
                scoped.setattr(mx, "clear_cache", spy_clear_cache)
                scoped.setattr(
                    "mlx_atomistic.dft.periodic_scf.run_periodic_scf", forbid_scf
                )
                scoped.setattr(
                    "mlx_atomistic.dft._periodic_scf_engine._run_periodic_scf_controlled",
                    forbid_scf,
                )

                mx.reset_peak_memory()
                bands_gpu = run_periodic_band_structure(
                    mixed_sys,
                    scf_gpu,
                    band_path,
                    n_bands=5,
                    guard_bands=2,
                    config=band_cfg,
                    observer=_BandObserver(detail_events=False),
                )
                band_peak_bytes = mx.get_peak_memory()

                assert band_peak_bytes > 0
                assert len(xc_devices) == 1
                assert len(hpsi_devices) >= 2
                assert "core_density_build" not in events
                assert "core_radial_transform" not in events
                assert events.count("admit") == 1
                assert "clear_cache" not in events
                assert reused_sources == [(2, 0)]

                # Pinned PeriodicFrozenDensity builds core once after admission, reuses density.
                events.clear()
                xc_devices.clear()
                hpsi_devices.clear()
                pinned = PeriodicFrozenDensity(
                    density=scf_gpu.density,
                    cutoff_hartree=cutoff,
                    electron_count=scf_gpu.electron_count,
                    system_fingerprint=mixed_sys.fingerprint,
                )
                assert pinned.density is not scf_gpu.density
                bands_pinned_gpu = run_periodic_band_structure(
                    mixed_sys,
                    pinned,
                    band_path,
                    n_bands=5,
                    guard_bands=2,
                    config=band_cfg,
                )
                assert events.count("core_density_build") == 1
                assert events.count("core_radial_transform") == 1
                assert events.count("admit") == 1
                assert len(xc_devices) == 1
                assert len(hpsi_devices) >= 2
                assert "clear_cache" not in events

                restored_cache = mx.set_cache_limit(strict_cache_limit)
                assert restored_cache == strict_cache_limit

            # 4. Spectral parity (occupied + empty, single reference energy across k points).
            eig_cpu = np.asarray(bands_cpu.eigenvalues, dtype=np.float64)
            eig_gpu = np.asarray(bands_gpu.eigenvalues, dtype=np.float64)
            eig_pinned = np.asarray(bands_pinned_gpu.eigenvalues, dtype=np.float64)
            assert eig_gpu.shape == (3, 5)
            assert bands_gpu.occupied_band_count == 2
            assert bands_gpu.guard_band_count == 2
            assert bands_gpu.to_dict()["self_consistency_iterations"] == 0
            assert all(pt.eigen.converged for pt in bands_gpu.points)
            assert all(pt.eigen.converged for pt in bands_pinned_gpu.points)
            assert np.all(np.diff(eig_gpu, axis=1) >= -1.0e-7)
            np.testing.assert_array_equal(eig_gpu[2], eig_gpu[0])
            assert float(np.max(np.abs(eig_gpu - eig_cpu))) <= _METAL_ENERGY_TOL_HA
            assert float(np.max(np.abs(eig_pinned - eig_gpu))) <= 2.0e-5
            scf_occ = np.asarray(scf_gpu.kpoints[0].eigen.eigenvalues, dtype=np.float64)
            assert float(np.max(np.abs(eig_gpu[0, :2] - scf_occ))) <= 2.0e-5

            # Removing the core at the same density shifts the spectrum detectably.
            plain_frozen = PeriodicFrozenDensity(
                density=scf_gpu.density,
                cutoff_hartree=cutoff,
                electron_count=scf_gpu.electron_count,
                system_fingerprint=plain_sys.fingerprint,
            )
            bands_plain_gpu = run_periodic_band_structure(
                plain_sys, plain_frozen, band_path, n_bands=5, guard_bands=2, config=band_cfg
            )
            assert float(
                np.max(
                    np.abs(eig_gpu - np.asarray(bands_plain_gpu.eigenvalues, dtype=np.float64))
                )
            ) > 5.0e-2

            # 5. Pinned identity, changed-core, and CPU-only stress guards remain enforced.
            unpinned = PeriodicFrozenDensity(
                density=scf_gpu.density,
                cutoff_hartree=cutoff,
                electron_count=scf_gpu.electron_count,
                system_fingerprint=None,
            )
            with pytest.raises(ValueError, match="exact system_fingerprint"):
                run_periodic_band_structure(mixed_sys, unpinned, band_path, n_bands=5)
            with pytest.raises(ValueError, match="must match the periodic system"):
                run_periodic_band_structure(changed_sys, scf_gpu, band_path, n_bands=5)
            with pytest.raises(ValueError, match="must match the periodic system"):
                run_periodic_band_structure(changed_sys, pinned, band_path, n_bands=5)
            with pytest.raises(ValueError, match="ProductionPBEExchangeCorrelation only"):
                run_periodic_band_structure(
                    mixed_sys,
                    replace(scf_gpu, _xc_functional_name=None),
                    band_path,
                    n_bands=5,
                )
            with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
                optimize_periodic_geometry(mixed_sys, cutoff_hartree=cutoff, kpoint_mesh=mesh)
            with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
                optimize_periodic_cell(mixed_sys, cutoff_hartree=cutoff, kpoint_mesh=mesh)
        finally:
            mx.set_cache_limit(previous_cache_limit)


@pytest.mark.gpu
def test_nlcc_metal_stress_cancellation_and_mixed_parity(
    tmp_path: Path, monkeypatch
):
    """Verify Metal double-float stress reductions and mixed NLCC analytic stress parity."""

    if not mx.metal.is_available():
        pytest.skip("Metal backend unavailable")

    base_sys, p_nlcc = _asymmetric_triclinic_case(
        tmp_path, nlcc_amplitude=0.25, name="metal_stress_nlcc.upf"
    )
    p_zero = _build_smooth_upf(tmp_path / "metal_stress_zero.upf", nlcc_amplitude=0.0)
    p_plain = _build_smooth_upf(tmp_path / "metal_stress_plain.upf", nlcc_amplitude=None)
    mixed_sys = PeriodicDFTSystem(
        base_sys.grid.cell,
        base_sys.grid.shape,
        base_sys.positions,
        pseudopotentials=(p_nlcc, p_plain),
    )
    zero_sys = PeriodicDFTSystem(
        base_sys.grid.cell,
        base_sys.grid.shape,
        base_sys.positions,
        pseudopotentials=(p_zero, p_plain),
    )
    plain_sys = PeriodicDFTSystem(
        base_sys.grid.cell,
        base_sys.grid.shape,
        base_sys.positions,
        pseudopotentials=(p_plain, p_plain),
    )
    mesh = GammaCenteredGrid((2, 1, 1))
    cfg = _tight_scf_config()
    cutoff = 6.0
    sym_cfg = PeriodicStressConfig(mode="symmetric")
    fv_cfg = PeriodicStressConfig(
        mode="symmetric",
        strain_step=1.0e-3,
        electronic_response="frozen_variational",
    )

    previous_device = mx.default_device()
    strict_cache_limit = 32 * 1024 * 1024
    previous_cache_limit: int | None = None
    try:
        # 1. Cancellation-sensitive grid control (forward + backward diagonal & shear).
        rng = np.random.default_rng(7)
        grid_n = 16 * 16 * 16
        half = grid_n // 2
        big = np.concatenate(
            [np.full(half, 1.0e5, dtype=np.float32), np.full(half, -1.0e5, dtype=np.float32)]
        )
        signal = (np.arange(grid_n, dtype=np.float32) - grid_n / 2.0) * 1.0e-3
        perm = rng.permutation(grid_n)
        terms_np = (big + signal)[perm].reshape(16, 16, 16)
        weights_np = np.linspace(0.5, 1.5, grid_n, dtype=np.float32)[perm].reshape(16, 16, 16)
        z_np = (
            terms_np + 1j * (big * 0.5 - signal)[perm].reshape(16, 16, 16)
        ).astype(np.complex64)
        wz_np = (
            weights_np + 1j * np.linspace(-0.7, 1.2, grid_n, dtype=np.float32)[perm].reshape(
                16, 16, 16
            )
        ).astype(np.complex64)
        vecs_np = rng.normal(size=(16, 16, 16, 3)).astype(np.float32)
        vecs_np[:8] += 100.0
        vecs_np[8:] -= 100.0
        cvec_np = rng.normal(size=(16, 16, 16, 3)).astype(np.float32)

        def eval_cancellation_probe() -> tuple[float, float, float, float, np.ndarray]:
            t_arr = mx.array(terms_np)
            w_arr = mx.array(weights_np)
            z_arr = mx.array(z_np)
            wz_arr = mx.array(wz_np)
            v_arr = mx.array(vecs_np)
            cv_arr = mx.array(cvec_np)
            s_val, s_grad = mx.value_and_grad(
                lambda scale: _stable_scaled_real_sum(t_arr, scale, factor=1.0 / grid_n)
            )(mx.array(1.0, dtype=mx.float32))
            _, vol_grad = mx.value_and_grad(
                lambda scale: _stable_scaled_real_sum(
                    _scale_real_by_inv_volume(t_arr, scale) * w_arr,
                    mx.array(1.0, dtype=mx.float32),
                    factor=1.0 / grid_n,
                )
            )(mx.array(1.0, dtype=mx.float32))
            _, cvol_grad = mx.value_and_grad(
                lambda scale: _stable_scaled_real_sum(
                    mx.real(_scale_complex_by_inv_volume(z_arr, scale)) * mx.real(wz_arr)
                    + mx.imag(_scale_complex_by_inv_volume(z_arr, scale)) * mx.imag(wz_arr),
                    mx.array(1.0, dtype=mx.float32),
                    factor=1.0 / grid_n,
                )
            )(mx.array(1.0, dtype=mx.float32))
            _, mat_grad = mx.value_and_grad(
                lambda mat: _stable_scaled_real_sum(
                    mx.sum(_apply_3x3(v_arr, mat) * cv_arr, axis=-1),
                    mx.array(1.0, dtype=mx.float32),
                    factor=1.0 / grid_n,
                )
            )(mx.eye(3, dtype=mx.float32))
            mx.eval(s_val, s_grad, vol_grad, cvol_grad, mat_grad)
            return (
                float(s_val),
                float(s_grad),
                float(vol_grad),
                float(cvol_grad),
                np.asarray(mat_grad, dtype=np.float64),
            )

        mx.set_default_device(mx.cpu)
        sv_c, sg_c, vg_c, cvg_c, mg_c = eval_cancellation_probe()
        scf_cpu = run_periodic_scf(
            mixed_sys, cutoff_hartree=cutoff, kpoint_mesh=mesh, config=cfg
        )
        stress_cpu = periodic_analytic_stress(
            mixed_sys,
            cutoff_hartree=cutoff,
            kpoint_mesh=mesh,
            config=sym_cfg,
            scf_config=cfg,
            base_result=scf_cpu,
        )

        # 2. Metal cancellation probe + real mixed NLCC stress with spies.
        monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
        mx.set_default_device(mx.gpu)
        previous_cache_limit = mx.set_cache_limit(strict_cache_limit)
        sv_g, sg_g, vg_g, cvg_g, mg_g = eval_cancellation_probe()
        assert abs(sv_g - sv_c) <= 1.0e-6
        assert abs(sg_g - sg_c) <= 1.0e-6
        assert abs(vg_g - vg_c) <= 1.0e-3
        assert abs(cvg_g - cvg_c) <= 1.0e-3
        assert float(np.max(np.abs(mg_g - mg_c))) <= 1.0e-5

        scf_gpu = run_periodic_scf(
            mixed_sys, cutoff_hartree=cutoff, kpoint_mesh=mesh, config=cfg
        )
        assert scf_gpu.converged and all(kp.eigen.converged for kp in scf_gpu.kpoints)

        grid_devices: list[mx.DeviceType] = []
        kpt_devices: list[mx.DeviceType] = []
        xc_devices: list[mx.DeviceType] = []
        memory_requests: list[int] = []
        core_builds = 0
        clear_calls = 0
        orig_grid = _PeriodicAnalyticStressGraph._grid_terms
        orig_kpt = _PeriodicAnalyticStressGraph._kpoint_chunk_terms
        orig_xc = ProductionPBEExchangeCorrelation.evaluate
        orig_admit = _admission.admit
        orig_core_build = periodic_upf._upf_core_charge_density_grid_impl
        orig_clear = mx.clear_cache

        def spy_grid(self, strain):
            dev = mx.default_device().type
            assert dev == mx.DeviceType.gpu
            assert mx.default_stream(mx.default_device()).device.type == mx.DeviceType.gpu
            grid_devices.append(dev)
            current_cache = mx.set_cache_limit(strict_cache_limit)
            mx.set_cache_limit(current_cache)
            assert current_cache <= strict_cache_limit
            return orig_grid(self, strain)

        def spy_kpt(self, strain, start, stop, *, chunk_phases=None):
            dev = mx.default_device().type
            assert dev == mx.DeviceType.gpu
            assert mx.default_stream(mx.default_device()).device.type == mx.DeviceType.gpu
            kpt_devices.append(dev)
            return orig_kpt(self, strain, start, stop, chunk_phases=chunk_phases)

        def spy_xc(self, density, grid, *args, **kwargs):
            dev = mx.default_device().type
            assert dev == mx.DeviceType.gpu
            assert mx.default_stream(mx.default_device()).device.type == mx.DeviceType.gpu
            xc_devices.append(dev)
            return orig_xc(self, density, grid, *args, **kwargs)

        def spy_admit(*args, additional_bytes: int = 0, **kwargs) -> int:
            memory_requests.append(int(additional_bytes))
            return orig_admit(*args, additional_bytes=additional_bytes, **kwargs)

        def spy_core_build(*args, **kwargs):
            nonlocal core_builds
            core_builds += 1
            return orig_core_build(*args, **kwargs)

        def spy_clear():
            nonlocal clear_calls
            clear_calls += 1
            return orig_clear()

        def forbid_scf(*args, **kwargs):
            pytest.fail("periodic_analytic_stress must reuse base_result without new SCF")

        with monkeypatch.context() as scoped:
            scoped.setattr(_PeriodicAnalyticStressGraph, "_grid_terms", spy_grid)
            scoped.setattr(_PeriodicAnalyticStressGraph, "_kpoint_chunk_terms", spy_kpt)
            scoped.setattr(ProductionPBEExchangeCorrelation, "evaluate", spy_xc)
            scoped.setattr(_admission, "admit", spy_admit)
            scoped.setattr(
                periodic_upf, "_upf_core_charge_density_grid_impl", spy_core_build
            )
            scoped.setattr(mx, "clear_cache", spy_clear)
            scoped.setattr(
                "mlx_atomistic.dft.periodic_stress.run_periodic_scf", forbid_scf
            )

            stress_start_bytes = mx.get_active_memory()
            mx.reset_peak_memory()
            stress_gpu = periodic_analytic_stress(
                mixed_sys,
                cutoff_hartree=cutoff,
                kpoint_mesh=mesh,
                config=sym_cfg,
                scf_config=cfg,
                base_result=scf_gpu,
            )
            stress_peak_bytes = mx.get_peak_memory()
            live_plus_cache = mx.get_active_memory() + mx.get_cache_memory()

            assert stress_gpu.scf_evaluations == 0
            assert stress_peak_bytes > 0
            assert live_plus_cache > 0
            assert len(grid_devices) == 1
            assert len(kpt_devices) >= 1
            assert len(xc_devices) == 1
            assert len(memory_requests) == 1
            assert memory_requests[0] >= stress_peak_bytes - stress_start_bytes
            assert core_builds == 0
            assert clear_calls == 0

            restored_ok = mx.set_cache_limit(strict_cache_limit)
            assert restored_ok == strict_cache_limit

            def fail_grid(self, strain):
                raise RuntimeError("injected GPU stress failure")

            scoped.setattr(_PeriodicAnalyticStressGraph, "_grid_terms", fail_grid)
            with pytest.raises(RuntimeError, match="injected GPU stress failure"):
                periodic_analytic_stress(
                    mixed_sys,
                    cutoff_hartree=cutoff,
                    kpoint_mesh=mesh,
                    config=sym_cfg,
                    scf_config=cfg,
                    base_result=scf_gpu,
                )
            restored_err = mx.set_cache_limit(strict_cache_limit)
            assert restored_err == strict_cache_limit

        # 3. Independent fixed-topology strain difference on Metal and parity checks.
        fd_gpu = periodic_finite_difference_stress(
            mixed_sys,
            cutoff_hartree=cutoff,
            kpoint_mesh=mesh,
            config=fv_cfg,
            scf_config=cfg,
            base_result=scf_gpu,
        )
        assert mx.default_device().type == mx.DeviceType.gpu
        assert fd_gpu.scf_evaluations == 0
        assert stress_gpu.base_variational_energy_error is not None
        assert stress_gpu.base_variational_energy_error < 5.0e-5
        np.testing.assert_allclose(stress_gpu.stress, stress_gpu.stress.T, atol=1.0e-12)
        assert stress_gpu.pressure == pytest.approx(
            float(np.trace(stress_gpu.stress) / 3.0), abs=1.0e-12
        )
        assert float(np.max(np.abs(stress_gpu.stress - stress_cpu.stress))) <= (
            _STRESS_DIAG_TOL_HA_PER_BOHR3
        )
        assert abs(stress_gpu.pressure - stress_cpu.pressure) <= (
            _STRESS_DIAG_TOL_HA_PER_BOHR3
        )
        assert float(np.max(np.abs(stress_gpu.stress - fd_gpu.stress))) <= (
            _STRESS_DIAG_TOL_HA_PER_BOHR3
        )
        offdiag_mask = ~np.eye(3, dtype=bool)
        assert float(np.max(np.abs(stress_gpu.stress[offdiag_mask]))) > 2.0e-5

        # 4. Zero-core regression vs plain UPF on Metal and core-removal detectability.
        plain_scf = run_periodic_scf(
            plain_sys, cutoff_hartree=cutoff, kpoint_mesh=mesh, config=cfg
        )
        zero_scf = run_periodic_scf(
            zero_sys, cutoff_hartree=cutoff, kpoint_mesh=mesh, config=cfg
        )
        plain_stress = periodic_analytic_stress(
            plain_sys,
            cutoff_hartree=cutoff,
            kpoint_mesh=mesh,
            config=sym_cfg,
            scf_config=cfg,
            base_result=plain_scf,
        )
        zero_stress = periodic_analytic_stress(
            zero_sys,
            cutoff_hartree=cutoff,
            kpoint_mesh=mesh,
            config=sym_cfg,
            scf_config=cfg,
            base_result=zero_scf,
        )
        assert float(np.max(np.abs(zero_stress.stress - plain_stress.stress))) <= (
            _STRESS_DIAG_TOL_HA_PER_BOHR3
        )
        delta_core = stress_gpu.stress - plain_stress.stress
        assert float(np.max(np.abs(np.diag(delta_core)))) > 1.0e-4
        assert float(np.max(np.abs(delta_core[offdiag_mask]))) > 1.0e-5

        # 5. Unsupported routes remain closed on real Metal.
        with pytest.raises(ValueError, match="ProductionPBEExchangeCorrelation only"):
            periodic_analytic_stress(
                mixed_sys,
                cutoff_hartree=cutoff,
                kpoint_mesh=mesh,
                config=sym_cfg,
                scf_config=cfg,
                base_result=replace(scf_gpu, _xc_functional_name=None),
            )
        with pytest.raises(ValueError, match="ProductionPBEExchangeCorrelation only"):
            periodic_analytic_stress(
                mixed_sys,
                cutoff_hartree=cutoff,
                kpoint_mesh=mesh,
                xc_functional=LDAExchangeCorrelation(),
                base_result=scf_gpu,
            )
        with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
            optimize_periodic_cell(mixed_sys, cutoff_hartree=cutoff, kpoint_mesh=mesh)
        with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
            optimize_periodic_geometry(mixed_sys, cutoff_hartree=cutoff, kpoint_mesh=mesh)
    finally:
        if previous_cache_limit is not None:
            mx.set_cache_limit(previous_cache_limit)
        mx.set_default_device(previous_device)


def _spin_nlcc_mixed_fixture(
    tmp_path: Path,
    *,
    nlcc_amplitude: float | None = 0.35,
    grid_shape: tuple[int, int, int] = (16, 16, 16),
    name: str = "spin_nlcc.upf",
) -> tuple[PeriodicDFTSystem, PseudopotentialData, PseudopotentialData, GammaCenteredGrid]:
    base_sys, p_nlcc = _asymmetric_triclinic_case(
        tmp_path,
        nlcc_amplitude=nlcc_amplitude,
        grid_shape=grid_shape,
        name=name,
    )
    p_plain = _build_smooth_upf(
        tmp_path / f"plain_{name}",
        nlcc_amplitude=None,
        z_valence=1.0,
        element="H",
    )
    system = PeriodicDFTSystem(
        base_sys.grid.cell,
        base_sys.grid.shape,
        base_sys.positions,
        pseudopotentials=(p_nlcc, p_plain),
    )
    return system, p_nlcc, p_plain, GammaCenteredGrid((1, 1, 1))


def _spin_nlcc_scf_config(*, magnetization: float = 1.0) -> PeriodicSCFConfig:
    return replace(
        _tight_scf_config(),
        max_iterations=80,
        spin=PeriodicCollinearSpinConfig(
            mode="fixed_magnetization",
            magnetization=magnetization,
            magnetization_mixing_beta=0.6,
        ),
    )


def test_nlcc_collinear_spin_scf_accounting_symmetry_and_zero_core(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify CPU fixed-magnetization NLCC spin SCF, channel exchange, reuse, and zero core."""

    assert mx.default_device().type == mx.DeviceType.cpu
    system, _, _, mesh = _spin_nlcc_mixed_fixture(tmp_path)
    cfg_pos = _spin_nlcc_scf_config(magnetization=1.0)
    cfg_neg = _spin_nlcc_scf_config(magnetization=-1.0)

    events: list[str] = []
    orig_build = periodic_upf._upf_core_charge_density_grid_impl
    orig_radial = periodic_upf._upf_core_charge_radial_transform

    def spy_build(*args, **kwargs):
        events.append("core_build")
        return orig_build(*args, **kwargs)

    def spy_radial(*args, **kwargs):
        events.append("core_radial")
        return orig_radial(*args, **kwargs)

    def record_event(event: dict[str, object]) -> None:
        if event["event"] == "scf_iteration" and event["status"] == "started":
            events.append(f"iter:{event['iteration']}")

    with monkeypatch.context() as scoped:
        scoped.setattr(periodic_upf, "_upf_core_charge_density_grid_impl", spy_build)
        scoped.setattr(periodic_upf, "_upf_core_charge_radial_transform", spy_radial)
        res_pos = run_periodic_scf(
            system,
            cutoff_hartree=6.0,
            kpoint_mesh=mesh,
            n_bands=2,
            config=cfg_pos,
            observer=RuntimeObserver(callback=record_event),
        )
        assert res_pos.converged
        assert res_pos._xc_functional_name == ProductionSpinPBEExchangeCorrelation.name
        assert res_pos.electron_count == pytest.approx(system.electron_count, abs=1.0e-5)
        assert res_pos.integrated_magnetization == pytest.approx(1.0, abs=1.0e-5)
        assert len(res_pos.spin_channels) == 2
        assert res_pos.spin_channels[0].electron_count == pytest.approx(2.0, abs=1.0e-5)
        assert res_pos.spin_channels[1].electron_count == pytest.approx(1.0, abs=1.0e-5)
        first_iter = events.index("iter:1")
        assert events[:first_iter].count("core_build") == 1
        assert events[:first_iter].count("core_radial") == 1
        assert "core_build" not in events[first_iter:]
        assert "core_radial" not in events[first_iter:]

        events.clear()
        forces_pos = periodic_scf_forces(system, res_pos)
        assert "core_build" not in events
        assert forces_pos.nlcc is not None
        assert forces_pos.provenance["nlcc_xc_functional"] == (
            ProductionSpinPBEExchangeCorrelation.name
        )
        assert forces_pos.provenance["nlcc_device"] == "cpu"
        assert forces_pos.provenance["nlcc_xc_device"] == "cpu"
        assert float(np.max(np.abs(np.asarray(forces_pos.nlcc)[0]))) > 1.0e-3
        np.testing.assert_array_equal(
            np.asarray(forces_pos.nlcc)[1], np.zeros(3, dtype=np.float32)
        )

    # Channel exchange (+M vs -M) leaves energy and forces invariant and swaps channels.
    res_neg = run_periodic_scf(
        system, cutoff_hartree=6.0, kpoint_mesh=mesh, n_bands=2, config=cfg_neg
    )
    assert res_neg.converged
    assert res_neg.total_energy == pytest.approx(res_pos.total_energy, abs=2.0e-6)
    assert res_neg.integrated_magnetization == pytest.approx(-1.0, abs=1.0e-5)
    np.testing.assert_allclose(
        np.asarray(res_neg.spin_channels[0].density),
        np.asarray(res_pos.spin_channels[1].density),
        atol=5.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(res_neg.spin_channels[1].density),
        np.asarray(res_pos.spin_channels[0].density),
        atol=5.0e-6,
    )
    forces_neg = periodic_scf_forces(system, res_neg)
    np.testing.assert_allclose(
        np.asarray(forces_neg.forces, dtype=np.float64),
        np.asarray(forces_pos.forces, dtype=np.float64),
        atol=2.0e-5,
    )

    # Zero-amplitude core reproduces plain UPF spin SCF and forces.
    zero_sys, _, _, _ = _spin_nlcc_mixed_fixture(
        tmp_path, nlcc_amplitude=0.0, name="spin_zero.upf"
    )
    plain_sys, _, _, _ = _spin_nlcc_mixed_fixture(
        tmp_path, nlcc_amplitude=None, name="spin_plain_only.upf"
    )
    res_zero = run_periodic_scf(
        zero_sys, cutoff_hartree=6.0, kpoint_mesh=mesh, n_bands=2, config=cfg_pos
    )
    res_plain = run_periodic_scf(
        plain_sys, cutoff_hartree=6.0, kpoint_mesh=mesh, n_bands=2, config=cfg_pos
    )
    assert res_zero.converged and res_plain.converged
    assert res_zero.total_energy == pytest.approx(res_plain.total_energy, abs=1.0e-6)
    np.testing.assert_allclose(
        np.asarray(res_zero.spin_channels[0].density),
        np.asarray(res_plain.spin_channels[0].density),
        atol=2.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(res_zero.spin_channels[1].density),
        np.asarray(res_plain.spin_channels[1].density),
        atol=2.0e-6,
    )
    f_zero = periodic_scf_forces(zero_sys, res_zero)
    f_plain = periodic_scf_forces(plain_sys, res_plain)
    assert f_zero.nlcc is not None and f_plain.nlcc is None
    np.testing.assert_allclose(np.asarray(f_zero.nlcc), 0.0, atol=1.0e-7)
    np.testing.assert_allclose(
        np.asarray(f_zero.forces, dtype=np.float64),
        np.asarray(f_plain.forces, dtype=np.float64),
        atol=1.0e-6,
    )


def test_nlcc_collinear_spin_forces_fd_and_state_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify 3-band gap, FD force parity, discriminators, state edits, admission, and closures."""

    import mlx_atomistic.ase as ase_module

    assert mx.default_device().type == mx.DeviceType.cpu
    system, p_nlcc, p_plain, mesh = _spin_nlcc_mixed_fixture(tmp_path)
    cfg = _spin_nlcc_scf_config(magnetization=1.0)
    res = run_periodic_scf(
        system, cutoff_hartree=6.0, kpoint_mesh=mesh, n_bands=3, config=cfg
    )
    assert res.converged

    # Genuine HOMO-LUMO gap in both channels from the same 3-band base solve.
    ev_up = np.asarray(res.spin_channels[0].kpoints[0].eigen.eigenvalues)
    ev_dn = np.asarray(res.spin_channels[1].kpoints[0].eigen.eigenvalues)
    assert float(ev_up[2] - ev_up[1]) > 0.1
    assert float(ev_dn[1] - ev_dn[0]) > 0.1

    # Analytic force matches fresh 3-band central FD along a preselected discriminating axis.
    forces = periodic_scf_forces(system, res)
    assert forces.nlcc is not None
    axis = 2
    h = 2.0e-3
    disp = np.zeros_like(system.positions)
    disp[0, axis] = h
    rp = run_periodic_scf(
        system.with_positions(system.positions + disp),
        cutoff_hartree=6.0,
        kpoint_mesh=mesh,
        n_bands=3,
        config=cfg,
    )
    rm = run_periodic_scf(
        system.with_positions(system.positions - disp),
        cutoff_hartree=6.0,
        kpoint_mesh=mesh,
        n_bands=3,
        config=cfg,
    )
    assert rp.converged and rm.converged
    fd_axis = -(rp.total_energy - rm.total_energy) / (2.0 * h)
    analytic_axis = float(np.asarray(forces.forces, dtype=np.float64)[0, axis])
    nlcc_axis = float(np.asarray(forces.nlcc, dtype=np.float64)[0, axis])
    assert abs(analytic_axis - fd_axis) < _FORCE_ABS_TOL_HA_PER_BOHR
    assert abs((analytic_axis - nlcc_axis) - fd_axis) > 1.0e-3

    # Using only v_up instead of 0.5 * (v_up + v_down) must visibly fail on that axis.
    core = res._retained_nlcc_core
    assert core is not None
    half_core = (0.5 * core.core_density_f32).astype(mx.float32)
    xc_spin = ProductionSpinPBEExchangeCorrelation().evaluate(
        (res.spin_channels[0].density + half_core).astype(mx.float32),
        (res.spin_channels[1].density + half_core).astype(mx.float32),
        system.grid,
    )
    centers, per_ion, core_grids = periodic_upf._validated_upf_nlcc_ions(
        system.pseudopotentials, system.positions
    )
    groups = periodic_upf._upf_core_species_groups(per_ion, core_grids, centers)
    nlcc_up_only_axis = float(
        periodic_upf._periodic_upf_nlcc_forces_impl(
            np.asarray(xc_spin.up_potential, dtype=np.float64),
            groups,
            ion_count=system.ion_count,
            basis=res.spin_channels[0].kpoints[0].basis,
        )[0, axis]
    )
    assert abs(nlcc_up_only_axis - nlcc_axis) > 5.0e-4
    assert abs((analytic_axis - nlcc_axis + nlcc_up_only_axis) - fd_axis) > 5.0e-4

    # 1. State-consistency and tampering checks reusing the converged 3-band base result.
    up_ch, dn_ch = res.spin_channels
    up_pt = up_ch.kpoints[0]
    with pytest.raises(ValueError, match="converged SCF"):
        periodic_scf_forces(system, replace(res, converged=False))
    with pytest.raises(ValueError, match="ProductionSpinPBEExchangeCorrelation only"):
        periodic_scf_forces(system, replace(res, _xc_functional_name=None))
    with pytest.raises(ValueError, match="ProductionSpinPBEExchangeCorrelation only"):
        periodic_scf_forces(
            system, replace(res, _xc_functional_name=ProductionPBEExchangeCorrelation.name)
        )
    other_sys, _, _, _ = _spin_nlcc_mixed_fixture(
        tmp_path, nlcc_amplitude=0.42, name="spin_other.upf"
    )
    with pytest.raises(ValueError, match="does not match"):
        periodic_scf_forces(other_sys, res)

    with pytest.raises(ValueError, match="does not match its electron count"):
        periodic_scf_forces(
            system, replace(res, spin_channels=(replace(up_ch, density=up_ch.density * 1.1), dn_ch))
        )
    with pytest.raises(ValueError, match="electron counts do not match"):
        periodic_scf_forces(
            system,
            replace(
                res,
                spin_channels=(
                    replace(up_ch, electron_count=1.0),
                    replace(dn_ch, electron_count=2.0),
                ),
            ),
        )
    with pytest.raises(ValueError, match="up and down spin channels"):
        periodic_scf_forces(
            system,
            replace(res, spin_channels=(replace(up_ch, label="down"), replace(dn_ch, label="up"))),
        )

    # Non-contiguous, zeroed, perturbed, non-numeric, fractional, and wrong-length occupations.
    for bad_occ, pattern in (
        ((1.0, 0.0, 1.0), "fixed integer channel occupations"),
        ((0.0, 0.0, 0.0), "fixed integer channel occupations"),
        ((1.0, 1.00008, -0.00008), "fixed integer channel occupations"),
        ((1.0, 0.99991, 0.00009), "fixed integer channel occupations"),
        ((1.0, 0.5, 0.5), "fixed integer channel occupations"),
        (("1", "1", "0"), "real numeric"),
        (np.array([1.0, 1.0, 0.0], dtype=object), "real numeric"),
        ((1.0, 1.0), "retained band count"),
    ):
        bad_ch = (replace(up_ch, kpoints=(replace(up_pt, occupations=bad_occ),)), dn_ch)
        with pytest.raises(ValueError, match=pattern):
            periodic_scf_forces(system, replace(res, spin_channels=bad_ch))

    # Missing channel k-points and mismatched k-point metadata across channels.
    with pytest.raises(ValueError, match="matching non-empty k-point inventories"):
        periodic_scf_forces(system, replace(res, spin_channels=(replace(up_ch, kpoints=()), dn_ch)))
    with pytest.raises(ValueError, match="matching k-point metadata"):
        periodic_scf_forces(
            system,
            replace(
                res,
                spin_channels=(
                    replace(up_ch, kpoints=(replace(up_pt, reduced_kpoint=(0.25, 0.0, 0.0)),)),
                    dn_ch,
                ),
            ),
        )
    with pytest.raises(ValueError, match="matching k-point metadata"):
        periodic_scf_forces(
            system,
            replace(
                res,
                spin_channels=(replace(up_ch, kpoints=(replace(up_pt, weight=0.5),)), dn_ch),
            ),
        )
    import copy

    no_compact_eigen = copy.copy(up_pt.eigen)
    object.__setattr__(no_compact_eigen, "_compact_coefficients", None)
    no_compact = replace(up_pt, eigen=no_compact_eigen)
    with pytest.raises(ValueError, match="compact occupied k-point states"):
        periodic_scf_forces(
            system, replace(res, spin_channels=(replace(up_ch, kpoints=(no_compact,)), dn_ch))
        )
    short_eig_eigen = copy.copy(up_pt.eigen)
    object.__setattr__(short_eig_eigen, "eigenvalues", up_pt.eigen.eigenvalues[:2])
    short_eig = replace(up_pt, eigen=short_eig_eigen, occupations=(1.0, 1.0))
    with pytest.raises(ValueError, match="consistent band count|compact state band count"):
        periodic_scf_forces(
            system, replace(res, spin_channels=(replace(up_ch, kpoints=(short_eig,)), dn_ch))
        )

    # Complex densities must be rejected before float32 casting.
    imag_shift = mx.array(1j, dtype=mx.complex64)
    with pytest.raises(ValueError, match="real-valued"):
        periodic_scf_forces(system, replace(res, density=res.density + imag_shift))
    with pytest.raises(ValueError, match="real-valued"):
        periodic_scf_forces(
            system,
            replace(res, spin_channels=(replace(up_ch, density=up_ch.density + imag_shift), dn_ch)),
        )

    # 2. Denied memory admission fails before building the core or validating density grids.
    core_calls = 0

    def _forbid_core(*_args, **_kwargs):
        nonlocal core_calls
        core_calls += 1
        pytest.fail("core build ran after denied allocation")

    with monkeypatch.context() as scoped:
        scoped.setattr(periodic_upf, "_upf_core_charge_density_grid_impl", _forbid_core)
        scoped.setattr(
            _admission, "admit", lambda **_kw: (_ for _ in ()).throw(MemoryError("denied"))
        )
        with pytest.raises(MemoryError, match="denied"):
            run_periodic_scf(system, cutoff_hartree=6.0, kpoint_mesh=mesh, n_bands=3, config=cfg)
        scoped.setattr(
            _admission,
            "ensure_workspace",
            lambda _b: (_ for _ in ()).throw(MemoryError("denied")),
        )
        with pytest.raises(MemoryError, match="denied"):
            periodic_scf_forces(system, res)
    assert core_calls == 0

    # 3. Excluded routes remain strictly closed for spin + NLCC (including on simulated Metal).
    with monkeypatch.context() as scoped:
        gpu_device = mx.Device(mx.DeviceType.gpu, 0)
        scoped.setattr(mx, "default_device", lambda: gpu_device)
        scoped.setattr(mx.metal, "is_available", lambda: True)
        scoped.setattr(periodic_upf, "_upf_core_charge_density_grid_impl", _forbid_core)
        with pytest.raises(ValueError, match="standard Hpsi precision"):
            run_periodic_scf(
                system,
                cutoff_hartree=6.0,
                kpoint_mesh=mesh,
                n_bands=3,
                config=replace(cfg, hpsi_precision="compensated"),
            )
        with pytest.raises(ValueError, match="fixed_magnetization"):
            run_periodic_scf(
                system,
                cutoff_hartree=6.0,
                kpoint_mesh=mesh,
                n_bands=3,
                config=replace(
                    cfg,
                    spin=PeriodicCollinearSpinConfig(mode="unconstrained", magnetization=None),
                    smearing=PeriodicFermiDiracSmearing(width_hartree=0.01),
                ),
                pause_after_iteration=1,
            )
        with pytest.raises(ValueError, match="spin-unpolarized"):
            run_periodic_band_structure(
                system,
                res,
                BandPath((KPoint((0.0, 0.0, 0.0), coordinate_system="reduced"),)),
                n_bands=3,
            )
    assert core_calls == 0

    with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
        periodic_scf_calculation_contract(
            system, cutoff_hartree=6.0, kpoint_mesh=mesh, n_bands=3, config=cfg
        )
    with pytest.raises(ValueError, match="spin-unpolarized"):
        run_periodic_band_structure(
            system,
            res,
            BandPath((KPoint((0.0, 0.0, 0.0), coordinate_system="reduced"),)),
            n_bands=3,
        )
    with pytest.raises(ValueError, match="frozen_variational response only"):
        periodic_analytic_stress(
            system,
            cutoff_hartree=6.0,
            kpoint_mesh=mesh,
            config=PeriodicStressConfig(electronic_response="reconverged"),
            scf_config=cfg,
            base_result=res,
        )
    with pytest.raises(ValueError, match="frozen_variational response only"):
        periodic_finite_difference_stress(
            system,
            cutoff_hartree=6.0,
            kpoint_mesh=mesh,
            config=PeriodicStressConfig(
                strain_step=1.0e-3,
                electronic_response="reconverged",
            ),
            scf_config=cfg,
        )
    with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
        optimize_periodic_geometry(system, cutoff_hartree=6.0, kpoint_mesh=mesh, scf_config=cfg)
    with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
        optimize_periodic_cell(system, cutoff_hartree=6.0, kpoint_mesh=mesh, scf_config=cfg)
    phonon_plan = plan_periodic_phonon_displacements(system)
    with pytest.raises(ValueError, match="executable scalar norm-conserving UPF"):
        evaluate_periodic_phonon_sample(
            system, phonon_plan, 0, cutoff_hartree=6.0, kpoint_mesh=mesh, scf_config=cfg
        )
    with pytest.raises(ValueError, match="unpolarized xc_functional"):
        run_periodic_scf(
            system,
            cutoff_hartree=6.0,
            kpoint_mesh=mesh,
            n_bands=3,
            config=cfg,
            xc_functional=ProductionPBEExchangeCorrelation(),
        )
    reduced_mesh = reduce_kpoint_mesh_by_symmetry(
        GammaCenteredGrid((1, 1, 1)), cubic_reciprocal_symmetry_operations()
    )
    with pytest.raises(ValueError, match="point-group-reduced"):
        run_periodic_scf(
            system, cutoff_hartree=6.0, kpoint_mesh=reduced_mesh, n_bands=3, config=cfg
        )

    # Session adapters (BOMD PeriodicDFTForceTerm and ASE MLXCalculator) stay closed for spin+NLCC.
    bomd_term = PeriodicDFTForceTerm(
        pseudopotentials=(p_nlcc, p_plain),
        grid_shape=system.grid.shape,
        cutoff_hartree=6.0,
        cell=Cell(np.asarray(system.grid.cell.matrix) * ase_module.BOHR_TO_ANGSTROM),
        kpoint_mesh=mesh,
        n_bands=3,
        scf_config=cfg,
    )
    with pytest.raises(ValueError, match="spin-unpolarized"):
        bomd_term.energy_forces(mx.array(system.positions * ase_module.BOHR_TO_ANGSTROM))
    if ase_module._ASE_AVAILABLE:
        import ase

        bohr_to_ang = ase_module.BOHR_TO_ANGSTROM
        ase_atoms = ase.Atoms(
            symbols=["He", "H"],
            positions=np.asarray(system.positions, dtype=np.float64) * bohr_to_ang,
            cell=np.asarray(system.grid.cell.matrix, dtype=np.float64) * bohr_to_ang,
            pbc=True,
        )
        ase_atoms.calc = ase_module.MLXCalculator.from_periodic_dft(
            pseudopotentials=(p_nlcc, p_plain),
            grid_shape=system.grid.shape,
            cutoff_hartree=6.0,
            kpoints=mesh,
            n_bands=3,
            scf_config=cfg,
        )
        with pytest.raises(ValueError, match="spin-unpolarized"):
            ase_atoms.get_potential_energy()


@pytest.mark.gpu
def test_nlcc_collinear_spin_metal_matches_cpu_and_verifies_device(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify real Metal spin+NLCC SCF and forces match CPU and run GPU Hpsi and spin XC."""

    if not mx.metal.is_available():
        pytest.skip("Metal backend unavailable")

    previous_device = mx.default_device()
    strict_cache_limit = 32 * 1024 * 1024
    previous_cache_limit: int | None = None
    try:
        mx.set_default_device(mx.cpu)
        system, _, _, mesh = _spin_nlcc_mixed_fixture(tmp_path, name="spin_metal.upf")
        cfg = _spin_nlcc_scf_config(magnetization=1.0)
        scf_cpu = run_periodic_scf(
            system, cutoff_hartree=6.0, kpoint_mesh=mesh, n_bands=3, config=cfg
        )
        assert scf_cpu.converged
        forces_cpu = periodic_scf_forces(system, scf_cpu)
        assert forces_cpu.nlcc is not None

        monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
        mx.set_default_device(mx.gpu)
        previous_cache_limit = mx.set_cache_limit(strict_cache_limit)

        xc_devices: list[mx.DeviceType] = []
        xc_cache_limits: list[int] = []
        hpsi_devices: list[mx.DeviceType] = []
        events: list[str] = []

        orig_xc_eval = ProductionSpinPBEExchangeCorrelation.evaluate
        orig_hpsi = PeriodicKohnShamOperator._apply_compact_batch
        orig_density_impl = periodic_upf._upf_core_charge_density_grid_impl
        orig_radial = periodic_upf._upf_core_charge_radial_transform
        orig_admit = _admission.admit
        orig_clear_cache = mx.clear_cache

        def spy_xc(self, up, down, grid, *args, **kwargs):
            active_dev = mx.default_device().type
            stream_dev = mx.default_stream(mx.default_device()).device.type
            assert active_dev == mx.DeviceType.gpu
            assert stream_dev == mx.DeviceType.gpu
            xc_devices.append(active_dev)
            current_cache = mx.set_cache_limit(strict_cache_limit)
            mx.set_cache_limit(current_cache)
            xc_cache_limits.append(current_cache)
            return orig_xc_eval(self, up, down, grid, *args, **kwargs)

        def spy_hpsi(*args, **kwargs):
            active_dev = mx.default_device().type
            stream_dev = mx.default_stream(mx.default_device()).device.type
            assert active_dev == mx.DeviceType.gpu
            assert stream_dev == mx.DeviceType.gpu
            hpsi_devices.append(active_dev)
            return orig_hpsi(*args, **kwargs)

        def spy_density(*args, **kwargs):
            events.append("core_density_build")
            return orig_density_impl(*args, **kwargs)

        def spy_radial(*args, **kwargs):
            events.append("core_radial_transform")
            return orig_radial(*args, **kwargs)

        def spy_admit(*args, **kwargs):
            events.append("admit")
            return orig_admit(*args, **kwargs)

        def spy_clear_cache():
            events.append("clear_cache")
            return orig_clear_cache()

        class _IterObserver(RuntimeObserver):
            def emit(self, event: str, **fields):
                if event == "scf_iteration" and fields.get("status") == "started":
                    events.append(f"iter:{fields['iteration']}")
                return super().emit(event, **fields)

        with monkeypatch.context() as scoped:
            scoped.setattr(ProductionSpinPBEExchangeCorrelation, "evaluate", spy_xc)
            scoped.setattr(
                PeriodicKohnShamOperator,
                "_apply_compact_batch",
                staticmethod(spy_hpsi),
            )
            scoped.setattr(periodic_upf, "_upf_core_charge_density_grid_impl", spy_density)
            scoped.setattr(periodic_upf, "_upf_core_charge_radial_transform", spy_radial)
            scoped.setattr(_admission, "admit", spy_admit)
            scoped.setattr(mx, "clear_cache", spy_clear_cache)
            scoped.setattr("mlx_atomistic.dft._periodic_scf_engine.monotonic", lambda: 0.0)

            # 1. Disallowed spin+NLCC routes must refuse before GPU Hpsi or core build.
            with pytest.raises(ValueError, match="standard Hpsi precision"):
                run_periodic_scf(
                    system,
                    cutoff_hartree=6.0,
                    kpoint_mesh=mesh,
                    n_bands=3,
                    config=replace(cfg, hpsi_precision="compensated"),
                )
            with pytest.raises(ValueError, match="point-group-reduced"):
                run_periodic_scf(
                    system,
                    cutoff_hartree=6.0,
                    kpoint_mesh=_point_group_reduced_gamma_mesh(),
                    n_bands=3,
                    config=cfg,
                    pause_after_iteration=1,
                )
            with pytest.raises(ValueError, match="fixed_magnetization"):
                run_periodic_scf(
                    system,
                    cutoff_hartree=6.0,
                    kpoint_mesh=mesh,
                    n_bands=3,
                    config=replace(
                        cfg,
                        spin=PeriodicCollinearSpinConfig(mode="unconstrained", magnetization=None),
                        smearing=PeriodicFermiDiracSmearing(width_hartree=0.01),
                    ),
                    pause_after_iteration=1,
                )
            assert len(hpsi_devices) == 0 and len(xc_devices) == 0 and not events
            assert mx.set_cache_limit(strict_cache_limit) == strict_cache_limit

            # 2. Converged Metal spin+NLCC SCF executes GPU Hpsi for both channels and GPU spin XC.
            mx.reset_peak_memory()
            scf_gpu = run_periodic_scf(
                system,
                cutoff_hartree=6.0,
                kpoint_mesh=mesh,
                n_bands=3,
                config=cfg,
                observer=_IterObserver(detail_events=False),
            )
            assert scf_gpu.converged and scf_gpu.iterations >= 3
            assert mx.get_peak_memory() > 0
            assert scf_gpu.integrated_magnetization is not None
            assert scf_gpu.integrated_magnetization > 0.0
            assert scf_gpu.spin_channels[0].kpoints[0].occupations == (1.0, 1.0, 0.0)
            assert scf_gpu.spin_channels[1].kpoints[0].occupations == (1.0, 0.0, 0.0)
            ev_up = np.asarray(scf_gpu.spin_channels[0].kpoints[0].eigen.eigenvalues)
            ev_dn = np.asarray(scf_gpu.spin_channels[1].kpoints[0].eigen.eigenvalues)
            assert float(ev_up[2] - ev_up[1]) > 0.1
            assert float(ev_dn[1] - ev_dn[0]) > 0.1

            first_iter = events.index("iter:1")
            assert events[:first_iter].count("core_density_build") == 1
            assert events[:first_iter].count("core_radial_transform") == 1
            assert "core_density_build" not in events[first_iter:]
            assert "core_radial_transform" not in events[first_iter:]
            assert "admit" not in events[first_iter:]
            assert "clear_cache" not in events
            assert len(xc_devices) >= scf_gpu.iterations
            assert len(hpsi_devices) >= 2 * scf_gpu.iterations

            # 2b. Supported same-process Metal pause and continuation matches continuous SCF.
            paused_gpu = run_periodic_scf(
                system,
                cutoff_hartree=6.0,
                kpoint_mesh=mesh,
                n_bands=3,
                config=cfg,
                pause_after_iteration=1,
            )
            assert paused_gpu.continuation is not None
            assert not paused_gpu.converged and paused_gpu.iterations == 1
            resumed_gpu = run_periodic_scf(
                system,
                cutoff_hartree=6.0,
                kpoint_mesh=mesh,
                n_bands=3,
                config=cfg,
                continue_from=paused_gpu.continuation,
            )
            assert resumed_gpu.converged and resumed_gpu.iterations == scf_gpu.iterations
            assert abs(resumed_gpu.total_energy - scf_gpu.total_energy) <= 1.0e-6
            assert mx.set_cache_limit(strict_cache_limit) == strict_cache_limit

            # 3. Direct Metal force call reuses retained core and runs GPU spin XC.
            events.clear()
            xc_before_forces = len(xc_devices)
            forces_gpu = periodic_scf_forces(system, scf_gpu)
            assert "core_density_build" not in events
            assert events.count("core_radial_transform") == 1
            assert "clear_cache" not in events
            assert len(xc_devices) == xc_before_forces + 1
            assert all(limit <= strict_cache_limit for limit in xc_cache_limits)
            assert forces_gpu.nlcc is not None
            assert forces_gpu.provenance["nlcc_device"] == "gpu-xc-cpu-core"
            assert forces_gpu.provenance["nlcc_xc_device"] == "gpu"
            assert forces_gpu.provenance["nlcc_xc_functional"] == (
                ProductionSpinPBEExchangeCorrelation.name
            )
            assert mx.set_cache_limit(strict_cache_limit) == strict_cache_limit

            # Outer cache limit is also restored after an error inside GPU force XC.
            def fail_xc(self, up, down, grid, *args, **kwargs):
                raise RuntimeError("injected GPU spin force XC failure")

            scoped.setattr(ProductionSpinPBEExchangeCorrelation, "evaluate", fail_xc)
            with pytest.raises(RuntimeError, match="injected GPU spin force XC failure"):
                periodic_scf_forces(system, scf_gpu)
            assert mx.set_cache_limit(strict_cache_limit) == strict_cache_limit

        # 4. Predeclared parity bounds against CPU on the same converged state.
        assert abs(scf_gpu.total_energy - scf_cpu.total_energy) <= 1.0e-5
        assert abs(scf_gpu.electron_count - scf_cpu.electron_count) <= 1.0e-4
        assert abs(
            float(scf_gpu.integrated_magnetization) - float(scf_cpu.integrated_magnetization)
        ) <= 1.0e-4
        for idx in range(2):
            assert abs(
                scf_gpu.spin_channels[idx].electron_count
                - scf_cpu.spin_channels[idx].electron_count
            ) <= 1.0e-4
        f_cpu = np.asarray(forces_cpu.forces, dtype=np.float64)
        f_gpu = np.asarray(forces_gpu.forces, dtype=np.float64)
        fnlcc_cpu = np.asarray(forces_cpu.nlcc, dtype=np.float64)
        fnlcc_gpu = np.asarray(forces_gpu.nlcc, dtype=np.float64)
        assert float(np.max(np.abs(f_gpu - f_cpu))) <= 1.0e-5
        assert float(np.max(np.abs(fnlcc_gpu - fnlcc_cpu))) <= 1.0e-5
        assert float(np.max(np.abs(fnlcc_gpu[0]))) > 1.0e-3
        np.testing.assert_array_equal(fnlcc_gpu[1], np.zeros(3, dtype=np.float64))
    finally:
        if previous_cache_limit is not None:
            mx.set_cache_limit(previous_cache_limit)
        mx.set_default_device(previous_device)
