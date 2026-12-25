"""CPU regression tests for CIS backend provenance, close-root refinement, and 2D tracking."""

from __future__ import annotations

import contextlib
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.qc.excited as _excited_mod
import mlx_atomistic.qc.excited_grad as _excited_grad_mod
from mlx_atomistic.qc import (
    CISForceTerm,
    CISResult,
    MolecularSystem,
    PointChargeField,
    RHFConfig,
    RIIntegrals,
    RIMP2GradientConfig,
    StateTrackingError,
    build_ri_integrals,
    load_basis,
    run_rhf,
    run_ri_cis,
    run_ri_cis_gradient,
)
from mlx_atomistic.qc.excited_grad import _build_cis_r_response_ao, _min_root_gap
from mlx_atomistic.qc.integrals import compute_eri_3c
from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM
from tests.helpers.metal import metal_device

_TIGHT_RHF_CFG = RHFConfig(
    max_iterations=150,
    energy_tol=1e-12,
    density_tol=1e-10,
    grad_tol=1e-10,
)


def _h2o_system(scale: float = 1.0) -> MolecularSystem:
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, -0.757 * scale, 0.587 * scale],
            [0.0, 0.757 * scale, 0.587 * scale],
        ],
        dtype=np.float64,
    )
    return MolecularSystem.from_positions(["O", "H", "H"], coords, unit="angstrom")


def _nh3_system(delta_x_bohr: float = 0.0) -> MolecularSystem:
    r_nh = 1.913
    z_h = -0.72
    rho = float(np.sqrt(r_nh * r_nh - z_h * z_h))
    angles = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0], dtype=np.float64)
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [rho * np.cos(angles[0]) + delta_x_bohr, rho * np.sin(angles[0]), z_h],
            [rho * np.cos(angles[1]), rho * np.sin(angles[1]), z_h],
            [rho * np.cos(angles[2]), rho * np.sin(angles[2]), z_h],
        ],
        dtype=np.float64,
    )
    return MolecularSystem.from_positions(["N", "H", "H", "H"], coords, unit="bohr")


def _rotated_distorted_nh3(trial: int = 1) -> tuple[MolecularSystem, np.ndarray]:
    """Return rotated NH3 with ~2e-4 Angstrom distortions so mirror symmetry cannot hide FP32."""

    r_xy = 1.012 * float(np.sin(np.deg2rad(106.7) / 2.0)) * 2.0 / float(np.sqrt(3.0))
    z_h = -float(np.sqrt(1.012 * 1.012 - r_xy * r_xy))
    angles = 2.0 * np.pi * np.arange(3, dtype=np.float64) / 3.0
    base = np.array(
        [[0.0, 0.0, 0.0]]
        + [[r_xy * float(np.cos(a)), r_xy * float(np.sin(a)), z_h] for a in angles],
        dtype=np.float64,
    )
    rng = np.random.default_rng(5)
    xyz = base
    for _ in range(trial + 1):
        q_rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        xyz = (base + rng.normal(scale=2e-4, size=base.shape)) @ q_rot
    mol = MolecularSystem.from_positions(["N", "H", "H", "H"], xyz, unit="angstrom")
    return mol, np.ascontiguousarray(xyz, dtype=np.float64)


def _fibonacci_point_charges(
    n_charges: int = 120,
    *,
    charge: float = 2.0,
    radius_bohr: float = 50.0,
) -> PointChargeField:
    """Build a uniform-potential sphere of point charges that preserves close NH3 roots."""

    idx = np.arange(n_charges, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / float(n_charges))
    theta = np.pi * (1.0 + np.sqrt(5.0)) * idx
    coords = radius_bohr * np.column_stack(
        [np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)]
    )
    return PointChargeField(
        coords_bohr=coords,
        charges=np.full(n_charges, charge, dtype=np.float64),
        include_nuc_mm=True,
    )


def _rotate_root_pair(amplitudes: np.ndarray, i: int, j: int, theta_rad: float) -> np.ndarray:
    rotated = np.array(amplitudes, dtype=np.float64, copy=True)
    cos_t = float(np.cos(theta_rad))
    sin_t = float(np.sin(theta_rad))
    ai = rotated[i].copy()
    aj = rotated[j].copy()
    rotated[i] = cos_t * ai + sin_t * aj
    rotated[j] = -sin_t * ai + cos_t * aj
    return rotated


def _patch_metal_grad_on_cpu(
    patch: pytest.MonkeyPatch,
    *,
    fake_run_ri_cis,
) -> None:
    """Route `_run_ri_cis_gradient_core` through its Metal CIS path strictly on CPU."""

    orig_jk = _excited_grad_mod._ri_jk_response
    orig_cphf = _excited_grad_mod._solve_cphf_zvector
    orig_3c_grad = _excited_grad_mod._contract_eri_3c_gradient_with_schwarz

    patch.setattr(mx.metal, "is_available", lambda: False)
    patch.setattr(
        _excited_grad_mod,
        "resolve_grad_backend",
        lambda req, *a, **k: "cpu" if req == "cpu" else "metal",
    )
    patch.setattr(
        _excited_grad_mod,
        "ClosedShellCPHFMetalOperator",
        lambda *a, **k: contextlib.nullcontext(None),
    )
    patch.setattr(
        _excited_grad_mod,
        "_ri_jk_response",
        lambda b, d, **k: orig_jk(b, d, backend="cpu", metal_op=None),
    )
    patch.setattr(
        _excited_grad_mod,
        "_solve_cphf_zvector",
        lambda *a, **k: orig_cphf(*a, **{**k, "backend": "cpu", "metal_op": None}),
    )
    patch.setattr(
        _excited_grad_mod,
        "_contract_eri_3c_gradient_with_schwarz",
        lambda *a, **k: orig_3c_grad(*a, **{**k, "backend": "cpu"}),
    )
    patch.setattr(_excited_grad_mod, "run_ri_cis", fake_run_ri_cis)


def test_cis_result_backend_used_validation_equality_and_solver_recording() -> None:
    """Verify CISResult backend_used and eri_precision defaults, validation, and provenance."""

    e_ha = np.array([0.4], dtype=np.float64)
    e_ev = e_ha * _excited_mod._HARTREE_TO_EV
    wl_nm = _excited_mod._HC_EV_NM / e_ev
    amps = np.array([[[1.0]]], dtype=np.float64)
    e_tot = np.array([-0.7], dtype=np.float64)

    # Positional construction without trailing provenance fields remains backwards-compatible.
    manual_pos = CISResult(
        e_ha,
        e_ev,
        wl_nm,
        amps,
        None,
        None,
        "singlet",
        True,
        1,
        -1.1,
        e_tot,
        0,
        1,
        1,
    )
    assert manual_pos.backend_used is None
    assert manual_pos.eri_precision is None

    manual_kw_none = CISResult(
        excitation_energies=e_ha,
        excitation_energies_ev=e_ev,
        wavelengths_nm=wl_nm,
        amplitudes=amps,
        transition_dipoles=None,
        oscillator_strengths=None,
        spin_state="singlet",
        converged=True,
        iterations=1,
        ground_energy=-1.1,
        excited_total_energies=e_tot,
        n_frozen=0,
        n_occ_active=1,
        n_virt=1,
    )
    assert manual_kw_none.backend_used is None
    assert manual_kw_none.eri_precision is None
    assert manual_pos == manual_kw_none

    manual_cpu = replace(manual_pos, backend_used="cpu", eri_precision="fp64")
    manual_cpu_fp32 = replace(manual_pos, backend_used="cpu", eri_precision="fp32")
    manual_metal = replace(manual_pos, backend_used="metal", eri_precision="fp64")
    assert manual_cpu.backend_used == "cpu"
    assert manual_cpu.eri_precision == "fp64"
    assert manual_cpu_fp32.eri_precision == "fp32"
    assert manual_metal.backend_used == "metal"
    assert manual_cpu == replace(manual_kw_none, backend_used="cpu", eri_precision="fp64")
    assert manual_cpu != manual_pos
    assert manual_cpu != manual_metal
    assert manual_cpu != manual_cpu_fp32
    assert manual_metal != manual_pos

    for bad_backend in ("auto", "mlx_fp32", "CPU", "", 123, True, b"cpu"):
        with pytest.raises(ValueError, match="backend_used"):
            replace(manual_pos, backend_used=bad_backend)  # type: ignore[arg-type]

    for bad_prec in ("fp16", "FP64", "", 123, True, b"fp64"):
        with pytest.raises(ValueError, match="eri_precision"):
            replace(manual_pos, eri_precision=bad_prec)  # type: ignore[arg-type]

    h2o = _h2o_system()
    bas = load_basis(h2o, "sto-3g")
    ints = build_ri_integrals(h2o, bas)
    rhf = run_rhf(ints, config=_TIGHT_RHF_CFG)
    cis_cpu = run_ri_cis(rhf, ints, n_roots=2, basis=bas, tol=1e-10, backend="cpu")
    cis_auto = run_ri_cis(rhf, ints, n_roots=2, basis=bas, tol=1e-10, backend="auto")
    assert cis_cpu.backend_used == "cpu"
    assert cis_cpu.eri_precision == "fp64"
    assert cis_auto.backend_used == "cpu"
    assert cis_auto.eri_precision == "fp64"

    # CPU CIS solved on integrals tagged eri_precision="fp32" records eri_precision="fp32".
    ints_fp32 = RIIntegrals(
        overlap=ints.overlap,
        kinetic=ints.kinetic,
        nuclear=ints.nuclear,
        b_tensor=ints.b_tensor,
        nuclear_repulsion_energy=ints.nuclear_repulsion_energy,
        n_electrons=ints.n_electrons,
        eri_precision="fp32",
    )
    rhf_fp32 = run_rhf(ints_fp32, config=_TIGHT_RHF_CFG)
    cis_cpu_on_fp32 = run_ri_cis(
        rhf_fp32, ints_fp32, n_roots=2, basis=bas, tol=1e-10, backend="cpu"
    )
    assert cis_cpu_on_fp32.backend_used == "cpu"
    assert cis_cpu_on_fp32.eri_precision == "fp32"


def test_supplied_cis_result_enforces_strict_float64_tolerances_for_cpu_backend() -> None:
    """Verify supplied CISResult tolerance gating for backend_used, eri_precision, and noise."""

    h2o = _h2o_system()
    bas = load_basis(h2o, "sto-3g")
    ints = build_ri_integrals(h2o, bas)
    rhf = run_rhf(ints, config=_TIGHT_RHF_CFG)
    cis = run_ri_cis(rhf, ints, n_roots=4, basis=bas, tol=1e-10, backend="cpu")
    assert cis.backend_used == "cpu"
    assert cis.eri_precision == "fp64"

    fresh = run_ri_cis_gradient(
        h2o,
        bas,
        rhf_result=rhf,
        integrals=ints,
        state_index=2,
        backend="cpu",
    )
    accepted = run_ri_cis_gradient(
        h2o,
        bas,
        rhf_result=rhf,
        cis_result=cis,
        integrals=ints,
        state_index=2,
        backend="cpu",
    )
    np.testing.assert_allclose(accepted.gradient, fresh.gradient, rtol=0.0, atol=1e-12)

    # Energy error 3e-5 Ha sits above the float64 limit (1e-6) and below the FP32 limit (5e-5).
    cis_energy_shift = replace(cis, excitation_energies=cis.excitation_energies + 3e-5)
    with pytest.raises(ValueError, match="not an accurate eigenpair"):
        run_ri_cis_gradient(
            h2o,
            bas,
            rhf_result=rhf,
            cis_result=cis_energy_shift,
            integrals=ints,
            state_index=2,
            backend="cpu",
        )
    for backend_tag, prec_tag in (("metal", "fp64"), (None, None), ("cpu", "fp32")):
        res_ok = run_ri_cis_gradient(
            h2o,
            bas,
            rhf_result=rhf,
            cis_result=replace(cis_energy_shift, backend_used=backend_tag, eri_precision=prec_tag),
            integrals=ints,
            state_index=2,
            backend="cpu",
        )
        assert res_ok.cphf_converged

    # Mixing angle 5e-5 rad sits above the float64 limit (1e-5) and below the FP32 limit (3e-4).
    mixed_amps = _rotate_root_pair(cis.amplitudes, 1, 2, 5e-5)
    cis_mixed = replace(cis, amplitudes=mixed_amps)
    with pytest.raises(ValueError, match="not an accurate eigenpair"):
        run_ri_cis_gradient(
            h2o,
            bas,
            rhf_result=rhf,
            cis_result=cis_mixed,
            integrals=ints,
            state_index=2,
            backend="cpu",
        )
    for backend_tag, prec_tag in (("metal", "fp64"), (None, None), ("cpu", "fp32")):
        res_ok = run_ri_cis_gradient(
            h2o,
            bas,
            rhf_result=rhf,
            cis_result=replace(cis_mixed, backend_used=backend_tag, eri_precision=prec_tag),
            integrals=ints,
            state_index=2,
            backend="cpu",
        )
        assert res_ok.cphf_converged

    # CPU CIS solved on FP32-precision RIIntegrals (1e-7 relative error, near FP32 eps)
    # on close-root NH3 must not be falsely rejected when integrals=None rebuilds FP64 b_scf,
    # whereas tagging the same result eri_precision="fp64" fails the strict float64 mixing limit.
    nh3 = _nh3_system(delta_x_bohr=1e-4)
    bas_nh3 = load_basis(nh3, "sto-3g")
    ints_nh3 = build_ri_integrals(nh3, bas_nh3)
    rng_fp32 = np.random.default_rng(7)
    raw_fp32 = rng_fp32.standard_normal(ints_nh3.b_tensor.shape)
    b_fp32 = ints_nh3.b_tensor * (1.0 + 1e-7 * raw_fp32)
    b_fp32 = 0.5 * (b_fp32 + b_fp32.transpose(0, 2, 1))
    ints_fp32 = RIIntegrals(
        overlap=ints_nh3.overlap,
        kinetic=ints_nh3.kinetic,
        nuclear=ints_nh3.nuclear,
        b_tensor=b_fp32,
        nuclear_repulsion_energy=ints_nh3.nuclear_repulsion_energy,
        n_electrons=ints_nh3.n_electrons,
        eri_precision="fp32",
    )
    rhf_fp32 = run_rhf(ints_fp32, config=_TIGHT_RHF_CFG)
    cis_fp32 = run_ri_cis(
        rhf_fp32, ints_fp32, n_roots=4, basis=bas_nh3, tol=1e-10, backend="cpu"
    )
    assert cis_fp32.backend_used == "cpu"
    assert cis_fp32.eri_precision == "fp32"
    grad_fp32_cis = run_ri_cis_gradient(
        nh3,
        bas_nh3,
        rhf_result=rhf_fp32,
        cis_result=cis_fp32,
        state_index=2,
        backend="cpu",
    )
    assert grad_fp32_cis.cphf_converged
    with pytest.raises(ValueError, match="not an accurate eigenpair"):
        run_ri_cis_gradient(
            nh3,
            bas_nh3,
            rhf_result=rhf_fp32,
            cis_result=replace(cis_fp32, eri_precision="fp64"),
            state_index=2,
            backend="cpu",
        )

    # 4e-15 integral/b_tensor noise between run_ri_cis and run_ri_cis_gradient passes cleanly
    # on both H2O and close-root distorted NH3 (gap ~ 3.15e-5 Ha) under strict float64 limits.
    rng = np.random.default_rng(202612)
    for sys_obj, state_idx in ((h2o, 2), (_nh3_system(delta_x_bohr=1e-4), 2)):
        bas_cur = load_basis(sys_obj, "sto-3g")
        ints_cur = build_ri_integrals(sys_obj, bas_cur)
        noise = rng.standard_normal(ints_cur.b_tensor.shape)
        noise = 0.5 * (noise + noise.transpose(0, 2, 1))
        b_noisy = ints_cur.b_tensor + 4e-15 * noise
        ints_noisy = RIIntegrals(
            overlap=ints_cur.overlap,
            kinetic=ints_cur.kinetic,
            nuclear=ints_cur.nuclear,
            b_tensor=b_noisy,
            nuclear_repulsion_energy=ints_cur.nuclear_repulsion_energy,
            n_electrons=ints_cur.n_electrons,
            eri_precision="fp64",
        )
        rhf_cur = run_rhf(ints_cur, config=_TIGHT_RHF_CFG)
        cis_noisy = run_ri_cis(
            rhf_cur, ints_noisy, n_roots=4, basis=bas_cur, tol=1e-10, backend="cpu"
        )
        assert cis_noisy.backend_used == "cpu"
        assert cis_noisy.eri_precision == "fp64"
        res_noisy = run_ri_cis_gradient(
            sys_obj,
            bas_cur,
            rhf_result=rhf_cur,
            cis_result=cis_noisy,
            integrals=ints_cur,
            state_index=state_idx,
            backend="cpu",
        )
        assert res_noisy.cphf_converged


def test_fresh_fp32_close_root_refinement_on_distorted_nh3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify close-root Metal solves refine once on float64 CPU while separated roots skip it."""

    nh3 = _nh3_system(delta_x_bohr=1e-4)
    bas = load_basis(nh3, "sto-3g")
    ints = build_ri_integrals(nh3, bas)
    rhf = run_rhf(ints, config=_TIGHT_RHF_CFG)
    cis_clean = run_ri_cis(rhf, ints, n_roots=4, basis=bas, tol=1e-10, backend="cpu")

    gap12 = float(cis_clean.excitation_energies[1] - cis_clean.excitation_energies[0])
    gap23 = float(cis_clean.excitation_energies[2] - cis_clean.excitation_energies[1])
    assert gap12 > 1e-2
    assert 1e-5 < gap23 < 1e-4

    # 1. Confirm a 5e-3 rad close-pair rotation hides beneath the 1e-6 Ha FP32 Davidson floor
    #    yet injects > 1e-4 Ha/bohr force error if left unrefined.
    rotated_amps = _rotate_root_pair(cis_clean.amplitudes, 1, 2, 5e-3)
    c_act = rhf.mo_coefficients[:, : rhf.n_occ]
    c_vir = rhf.mo_coefficients[:, rhf.n_occ : rhf.n_mo]
    eps_diff = (
        rhf.orbital_energies[rhf.n_occ : rhf.n_mo][None, :]
        - rhf.orbital_energies[: rhf.n_occ][:, None]
    )
    resp_ao = _build_cis_r_response_ao(
        ints.b_tensor,
        c_act @ rotated_amps[1] @ c_vir.T,
        delta_s=1.0,
    )
    ax1 = eps_diff * rotated_amps[1] + c_act.T @ resp_ao @ c_vir
    residual_norm = float(np.linalg.norm(ax1 - cis_clean.excitation_energies[1] * rotated_amps[1]))
    assert residual_norm < 1e-6

    exact_s1 = run_ri_cis_gradient(
        nh3, bas, rhf_result=rhf, integrals=ints, state_index=1, backend="cpu"
    )
    exact_s2 = run_ri_cis_gradient(
        nh3, bas, rhf_result=rhf, integrals=ints, state_index=2, backend="cpu"
    )
    exact_s3 = run_ri_cis_gradient(
        nh3, bas, rhf_result=rhf, integrals=ints, state_index=3, backend="cpu"
    )

    with monkeypatch.context() as patch:
        patch.setattr(_excited_grad_mod, "validate_supplied_root", lambda *a, **k: None)
        unrefined_s2 = run_ri_cis_gradient(
            nh3,
            bas,
            rhf_result=rhf,
            cis_result=replace(cis_clean, amplitudes=rotated_amps, backend_used="metal"),
            integrals=ints,
            state_index=2,
            backend="cpu",
        )
    unrefined_force_err = float(np.max(np.abs(unrefined_s2.forces - exact_s2.forces)))
    assert unrefined_force_err > 1e-4

    # 2. Emulate Metal FP32 solves that mix roots 2 and 3 by theta_rad whenever both are present.
    calls: list[tuple[str, int, float]] = []
    orig_run_ri_cis = _excited_grad_mod.run_ri_cis
    theta_box = [5e-3]

    def _emulated_run_ri_cis(*args, **kwargs) -> CISResult:
        req_backend = str(kwargs.get("backend", "auto"))
        n_req = int(kwargs.get("n_roots", 5))
        tol_req = float(kwargs.get("tol", 1e-8))
        calls.append((req_backend, n_req, tol_req))
        cpu_kwargs = {**kwargs, "backend": "cpu"}
        if req_backend == "metal":
            cpu_kwargs["tol"] = 1e-10
            res = orig_run_ri_cis(*args, **cpu_kwargs)
            amps = res.amplitudes
            if n_req >= 3:
                amps = _rotate_root_pair(amps, 1, 2, theta_box[0])
            return replace(res, amplitudes=amps, backend_used="metal")
        return orig_run_ri_cis(*args, **cpu_kwargs)

    with monkeypatch.context() as patch:
        _patch_metal_grad_on_cpu(patch, fake_run_ri_cis=_emulated_run_ri_cis)

        # (a) Close roots without state tracking refine exactly once on CPU float64.
        for state_idx, ref_grad in ((2, exact_s2), (3, exact_s3)):
            calls.clear()
            refined = run_ri_cis_gradient(
                nh3,
                bas,
                rhf_result=rhf,
                integrals=ints,
                state_index=state_idx,
                backend="auto",
            )
            assert [b for b, _, _ in calls] == ["metal", "cpu"]
            assert calls[1][2] == pytest.approx(1e-10)
            np.testing.assert_allclose(refined.gradient, ref_grad.gradient, rtol=0.0, atol=1e-11)
            np.testing.assert_allclose(refined.forces, ref_grad.forces, rtol=0.0, atol=1e-11)

        # (b) Close roots with state tracking re-match on clean float64 roots.
        for state_idx, ref_grad in ((2, exact_s2), (3, exact_s3)):
            calls.clear()
            refined_trk = run_ri_cis_gradient(
                nh3,
                bas,
                rhf_result=rhf,
                integrals=ints,
                state_index=state_idx,
                reference_amplitudes=cis_clean.amplitudes,
                backend="auto",
            )
            assert [b for b, _, _ in calls] == ["metal", "cpu"]
            assert refined_trk.state_index == state_idx
            assert refined_trk.tracking_result is not None
            assert float(refined_trk.tracking_result.assigned_overlaps[state_idx - 1]) > 1.0 - 1e-10
            assert refined_trk.state_amplitudes is not None
            np.testing.assert_allclose(
                np.abs(refined_trk.state_amplitudes),
                np.abs(ref_grad.state_amplitudes),
                rtol=0.0,
                atol=1e-11,
            )
            np.testing.assert_allclose(
                refined_trk.gradient, ref_grad.gradient, rtol=0.0, atol=1e-11
            )

        # (c) Severe FP32 close-root mixing that triggers ambiguity on first match recovers via CPU.
        theta_box[0] = 0.70
        calls.clear()
        recovered = run_ri_cis_gradient(
            nh3,
            bas,
            rhf_result=rhf,
            integrals=ints,
            state_index=2,
            reference_amplitudes=cis_clean.amplitudes,
            backend="auto",
        )
        assert [b for b, _, _ in calls] == ["metal", "cpu"]
        assert recovered.state_index == 2
        np.testing.assert_allclose(recovered.gradient, exact_s2.gradient, rtol=0.0, atol=1e-11)
        theta_box[0] = 5e-3

        # (d) Tracking selects highest solved root (n_roots=2 -> root 2): upper-neighbor probe
        #     discovers root 3 within 1e-3 Ha and triggers one 3-root CPU float64 refinement.
        calls.clear()
        probed = run_ri_cis_gradient(
            nh3,
            bas,
            rhf_result=rhf,
            integrals=ints,
            state_index=1,
            n_roots=2,
            reference_amplitudes=cis_clean.amplitudes[1],
            backend="auto",
        )
        assert [b for b, _, _ in calls] == ["metal", "metal", "cpu"]
        assert [n for _, n, _ in calls] == [2, 3, 3]
        assert probed.state_index == 2
        np.testing.assert_allclose(probed.gradient, exact_s2.gradient, rtol=0.0, atol=1e-11)

        # (e) CISForceTerm with track_state=True refines close roots once and stores clean refs.
        calls.clear()
        term_close = CISForceTerm(
            nh3.symbols,
            "sto-3g",
            state_index=2,
            unit="bohr",
            energy_unit="hartree",
            rhf_config=_TIGHT_RHF_CFG,
            eri_precision="fp64",
            eri_backend="cpu",
            backend="auto",
            track_state=True,
            initial_reference_amplitudes=cis_clean.amplitudes,
            initial_reference_rhf=rhf,
            initial_reference_positions=nh3.positions_bohr,
            require_reference_on_track=True,
        )
        e_term, f_term = term_close.energy_forces(mx.array(nh3.positions_bohr, dtype=mx.float64))
        assert [b for b, _, _ in calls] == ["metal", "cpu"]
        assert float(np.asarray(e_term)) == pytest.approx(
            exact_s2.total_energy, rel=0.0, abs=1e-11
        )
        np.testing.assert_allclose(np.asarray(f_term), exact_s2.forces, rtol=0.0, atol=1e-11)
        assert term_close.reference_amplitudes is not None
        assert exact_s2.state_amplitudes is not None
        np.testing.assert_allclose(
            np.abs(term_close.reference_amplitudes[1]),
            np.abs(exact_s2.state_amplitudes),
            rtol=0.0,
            atol=1e-11,
        )

        # (f) Well-separated root 1 (gap > 1e-3 Ha) performs zero CPU refinement solves.
        for ref_arg in (None, cis_clean.amplitudes[0]):
            calls.clear()
            sep_res = run_ri_cis_gradient(
                nh3,
                bas,
                rhf_result=rhf,
                integrals=ints,
                state_index=1,
                reference_amplitudes=ref_arg,
                backend="auto",
            )
            assert [b for b, _, _ in calls] == ["metal"]
            np.testing.assert_allclose(sep_res.gradient, exact_s1.gradient, rtol=0.0, atol=1e-11)


def test_fresh_fp32_edge_cases_degeneracy_jitter_upper_probe_and_1d_cis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify refinement catches FP32-jittered degeneracies, reuses probes, and handles 1D CIS."""

    orig_run_ri_cis = _excited_grad_mod.run_ri_cis
    calls: list[tuple[str, int]] = []

    # 1. Exact C3v NH3 has degenerate S2 == S3: even if FP32 jitters the gap to 2e-6 Ha
    #    (above 1e-6 degeneracy tol), close-root CPU refinement sees the true 0.0 gap and fails.
    nh3_sym = _nh3_system(delta_x_bohr=0.0)
    bas_nh3 = load_basis(nh3_sym, "sto-3g")
    ints_nh3 = build_ri_integrals(nh3_sym, bas_nh3)
    rhf_nh3 = run_rhf(ints_nh3, config=_TIGHT_RHF_CFG)

    def _jittered_metal_cis(*args, **kwargs) -> CISResult:
        req_backend = str(kwargs.get("backend", "auto"))
        n_req = int(kwargs.get("n_roots", 5))
        calls.append((req_backend, n_req))
        res = orig_run_ri_cis(*args, **{**kwargs, "backend": "cpu", "tol": 1e-10})
        if req_backend == "metal":
            jittered_e = np.array(res.excitation_energies, copy=True)
            jittered_e[2] = jittered_e[1] + 2e-6
            return replace(
                res,
                excitation_energies=jittered_e,
                excited_total_energies=res.ground_energy + jittered_e,
                backend_used="metal",
            )
        return res

    with monkeypatch.context() as patch:
        _patch_metal_grad_on_cpu(patch, fake_run_ri_cis=_jittered_metal_cis)
        with pytest.raises(ValueError, match="degenerate"):
            run_ri_cis_gradient(
                nh3_sym,
                bas_nh3,
                rhf_result=rhf_nh3,
                integrals=ints_nh3,
                state_index=2,
                backend="auto",
            )
    assert [b for b, _ in calls] == ["metal", "cpu"]

    # 2. Well-separated upper-neighbor probe on H2O reuses probed energies with zero CPU solves.
    h2o = _h2o_system()
    bas_h2o = load_basis(h2o, "sto-3g")
    ints_h2o = build_ri_integrals(h2o, bas_h2o)
    rhf_h2o = run_rhf(ints_h2o, config=_TIGHT_RHF_CFG)
    cis_h2o = run_ri_cis(rhf_h2o, ints_h2o, n_roots=3, basis=bas_h2o, tol=1e-10, backend="cpu")

    def _clean_metal_cis(*args, **kwargs) -> CISResult:
        req_backend = str(kwargs.get("backend", "auto"))
        n_req = int(kwargs.get("n_roots", 5))
        calls.append((req_backend, n_req))
        res = orig_run_ri_cis(*args, **{**kwargs, "backend": "cpu", "tol": 1e-10})
        if req_backend == "metal":
            return replace(res, backend_used="metal")
        return res

    calls.clear()
    with monkeypatch.context() as patch:
        _patch_metal_grad_on_cpu(patch, fake_run_ri_cis=_clean_metal_cis)
        res_h2o = run_ri_cis_gradient(
            h2o,
            bas_h2o,
            rhf_result=rhf_h2o,
            integrals=ints_h2o,
            state_index=1,
            n_roots=2,
            reference_amplitudes=cis_h2o.amplitudes[1],
            backend="auto",
        )
    assert res_h2o.state_index == 2
    assert calls == [("metal", 2), ("metal", 3)]

    # 3. Single-root CIS space (H2 / STO-3G, n_cis_dim == 1) performs zero CPU refinement solves.
    h2 = MolecularSystem.from_positions(
        ["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], unit="bohr"
    )
    bas_h2 = load_basis(h2, "sto-3g")
    ints_h2 = build_ri_integrals(h2, bas_h2)
    rhf_h2 = run_rhf(ints_h2, config=_TIGHT_RHF_CFG)

    calls.clear()
    with monkeypatch.context() as patch:
        _patch_metal_grad_on_cpu(patch, fake_run_ri_cis=_clean_metal_cis)
        res_h2 = run_ri_cis_gradient(
            h2,
            bas_h2,
            rhf_result=rhf_h2,
            integrals=ints_h2,
            state_index=1,
            backend="auto",
        )
    assert res_h2.cphf_converged
    assert calls == [("metal", 1)]

    # 4. _min_root_gap anchors self_idx inside probe_energies rather than mixing solves.
    shifted_probe = np.array([0.40, 0.502, 0.5025], dtype=np.float64)
    anchored_gap = _min_root_gap(shifted_probe, 1, omega_ref=0.500)
    assert anchored_gap == pytest.approx(5e-4, rel=0.0, abs=1e-15)

    # 5. Probe failure inside StateTrackingError recovery re-raises original StateTrackingError.
    bad_ref = _rotate_root_pair(cis_h2o.amplitudes, 1, 2, np.pi / 4.0)[1]

    def _failing_probe_metal_cis(*args, **kwargs) -> CISResult:
        req_backend = str(kwargs.get("backend", "auto"))
        n_req = int(kwargs.get("n_roots", 5))
        if req_backend == "metal" and n_req > 2:
            msg = "simulated probe failure"
            raise RuntimeError(msg)
        res = orig_run_ri_cis(*args, **{**kwargs, "backend": "cpu", "tol": 1e-10})
        return replace(res, backend_used="metal") if req_backend == "metal" else res

    with monkeypatch.context() as patch:
        _patch_metal_grad_on_cpu(patch, fake_run_ri_cis=_failing_probe_metal_cis)
        with pytest.raises(StateTrackingError, match="below min_overlap|ambiguous"):
            run_ri_cis_gradient(
                h2o,
                bas_h2o,
                rhf_result=rhf_h2o,
                integrals=ints_h2o,
                state_index=1,
                n_roots=2,
                reference_amplitudes=bad_ref,
                track_min_overlap=0.95,
                backend="auto",
            )


def test_ordinary_use_highest_root_and_default_settings() -> None:
    """Verify ordinary use on default settings and highest-root selections."""

    # 1. Default settings for fresh and supplied CPU gradients on H2O / STO-3G.
    h2o = _h2o_system()
    bas = load_basis(h2o, "sto-3g")
    ints = build_ri_integrals(h2o, bas)
    rhf = run_rhf(ints)
    cis = run_ri_cis(rhf, ints, n_roots=4, basis=bas)
    assert cis.backend_used == "cpu"
    assert cis.eri_precision == "fp64"

    g_fresh_default = run_ri_cis_gradient(h2o, "sto-3g")
    g_supplied_default = run_ri_cis_gradient(
        h2o, bas, rhf_result=rhf, cis_result=cis, integrals=ints
    )
    assert g_fresh_default.cphf_converged and g_supplied_default.cphf_converged
    np.testing.assert_allclose(
        g_supplied_default.gradient, g_fresh_default.gradient, rtol=0.0, atol=1e-6
    )

    # 2. Highest available root with state_index == n_roots < n_cis_dim auto-checks upper root.
    g_s2_n2 = run_ri_cis_gradient(
        h2o, bas, rhf_result=rhf, integrals=ints, state_index=2, n_roots=2, backend="cpu"
    )
    g_s2_ref = run_ri_cis_gradient(
        h2o, bas, rhf_result=rhf, integrals=ints, state_index=2, backend="cpu"
    )
    np.testing.assert_allclose(g_s2_n2.gradient, g_s2_ref.gradient, rtol=0.0, atol=1e-12)

    # 3. Last root of full CIS space (state_index == n_roots == n_cis_dim) both fresh and supplied.
    n_cis_h2o = rhf.n_occ * (rhf.n_mo - rhf.n_occ)
    assert n_cis_h2o == 10
    cis_all = run_ri_cis(rhf, ints, n_roots=n_cis_h2o, basis=bas, tol=1e-10, backend="cpu")
    g_last_fresh = run_ri_cis_gradient(
        h2o,
        bas,
        rhf_result=rhf,
        integrals=ints,
        state_index=n_cis_h2o,
        n_roots=n_cis_h2o,
        backend="cpu",
    )
    g_last_supplied = run_ri_cis_gradient(
        h2o,
        bas,
        rhf_result=rhf,
        cis_result=cis_all,
        integrals=ints,
        state_index=n_cis_h2o,
        backend="cpu",
    )
    assert g_last_fresh.cphf_converged and g_last_supplied.cphf_converged
    np.testing.assert_allclose(
        g_last_supplied.gradient, g_last_fresh.gradient, rtol=0.0, atol=1e-12
    )


def test_cis_force_term_2d_reference_amplitudes_across_lindep_ao_n_virt_change() -> None:
    """Verify CISForceTerm preserves 2D single-state tracking when lindep_ao changes n_virt."""

    # On H2O / 6-31g*, smallest AO overlap eigenvalue is ~0.02415 at scale=1.00,
    # drops below 0.023 to ~0.02214 at scale=0.95 (dropping one virtual MO), and
    # rises back to ~0.02628 at scale=1.05 (restoring it).
    rhf_cfg = replace(_TIGHT_RHF_CFG, lindep_ao=0.023)
    h2o_0 = _h2o_system(scale=1.00)
    h2o_1 = _h2o_system(scale=0.95)
    h2o_2 = _h2o_system(scale=1.05)

    pos0 = np.array(
        [[0.0, 0.0, 0.0], [0.0, -0.757, 0.587], [0.0, 0.757, 0.587]],
        dtype=np.float64,
    )
    pos1 = pos0 * 0.95
    pos2 = pos0 * 1.05

    ints0 = build_ri_integrals(h2o_0, "6-31g*")
    rhf0 = run_rhf(ints0, config=rhf_cfg)
    cis0 = run_ri_cis(rhf0, ints0, n_roots=4, tol=1e-10, backend="cpu")
    n_occ0 = rhf0.n_occ
    n_virt0 = rhf0.n_mo - rhf0.n_occ
    assert n_occ0 == 5 and n_virt0 == 14

    # 1. Single-state 2D reference for state_index=2 across n_virt: 14 -> 13 -> 14.
    ref_2d = np.array(cis0.amplitudes[1], dtype=np.float64, copy=True)
    assert ref_2d.shape == (5, 14)

    term = CISForceTerm(
        ["O", "H", "H"],
        "6-31g*",
        state_index=2,
        unit="angstrom",
        energy_unit="hartree",
        rhf_config=rhf_cfg,
        backend="cpu",
        track_state=True,
        initial_reference_amplitudes=ref_2d,
        initial_reference_rhf=rhf0,
        initial_reference_positions=pos0,
        require_reference_on_track=True,
    )

    # Step 1: AO mode dropped (n_virt 14 -> 13). Dropping the diffuse mode also reorders
    # the tracked S2 character into state_index=1 with overlap > 0.999.
    e1, f1 = term.energy_forces(mx.array(pos1, dtype=mx.float64))
    assert term.reference_rhf is not None
    assert term.last_result is not None
    assert term.last_result.state_amplitudes is not None
    assert term.last_tracking is not None
    assert term.reference_amplitudes is not None
    n_virt1 = term.reference_rhf.n_mo - term.reference_rhf.n_occ
    assert n_virt1 == 13
    assert term.last_result.state_index == 1
    assert term.last_tracking.min_assigned_overlap > 0.99
    assert term.reference_amplitudes.ndim == 2
    assert term.reference_amplitudes.shape == (5, 13)
    assert not term.reference_amplitudes.flags.writeable
    np.testing.assert_array_equal(term.reference_amplitudes, term.last_result.state_amplitudes)

    direct1 = run_ri_cis_gradient(
        h2o_1,
        "6-31g*",
        state_index=1,
        rhf_config=rhf_cfg,
        backend="cpu",
    )
    assert float(np.asarray(e1)) == pytest.approx(direct1.total_energy, rel=0.0, abs=1e-11)
    np.testing.assert_allclose(
        np.asarray(f1),
        direct1.forces / BOHR_TO_ANGSTROM,
        rtol=0.0,
        atol=1e-10,
    )

    # Step 2: AO mode restored (n_virt 13 -> 14) and tracked state returns to state_index=2.
    # Previously crashed on Step 2 with root count 1 < state_index 2.
    e2, f2 = term.energy_forces(mx.array(pos2, dtype=mx.float64))
    assert term.reference_rhf is not None
    assert term.last_result is not None
    assert term.last_result.state_amplitudes is not None
    assert term.last_tracking is not None
    assert term.reference_amplitudes is not None
    n_virt2 = term.reference_rhf.n_mo - term.reference_rhf.n_occ
    assert n_virt2 == 14
    assert term.last_result.state_index == 2
    assert term.last_tracking.min_assigned_overlap > 0.99
    assert term.reference_amplitudes.ndim == 2
    assert term.reference_amplitudes.shape == (5, 14)
    assert not term.reference_amplitudes.flags.writeable
    np.testing.assert_array_equal(term.reference_amplitudes, term.last_result.state_amplitudes)

    direct2 = run_ri_cis_gradient(
        h2o_2,
        "6-31g*",
        state_index=2,
        rhf_config=rhf_cfg,
        backend="cpu",
    )
    assert float(np.asarray(e2)) == pytest.approx(direct2.total_energy, rel=0.0, abs=1e-11)
    np.testing.assert_allclose(
        np.asarray(f2),
        direct2.forces / BOHR_TO_ANGSTROM,
        rtol=0.0,
        atol=1e-10,
    )

    # 2. Flattened multi-state 2D reference (n_ref=3, n_occ * n_virt) still preserves all 3 states.
    ref_flat = np.ascontiguousarray(cis0.amplitudes[:3].reshape(3, -1), dtype=np.float64)
    assert ref_flat.shape == (3, 70)
    term_multi = CISForceTerm(
        ["O", "H", "H"],
        "6-31g*",
        state_index=2,
        unit="angstrom",
        energy_unit="hartree",
        rhf_config=rhf_cfg,
        backend="cpu",
        track_state=True,
        initial_reference_amplitudes=ref_flat,
        initial_reference_rhf=rhf0,
        initial_reference_positions=pos0,
        require_reference_on_track=True,
    )
    term_multi.energy_forces(mx.array(pos1, dtype=mx.float64))
    assert term_multi.reference_amplitudes is not None
    assert term_multi.reference_amplitudes.shape == (3, 5, 13)
    assert term_multi.last_result is not None
    assert term_multi.last_result.state_index == 1
    term_multi.energy_forces(mx.array(pos2, dtype=mx.float64))
    assert term_multi.reference_amplitudes is not None
    assert term_multi.reference_amplitudes.shape == (3, 5, 14)
    assert term_multi.last_result is not None
    assert term_multi.last_result.state_index == 2


def _patch_emulated_metal_fp32_pipeline(
    patch: pytest.MonkeyPatch,
) -> tuple[list[str], list[str], list[tuple[str, int, float]]]:
    """Emulate Metal FP32 ERIs, point-charge attraction, RHF, and CIS strictly on CPU."""

    eri_calls: list[str] = []
    pc_calls: list[str] = []
    cis_calls: list[tuple[str, int, float]] = []

    orig_pc_attr = _excited_grad_mod.compute_point_charge_attraction
    orig_pc_grad = _excited_grad_mod.contract_point_charge_gradients
    orig_run_rhf = _excited_grad_mod.run_rhf
    orig_run_ri_cis = _excited_grad_mod.run_ri_cis
    orig_jk = _excited_grad_mod._ri_jk_response
    orig_cphf = _excited_grad_mod._solve_cphf_zvector
    orig_3c_grad = _excited_grad_mod._contract_eri_3c_gradient_with_schwarz

    def _emulated_eri_3c(basis, aux_basis, **kwargs) -> np.ndarray:
        prec = str(kwargs.get("precision", "fp64"))
        eri_calls.append(prec)
        e3 = compute_eri_3c(
            basis,
            aux_basis,
            pair_screen_tol=float(kwargs.get("pair_screen_tol", 1e-15)),
            precision="fp64",
            backend="cpu",
        )
        if prec == "fp32":
            e3 = np.ascontiguousarray(e3.astype(np.float32), dtype=np.float64)
        return e3

    def _emulated_pc_attr(pc_field, basis, **kwargs) -> np.ndarray:
        req_backend = str(kwargs.get("backend", "auto"))
        pc_calls.append(req_backend)
        v_mat = orig_pc_attr(pc_field, basis, backend="cpu")
        if req_backend != "cpu":
            v_mat = np.ascontiguousarray(v_mat.astype(np.float32), dtype=np.float64)
            v_mat = 0.5 * (v_mat + v_mat.T)
        return v_mat

    def _emulated_run_rhf(ints, *, config=None, **kwargs):
        cfg = RHFConfig() if config is None else config
        if cfg.backend == "mlx_fp32":
            res = orig_run_rhf(ints, config=replace(cfg, backend="cpu"), **kwargs)
            return replace(res, backend_used="mlx_fp32")
        return orig_run_rhf(ints, config=replace(cfg, backend="cpu"), **kwargs)

    def _emulated_run_ri_cis(rhf_obj, ints_obj, **kwargs) -> CISResult:
        req_backend = str(kwargs.get("backend", "auto"))
        n_req = int(kwargs.get("n_roots", 5))
        tol_req = float(kwargs.get("tol", 1e-8))
        cis_calls.append((req_backend, n_req, tol_req))
        if req_backend == "metal":
            b_f32 = np.ascontiguousarray(
                ints_obj.b_tensor.astype(np.float32), dtype=np.float64
            )
            ints_f32 = replace(ints_obj, b_tensor=b_f32)
            res = orig_run_ri_cis(
                rhf_obj,
                ints_f32,
                **{**kwargs, "tol": max(tol_req, 1e-6), "backend": "cpu"},
            )
            return replace(res, backend_used="metal")
        return orig_run_ri_cis(rhf_obj, ints_obj, **{**kwargs, "backend": "cpu"})

    patch.setattr(mx.metal, "is_available", lambda: True)
    patch.setattr(
        _excited_grad_mod,
        "resolve_grad_backend",
        lambda req, *a, **k: "cpu" if req == "cpu" else "metal",
    )
    patch.setattr(_excited_grad_mod, "compute_eri_3c_for_grad", _emulated_eri_3c)
    patch.setattr(_excited_grad_mod, "compute_point_charge_attraction", _emulated_pc_attr)
    patch.setattr(
        _excited_grad_mod,
        "contract_point_charge_gradients",
        lambda *a, **k: orig_pc_grad(*a, **{**k, "backend": "cpu"}),
    )
    patch.setattr(_excited_grad_mod, "run_rhf", _emulated_run_rhf)
    patch.setattr(_excited_grad_mod, "run_ri_cis", _emulated_run_ri_cis)
    patch.setattr(
        _excited_grad_mod,
        "ClosedShellCPHFMetalOperator",
        lambda *a, **k: contextlib.nullcontext(None),
    )
    patch.setattr(
        _excited_grad_mod,
        "_ri_jk_response",
        lambda b, d, **k: orig_jk(b, d, backend="cpu", metal_op=None),
    )
    patch.setattr(
        _excited_grad_mod,
        "_solve_cphf_zvector",
        lambda *a, **k: orig_cphf(*a, **{**k, "backend": "cpu", "metal_op": None}),
    )
    patch.setattr(
        _excited_grad_mod,
        "_contract_eri_3c_gradient_with_schwarz",
        lambda *a, **k: orig_3c_grad(*a, **{**k, "backend": "cpu"}),
    )
    return eri_calls, pc_calls, cis_calls


def test_metal_closeroot_default_rebuilds_fp64_eri_rhf_and_point_charges_cpu_emulated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify close-root Metal solves rebuild float64 ERIs, RHF, and MM attraction."""

    mol, xyz0 = _rotated_distorted_nh3(trial=1)
    pc_field = _fibonacci_point_charges(n_charges=120, charge=2.0, radius_bohr=50.0)
    rhf_cfg = RHFConfig(
        max_iterations=200,
        energy_tol=1e-12,
        density_tol=1e-10,
        grad_tol=1e-10,
        backend="cpu",
    )

    cpu_s1 = run_ri_cis_gradient(
        mol, "def2-svp", state_index=1, rhf_config=rhf_cfg, backend="cpu"
    )
    cpu_s2 = run_ri_cis_gradient(
        mol, "def2-svp", state_index=2, rhf_config=rhf_cfg, backend="cpu"
    )
    cpu_s2_pc = run_ri_cis_gradient(
        mol,
        "def2-svp",
        state_index=2,
        point_charges=pc_field,
        rhf_config=rhf_cfg,
        backend="cpu",
    )

    with monkeypatch.context() as patch:
        eri_calls, pc_calls, cis_calls = _patch_emulated_metal_fp32_pipeline(patch)

        # (a) Plain S2 rebuilds float64 ERIs and recovers exact float64 gradient.
        #     Well-separated S1 runs a single FP32 pass with zero CPU refinement.
        met_s2 = run_ri_cis_gradient(
            mol, "def2-svp", state_index=2, rhf_config=rhf_cfg, backend="metal"
        )
        assert eri_calls == ["fp32", "fp64"]
        assert [b for b, _, _ in cis_calls] == ["metal", "cpu"]
        np.testing.assert_allclose(met_s2.gradient, cpu_s2.gradient, rtol=0.0, atol=1e-8)
        np.testing.assert_allclose(met_s2.forces, cpu_s2.forces, rtol=0.0, atol=1e-8)

        eri_calls.clear()
        pc_calls.clear()
        cis_calls.clear()
        met_s1 = run_ri_cis_gradient(
            mol, "def2-svp", state_index=1, rhf_config=rhf_cfg, backend="metal"
        )
        assert eri_calls == ["fp32"]
        assert [b for b, _, _ in cis_calls] == ["metal"]
        np.testing.assert_allclose(met_s1.gradient, cpu_s1.gradient, rtol=0.0, atol=5e-5)

        # (b) PointChargeField S2 rebuilds both ERIs and point-charge attraction in float64.
        eri_calls.clear()
        pc_calls.clear()
        cis_calls.clear()
        met_s2_pc = run_ri_cis_gradient(
            mol,
            "def2-svp",
            state_index=2,
            point_charges=pc_field,
            rhf_config=rhf_cfg,
            backend="metal",
        )
        assert eri_calls == ["fp32", "fp64"]
        assert pc_calls == ["metal", "cpu"]
        assert [b for b, _, _ in cis_calls] == ["metal", "cpu"]
        np.testing.assert_allclose(met_s2_pc.gradient, cpu_s2_pc.gradient, rtol=0.0, atol=1e-8)
        assert met_s2_pc.mm_gradient is not None and cpu_s2_pc.mm_gradient is not None
        np.testing.assert_allclose(
            met_s2_pc.mm_gradient, cpu_s2_pc.mm_gradient, rtol=0.0, atol=1e-8
        )

        # (c) CISForceTerm with default eri_precision=None and track_state=True over 2 steps.
        xyz1 = xyz0.copy()
        xyz1[1, 0] += 1e-3
        term_cpu = CISForceTerm(
            mol.symbols,
            "def2-svp",
            state_index=2,
            unit="angstrom",
            energy_unit="hartree",
            rhf_config=rhf_cfg,
            backend="cpu",
            track_state=True,
        )
        term_met = CISForceTerm(
            mol.symbols,
            "def2-svp",
            state_index=2,
            unit="angstrom",
            energy_unit="hartree",
            rhf_config=rhf_cfg,
            backend="metal",
            track_state=True,
        )
        for step_xyz in (xyz0, xyz1):
            e_c, f_c = term_cpu.energy_forces(mx.array(step_xyz, dtype=mx.float64))
            eri_calls.clear()
            cis_calls.clear()
            e_m, f_m = term_met.energy_forces(mx.array(step_xyz, dtype=mx.float64))
            assert eri_calls == ["fp32", "fp64"]
            assert [b for b, _, _ in cis_calls] == ["metal", "cpu"]
            assert float(np.asarray(e_m)) == pytest.approx(
                float(np.asarray(e_c)), rel=0.0, abs=1e-8
            )
            np.testing.assert_allclose(
                np.asarray(f_m), np.asarray(f_c), rtol=0.0, atol=1e-8
            )

        # (d) Caller-supplied or explicitly requested FP32 inputs fail closed with ValueError.
        with pytest.raises(ValueError, match="eri_precision='fp64'"):
            run_ri_cis_gradient(
                mol,
                "def2-svp",
                state_index=2,
                rhf_config=rhf_cfg,
                eri_precision="fp32",
                backend="metal",
            )
        with pytest.raises(ValueError, match="eri_precision='fp64'"):
            run_ri_cis_gradient(
                mol,
                "def2-svp",
                state_index=2,
                rhf_config=rhf_cfg,
                grad_config=RIMP2GradientConfig(eri_precision="fp32"),
                backend="metal",
            )

        bas = load_basis(mol, "def2-svp")
        ints_f64 = build_ri_integrals(mol, bas)
        ints_f32 = replace(
            ints_f64,
            b_tensor=np.ascontiguousarray(
                ints_f64.b_tensor.astype(np.float32), dtype=np.float64
            ),
            eri_precision="fp32",
        )
        with pytest.raises(ValueError, match="eri_precision='fp64'"):
            run_ri_cis_gradient(
                mol,
                bas,
                integrals=ints_f32,
                state_index=2,
                rhf_config=rhf_cfg,
                backend="metal",
            )

        rhf_supplied = run_rhf(replace(ints_f32, eri_schwarz_tol=1e-12), config=rhf_cfg)
        with pytest.raises(ValueError, match="eri_precision='fp64'"):
            run_ri_cis_gradient(
                mol,
                bas,
                rhf_result=rhf_supplied,
                state_index=2,
                backend="metal",
            )

        rhf_supplied_mlx = replace(run_rhf(ints_f64, config=rhf_cfg), backend_used="mlx_fp32")
        with pytest.raises(ValueError, match="eri_precision='fp64'"):
            run_ri_cis_gradient(
                mol,
                bas,
                integrals=ints_f64,
                rhf_result=rhf_supplied_mlx,
                state_index=2,
                backend="metal",
            )

        rhf_cfg_fp32 = replace(rhf_cfg, backend="mlx_fp32")
        for prec_opt in (None, "fp64"):
            with pytest.raises(ValueError, match="eri_precision='fp64'"):
                run_ri_cis_gradient(
                    mol,
                    "def2-svp",
                    state_index=2,
                    rhf_config=rhf_cfg_fp32,
                    eri_precision=prec_opt,
                    backend="metal",
                )

        term_fp32 = CISForceTerm(
            mol.symbols,
            "def2-svp",
            state_index=2,
            unit="angstrom",
            energy_unit="hartree",
            rhf_config=rhf_cfg,
            eri_precision="fp32",
            backend="metal",
        )
        with pytest.raises(ValueError, match="eri_precision='fp64'"):
            term_fp32.energy_forces(mx.array(xyz0, dtype=mx.float64))


@pytest.mark.gpu
def test_metal_ri_cis_closeroot_default_rebuilds_fp64_plain_and_point_charges() -> None:
    """Verify Metal close-root default route rebuilds float64 plain and MM-embedded forces."""

    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")

    mol, _ = _rotated_distorted_nh3(trial=1)
    pc_field = _fibonacci_point_charges(n_charges=120, charge=2.0, radius_bohr=50.0)
    rhf_cfg = RHFConfig(
        max_iterations=200,
        energy_tol=1e-11,
        density_tol=1e-9,
        grad_tol=1e-9,
        backend="cpu",
    )

    cpu_s1 = run_ri_cis_gradient(
        mol, "def2-svp", state_index=1, rhf_config=rhf_cfg, backend="cpu"
    )
    met_s1 = run_ri_cis_gradient(
        mol, "def2-svp", state_index=1, rhf_config=rhf_cfg, backend="metal"
    )
    np.testing.assert_allclose(met_s1.forces, cpu_s1.forces, rtol=0.0, atol=5e-5)

    cpu_s2 = run_ri_cis_gradient(
        mol, "def2-svp", state_index=2, rhf_config=rhf_cfg, backend="cpu"
    )
    met_s2 = run_ri_cis_gradient(
        mol, "def2-svp", state_index=2, rhf_config=rhf_cfg, backend="metal"
    )
    np.testing.assert_allclose(met_s2.forces, cpu_s2.forces, rtol=0.0, atol=1e-5)

    cpu_s2_pc = run_ri_cis_gradient(
        mol,
        "def2-svp",
        state_index=2,
        point_charges=pc_field,
        rhf_config=rhf_cfg,
        backend="cpu",
    )
    met_s2_pc = run_ri_cis_gradient(
        mol,
        "def2-svp",
        state_index=2,
        point_charges=pc_field,
        rhf_config=rhf_cfg,
        backend="metal",
    )
    np.testing.assert_allclose(met_s2_pc.forces, cpu_s2_pc.forces, rtol=0.0, atol=1e-5)
    assert met_s2_pc.mm_forces is not None and cpu_s2_pc.mm_forces is not None
    np.testing.assert_allclose(met_s2_pc.mm_forces, cpu_s2_pc.mm_forces, rtol=0.0, atol=1e-5)


@pytest.mark.gpu
def test_metal_cis_force_term_closeroot_default_rebuilds_fp64_and_rejects_explicit_fp32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Metal CISForceTerm rebuilds float64 on close roots and rejects explicit FP32."""

    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")

    mol, xyz0 = _rotated_distorted_nh3(trial=1)
    xyz1 = xyz0.copy()
    xyz1[1, 0] += 1e-3
    rhf_cfg = RHFConfig(
        max_iterations=200,
        energy_tol=1e-11,
        density_tol=1e-9,
        grad_tol=1e-9,
        backend="cpu",
    )

    term_cpu = CISForceTerm(
        mol.symbols,
        "def2-svp",
        state_index=2,
        unit="angstrom",
        energy_unit="hartree",
        rhf_config=rhf_cfg,
        backend="cpu",
        track_state=True,
    )
    term_met = CISForceTerm(
        mol.symbols,
        "def2-svp",
        state_index=2,
        unit="angstrom",
        energy_unit="hartree",
        rhf_config=rhf_cfg,
        backend="metal",
        track_state=True,
    )
    for step_xyz in (xyz0, xyz1):
        e_c, f_c = term_cpu.energy_forces(step_xyz)
        e_m, f_m = term_met.energy_forces(step_xyz)
        assert float(np.asarray(e_m)) == pytest.approx(float(np.asarray(e_c)), rel=0.0, abs=1e-5)
        np.testing.assert_allclose(np.asarray(f_m), np.asarray(f_c), rtol=0.0, atol=1e-5)

    with pytest.raises(ValueError, match="eri_precision='fp64'"):
        run_ri_cis_gradient(
            mol,
            "def2-svp",
            state_index=2,
            rhf_config=rhf_cfg,
            eri_precision="fp32",
            backend="metal",
        )

    term_fp32 = CISForceTerm(
        mol.symbols,
        "def2-svp",
        state_index=2,
        unit="angstrom",
        energy_unit="hartree",
        rhf_config=rhf_cfg,
        eri_precision="fp32",
        backend="metal",
    )
    with pytest.raises(ValueError, match="eri_precision='fp64'"):
        term_fp32.energy_forces(xyz0)

    with metal_device(monkeypatch):
        ints_fp32 = build_ri_integrals(
            mol, "def2-svp", eri_precision="fp32", eri_backend="metal"
        )
    assert ints_fp32.eri_precision == "fp32"
    with pytest.raises(ValueError, match="eri_precision='fp64'"):
        run_ri_cis_gradient(
            mol,
            "def2-svp",
            integrals=ints_fp32,
            state_index=2,
            rhf_config=rhf_cfg,
            backend="metal",
        )
