"""CPU regression tests for Hardening PR 1 gradient, CPHF, and Schwarz fixes."""

from __future__ import annotations

from contextlib import nullcontext

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.qc._eri_metal as _eri_metal_mod
import mlx_atomistic.qc.grad as _grad_mod
from mlx_atomistic.qc import (
    BasisSet,
    BasisShell,
    CISForceTerm,
    MolecularSystem,
    PointChargeField,
    QCForceTerm,
    RHFConfig,
    RIIntegrals,
    RIMP2GradientConfig,
    RIUMP2GradientConfig,
    UHFConfig,
    build_ri_integrals,
    load_basis,
    run_rhf,
    run_rhf_gradient,
    run_ri_cis,
    run_ri_cis_gradient,
    run_rimp2,
    run_rimp2_gradient,
    run_riump2,
    run_riump2_gradient,
    run_uhf,
    run_uhf_gradient,
)
from mlx_atomistic.qc._eri_metal import (
    Eri3cExecutionInfo,
    _build_aux_func_schwarz_bounds,
    _compute_aux_subshell_schwarz_bounds,
    _compute_subshell_schwarz_bounds,
    _expand_basis,
    _scatter_eri_chunk,
    apply_eri_3c_schwarz_mask,
    compute_eri_3c_metal_with_info,
)
from mlx_atomistic.qc._gto_kernels import (
    compute_eri_2c_matrix,
    compute_eri_3c_tensor,
    compute_kinetic_matrix,
    compute_nuclear_matrix,
    compute_overlap_matrix,
)
from mlx_atomistic.qc.integrals import build_ri_b_tensor

_TIGHT_RHF_CFG = RHFConfig(
    max_iterations=150,
    energy_tol=1e-12,
    density_tol=1e-10,
    grad_tol=1e-10,
)
_TIGHT_UHF_CFG = UHFConfig(
    max_iterations=200,
    energy_tol=1e-12,
    density_tol=1e-10,
    grad_tol=1e-10,
)


class _ExactClosedShellMetalOpStub:
    """CPU-backed stub exercising the Metal CPHF stopping rule without GPU."""

    def __init__(self, b_tensor: np.ndarray, *, bias: float = 0.0) -> None:
        self._b = np.ascontiguousarray(b_tensor, dtype=np.float64)
        self._bias = float(bias)
        self.calls = 0

    def response(self, matrix_ao: np.ndarray) -> np.ndarray:
        self.calls += 1
        out = _grad_mod._ri_jk_response(self._b, matrix_ao, backend="cpu")
        if self._bias != 0.0:
            out = out + self._bias * matrix_ao
        return out


class _ExactOpenShellMetalOpStub:
    """CPU-backed stub exercising the Metal UHF CPHF stopping rule without GPU."""

    def __init__(self, b_tensor: np.ndarray, *, bias: float = 0.0) -> None:
        self._b = np.ascontiguousarray(b_tensor, dtype=np.float64)
        self._bias = float(bias)
        self.calls = 0

    def response(
        self,
        matrix_a: np.ndarray,
        matrix_b: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        self.calls += 1
        ga, gb = _grad_mod._ri_uhf_jk_response(self._b, matrix_a, matrix_b, backend="cpu")
        if self._bias != 0.0:
            ga = ga + self._bias * matrix_a
            gb = gb + self._bias * matrix_b
        return ga, gb


def _build_schwarz_screened_ri(
    system: MolecularSystem,
    basis_name: str,
    aux_basis_name: str,
    *,
    schwarz_tol: float,
    eri_precision: str = "fp32",
    eri_schwarz_tol: float | None = None,
) -> RIIntegrals:
    """Build exact float64 RI integrals masked by the canonical Schwarz rule."""

    orb = load_basis(system, basis_name)
    aux = load_basis(system, aux_basis_name)
    eri_3c = compute_eri_3c_tensor(orb, aux)
    eri_3c_masked = apply_eri_3c_schwarz_mask(
        eri_3c,
        orb,
        aux,
        schwarz_tol=schwarz_tol,
        in_place=False,
    )
    j2c = compute_eri_2c_matrix(aux)
    b_tensor = build_ri_b_tensor(j2c, eri_3c_masked)
    return RIIntegrals(
        overlap=compute_overlap_matrix(orb),
        kinetic=compute_kinetic_matrix(orb),
        nuclear=compute_nuclear_matrix(system.atomic_numbers, system.positions_bohr, orb),
        b_tensor=b_tensor,
        nuclear_repulsion_energy=system.nuclear_repulsion_energy,
        n_electrons=system.n_electrons,
        eri_precision=eri_precision,  # type: ignore[arg-type]
        eri_schwarz_tol=schwarz_tol if eri_schwarz_tol is None else eri_schwarz_tol,
    )


def test_p1a_cphf_metal_stopping_rule_rejects_large_z_residual_and_falls_back() -> None:
    """Verify Astra's exact counterexample rejects Z=1e5 at residual 0.9 and reaches Z=1e6."""

    # Exact Astra counterexample: B = 0.003 * I[None], C = I, gap = 1e-5, RHS = 1, tol = 1e-11.
    # Operator is (1e-5 - 9e-6) * Z = 1e-6 * Z, exact solution Z = 1e6.
    # Jacobi initial guess is Z_0 = 1e5 with true residual 0.9.
    b_scf = 0.003 * np.eye(2, dtype=np.float64)[None, :, :]
    c_occ = np.array([[1.0], [0.0]], dtype=np.float64)
    c_vir = np.array([[0.0], [1.0]], dtype=np.float64)
    eps_occ = np.array([0.0], dtype=np.float64)
    eps_vir = np.array([1e-5], dtype=np.float64)
    lag_vo = np.array([[-1.0]], dtype=np.float64)

    # 1. Exact CPU reference converges to Z = 1e6 with zero residual.
    z_cpu, conv_cpu, _, res_cpu = _grad_mod._solve_cphf_zvector(
        b_scf,
        c_occ,
        c_vir,
        eps_occ,
        eps_vir,
        lag_vo,
        tol=1e-11,
        max_iter=20,
        backend="cpu",
    )
    assert conv_cpu
    assert res_cpu <= 1e-11
    np.testing.assert_allclose(z_cpu, np.array([[1e6]]), rtol=1e-12, atol=0.0)

    # 2. Metal stopping rule with exact operator must reject Z = 1e5 (residual 0.9)
    # and converge to Z = 1e6.
    stub_exact = _ExactClosedShellMetalOpStub(b_scf)
    z_m, conv_m, _, res_m = _grad_mod._solve_cphf_zvector(
        b_scf,
        c_occ,
        c_vir,
        eps_occ,
        eps_vir,
        lag_vo,
        tol=1e-11,
        max_iter=20,
        backend="metal",
        metal_op=stub_exact,  # type: ignore[arg-type]
    )
    assert conv_m
    assert res_m <= 1e-11
    assert stub_exact.calls >= 2
    np.testing.assert_allclose(z_m, np.array([[1e6]]), rtol=1e-12, atol=0.0)

    # 3. Metal operator corrupted by FP32-like bias cannot certify against CPU binary64
    # and falls back to exact CPU binary64 rather than returning an unconverged Z.
    stub_noisy = _ExactClosedShellMetalOpStub(b_scf, bias=2e-6)
    z_fb, conv_fb, _, res_fb = _grad_mod._solve_cphf_zvector(
        b_scf,
        c_occ,
        c_vir,
        eps_occ,
        eps_vir,
        lag_vo,
        tol=1e-11,
        max_iter=20,
        backend="metal",
        metal_op=stub_noisy,  # type: ignore[arg-type]
    )
    assert conv_fb
    assert res_fb <= 1e-11
    np.testing.assert_allclose(z_fb, np.array([[1e6]]), rtol=1e-12, atol=0.0)

    # 4. Same Astra counterexample on open-shell UHF CPHF (alpha-only and symmetric alpha/beta).
    stub_uhf_exact = _ExactOpenShellMetalOpStub(b_scf)
    za_m, zb_m, conv_u, _, res_u = _grad_mod._solve_uhf_cphf_zvector(
        b_scf,
        c_occ,
        c_vir,
        eps_occ,
        eps_vir,
        c_occ,
        c_vir,
        eps_occ,
        eps_vir,
        lag_vo,
        lag_vo,
        tol=1e-11,
        max_iter=20,
        backend="metal",
        metal_op=stub_uhf_exact,  # type: ignore[arg-type]
    )
    assert conv_u
    assert res_u <= 1e-11
    assert stub_uhf_exact.calls >= 2
    np.testing.assert_allclose(za_m, np.array([[1e6]]), rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(zb_m, np.array([[1e6]]), rtol=1e-12, atol=0.0)

    stub_uhf_noisy = _ExactOpenShellMetalOpStub(b_scf, bias=2e-6)
    za_fb, zb_fb, conv_ufb, _, res_ufb = _grad_mod._solve_uhf_cphf_zvector(
        b_scf,
        c_occ,
        c_vir,
        eps_occ,
        eps_vir,
        c_occ,
        c_vir,
        eps_occ,
        eps_vir,
        lag_vo,
        lag_vo,
        tol=1e-11,
        max_iter=20,
        backend="metal",
        metal_op=stub_uhf_noisy,  # type: ignore[arg-type]
    )
    assert conv_ufb
    assert res_ufb <= 1e-11
    np.testing.assert_allclose(za_fb, np.array([[1e6]]), rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(zb_fb, np.array([[1e6]]), rtol=1e-12, atol=0.0)


def test_p1a_cphf_metal_certifies_strictly_against_requested_rhs_tolerance() -> None:
    """Verify Metal certification never relaxes requested tol = 1e-11 to 1e-5 * rhs_norm."""

    # Exact Oracle counterexample: B = 3e-6 * I[None], C = I, gap = 1e-5, RHS = 1, tol = 1e-11.
    # Jacobi initial guess Z_0 = 1e5 has residual 9e-7 (< 1e-5 * rhs_norm, but 90,000x over tol).
    # Exact solution is Z = 1 / (1e-5 - 9e-12) ~= 100000.090000081 with residual 0.
    b_small = 3e-6 * np.eye(2, dtype=np.float64)[None, :, :]
    c_occ = np.array([[1.0], [0.0]], dtype=np.float64)
    c_vir = np.array([[0.0], [1.0]], dtype=np.float64)
    eps_occ = np.array([0.0], dtype=np.float64)
    eps_vir = np.array([1e-5], dtype=np.float64)
    lag_vo = np.array([[-1.0]], dtype=np.float64)
    tol = 1e-11
    rhs_norm = float(np.max(np.abs(lag_vo)))
    cert_tol = tol * max(1.0, rhs_norm)
    expected_z = np.array([[1.0 / (1e-5 - 9e-12)]], dtype=np.float64)

    z_rhf, conv_rhf, _, res_rhf = _grad_mod._solve_cphf_zvector(
        b_small,
        c_occ,
        c_vir,
        eps_occ,
        eps_vir,
        lag_vo,
        tol=tol,
        max_iter=20,
        backend="metal",
        metal_op=_ExactClosedShellMetalOpStub(b_small),  # type: ignore[arg-type]
    )
    assert conv_rhf
    assert res_rhf <= cert_tol
    np.testing.assert_allclose(z_rhf, expected_z, rtol=1e-12, atol=0.0)

    za_uhf, zb_uhf, conv_uhf, _, res_uhf = _grad_mod._solve_uhf_cphf_zvector(
        b_small,
        c_occ,
        c_vir,
        eps_occ,
        eps_vir,
        c_occ,
        c_vir,
        eps_occ,
        eps_vir,
        lag_vo,
        lag_vo,
        tol=tol,
        max_iter=20,
        backend="metal",
        metal_op=_ExactOpenShellMetalOpStub(b_small),  # type: ignore[arg-type]
    )
    assert conv_uhf
    assert res_uhf <= cert_tol
    np.testing.assert_allclose(za_uhf, expected_z, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(zb_uhf, expected_z, rtol=1e-12, atol=0.0)

    # Budget-exhausted fail-closed check: a 2D coupled system that cannot finish in 1 iteration
    # must return converged=False under the Metal path when residual > cert_tol.
    b_2d = np.array(
        [
            [[0.4, 0.2, 0.1], [0.2, 0.5, 0.15], [0.1, 0.15, 0.6]],
            [[0.1, 0.3, 0.05], [0.3, 0.2, 0.25], [0.05, 0.25, 0.35]],
        ],
        dtype=np.float64,
    )
    c_occ_2 = np.array([[1.0], [0.0], [0.0]], dtype=np.float64)
    c_vir_2 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    eps_vir_2 = np.array([0.8, 1.3], dtype=np.float64)
    lag_2 = np.array([[-1.0], [0.7]], dtype=np.float64)
    _, conv_fail, _, res_fail = _grad_mod._solve_cphf_zvector(
        b_2d,
        c_occ_2,
        c_vir_2,
        eps_occ,
        eps_vir_2,
        lag_2,
        tol=1e-12,
        max_iter=1,
        backend="metal",
        metal_op=_ExactClosedShellMetalOpStub(b_2d),  # type: ignore[arg-type]
    )
    assert not conv_fail
    assert res_fail > 1e-12


def test_p1a_force_terms_fail_closed_when_cphf_cannot_converge() -> None:
    """Verify QCForceTerm and CISForceTerm never consume unconverged CPHF Z-vectors."""

    h2o = MolecularSystem.from_positions(
        ["O", "H", "H"],
        np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, -0.757, 0.587],
                [0.0, 0.757, 0.587],
            ],
            dtype=np.float64,
        ),
        unit="angstrom",
    )
    pos_h2o = mx.array(h2o.positions_bohr, dtype=mx.float64)

    mp2_term = QCForceTerm(
        h2o.symbols,
        "sto-3g",
        method="rimp2",
        aux_basis="def2-svp-jkfit",
        grad_config=RIMP2GradientConfig(cphf_tol=1e-15, cphf_max_iter=1, backend="cpu"),
        unit="bohr",
        backend="cpu",
    )
    with pytest.raises(RuntimeError, match="CPHF"):
        mp2_term.energy_forces(pos_h2o)

    cis_term = CISForceTerm(
        h2o.symbols,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        state_index=1,
        grad_config=RIMP2GradientConfig(cphf_tol=1e-15, cphf_max_iter=1, backend="cpu"),
        unit="bohr",
        backend="cpu",
    )
    with pytest.raises(RuntimeError, match="CPHF"):
        cis_term.energy_forces(pos_h2o)

    ch2 = MolecularSystem.from_positions(
        ["C", "H", "H"],
        np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.86, 0.65],
                [0.0, -0.86, 0.65],
            ],
            dtype=np.float64,
        ),
        spin=2,
        unit="angstrom",
    )
    pos_ch2 = mx.array(ch2.positions_bohr, dtype=mx.float64)
    ump2_term = QCForceTerm(
        ch2.symbols,
        "sto-3g",
        method="riump2",
        spin=2,
        aux_basis="def2-svp-jkfit",
        grad_config=RIUMP2GradientConfig(cphf_tol=1e-15, cphf_max_iter=1, backend="cpu"),
        unit="bohr",
        backend="cpu",
    )
    with pytest.raises(RuntimeError, match="CPHF"):
        ump2_term.energy_forces(pos_ch2)


def test_p1e_h2_sto3g_loose_schwarz_gradients_match_finite_difference() -> None:
    """Verify loose Schwarz screening propagates consistently to all gradient drivers."""

    r0 = 1.4
    h = 1e-4
    schwarz_tol = 4.0

    def make_h2(r_bohr: float) -> tuple[MolecularSystem, RIIntegrals]:
        sys = MolecularSystem.from_positions(
            ["H", "H"],
            np.array([[0.0, 0.0, 0.0], [0.0, 0.0, r_bohr]], dtype=np.float64),
            unit="bohr",
        )
        return sys, _build_schwarz_screened_ri(
            sys, "sto-3g", "sto-3g", schwarz_tol=schwarz_tol
        )

    sys0, ri0 = make_h2(r0)
    _, ri_p = make_h2(r0 + h)
    _, ri_m = make_h2(r0 - h)

    # 1. RHF gradient matches screened finite difference (~0.19344 Ha/Bohr, not 0.01852).
    fd_rhf = (
        run_rhf(ri_p, config=_TIGHT_RHF_CFG).total_energy
        - run_rhf(ri_m, config=_TIGHT_RHF_CFG).total_energy
    ) / (2.0 * h)
    g_rhf = run_rhf_gradient(
        sys0,
        "sto-3g",
        aux_basis="sto-3g",
        integrals=ri0,
        rhf_config=_TIGHT_RHF_CFG,
        schwarz_tol=schwarz_tol,
        backend="cpu",
    )
    assert abs(fd_rhf - 0.1934419468) < 1e-6
    assert abs(g_rhf.gradient[1, 2] - fd_rhf) < 1e-7
    np.testing.assert_allclose(np.sum(g_rhf.gradient, axis=0), np.zeros(3), atol=1e-13)

    # 2. RI-MP2 gradient matches screened finite difference.
    e_mp2_p = run_rimp2(run_rhf(ri_p, config=_TIGHT_RHF_CFG), ri_p).total_energy
    e_mp2_m = run_rimp2(run_rhf(ri_m, config=_TIGHT_RHF_CFG), ri_m).total_energy
    fd_mp2 = (e_mp2_p - e_mp2_m) / (2.0 * h)
    g_mp2 = run_rimp2_gradient(
        sys0,
        "sto-3g",
        aux_basis="sto-3g",
        integrals=ri0,
        rhf_config=_TIGHT_RHF_CFG,
        schwarz_tol=schwarz_tol,
        backend="cpu",
    )
    assert g_mp2.cphf_converged
    assert abs(g_mp2.gradient[1, 2] - fd_mp2) < 1e-7
    np.testing.assert_allclose(np.sum(g_mp2.gradient, axis=0), np.zeros(3), atol=1e-13)

    # 3. RI-CIS singlet gradient matches screened finite difference.
    rhf_p = run_rhf(ri_p, config=_TIGHT_RHF_CFG)
    rhf_m = run_rhf(ri_m, config=_TIGHT_RHF_CFG)
    cis_p = run_ri_cis(rhf_p, ri_p, n_roots=1, spin_state="singlet")
    cis_m = run_ri_cis(rhf_m, ri_m, n_roots=1, spin_state="singlet")
    fd_cis = (
        (rhf_p.total_energy + float(cis_p.excitation_energies[0]))
        - (rhf_m.total_energy + float(cis_m.excitation_energies[0]))
    ) / (2.0 * h)
    g_cis = run_ri_cis_gradient(
        sys0,
        "sto-3g",
        aux_basis="sto-3g",
        state_index=1,
        spin_state="singlet",
        integrals=ri0,
        rhf_config=_TIGHT_RHF_CFG,
        schwarz_tol=schwarz_tol,
        backend="cpu",
    )
    assert g_cis.cphf_converged
    assert abs(g_cis.gradient[1, 2] - fd_cis) < 1e-7
    np.testing.assert_allclose(np.sum(g_cis.gradient, axis=0), np.zeros(3), atol=1e-13)

    # 4. UHF and RI-UMP2 gradients (spin=0 closed-shell symmetry-broken or open-shell H2+ -> H2).
    # Test open-shell H2 (singlet UHF) and H2 with stretched bond / UHF.
    uhf_p = run_uhf(ri_p, spin=0, config=_TIGHT_UHF_CFG)
    uhf_m = run_uhf(ri_m, spin=0, config=_TIGHT_UHF_CFG)
    fd_uhf = (uhf_p.total_energy - uhf_m.total_energy) / (2.0 * h)
    g_uhf = run_uhf_gradient(
        sys0,
        "sto-3g",
        aux_basis="sto-3g",
        integrals=ri0,
        uhf_config=_TIGHT_UHF_CFG,
        schwarz_tol=schwarz_tol,
        backend="cpu",
    )
    assert abs(g_uhf.gradient[1, 2] - fd_uhf) < 1e-7

    e_ump2_p = run_riump2(uhf_p, ri_p).total_energy
    e_ump2_m = run_riump2(uhf_m, ri_m).total_energy
    fd_ump2 = (e_ump2_p - e_ump2_m) / (2.0 * h)
    g_ump2 = run_riump2_gradient(
        sys0,
        "sto-3g",
        aux_basis="sto-3g",
        integrals=ri0,
        uhf_config=_TIGHT_UHF_CFG,
        schwarz_tol=schwarz_tol,
        backend="cpu",
    )
    assert g_ump2.cphf_converged
    assert abs(g_ump2.gradient[1, 2] - fd_ump2) < 1e-7


def test_p1e_mixed_aux_partial_schwarz_and_scatter_chunk_invariance() -> None:
    """Verify per-pair-per-aux Schwarz masking is chunk-independent and matches FD."""

    r0 = 1.4
    h = 1e-4
    sys0 = MolecularSystem.from_positions(
        ["H", "H"],
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, r0]], dtype=np.float64),
        unit="bohr",
    )
    orb = load_basis(sys0, "sto-3g")
    aux = load_basis(sys0, "def2-svp-jkfit")
    ao_subs = _expand_basis(orb)
    aux_subs = _expand_basis(aux)
    q_pair = _compute_subshell_schwarz_bounds(ao_subs, spherical=orb.spherical)
    q_aux = _compute_aux_subshell_schwarz_bounds(aux_subs, spherical=aux.spherical)
    q_aux_func = _build_aux_func_schwarz_bounds(aux_subs, q_aux, aux.n_ao)

    # Pick a threshold well inside the [0.54, 0.82] gap so partial aux screening removes
    # only the weakest off-diagonal aux triples while keeping RHF physically stable across R +/- h.
    s_tol = 0.7

    # Verify _scatter_eri_chunk enforces the exact canonical mask independent of chunk grouping.
    raw = compute_eri_3c_tensor(orb, aux)
    ref_masked = apply_eri_3c_schwarz_mask(raw, orb, aux, schwarz_tol=s_tol, in_place=False)
    assert np.any(ref_masked != raw) and np.any(ref_masked != 0.0)

    out_scattered = np.zeros_like(raw)
    all_pairs = [(0, 0), (0, 1), (1, 1)]
    chunk_data = np.stack(
        [
            raw[
                :,
                ao_subs[ia].ao_start : ao_subs[ia].ao_stop,
                ao_subs[ib].ao_start : ao_subs[ib].ao_stop,
            ]
            for ia, ib in all_pairs
        ],
        axis=0,
    )
    _scatter_eri_chunk(
        out_scattered,
        chunk_data,
        all_pairs,
        ao_subs,
        np.arange(aux.n_ao, dtype=np.intp),
        q_pair_sub=q_pair,
        q_aux_func=q_aux_func,
        schwarz_tol=s_tol,
    )
    np.testing.assert_array_equal(out_scattered, ref_masked)

    # Verify analytic RHF gradient matches central finite difference under partial aux screening.
    ri0 = _build_schwarz_screened_ri(sys0, "sto-3g", "def2-svp-jkfit", schwarz_tol=s_tol)
    sys_p = MolecularSystem.from_positions(
        ["H", "H"],
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, r0 + h]], dtype=np.float64),
        unit="bohr",
    )
    sys_m = MolecularSystem.from_positions(
        ["H", "H"],
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, r0 - h]], dtype=np.float64),
        unit="bohr",
    )
    ri_p = _build_schwarz_screened_ri(sys_p, "sto-3g", "def2-svp-jkfit", schwarz_tol=s_tol)
    ri_m = _build_schwarz_screened_ri(sys_m, "sto-3g", "def2-svp-jkfit", schwarz_tol=s_tol)
    fd_rhf = (
        run_rhf(ri_p, config=_TIGHT_RHF_CFG).total_energy
        - run_rhf(ri_m, config=_TIGHT_RHF_CFG).total_energy
    ) / (2.0 * h)
    g_rhf = run_rhf_gradient(
        sys0,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        integrals=ri0,
        rhf_config=_TIGHT_RHF_CFG,
        schwarz_tol=s_tol,
        backend="cpu",
    )
    assert abs(g_rhf.gradient[1, 2] - fd_rhf) < 1e-7
    assert _eri_metal_mod.apply_eri_3c_schwarz_mask is apply_eri_3c_schwarz_mask


def test_eri_3c_metal_with_info_reports_actual_fp32_and_schwarz_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify compute_eri_3c_metal_with_info reports actual FP32 and Schwarz telemetry."""

    h2 = MolecularSystem.from_positions(
        ["H", "H"],
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=np.float64),
        unit="bohr",
    )
    orb = load_basis(h2, "sto-3g")
    aux = load_basis(h2, "sto-3g")

    # 1. CPU/FP64 early fallback sets used_fp32=False, schwarz_applied=False, schwarz_tol=0.0.
    eri_f64, info_f64 = compute_eri_3c_metal_with_info(
        orb,
        aux,
        schwarz_tol=4.0,
        precision="fp64",
    )
    assert info_f64 == Eri3cExecutionInfo(
        used_fp32=False,
        schwarz_applied=False,
        schwarz_tol=0.0,
    )
    np.testing.assert_allclose(eri_f64, compute_eri_3c_tensor(orb, aux), rtol=0.0, atol=1e-15)

    # 2. All-screened schwarz_tol=1e30 under Metal eligibility executes zero FP32 kernels
    # while still recording schwarz_applied=True and schwarz_tol=1e30.
    with monkeypatch.context() as patch:
        patch.setattr(_eri_metal_mod, "can_use_metal_eri_3c", lambda *a, **k: True)
        patch.setattr(_eri_metal_mod, "_bounded_eri_metal_allocator", lambda cap: nullcontext())
        patch.setattr(_eri_metal_mod.mx, "stream", lambda dev: nullcontext())
        eri_zero, info_zero = compute_eri_3c_metal_with_info(
            orb,
            aux,
            schwarz_tol=1e30,
            precision="fp32",
            require_default_gpu=False,
        )
    assert info_zero == Eri3cExecutionInfo(
        used_fp32=False,
        schwarz_applied=True,
        schwarz_tol=1e30,
    )
    np.testing.assert_array_equal(eri_zero, np.zeros_like(eri_f64))

    # 3. Bucket forced onto CPU f64 fallback by exponent > 1e15 still applies Schwarz
    # while recording used_fp32=False, schwarz_applied=True, schwarz_tol=4.0.
    steep_aux = BasisSet(
        name="steep-aux",
        role="jkfit",
        spherical=True,
        shells=(
            BasisShell(
                0,
                h2.positions_bohr[0],
                0,
                np.array([2.0e15], dtype=np.float64),
                np.array([1.0], dtype=np.float64),
                spherical=True,
            ),
        ),
        n_ao=1,
        max_l=0,
    )
    with monkeypatch.context() as patch:
        patch.setattr(_eri_metal_mod, "can_use_metal_eri_3c", lambda *a, **k: True)
        patch.setattr(_eri_metal_mod, "_bounded_eri_metal_allocator", lambda cap: nullcontext())
        patch.setattr(_eri_metal_mod.mx, "stream", lambda dev: nullcontext())
        eri_cpu_fb, info_cpu_fb = compute_eri_3c_metal_with_info(
            orb,
            steep_aux,
            schwarz_tol=4.0,
            precision="fp32",
            require_default_gpu=False,
        )
    assert info_cpu_fb == Eri3cExecutionInfo(
        used_fp32=False,
        schwarz_applied=True,
        schwarz_tol=4.0,
    )
    expected_cpu_fb = apply_eri_3c_schwarz_mask(
        compute_eri_3c_tensor(orb, steep_aux),
        orb,
        steep_aux,
        schwarz_tol=4.0,
    )
    np.testing.assert_allclose(eri_cpu_fb, expected_cpu_fb, rtol=1e-12, atol=1e-12)

    # 4. Orbital basis with exp > 1e15 on every shell forces ao_fp32_ok=False (CPU f64 fallback,
    # zero GPU kernels) while still applying Schwarz screening at the requested threshold.
    steep_orb = BasisSet(
        name="steep-orb",
        role="orbital",
        spherical=True,
        shells=(
            BasisShell(
                0,
                h2.positions_bohr[0],
                0,
                np.array([2.0e15], dtype=np.float64),
                np.array([1.0], dtype=np.float64),
                spherical=True,
            ),
            BasisShell(
                1,
                h2.positions_bohr[1],
                0,
                np.array([2.0e15], dtype=np.float64),
                np.array([1.0], dtype=np.float64),
                spherical=True,
            ),
        ),
        n_ao=2,
        max_l=0,
    )
    with monkeypatch.context() as patch:
        patch.setattr(_eri_metal_mod, "can_use_metal_eri_3c", lambda *a, **k: True)
        patch.setattr(_eri_metal_mod, "_bounded_eri_metal_allocator", lambda cap: nullcontext())
        patch.setattr(_eri_metal_mod.mx, "stream", lambda dev: nullcontext())
        eri_orb_fb, info_orb_fb = compute_eri_3c_metal_with_info(
            steep_orb,
            aux,
            schwarz_tol=1e-30,
            precision="fp32",
            require_default_gpu=False,
        )
    assert info_orb_fb == Eri3cExecutionInfo(
        used_fp32=False,
        schwarz_applied=True,
        schwarz_tol=1e-30,
    )
    expected_orb_fb = apply_eri_3c_schwarz_mask(
        compute_eri_3c_tensor(steep_orb, aux),
        steep_orb,
        aux,
        schwarz_tol=1e-30,
    )
    np.testing.assert_allclose(eri_orb_fb, expected_orb_fb, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("include_nuc_mm", [True, False])
def test_p1b_h2_sto3g_embedding_and_scf_identity_validation(
    include_nuc_mm: bool,
) -> None:
    """Verify Astra's exact symmetric-dipole H2 counterexample rejects stale SCF/integrals."""

    # Exact Astra P1-B counterexample: H2 STO-3G (R = 1.4 Bohr) with +/-0.25 e point charges
    # at (1.3, 0, 2.7) and (1.3, 0, -1.3). Nuclear-MM repulsion cancels identically to 0.0
    # by symmetry, so E_nuc matches vacuum even when include_nuc_mm=True.
    h2 = MolecularSystem.from_positions(
        ["H", "H"],
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=np.float64),
        unit="bohr",
    )
    pc_field = PointChargeField(
        coords_bohr=np.array([[1.3, 0.0, 2.7], [1.3, 0.0, -1.3]], dtype=np.float64),
        charges=np.array([0.25, -0.25], dtype=np.float64),
        include_nuc_mm=include_nuc_mm,
    )
    pc_flipped = PointChargeField(
        coords_bohr=np.array([[1.3, 0.0, 2.7], [1.3, 0.0, -1.3]], dtype=np.float64),
        charges=np.array([-0.25, 0.25], dtype=np.float64),
        include_nuc_mm=include_nuc_mm,
    )

    ri_vac = build_ri_integrals(h2, "sto-3g", aux_basis="def2-svp-jkfit")
    ri_emb = build_ri_integrals(
        h2, "sto-3g", aux_basis="def2-svp-jkfit", point_charges=pc_field
    )
    assert abs(ri_emb.nuclear_repulsion_energy - ri_vac.nuclear_repulsion_energy) < 1e-14

    rhf_vac = run_rhf(ri_vac, config=_TIGHT_RHF_CFG)
    rhf_emb = run_rhf(ri_emb, config=_TIGHT_RHF_CFG)
    uhf_vac = run_uhf(ri_vac, spin=0, config=_TIGHT_UHF_CFG)
    uhf_emb = run_uhf(ri_emb, spin=0, config=_TIGHT_UHF_CFG)

    # Confirm the exact Astra energy gap between vacuum and embedded H2.
    assert abs(rhf_vac.total_energy - (-1.116738329)) < 1e-6
    assert abs(rhf_emb.total_energy - (-1.123988142)) < 1e-6

    # 1. Stale vacuum RHFResult must be rejected across all embedded closed-shell gradients.
    with pytest.raises(ValueError, match="embedding"):
        run_rhf_gradient(
            h2,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            rhf_result=rhf_vac,
            point_charges=pc_field,
            backend="cpu",
        )
    with pytest.raises(ValueError, match="embedding"):
        run_rimp2_gradient(
            h2,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            rhf_result=rhf_vac,
            point_charges=pc_field,
            backend="cpu",
        )
    with pytest.raises(ValueError, match="embedding"):
        run_ri_cis_gradient(
            h2,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            state_index=1,
            spin_state="singlet",
            rhf_result=rhf_vac,
            point_charges=pc_field,
            backend="cpu",
        )

    # 2. Stale vacuum UHFResult must be rejected across embedded open-shell gradients.
    with pytest.raises(ValueError, match="embedding"):
        run_uhf_gradient(
            h2,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            uhf_result=uhf_vac,
            point_charges=pc_field,
            backend="cpu",
        )
    with pytest.raises(ValueError, match="embedding"):
        run_riump2_gradient(
            h2,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            uhf_result=uhf_vac,
            point_charges=pc_field,
            backend="cpu",
        )

    # 3. Embedded SCF results must be rejected for vacuum or different-field gradients.
    with pytest.raises(ValueError, match="embedding"):
        run_rhf_gradient(
            h2,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            rhf_result=rhf_emb,
            backend="cpu",
        )
    with pytest.raises(ValueError, match="embedding"):
        run_rhf_gradient(
            h2,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            rhf_result=rhf_emb,
            point_charges=pc_flipped,
            backend="cpu",
        )
    with pytest.raises(ValueError, match="embedding"):
        run_uhf_gradient(
            h2,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            uhf_result=uhf_emb,
            backend="cpu",
        )
    with pytest.raises(ValueError, match="embedding"):
        run_ri_cis_gradient(
            h2,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            state_index=1,
            spin_state="singlet",
            rhf_result=rhf_emb,
            backend="cpu",
        )

    # 4. Matching embedded RHFResult/UHFResult and RIIntegrals succeed and match fresh runs.
    g_rhf_fresh = run_rhf_gradient(
        h2,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        rhf_config=_TIGHT_RHF_CFG,
        point_charges=pc_field,
        backend="cpu",
    )
    g_rhf_pre = run_rhf_gradient(
        h2,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        rhf_result=rhf_emb,
        integrals=ri_emb,
        point_charges=pc_field,
        backend="cpu",
    )
    np.testing.assert_allclose(g_rhf_pre.gradient, g_rhf_fresh.gradient, rtol=0.0, atol=1e-12)
    assert g_rhf_pre.mm_gradient is not None and g_rhf_fresh.mm_gradient is not None
    np.testing.assert_allclose(
        g_rhf_pre.mm_gradient, g_rhf_fresh.mm_gradient, rtol=0.0, atol=1e-12
    )

    g_cis_fresh = run_ri_cis_gradient(
        h2,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        state_index=1,
        spin_state="singlet",
        rhf_config=_TIGHT_RHF_CFG,
        point_charges=pc_field,
        backend="cpu",
    )
    g_cis_pre = run_ri_cis_gradient(
        h2,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        state_index=1,
        spin_state="singlet",
        rhf_result=rhf_emb,
        integrals=ri_emb,
        point_charges=pc_field,
        backend="cpu",
    )
    np.testing.assert_allclose(g_cis_pre.gradient, g_cis_fresh.gradient, rtol=0.0, atol=1e-12)


def test_p1b_swapped_frame_and_mismatched_integrals_rejected_in_gradients() -> None:
    """Verify translated/swapped-frame H2 RIIntegrals with identical S/E_nuc/B are rejected."""

    h2_a = MolecularSystem.from_positions(
        ["H", "H"],
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=np.float64),
        unit="bohr",
    )
    # Rigidly translated frame: identical overlap, nuclear repulsion, and B tensor.
    h2_b = MolecularSystem.from_positions(
        ["H", "H"],
        np.array([[5.0, 0.0, 0.0], [5.0, 0.0, 1.4]], dtype=np.float64),
        unit="bohr",
    )
    ri_b = build_ri_integrals(h2_b, "sto-3g", aux_basis="def2-svp-jkfit")
    rhf_b = run_rhf(ri_b, config=_TIGHT_RHF_CFG)
    uhf_b = run_uhf(ri_b, spin=0, config=_TIGHT_UHF_CFG)

    with pytest.raises(ValueError, match="geometry"):
        run_rhf_gradient(h2_a, "sto-3g", aux_basis="def2-svp-jkfit", integrals=ri_b, backend="cpu")
    with pytest.raises(ValueError, match="geometry"):
        run_rimp2_gradient(
            h2_a, "sto-3g", aux_basis="def2-svp-jkfit", integrals=ri_b, backend="cpu"
        )
    with pytest.raises(ValueError, match="geometry"):
        run_uhf_gradient(h2_a, "sto-3g", aux_basis="def2-svp-jkfit", integrals=ri_b, backend="cpu")
    with pytest.raises(ValueError, match="geometry"):
        run_riump2_gradient(
            h2_a, "sto-3g", aux_basis="def2-svp-jkfit", integrals=ri_b, backend="cpu"
        )
    with pytest.raises(ValueError, match="geometry"):
        run_ri_cis_gradient(
            h2_a,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            state_index=1,
            integrals=ri_b,
            backend="cpu",
        )
    with pytest.raises(ValueError, match="geometry"):
        run_rhf_gradient(
            h2_a, "sto-3g", aux_basis="def2-svp-jkfit", rhf_result=rhf_b, backend="cpu"
        )
    with pytest.raises(ValueError, match="geometry"):
        run_uhf_gradient(
            h2_a, "sto-3g", aux_basis="def2-svp-jkfit", uhf_result=uhf_b, backend="cpu"
        )
    with pytest.raises(ValueError, match="geometry"):
        run_ri_cis_gradient(
            h2_a,
            "sto-3g",
            aux_basis="def2-svp-jkfit",
            state_index=1,
            rhf_result=rhf_b,
            backend="cpu",
        )


def test_p1e_g4_screened_scf_without_integrals_and_mismatch_rejection() -> None:
    """Verify screened SCF passed with integrals=None matches FD and rejects conflicts."""

    r0 = 1.4
    h = 1e-4
    s_tol = 4.0

    def make_h2(r_bohr: float) -> tuple[MolecularSystem, RIIntegrals]:
        sys = MolecularSystem.from_positions(
            ["H", "H"],
            np.array([[0.0, 0.0, 0.0], [0.0, 0.0, r_bohr]], dtype=np.float64),
            unit="bohr",
        )
        return sys, _build_schwarz_screened_ri(
            sys,
            "sto-3g",
            "sto-3g",
            schwarz_tol=s_tol,
            eri_precision="fp64",
            eri_schwarz_tol=s_tol,
        )

    sys0, ri0 = make_h2(r0)
    _, ri_p = make_h2(r0 + h)
    _, ri_m = make_h2(r0 - h)

    rhf0 = run_rhf(ri0, config=_TIGHT_RHF_CFG)
    uhf0 = run_uhf(ri0, spin=0, config=_TIGHT_UHF_CFG)
    assert rhf0.eri_schwarz_tol == pytest.approx(s_tol)
    assert uhf0.eri_schwarz_tol == pytest.approx(s_tol)

    fd_rhf = (
        run_rhf(ri_p, config=_TIGHT_RHF_CFG).total_energy
        - run_rhf(ri_m, config=_TIGHT_RHF_CFG).total_energy
    ) / (2.0 * h)
    assert abs(fd_rhf - 0.1934419468) < 1e-6

    # RHF gradient without integrals= masks local B and derivatives at 4.0 even on CPU.
    g_rhf_no_int = run_rhf_gradient(
        sys0,
        "sto-3g",
        aux_basis="sto-3g",
        rhf_result=rhf0,
        schwarz_tol=s_tol,
        backend="cpu",
    )
    assert abs(g_rhf_no_int.gradient[1, 2] - fd_rhf) < 1e-7

    # UHF, RI-MP2, RI-UMP2, and RI-CIS gradients without integrals= also match screened FD.
    g_uhf_no_int = run_uhf_gradient(
        sys0,
        "sto-3g",
        aux_basis="sto-3g",
        uhf_result=uhf0,
        schwarz_tol=s_tol,
        backend="cpu",
    )
    assert abs(g_uhf_no_int.gradient[1, 2] - fd_rhf) < 1e-7

    fd_mp2 = (
        run_rimp2(run_rhf(ri_p, config=_TIGHT_RHF_CFG), ri_p).total_energy
        - run_rimp2(run_rhf(ri_m, config=_TIGHT_RHF_CFG), ri_m).total_energy
    ) / (2.0 * h)
    g_mp2_no_int = run_rimp2_gradient(
        sys0,
        "sto-3g",
        aux_basis="sto-3g",
        rhf_result=rhf0,
        schwarz_tol=s_tol,
        backend="cpu",
    )
    assert abs(g_mp2_no_int.gradient[1, 2] - fd_mp2) < 1e-7

    g_ump2_no_int = run_riump2_gradient(
        sys0,
        "sto-3g",
        aux_basis="sto-3g",
        uhf_result=uhf0,
        schwarz_tol=s_tol,
        backend="cpu",
    )
    assert abs(g_ump2_no_int.gradient[1, 2] - fd_mp2) < 1e-7

    rhf_p = run_rhf(ri_p, config=_TIGHT_RHF_CFG)
    rhf_m = run_rhf(ri_m, config=_TIGHT_RHF_CFG)
    fd_cis = (
        (rhf_p.total_energy + float(run_ri_cis(rhf_p, ri_p, n_roots=1).excitation_energies[0]))
        - (rhf_m.total_energy + float(run_ri_cis(rhf_m, ri_m, n_roots=1).excitation_energies[0]))
    ) / (2.0 * h)
    g_cis_no_int = run_ri_cis_gradient(
        sys0,
        "sto-3g",
        aux_basis="sto-3g",
        state_index=1,
        spin_state="singlet",
        rhf_result=rhf0,
        schwarz_tol=s_tol,
        backend="cpu",
    )
    assert abs(g_cis_no_int.gradient[1, 2] - fd_cis) < 1e-7

    # Conflicting explicit schwarz_tol must fail closed with ValueError.
    for bad_tol in (0.0, 1.0, 1e-12):
        with pytest.raises(ValueError, match="eri_schwarz_tol"):
            run_rhf_gradient(
                sys0,
                "sto-3g",
                aux_basis="sto-3g",
                rhf_result=rhf0,
                schwarz_tol=bad_tol,
                backend="cpu",
            )
        with pytest.raises(ValueError, match="eri_schwarz_tol"):
            run_uhf_gradient(
                sys0,
                "sto-3g",
                aux_basis="sto-3g",
                uhf_result=uhf0,
                schwarz_tol=bad_tol,
                backend="cpu",
            )
        with pytest.raises(ValueError, match="eri_schwarz_tol"):
            run_ri_cis_gradient(
                sys0,
                "sto-3g",
                aux_basis="sto-3g",
                state_index=1,
                rhf_result=rhf0,
                schwarz_tol=bad_tol,
                backend="cpu",
            )

    # Screened integrals with conflicting explicit schwarz_tol or unscreened SCF must reject.
    ri_unscreened = build_ri_integrals(sys0, "sto-3g", aux_basis="sto-3g", eri_backend="cpu")
    rhf_unscreened = run_rhf(ri_unscreened, config=_TIGHT_RHF_CFG)
    with pytest.raises(ValueError, match="eri_schwarz_tol"):
        run_rhf_gradient(
            sys0,
            "sto-3g",
            aux_basis="sto-3g",
            integrals=ri0,
            schwarz_tol=1.0,
            backend="cpu",
        )
    with pytest.raises(ValueError, match="eri_schwarz_tol"):
        run_rhf_gradient(
            sys0,
            "sto-3g",
            aux_basis="sto-3g",
            integrals=ri0,
            rhf_result=rhf_unscreened,
            backend="cpu",
        )


def test_p1e_g4_all_screened_zero_b_passes_gauge_and_matches_fd() -> None:
    """Verify all-screened schwarz_tol=1e30 (B==0, eri_precision='fp64') works end-to-end."""

    r0 = 1.4
    h = 1e-4
    s_tol = 1e30

    def make_zero_b(r_bohr: float) -> tuple[MolecularSystem, RIIntegrals]:
        sys = MolecularSystem.from_positions(
            ["H", "H"],
            np.array([[0.0, 0.0, 0.0], [0.0, 0.0, r_bohr]], dtype=np.float64),
            unit="bohr",
        )
        ri = _build_schwarz_screened_ri(
            sys,
            "sto-3g",
            "sto-3g",
            schwarz_tol=s_tol,
            eri_precision="fp64",
            eri_schwarz_tol=s_tol,
        )
        assert float(np.max(np.abs(ri.b_tensor))) == 0.0
        assert ri.eri_precision == "fp64"
        assert ri.eri_schwarz_tol == pytest.approx(s_tol)
        return sys, ri

    sys0, ri0 = make_zero_b(r0)
    _, ri_p = make_zero_b(r0 + h)
    _, ri_m = make_zero_b(r0 - h)

    rhf0 = run_rhf(ri0, config=_TIGHT_RHF_CFG)
    uhf0 = run_uhf(ri0, spin=0, config=_TIGHT_UHF_CFG)
    fd_zero = (
        run_rhf(ri_p, config=_TIGHT_RHF_CFG).total_energy
        - run_rhf(ri_m, config=_TIGHT_RHF_CFG).total_energy
    ) / (2.0 * h)

    # 1. With integrals= supplied (passes gauge check cleanly despite eri_precision='fp64').
    g_with_int = run_rhf_gradient(
        sys0,
        "sto-3g",
        aux_basis="sto-3g",
        integrals=ri0,
        rhf_result=rhf0,
        backend="cpu",
    )
    assert abs(g_with_int.gradient[1, 2] - fd_zero) < 1e-7
    np.testing.assert_allclose(g_with_int.two_electron_gradient, np.zeros((2, 3)), atol=1e-15)

    # 2. With rhf_result= and integrals=None (both explicit schwarz_tol=1e30 and omitted).
    g_no_int_exp = run_rhf_gradient(
        sys0,
        "sto-3g",
        aux_basis="sto-3g",
        rhf_result=rhf0,
        schwarz_tol=s_tol,
        backend="cpu",
    )
    g_no_int_imp = run_rhf_gradient(
        sys0,
        "sto-3g",
        aux_basis="sto-3g",
        rhf_result=rhf0,
        backend="cpu",
    )
    assert abs(g_no_int_exp.gradient[1, 2] - fd_zero) < 1e-7
    assert abs(g_no_int_imp.gradient[1, 2] - fd_zero) < 1e-7

    # 3. UHF and RI-CIS all-screened zero-B gradients also pass gauge and match FD.
    g_uhf_zero = run_uhf_gradient(
        sys0,
        "sto-3g",
        aux_basis="sto-3g",
        integrals=ri0,
        uhf_result=uhf0,
        backend="cpu",
    )
    assert abs(g_uhf_zero.gradient[1, 2] - fd_zero) < 1e-7

    rhf_p = run_rhf(ri_p, config=_TIGHT_RHF_CFG)
    rhf_m = run_rhf(ri_m, config=_TIGHT_RHF_CFG)
    fd_cis_zero = (
        (rhf_p.total_energy + float(run_ri_cis(rhf_p, ri_p, n_roots=1).excitation_energies[0]))
        - (rhf_m.total_energy + float(run_ri_cis(rhf_m, ri_m, n_roots=1).excitation_energies[0]))
    ) / (2.0 * h)
    g_cis_zero = run_ri_cis_gradient(
        sys0,
        "sto-3g",
        aux_basis="sto-3g",
        state_index=1,
        integrals=ri0,
        rhf_result=rhf0,
        backend="cpu",
    )
    assert abs(g_cis_zero.gradient[1, 2] - fd_cis_zero) < 1e-7


def test_p1e_g4_steep_fallback_and_split_aux_independent_schwarz() -> None:
    """Verify #18 steep-exponent fallback (fp64 + schwarz) and split-aux reverse mismatch."""

    r0 = 1.4
    h = 1e-4

    # 1. #18 steep-exponent repro: H2 STO-3G + extra exp=2e15 s-shell (n_ao=3), aux=STO-3G,
    # tagged eri_precision="fp64" and eri_schwarz_tol=4.0.
    def make_steep_h2(r_bohr: float) -> tuple[MolecularSystem, BasisSet, BasisSet, RIIntegrals]:
        sys = MolecularSystem.from_positions(
            ["H", "H"],
            np.array([[0.0, 0.0, 0.0], [0.0, 0.0, r_bohr]], dtype=np.float64),
            unit="bohr",
        )
        base_orb = load_basis(sys, "sto-3g")
        orb = BasisSet(
            name="sto-3g-steep",
            role="orbital",
            spherical=True,
            shells=(
                *base_orb.shells,
                BasisShell(
                    0,
                    sys.positions_bohr[0],
                    0,
                    np.array([2.0e15], dtype=np.float64),
                    np.array([1.0], dtype=np.float64),
                    spherical=True,
                ),
            ),
            n_ao=base_orb.n_ao + 1,
            max_l=0,
        )
        aux = load_basis(sys, "sto-3g")
        e3 = apply_eri_3c_schwarz_mask(
            compute_eri_3c_tensor(orb, aux), orb, aux, schwarz_tol=4.0
        )
        b_ten = build_ri_b_tensor(compute_eri_2c_matrix(aux), e3)
        ri = RIIntegrals(
            overlap=compute_overlap_matrix(orb),
            kinetic=compute_kinetic_matrix(orb),
            nuclear=compute_nuclear_matrix(sys.atomic_numbers, sys.positions_bohr, orb),
            b_tensor=b_ten,
            nuclear_repulsion_energy=sys.nuclear_repulsion_energy,
            n_electrons=sys.n_electrons,
            eri_precision="fp64",
            eri_schwarz_tol=4.0,
        )
        return sys, orb, aux, ri

    sys0, orb0, aux0, ri0 = make_steep_h2(r0)
    _, _, _, ri_p = make_steep_h2(r0 + h)
    _, _, _, ri_m = make_steep_h2(r0 - h)
    fd_steep = (
        run_rhf(ri_p, config=_TIGHT_RHF_CFG).total_energy
        - run_rhf(ri_m, config=_TIGHT_RHF_CFG).total_energy
    ) / (2.0 * h)
    g_steep = run_rhf_gradient(
        sys0,
        orb0,
        aux_basis=aux0,
        integrals=ri0,
        rhf_config=_TIGHT_RHF_CFG,
        schwarz_tol=4.0,
        backend="cpu",
    )
    assert abs(g_steep.gradient[1, 2] - fd_steep) < 1e-7

    # 2. #18 split-aux independent SCF vs MP2 Schwarz thresholds (both directions).
    for scf_tol, mp2_tol in ((4.0, 0.0), (0.0, 0.7)):
        def make_split_ri(
            r_bohr: float,
            s_scf: float = scf_tol,
            s_mp2: float = mp2_tol,
        ) -> tuple[MolecularSystem, RIIntegrals]:
            sys = MolecularSystem.from_positions(
                ["H", "H"],
                np.array([[0.0, 0.0, 0.0], [0.0, 0.0, r_bohr]], dtype=np.float64),
                unit="bohr",
            )
            orb = load_basis(sys, "sto-3g")
            aux_scf = load_basis(sys, "sto-3g")
            aux_mp2 = load_basis(sys, "def2-svp-jkfit")
            e3_scf = compute_eri_3c_tensor(orb, aux_scf)
            if s_scf > 0.0:
                apply_eri_3c_schwarz_mask(e3_scf, orb, aux_scf, schwarz_tol=s_scf, in_place=True)
            e3_mp2 = compute_eri_3c_tensor(orb, aux_mp2)
            if s_mp2 > 0.0:
                apply_eri_3c_schwarz_mask(e3_mp2, orb, aux_mp2, schwarz_tol=s_mp2, in_place=True)
            b_scf = build_ri_b_tensor(compute_eri_2c_matrix(aux_scf), e3_scf)
            b_mp2 = build_ri_b_tensor(compute_eri_2c_matrix(aux_mp2), e3_mp2)
            ri = RIIntegrals(
                overlap=compute_overlap_matrix(orb),
                kinetic=compute_kinetic_matrix(orb),
                nuclear=compute_nuclear_matrix(sys.atomic_numbers, sys.positions_bohr, orb),
                b_tensor=b_scf,
                b_tensor_mp2=b_mp2,
                nuclear_repulsion_energy=sys.nuclear_repulsion_energy,
                n_electrons=sys.n_electrons,
                eri_precision="fp32",
                eri_schwarz_tol=s_scf,
                eri_schwarz_tol_mp2=s_mp2,
            )
            return sys, ri

        s0, sp_ri0 = make_split_ri(r0)
        _, sp_rip = make_split_ri(r0 + h)
        _, sp_rim = make_split_ri(r0 - h)
        fd_split = (
            run_rimp2(run_rhf(sp_rip, config=_TIGHT_RHF_CFG), sp_rip).total_energy
            - run_rimp2(run_rhf(sp_rim, config=_TIGHT_RHF_CFG), sp_rim).total_energy
        ) / (2.0 * h)
        g_split = run_rimp2_gradient(
            s0,
            "sto-3g",
            aux_basis="sto-3g",
            aux_basis_mp2="def2-svp-jkfit",
            integrals=sp_ri0,
            rhf_config=_TIGHT_RHF_CFG,
            backend="cpu",
        )
        assert g_split.cphf_converged
        assert abs(g_split.gradient[1, 2] - fd_split) < 1e-7


def test_p1_2_compute_eri_3c_for_grad_forwards_resolved_schwarz_tol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All compute_eri_3c_for_grad calls forward resolved SCF/MP2 Schwarz tolerances."""

    import mlx_atomistic.qc.excited_grad as _excited_grad_mod

    h2 = MolecularSystem.from_positions(
        ["H", "H"],
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=np.float64),
        unit="bohr",
    )
    ri_fine = _build_schwarz_screened_ri(h2, "sto-3g", "sto-3g", schwarz_tol=1e-14)
    rhf_fine = run_rhf(ri_fine, config=_TIGHT_RHF_CFG)

    seen_tols: list[float] = []
    orig_grad_fn = _grad_mod.compute_eri_3c_for_grad
    orig_ex_fn = _excited_grad_mod.compute_eri_3c_for_grad

    def _spy_grad(*args, **kwargs):
        seen_tols.append(float(kwargs["schwarz_tol"]))
        return orig_grad_fn(*args, **kwargs)

    def _spy_ex(*args, **kwargs):
        seen_tols.append(float(kwargs["schwarz_tol"]))
        return orig_ex_fn(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_grad_mod, "compute_eri_3c_for_grad", _spy_grad)
        patch.setattr(_excited_grad_mod, "compute_eri_3c_for_grad", _spy_ex)

        # Case 1: prebuilt RHF with finer eri_schwarz_tol=1e-14 and integrals=None
        # must forward 1e-14 (not default 1e-12) to compute_eri_3c_for_grad.
        run_rhf_gradient(
            h2,
            "sto-3g",
            aux_basis="sto-3g",
            rhf_result=rhf_fine,
            rhf_config=_TIGHT_RHF_CFG,
            backend="cpu",
        )
        assert seen_tols and all(t == pytest.approx(1e-14) for t in seen_tols)

        seen_tols.clear()
        run_ri_cis_gradient(
            h2,
            "sto-3g",
            aux_basis="sto-3g",
            state_index=1,
            spin_state="singlet",
            rhf_result=rhf_fine,
            rhf_config=_TIGHT_RHF_CFG,
            backend="cpu",
        )
        assert seen_tols and all(t == pytest.approx(1e-14) for t in seen_tols)

        # Case 2: unscreened prebuilt integrals (eri_schwarz_tol=0.0) with dropped
        # auxiliary eigenvalue (has_dropped=True) and caller schwarz_tol=4.0 must
        # forward 0.0 (not 4.0) to compute_eri_3c_for_grad.
        seen_tols.clear()
        orb = load_basis(h2, "sto-3g")
        aux_base = load_basis(h2, "sto-3g")
        aux_dup = BasisSet(
            name="sto-3g-dup",
            role="jkfit",
            spherical=aux_base.spherical,
            shells=aux_base.shells + (aux_base.shells[0],),
            n_ao=aux_base.n_ao + aux_base.shells[0].n_functions,
            max_l=aux_base.max_l,
        )
        ri_dup = build_ri_integrals(
            h2,
            orb,
            aux_basis=aux_dup,
            lindep=1e-8,
            eri_backend="cpu",
        )
        assert ri_dup.eri_schwarz_tol == 0.0
        assert ri_dup.b_tensor.shape[0] < aux_dup.n_ao
        run_rhf_gradient(
            h2,
            orb,
            aux_basis=aux_dup,
            integrals=ri_dup,
            lindep=1e-8,
            schwarz_tol=4.0,
            rhf_config=_TIGHT_RHF_CFG,
            backend="cpu",
        )
        assert seen_tols and all(t == 0.0 for t in seen_tols)

        seen_tols.clear()
        run_ri_cis_gradient(
            h2,
            orb,
            aux_basis=aux_dup,
            state_index=1,
            spin_state="singlet",
            integrals=ri_dup,
            lindep=1e-8,
            schwarz_tol=4.0,
            rhf_config=_TIGHT_RHF_CFG,
            backend="cpu",
        )
        assert seen_tols and all(t == 0.0 for t in seen_tols)
