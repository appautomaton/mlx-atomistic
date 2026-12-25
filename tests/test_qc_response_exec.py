"""Focused CPU structural and numerical tests for scoped RI response execution."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

import mlx_atomistic.qc.mol_tda_grad as mol_tda_grad
from mlx_atomistic.qc._response_exec import RICPUResponseExecutor
from mlx_atomistic.qc.basis import load_basis
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.mol_grids import build_molecular_grid
from mlx_atomistic.qc.mol_ks import RKSConfig, build_ri_b_lr_tensor, run_rks
from mlx_atomistic.qc.mol_tda_grad import (
    _build_tda_r_response_ao,
    _ks_fock_response_ao,
    _solve_cpks_zvector,
    run_ri_tda_gradient,
)
from mlx_atomistic.qc.mol_tddft import run_ri_tda
from mlx_atomistic.qc.mol_xc import resolve_functional
from mlx_atomistic.qc.molecule import MolecularSystem


def _einsum_reference(
    b_scf: np.ndarray,
    b_lr: np.ndarray | None,
    matrix_ao: np.ndarray,
    *,
    symmetric: bool,
    c_j: float = 0.0,
    c_k: float = 0.0,
    c_klr: float = 0.0,
) -> np.ndarray:
    """Direct unchunked float64 einsum reference for RI Coulomb and exchange."""

    m_sym = 0.5 * (matrix_ao + matrix_ao.T)
    m_exch = m_sym if symmetric else matrix_ao
    out = np.zeros_like(m_sym, dtype=np.float64)
    if c_j != 0.0 and b_scf.shape[0] > 0:
        j_raw = np.einsum("puv,uv,pab->ab", b_scf, m_sym, b_scf, optimize=True)
        out += c_j * (0.5 * (j_raw + j_raw.T))
    if c_k != 0.0 and b_scf.shape[0] > 0:
        out += c_k * np.einsum("pua,ab,pbv->uv", b_scf, m_exch, b_scf, optimize=True)
    if c_klr != 0.0 and b_lr is not None and b_lr.shape[0] > 0:
        out += c_klr * np.einsum("pua,ab,pbv->uv", b_lr, m_exch, b_lr, optimize=True)
    if symmetric:
        out = 0.5 * (out + out.T)
    return out


def _sym_ri_tensor(rng: np.random.Generator, n_aux: int, n_ao: int) -> np.ndarray:
    raw = rng.standard_normal((n_aux, n_ao, n_ao))
    return np.ascontiguousarray(0.5 * (raw + raw.transpose(0, 2, 1)), dtype=np.float64)


def test_nonsymmetric_identity_exchange_counterexample() -> None:
    """Verify nonsymmetric TDA exchange preserves R while symmetric action averages it."""

    b_ident = np.eye(2, dtype=np.float64)[None, :, :]
    r_trans = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)

    with RICPUResponseExecutor(b_ident) as op:
        k_general = op.apply(r_trans, symmetric=False, c_k=1.0)
        k_symmetric = op.apply(r_trans, symmetric=True, c_k=1.0)

        np.testing.assert_array_equal(k_general, r_trans)
        np.testing.assert_array_equal(
            k_symmetric,
            np.array([[0.0, 0.5], [0.5, 0.0]], dtype=np.float64),
        )

        # Antisymmetric R has vanishing symmetric part, so Coulomb skips while K(R) = R.
        r_anti = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)
        before_j = op.telemetry.j_contractions
        out_anti = op.apply(r_anti, symmetric=False, c_j=2.0, c_k=-1.0)
        np.testing.assert_array_equal(out_anti, -r_anti)
        assert op.telemetry.j_contractions == before_j


def test_full_slab_plus_tail_single_pass_reuse_and_parity() -> None:
    """Check full-block + tail streaming, single-pass J+K fusion, and CAM-B3LYP weights."""

    rng = np.random.default_rng(20261225)
    n_ao = 4
    ao_bytes = 8 * n_ao * n_ao  # 128 bytes
    # n_aux = 5 and n_aux_lr = 7 with p_max = 2 give [2, 2, 1] and [2, 2, 2, 1] slabs.
    b_scf = _sym_ri_tensor(rng, 5, n_ao)
    b_lr = _sym_ri_tensor(rng, 7, n_ao)

    # 4 fixed AO matrices (512 B) + 2 * (128 + 8) B = 784 B forces slab width 2.
    budget = 4 * ao_bytes + 2 * (ao_bytes + 8)
    alpha, beta = 0.19, 0.46  # CAM-B3LYP local weights

    m1 = rng.standard_normal((n_ao, n_ao))
    m2 = rng.standard_normal((n_ao, n_ao))

    with RICPUResponseExecutor(b_scf, b_lr, workspace_budget_bytes=budget) as op:
        tel0 = op.telemetry
        assert tel0.scf_is_resident is True
        assert tel0.lr_is_resident is True
        assert tel0.scf_slab_size == 2
        assert tel0.lr_slab_size == 2
        assert tel0.allocated_channels == ()

        # Action 1: symmetric CPKS response J - 0.5*alpha*K - 0.5*beta*K_lr.
        out_sym1 = op.apply(
            m1,
            symmetric=True,
            c_j=1.0,
            c_k=-0.5 * alpha,
            c_klr=-0.5 * beta,
        )
        ref_sym1 = _einsum_reference(
            b_scf,
            b_lr,
            m1,
            symmetric=True,
            c_j=1.0,
            c_k=-0.5 * alpha,
            c_klr=-0.5 * beta,
        )
        np.testing.assert_allclose(out_sym1, ref_sym1, rtol=1e-14, atol=1e-13)
        np.testing.assert_array_equal(out_sym1, out_sym1.T)

        tel1 = op.telemetry
        # 5 aux functions at slab_size=2 takes 3 visits (2 full + 1 tail), shared by J and K.
        assert tel1.scf_slab_visits == 3
        assert tel1.j_contractions == 3
        assert tel1.k_contractions == 3
        # 7 LR aux functions at slab_size=2 takes 4 visits (3 full + 1 tail).
        assert tel1.lr_slab_visits == 4
        assert tel1.klr_contractions == 4
        assert tel1.repack_bytes == 0
        assert tel1.peak_live_bytes <= budget
        owned_after_first = op.live_owned_bytes

        # Action 2: nonsymmetric singlet TDA response 2*J(R_sym) - alpha*K(R) - beta*K_lr(R).
        out_gen2 = op.apply(
            m2,
            symmetric=False,
            c_j=2.0,
            c_k=-alpha,
            c_klr=-beta,
        )
        ref_gen2 = _einsum_reference(
            b_scf,
            b_lr,
            m2,
            symmetric=False,
            c_j=2.0,
            c_k=-alpha,
            c_klr=-beta,
        )
        np.testing.assert_allclose(out_gen2, ref_gen2, rtol=1e-14, atol=1e-13)
        assert not np.allclose(out_gen2, out_gen2.T)

        tel2 = op.telemetry
        assert tel2.action_count == 2
        assert tel2.scf_slab_visits == 6
        assert tel2.lr_slab_visits == 8
        assert tel2.repack_bytes == 0
        assert op.live_owned_bytes == owned_after_first
        assert tel2.peak_live_bytes <= budget

    assert op.is_closed is True
    assert op.live_owned_bytes == 0
    assert op.telemetry.live_owned_bytes == 0

    # Also verify non-AO-symmetric synthetic B tensors and Fortran-strided streamed slabs.
    b_nonsym = np.asfortranarray(rng.standard_normal((5, n_ao, n_ao)))
    # Non-AO-symmetric (2 words/p) + streamed repack (1 word/p) + 8 B/p for p_max = 2.
    stream_budget = 4 * ao_bytes + 2 * (3 * ao_bytes + 8)
    with RICPUResponseExecutor(b_nonsym, workspace_budget_bytes=stream_budget) as stream_op:
        assert stream_op.telemetry.scf_is_resident is False
        assert stream_op.telemetry.scf_slab_size == 2
        got_ns = stream_op.apply(m2, symmetric=False, c_j=0.7, c_k=-0.4)
        ref_ns = _einsum_reference(
            np.ascontiguousarray(b_nonsym, dtype=np.float64),
            None,
            m2,
            symmetric=False,
            c_j=0.7,
            c_k=-0.4,
        )
        np.testing.assert_allclose(got_ns, ref_ns, rtol=1e-14, atol=1e-13)
        assert stream_op.telemetry.repack_bytes == 5 * ao_bytes
        assert stream_op.telemetry.peak_live_bytes <= stream_budget


def test_zero_weight_skip_and_lazy_channel_materialization() -> None:
    """Verify zero-weight channels neither traverse slabs nor allocate scratch."""

    rng = np.random.default_rng(77)
    b_scf = _sym_ri_tensor(rng, 6, 4)
    b_lr = _sym_ri_tensor(rng, 5, 4)
    m_mat = rng.standard_normal((4, 4))

    # 1. All-zero weights: zero slab visits and zero channel allocations.
    with RICPUResponseExecutor(b_scf, b_lr) as op_zero:
        res0 = op_zero.apply(m_mat, symmetric=True, c_j=0.0, c_k=0.0, c_klr=0.0)
        assert np.array_equal(res0, np.zeros((4, 4)))
        assert op_zero.telemetry.scf_slab_visits == 0
        assert op_zero.telemetry.lr_slab_visits == 0
        assert op_zero.telemetry.allocated_channels == ()
        assert op_zero.live_owned_bytes == 0

    # 2. Semilocal Coulomb-only (c_k = c_klr = 0): exchange scratch is never materialized.
    with RICPUResponseExecutor(b_scf, b_lr) as op_j:
        res_j = op_j.apply(m_mat, symmetric=True, c_j=1.0, c_k=0.0, c_klr=0.0)
        ref_j = _einsum_reference(
            b_scf, b_lr, m_mat, symmetric=True, c_j=1.0, c_k=0.0, c_klr=0.0
        )
        np.testing.assert_allclose(res_j, ref_j, rtol=0.0, atol=1e-14)
        assert op_j.telemetry.allocated_channels == ("coulomb",)
        assert op_j.telemetry.k_contractions == 0
        assert op_j.telemetry.klr_contractions == 0
        assert op_j.telemetry.lr_slab_visits == 0
        # Only _m_sym_buf (128 B) + _stage_ao (128 B) + _v_buf (48 B) = 304 B owned.
        assert op_j.live_owned_bytes == 2 * (8 * 16) + 8 * 6

    # 3. Triplet exchange-only (c_j = 0, symmetric=False): Coulomb scratch never materialized.
    with RICPUResponseExecutor(b_scf, b_lr) as op_k:
        res_k = op_k.apply(m_mat, symmetric=False, c_j=0.0, c_k=-1.0, c_klr=0.0)
        ref_k = _einsum_reference(
            b_scf, b_lr, m_mat, symmetric=False, c_j=0.0, c_k=-1.0, c_klr=0.0
        )
        np.testing.assert_allclose(res_k, ref_k, rtol=0.0, atol=1e-14)
        assert op_k.telemetry.allocated_channels == ("exchange",)
        assert op_k.telemetry.j_contractions == 0
        assert op_k.telemetry.lr_slab_visits == 0


def test_budget_enforcement_and_deterministic_cleanup() -> None:
    """Verify explicit failure before exceeding budget and cleanup on normal or error exit."""

    rng = np.random.default_rng(19)
    n_ao = 3
    ao_bytes = 8 * n_ao * n_ao  # 72 bytes
    b_scf = _sym_ri_tensor(rng, 4, n_ao)
    min_budget = 4 * ao_bytes + (ao_bytes + 8)  # 288 + 80 = 368 bytes

    with pytest.raises(ValueError, match="below minimum simultaneous working set"):
        RICPUResponseExecutor(b_scf, workspace_budget_bytes=min_budget - 1)

    m_contig = rng.standard_normal((n_ao, n_ao))
    m_f32_T = m_contig.astype(np.float32).T

    with RICPUResponseExecutor(b_scf, workspace_budget_bytes=min_budget) as op:
        assert op.telemetry.scf_slab_size == 1
        _ = op.apply(m_contig, symmetric=True, c_j=1.0, c_k=-0.25)
        # Non-contiguous float32 general perturbation exercises _m_gen_buf inside exact budget.
        _ = op.apply(m_f32_T, symmetric=False, c_j=1.0, c_k=-0.5)
        assert op.telemetry.peak_live_bytes == min_budget

        # Warm scratch must not grow across repeated iterations.
        tracemalloc.start()
        try:
            base_cur, _ = tracemalloc.get_traced_memory()
            for _ in range(8):
                out = op.apply(m_contig, symmetric=True, c_j=1.0, c_k=-0.25)
                del out
            after_cur, _ = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert after_cur - base_cur <= 256

    # Cleanup on exception inside context manager and rejection after close.
    with (
        pytest.raises(ValueError, match="c_klr is nonzero"),
        RICPUResponseExecutor(b_scf) as err_op,
    ):
        _ = err_op.apply(m_contig, symmetric=True, c_j=1.0)
        assert err_op.live_owned_bytes > 0
        _ = err_op.apply(m_contig, symmetric=True, c_klr=0.5)
    assert err_op.is_closed is True
    assert err_op.live_owned_bytes == 0

    with pytest.raises(RuntimeError, match="closed"):
        err_op.apply(m_contig, symmetric=True, c_j=1.0)
    with pytest.raises(RuntimeError, match="closed"), err_op:
        pass


def test_mol_tda_grad_cpu_cpks_reuses_single_scoped_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify run_ri_tda_gradient on CPU reuses one scoped executor and matches FD forces."""

    h2o = MolecularSystem.from_positions(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.0, 1.43, 1.11], [0.0, -1.43, 1.11]],
        unit="bohr",
    )
    created: list[RICPUResponseExecutor] = []
    real_cls = RICPUResponseExecutor

    def _recording_executor(*args: object, **kwargs: object) -> RICPUResponseExecutor:
        inst = real_cls(*args, **kwargs)  # type: ignore[arg-type]
        created.append(inst)
        return inst

    monkeypatch.setattr(mol_tda_grad, "RICPUResponseExecutor", _recording_executor)

    # 1. Semilocal PBE: one executor across h_r, g_p_unrel, CPKS Krylov loop, and g_p_rel_tot.
    res_pbe = run_ri_tda_gradient(
        h2o,
        "sto-3g",
        functional="pbe",
        state_index=1,
        spin_state="singlet",
        grid_level="coarse",
        backend="cpu",
        grid_backend="cpu",
    )
    assert res_pbe.cpks_converged is True
    assert len(created) == 1
    pbe_exec = created[0]
    assert pbe_exec.is_closed is True
    assert pbe_exec.live_owned_bytes == 0
    assert pbe_exec.telemetry.allocated_channels == ("coulomb",)
    assert pbe_exec.telemetry.k_contractions == 0
    assert pbe_exec.telemetry.klr_contractions == 0
    assert pbe_exec.telemetry.action_count == 3 + res_pbe.cpks_iterations

    # 2. Range-separated CAM-B3LYP with supplied tda_result: one executor, single-pass J+K,
    # and analytical gradient matching central finite differences.
    created.clear()
    spec_cam = resolve_functional("cam-b3lyp")
    grid = build_molecular_grid(h2o, level="coarse")
    orb_b = load_basis(h2o, "sto-3g")
    aux_b = load_basis(h2o, "def2-svp-jkfit")
    ints = build_ri_integrals(h2o, orb_b, aux_basis=aux_b)
    b_lr = build_ri_b_lr_tensor(orb_b, aux_b, spec_cam.range_sep_omega_bohr_inv)
    rks_cfg = RKSConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10, backend="cpu")
    rks = run_rks(ints, orb_b, grid, functional=spec_cam, b_tensor_lr=b_lr, config=rks_cfg)
    tda = run_ri_tda(
        rks,
        ints,
        system=h2o,
        basis=orb_b,
        grid=grid,
        functional=spec_cam,
        b_lr_tensor=b_lr,
        n_roots=2,
        spin_state="singlet",
        tol=1e-10,
        backend="cpu",
        grid_backend="cpu",
    )
    res_cam = run_ri_tda_gradient(
        h2o,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        functional=spec_cam,
        state_index=1,
        spin_state="singlet",
        grid=grid,
        integrals=ints,
        rks_result=rks,
        tda_result=tda,
        backend="cpu",
        grid_backend="cpu",
    )
    assert res_cam.cpks_converged is True
    assert len(created) == 1
    cam_exec = created[0]
    assert cam_exec.is_closed is True
    assert cam_exec.live_owned_bytes == 0
    tel_cam = cam_exec.telemetry
    # Every singlet CAM-B3LYP action runs J + K + K_lr in one b_scf pass.
    assert tel_cam.scf_slab_visits == tel_cam.j_contractions == tel_cam.k_contractions
    assert tel_cam.lr_slab_visits == tel_cam.klr_contractions
    assert tel_cam.repack_bytes == 0

    # Standalone helper entrypoints also remain functional when cpu_ri_exec is omitted.
    rng = np.random.default_rng(5)
    m_probe = rng.standard_normal((ints.n_ao, ints.n_ao))
    g_direct = _ks_fock_response_ao(
        ints.b_tensor,
        b_lr,
        None,
        m_probe,
        hf_exchange_alpha=spec_cam.hf_exchange_alpha,
        lr_exchange_beta=spec_cam.lr_exchange_beta,
        backend="cpu",
    )
    np.testing.assert_allclose(
        g_direct,
        _einsum_reference(
            ints.b_tensor,
            b_lr,
            m_probe,
            symmetric=True,
            c_j=1.0,
            c_k=-0.5 * spec_cam.hf_exchange_alpha,
            c_klr=-0.5 * spec_cam.lr_exchange_beta,
        ),
        rtol=0.0,
        atol=1e-13,
    )
    h_direct = _build_tda_r_response_ao(
        ints.b_tensor,
        b_lr,
        None,
        m_probe,
        delta_s=1.0,
        hf_exchange_alpha=spec_cam.hf_exchange_alpha,
        lr_exchange_beta=spec_cam.lr_exchange_beta,
        backend="cpu",
    )
    np.testing.assert_allclose(
        h_direct,
        _einsum_reference(
            ints.b_tensor,
            b_lr,
            m_probe,
            symmetric=False,
            c_j=2.0,
            c_k=-spec_cam.hf_exchange_alpha,
            c_klr=-spec_cam.lr_exchange_beta,
        ),
        rtol=0.0,
        atol=1e-13,
    )
    n_occ = rks.n_occ
    c_occ = np.ascontiguousarray(rks.mo_coefficients[:, :n_occ])
    c_vir = np.ascontiguousarray(rks.mo_coefficients[:, n_occ:])
    lag = rng.standard_normal((c_vir.shape[1], n_occ)) * 1e-2
    z_sol, z_conv, z_it, z_res = _solve_cpks_zvector(
        ints.b_tensor,
        b_lr,
        None,
        c_occ,
        c_vir,
        rks.orbital_energies[:n_occ],
        rks.orbital_energies[n_occ:],
        lag,
        hf_exchange_alpha=spec_cam.hf_exchange_alpha,
        lr_exchange_beta=spec_cam.lr_exchange_beta,
        tol=1e-11,
        max_iter=80,
        backend="cpu",
        use_fp32=False,
    )
    assert z_conv is True and z_it >= 1 and z_res <= 1e-11
    assert z_sol.shape == lag.shape

    # Central finite-difference check on O z-coordinate for CAM-B3LYP S1 total energy.
    step = 1e-4
    energies_pm: list[float] = []
    for sign in (-1.0, 1.0):
        pos = h2o.positions_bohr.copy()
        pos[0, 2] += sign * step
        mol_p = MolecularSystem.from_positions(["O", "H", "H"], pos, unit="bohr")
        grid_p = build_molecular_grid(mol_p, level="coarse")
        orb_p = load_basis(mol_p, "sto-3g")
        aux_p = load_basis(mol_p, "def2-svp-jkfit")
        ints_p = build_ri_integrals(mol_p, orb_p, aux_basis=aux_p)
        blr_p = build_ri_b_lr_tensor(orb_p, aux_p, spec_cam.range_sep_omega_bohr_inv)
        rks_p = run_rks(
            ints_p, orb_p, grid_p, functional=spec_cam, b_tensor_lr=blr_p, config=rks_cfg
        )
        tda_p = run_ri_tda(
            rks_p,
            ints_p,
            system=mol_p,
            basis=orb_p,
            grid=grid_p,
            functional=spec_cam,
            b_lr_tensor=blr_p,
            n_roots=2,
            spin_state="singlet",
            tol=1e-11,
            backend="cpu",
            grid_backend="cpu",
        )
        energies_pm.append(float(rks_p.total_energy + tda_p.excitation_energies[0]))
    fd_oz = (energies_pm[1] - energies_pm[0]) / (2.0 * step)
    assert abs(float(res_cam.gradient[0, 2]) - fd_oz) <= 5e-6
