"""Focused CPU and Metal FP32 tests for scoped RI response execution."""

from __future__ import annotations

import ast
import inspect
import tracemalloc
from collections import Counter
from collections.abc import Callable
from functools import partial

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.qc._response_exec as response_exec
import mlx_atomistic.qc._ump2_metal as ump2_metal
import mlx_atomistic.qc.mol_tda_grad as mol_tda_grad
from mlx_atomistic.qc._response_exec import (
    RICPUResponseExecutor,
    RIMetalFP32ResponseExecutor,
)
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


def test_metal_executor_guards_and_supplied_tda_cpu_validation_lifetime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Metal guardrails, no raw TF32 matmul, and closed CPU validator before Metal init."""

    # Static check: _response_exec must never call raw TF32 MLX products or @ inside GPU blocks.
    forbidden = {"matmul", "tensordot", "einsum", "inner", "addmm"}
    tree = ast.parse(inspect.getsource(response_exec))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and ast.unparse(node.value) == "mx":
            assert node.attr not in forbidden, f"mx.{node.attr} at line {node.lineno}"
        if isinstance(node, ast.With) and any(
            ast.unparse(item.context_expr) == "mx.stream(mx.gpu)" for item in node.items
        ):
            for inner in ast.walk(node):
                assert not isinstance(inner, ast.MatMult)

    # Telemetry backend tag on CPU executor.
    b_tiny = np.eye(3, dtype=np.float64)[None, :, :]
    with RICPUResponseExecutor(b_tiny) as cpu_op:
        assert cpu_op.telemetry.backend_used == "cpu"

    # Unavailable Metal fails explicitly before modifying cache limits.
    cache_calls: list[int] = []
    monkeypatch.setattr(response_exec.mx, "set_cache_limit", lambda val: cache_calls.append(val))
    monkeypatch.setattr(response_exec.mx.metal, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="Metal GPU"):
        RIMetalFP32ResponseExecutor(b_tiny)
    assert cache_calls == []

    # Under-budget Metal init fails before modifying cache limits.
    monkeypatch.setattr(response_exec.mx.metal, "is_available", lambda: True)
    n_ao_t = 3
    ao_f32_t = 4 * n_ao_t * n_ao_t
    min_stream_req = 36 * n_ao_t * n_ao_t + (4 * ao_f32_t + 8)
    with pytest.raises(ValueError, match="below minimum simultaneous working set"):
        RIMetalFP32ResponseExecutor(b_tiny, workspace_budget_bytes=min_stream_req - 1)
    assert cache_calls == []

    # Supplied tda_result on resolved_backend='mlx_fp32' closes check_cpu_exec before Metal init.
    h2o = MolecularSystem.from_positions(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.0, 1.43, 1.11], [0.0, -1.43, 1.11]],
        unit="bohr",
    )
    spec_cam = resolve_functional("cam-b3lyp")
    grid = build_molecular_grid(h2o, level="coarse", n_radial=10, angular_degree=7)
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

    real_cpu_cls = RICPUResponseExecutor
    cpu_created: list[RICPUResponseExecutor] = []
    metal_created: list[object] = []
    cpu_state_at_metal_init: list[tuple[bool, int]] = []
    cpu_state_at_cpks_start: list[tuple[bool, int]] = []
    cpks_metal_refs: list[object] = []

    def _recording_cpu(*args: object, **kwargs: object) -> RICPUResponseExecutor:
        inst = real_cpu_cls(*args, **kwargs)  # type: ignore[arg-type]
        cpu_created.append(inst)
        return inst

    class _FakeMetalExecutor:
        def __init__(
            self,
            b_scf: np.ndarray,
            b_lr_arg: np.ndarray | None = None,
        ) -> None:
            cpu_state_at_metal_init.extend(
                (ex.is_closed, ex.live_owned_bytes) for ex in cpu_created
            )
            self._delegate = real_cpu_cls(b_scf, b_lr_arg)
            self.is_closed = False
            self.apply_count = 0
            metal_created.append(self)

        def __enter__(self) -> _FakeMetalExecutor:
            return self

        def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
            self.close()

        def close(self) -> None:
            self._delegate.close()
            self.is_closed = True

        def apply(self, *args: object, **kwargs: object) -> np.ndarray:
            self.apply_count += 1
            return self._delegate.apply(*args, **kwargs)  # type: ignore[arg-type]

    real_cpks = mol_tda_grad._solve_cpks_zvector

    def _spy_cpks(*args: object, **kwargs: object) -> tuple[np.ndarray, bool, int, float]:
        cpu_state_at_cpks_start.extend(
            (ex.is_closed, ex.live_owned_bytes) for ex in cpu_created
        )
        cpks_metal_refs.append(kwargs.get("metal_ri_exec"))
        return real_cpks(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(mol_tda_grad, "resolve_tda_grad_backend", lambda *a, **k: "mlx_fp32")
    monkeypatch.setattr(mol_tda_grad, "RICPUResponseExecutor", _recording_cpu)
    monkeypatch.setattr(mol_tda_grad, "RIMetalFP32ResponseExecutor", _FakeMetalExecutor)
    monkeypatch.setattr(mol_tda_grad, "_solve_cpks_zvector", _spy_cpks)

    res = run_ri_tda_gradient(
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
        backend="mlx_fp32",
        grid_backend="cpu",
    )

    assert res.backend_used == "mlx_fp32"
    assert res.grid_backend_used == "cpu"
    assert res.cpks_converged is True
    assert len(cpu_created) == 1
    assert cpu_created[0].is_closed is True
    assert cpu_created[0].live_owned_bytes == 0
    assert cpu_state_at_metal_init == [(True, 0)]
    assert cpu_state_at_cpks_start == [(True, 0)]
    assert len(metal_created) == 1
    fake_metal = metal_created[0]
    assert cpks_metal_refs == [fake_metal]
    assert fake_metal.is_closed is True  # type: ignore[attr-defined]
    assert fake_metal.apply_count == 3 + res.cpks_iterations  # type: ignore[attr-defined]


def test_padded_exchange_budget_counts_whole_operand_copies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check padded slab budgets by arithmetic only, without any Metal allocation.

    The expected bytes list each FP32 array of both products by shape.
    """

    slab_bytes = partial(response_exec._exchange_slab_bytes, mpp=True)
    # 65 AOs, 1 auxiliary, first product: 2 (65, 65), 2 (128, 65) copies, 1 (128, 128).
    assert slab_bytes(65, 1) == 4 * (2 * 65 * 65 + 2 * 128 * 65 + 128 * 128)
    # 260 AOs, 62 auxiliaries, second product: 2 (16120, 260), 2 (384, 16120) copies and
    # the part of the (384, 384) result beyond (260, 260).
    assert slab_bytes(260, 62) == 4 * (2 * 16120 * 260 + 2 * 384 * 16120 + 384**2 - 260**2)
    # 64 AOs need no padding, but 3 * 64 rows pad to 256 and 4 * 64 rows do not.
    assert slab_bytes(64, 3) == 4 * (2 * 192 * 64 + 256 * 64 + 64 * 64 + 256 * 64)
    assert slab_bytes(64, 4) == 4 * (2 * 256 * 64 + 64 * 64 + 256 * 64)

    # The 64 MiB slab cap used to admit 62 streamed auxiliaries for 260 AOs. With the host
    # stage and the Coulomb vectors, 41 fit and 42 do not.
    largest = partial(response_exec._largest_slab_size, mpp=True)
    cap = 64 << 20
    assert largest(260, 1313, 0, cap, streamed=True) == 41
    assert slab_bytes(260, 41) + 41 * (4 * 260 * 260 + 8) <= cap
    assert slab_bytes(260, 42) + 42 * (4 * 260 * 260 + 8) > cap

    # A tail of 3 needs more than the full slab of 4, in either channel.
    avail = slab_bytes(64, 4) + 4 * 8
    assert largest(64, 8, 0, avail, streamed=False) == 4
    assert largest(64, 7, 0, avail, streamed=False) == 2
    assert largest(64, 8, 7, avail, streamed=False) == 2

    # The constructor rejects one byte less than the smallest 65 AO working set. It reserves two
    # 16 KiB pages for each of eight live arrays and for the kernel constants.
    monkeypatch.setattr(response_exec, "_exchange_uses_mpp", lambda _n_ao: True)
    monkeypatch.setattr(response_exec.mx, "set_cache_limit", lambda _limit: 0)
    monkeypatch.setattr(response_exec.mx.metal, "is_available", lambda: True)
    b_one = np.zeros((1, 65, 65))
    minimum = 36 * 65 * 65 + slab_bytes(65, 1) + 4 * 65 * 65 + 8 + 9 * 2 * 16_384
    with pytest.raises(ValueError, match="below minimum simultaneous working set"):
        RIMetalFP32ResponseExecutor(b_one, workspace_budget_bytes=minimum - 1)
    with RIMetalFP32ResponseExecutor(b_one, workspace_budget_bytes=minimum) as op:
        assert op.telemetry.scf_slab_size == 1

    # Without the MPP kernel nothing is padded.
    assert slab_bytes(260, 62, mpp=False) == 3 * 62 * 4 * 260 * 260


@pytest.mark.gpu
def test_metal_padded_exchange_stays_inside_budget(
    monkeypatch: pytest.MonkeyPatch, record_property: Callable[[str, object], None]
) -> None:
    """Measure real memory of padded full and tail slabs with mixed residency.

    The check covers live Metal buffers and the host arrays of the executor. The
    process-global MLX buffer cache is outside it.
    """

    if not (mx.metal.is_available() and response_exec._exchange_uses_mpp(65)):
        pytest.skip("the padded MPP route needs both exact FP32 Metal 4 tile shapes")

    rng = np.random.default_rng(65)
    n_ao, n_aux, n_aux_lr = 65, 23, 71
    b_scf = 0.25 * _sym_ri_tensor(rng, n_aux, n_ao)
    b_lr = 0.25 * _sym_ri_tensor(rng, n_aux_lr, n_ao)
    matrix = rng.standard_normal((n_ao, n_ao))
    weights = {"c_j": 1.0, "c_k": -0.19, "c_klr": -0.46}
    with RICPUResponseExecutor(b_scf, b_lr) as cpu_op:
        reference = {sym: cpu_op.apply(matrix, symmetric=sym, **weights) for sym in (True, False)}

    routes: Counter[tuple[tuple[int, ...], tuple[int, ...]]] = Counter()
    real_kernel = ump2_metal._mpp_fp32_kernel

    def _spy_kernel(rows_per_group: int):
        kernel = real_kernel(rows_per_group)

        def _call(**kwargs):
            lhs, rhs, _dims = kwargs["inputs"]
            routes[(tuple(lhs.shape), tuple(rhs.shape))] += 1
            return kernel(**kwargs)

        return _call

    monkeypatch.setattr(ump2_metal, "_mpp_fp32_kernel", _spy_kernel)

    # The array payloads of a slab of 16 fill this budget exactly, so page rounding used to
    # push the real memory above it. With the rounding allowance a slab of 13 fits.
    budget = 23 * 16_900 + 36 * 65 * 65 + 1_654_396 + 16 * (16_900 + 8)
    sentinel = 12_345_678
    orig_limit = mx.set_cache_limit(sentinel)
    try:
        mx.clear_cache()
        gpu_start = mx.get_active_memory()
        with RIMetalFP32ResponseExecutor(b_scf, b_lr, workspace_budget_bytes=budget) as op:
            op.apply(matrix, symmetric=False, **weights)
            tel = op.telemetry
            assert (tel.scf_is_resident, tel.lr_is_resident) == (True, False)
            assert (tel.scf_slab_size, tel.lr_slab_size) == (13, 13)
            # SCF runs 13 + 10 and LR runs 5 * 13 + 6. Their 845, 650, and 390 rows pad to 896,
            # 768, and 512.
            assert routes == {
                ((896, 65), (128, 65)): 6,
                ((128, 845), (128, 845)): 6,
                ((768, 65), (128, 65)): 1,
                ((128, 650), (128, 650)): 1,
                ((512, 65), (128, 65)): 1,
                ((128, 390), (128, 390)): 1,
            }

            for symmetric in (True, False):
                mx.reset_peak_memory()
                got = op.apply(matrix, symmetric=symmetric, **weights)
                gpu_peak = mx.get_peak_memory() - gpu_start
                host_arrays = (got, op._m_sym_buf, op._m_f32_stage, op._slab_f32_host)
                measured = gpu_peak + sum(array.nbytes for array in host_arrays)
                atol = 1e-6 * float(np.max(np.abs(reference[symmetric])))
                np.testing.assert_allclose(got, reference[symmetric], rtol=0.0, atol=atol)
                record_property(f"measured_bytes_symmetric_{symmetric}", measured)
                assert measured <= budget
            assert op.telemetry.peak_live_bytes <= budget
        assert mx.set_cache_limit(sentinel) == sentinel
    finally:
        mx.set_cache_limit(orig_limit)


@pytest.mark.gpu
def test_metal_fp32_ri_response_microcheck_resident_stream_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Metal FP32 resident, streaming, sentinel restore, and H2O gradient reuse."""

    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")

    rng = np.random.default_rng(20261225)
    n_ao = 18
    n_aux = 7
    n_aux_lr = 5
    ao_f32 = 4 * n_ao * n_ao
    fixed_bytes = 36 * n_ao * n_ao
    # Scale synthetic B tensors to realistic QC magnitudes so FP32 rounding stays well below 2e-5.
    b_scf = np.ascontiguousarray(0.25 * _sym_ri_tensor(rng, n_aux, n_ao), dtype=np.float64)
    b_lr = np.ascontiguousarray(0.25 * _sym_ri_tensor(rng, n_aux_lr, n_ao), dtype=np.float64)
    m_cpks = rng.standard_normal((n_ao, n_ao))
    r_tda = rng.standard_normal((n_ao, n_ao))
    alpha, beta = 0.19, 0.46

    with RICPUResponseExecutor(b_scf, b_lr) as cpu_op:
        assert cpu_op.telemetry.backend_used == "cpu"
        ref_sym = cpu_op.apply(
            m_cpks,
            symmetric=True,
            c_j=1.0,
            c_k=-0.5 * alpha,
            c_klr=-0.5 * beta,
        )
        ref_nonsym = cpu_op.apply(
            r_tda,
            symmetric=False,
            c_j=2.0,
            c_k=-alpha,
            c_klr=-beta,
        )

    # 1. Resident budget with slab_size=4 ([4, 3] and [4, 1], bp * n_ao = 72 >= 64).
    per_p_res = 3 * ao_f32 + 8
    res_budget = (n_aux + n_aux_lr) * ao_f32 + fixed_bytes + 4 * per_p_res
    with RIMetalFP32ResponseExecutor(
        b_scf, b_lr, workspace_budget_bytes=res_budget
    ) as res_op:
        tel0 = res_op.telemetry
        assert tel0.backend_used == "mlx_fp32"
        assert tel0.scf_is_resident is True
        assert tel0.lr_is_resident is True
        assert tel0.scf_slab_size == 4
        assert tel0.lr_slab_size == 4
        assert tel0.repack_bytes == 0
        assert res_op.live_owned_bytes == 0

        got_sym = res_op.apply(
            m_cpks,
            symmetric=True,
            c_j=1.0,
            c_k=-0.5 * alpha,
            c_klr=-0.5 * beta,
        )
        np.testing.assert_allclose(got_sym, ref_sym, rtol=0.0, atol=2e-5)
        np.testing.assert_array_equal(got_sym, got_sym.T)
        tel1 = res_op.telemetry
        assert tel1.scf_slab_visits == 2
        assert tel1.j_contractions == 2
        assert tel1.k_contractions == 2
        assert tel1.lr_slab_visits == 2
        assert tel1.klr_contractions == 2
        assert tel1.repack_bytes == 4 * (n_aux + n_aux_lr) * n_ao * n_ao
        assert tel1.peak_live_bytes <= res_budget

        got_nonsym = res_op.apply(
            r_tda,
            symmetric=False,
            c_j=2.0,
            c_k=-alpha,
            c_klr=-beta,
        )
        np.testing.assert_allclose(got_nonsym, ref_nonsym, rtol=0.0, atol=2e-5)
        assert not np.allclose(got_nonsym, got_nonsym.T)
        tel2 = res_op.telemetry
        assert tel2.action_count == 2
        assert tel2.scf_slab_visits == 4
        assert tel2.lr_slab_visits == 4
        assert tel2.repack_bytes == tel1.repack_bytes
        assert tel2.peak_live_bytes <= res_budget

    assert res_op.is_closed is True
    assert res_op.live_owned_bytes == 0

    # 2. 2x2 nonsymmetric identity K and lazy zero-weight b_lr skip on Metal.
    b_ident = np.eye(2, dtype=np.float64)[None, :, :]
    b_lr_unused = np.eye(2, dtype=np.float64)[None, :, :]
    r_ident = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    with RIMetalFP32ResponseExecutor(b_ident, b_lr_unused) as id_op:
        k_gen = id_op.apply(r_ident, symmetric=False, c_k=1.0, c_klr=0.0)
        k_sym = id_op.apply(r_ident, symmetric=True, c_k=1.0, c_klr=0.0)
        np.testing.assert_allclose(k_gen, r_ident, rtol=0.0, atol=1e-7)
        np.testing.assert_allclose(
            k_sym,
            np.array([[0.0, 0.5], [0.5, 0.0]], dtype=np.float64),
            rtol=0.0,
            atol=1e-7,
        )
        tel_id = id_op.telemetry
        assert tel_id.lr_slab_visits == 0
        assert tel_id.klr_contractions == 0
        assert tel_id.repack_bytes == 4 * 1 * 2 * 2

    # 3. Forced streaming budget with full + tail (slab_size=4 -> [4,4,4,3] and [4,4,4,1])
    #    plus cache-limit sentinel restoration across normal and exception exits.
    n_aux_s = 15
    n_aux_lr_s = 13
    b_scf_s = np.ascontiguousarray(0.25 * _sym_ri_tensor(rng, n_aux_s, n_ao), dtype=np.float64)
    b_lr_s = np.ascontiguousarray(0.25 * _sym_ri_tensor(rng, n_aux_lr_s, n_ao), dtype=np.float64)
    with RICPUResponseExecutor(b_scf_s, b_lr_s) as cpu_s_op:
        ref_s_sym = cpu_s_op.apply(
            m_cpks,
            symmetric=True,
            c_j=1.0,
            c_k=-0.5 * alpha,
            c_klr=-0.5 * beta,
        )
        ref_s_nonsym = cpu_s_op.apply(
            r_tda,
            symmetric=False,
            c_j=2.0,
            c_k=-alpha,
            c_klr=-beta,
        )

    per_p_stream = 4 * ao_f32 + 8
    stream_budget = fixed_bytes + 4 * per_p_stream
    sentinel = 12_345_678
    orig_limit = mx.set_cache_limit(sentinel)
    try:
        with RIMetalFP32ResponseExecutor(
            b_scf_s, b_lr_s, workspace_budget_bytes=stream_budget
        ) as stream_op:
            tel_s0 = stream_op.telemetry
            assert tel_s0.scf_is_resident is False
            assert tel_s0.lr_is_resident is False
            assert tel_s0.scf_slab_size == 4
            assert tel_s0.lr_slab_size == 4

            got_s_sym = stream_op.apply(
                m_cpks,
                symmetric=True,
                c_j=1.0,
                c_k=-0.5 * alpha,
                c_klr=-0.5 * beta,
            )
            got_s_nonsym = stream_op.apply(
                r_tda,
                symmetric=False,
                c_j=2.0,
                c_k=-alpha,
                c_klr=-beta,
            )
            np.testing.assert_allclose(got_s_sym, ref_s_sym, rtol=0.0, atol=2e-5)
            np.testing.assert_allclose(got_s_nonsym, ref_s_nonsym, rtol=0.0, atol=2e-5)
            tel_s = stream_op.telemetry
            assert tel_s.scf_slab_visits == 8
            assert tel_s.lr_slab_visits == 8
            assert tel_s.peak_live_bytes <= stream_budget

        assert stream_op.is_closed is True
        assert stream_op.live_owned_bytes == 0
        assert mx.set_cache_limit(sentinel) == sentinel

        with (
            pytest.raises(RuntimeError, match="forced failure"),
            RIMetalFP32ResponseExecutor(
                b_scf_s, b_lr_s, workspace_budget_bytes=stream_budget
            ) as err_op,
        ):
            _ = err_op.apply(m_cpks, symmetric=True, c_j=1.0)
            raise RuntimeError("forced failure")
        assert err_op.is_closed is True
        assert err_op.live_owned_bytes == 0
        assert mx.set_cache_limit(sentinel) == sentinel
    finally:
        mx.set_cache_limit(orig_limit)

    # 4. Tiny H2O/sto-3g CAM-B3LYP gradient spy check on Metal with supplied tda_result.
    h2o = MolecularSystem.from_positions(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.0, 1.43, 1.11], [0.0, -1.43, 1.11]],
        unit="bohr",
    )
    spec_cam = resolve_functional("cam-b3lyp")
    grid = build_molecular_grid(h2o, level="coarse", n_radial=10, angular_degree=7)
    orb_b = load_basis(h2o, "sto-3g")
    aux_b = load_basis(h2o, "def2-svp-jkfit")
    ints = build_ri_integrals(h2o, orb_b, aux_basis=aux_b)
    b_lr_h2o = build_ri_b_lr_tensor(orb_b, aux_b, spec_cam.range_sep_omega_bohr_inv)
    rks_cfg = RKSConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10, backend="cpu")
    rks = run_rks(ints, orb_b, grid, functional=spec_cam, b_tensor_lr=b_lr_h2o, config=rks_cfg)
    tda = run_ri_tda(
        rks,
        ints,
        system=h2o,
        basis=orb_b,
        grid=grid,
        functional=spec_cam,
        b_lr_tensor=b_lr_h2o,
        n_roots=2,
        spin_state="singlet",
        tol=1e-10,
        backend="cpu",
        grid_backend="cpu",
    )
    res_cpu = run_ri_tda_gradient(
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

    real_cpu_cls = RICPUResponseExecutor
    real_metal_cls = RIMetalFP32ResponseExecutor
    cpu_created: list[RICPUResponseExecutor] = []
    metal_created: list[RIMetalFP32ResponseExecutor] = []
    cpu_state_at_metal_init: list[tuple[bool, int]] = []

    def _recording_cpu(*args: object, **kwargs: object) -> RICPUResponseExecutor:
        inst = real_cpu_cls(*args, **kwargs)  # type: ignore[arg-type]
        cpu_created.append(inst)
        return inst

    def _recording_metal(*args: object, **kwargs: object) -> RIMetalFP32ResponseExecutor:
        cpu_state_at_metal_init.extend(
            (ex.is_closed, ex.live_owned_bytes) for ex in cpu_created
        )
        inst = real_metal_cls(*args, **kwargs)  # type: ignore[arg-type]
        metal_created.append(inst)
        return inst

    monkeypatch.setattr(mol_tda_grad, "RICPUResponseExecutor", _recording_cpu)
    monkeypatch.setattr(mol_tda_grad, "RIMetalFP32ResponseExecutor", _recording_metal)

    res_gpu = run_ri_tda_gradient(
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
        backend="mlx_fp32",
        grid_backend="cpu",
    )

    assert res_gpu.backend_used == "mlx_fp32"
    assert res_gpu.grid_backend_used == "cpu"
    assert res_gpu.cpks_converged is True
    assert len(cpu_created) == 1
    assert cpu_state_at_metal_init == [(True, 0)]
    assert len(metal_created) == 1
    metal_exec = metal_created[0]
    assert metal_exec.is_closed is True
    assert metal_exec.live_owned_bytes == 0
    tel_m = metal_exec.telemetry
    assert tel_m.backend_used == "mlx_fp32"
    assert tel_m.scf_is_resident is True
    assert tel_m.lr_is_resident is True
    assert tel_m.action_count == 3 + res_gpu.cpks_iterations
    expected_upload_bytes = (
        4 * (ints.b_tensor.shape[0] + b_lr_h2o.shape[0]) * ints.n_ao * ints.n_ao
    )
    assert tel_m.repack_bytes == expected_upload_bytes
    assert float(np.max(np.abs(res_gpu.forces - res_cpu.forces))) <= 5e-5
