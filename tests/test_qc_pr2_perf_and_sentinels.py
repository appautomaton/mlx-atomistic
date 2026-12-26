"""Step 3a structural quick-win spies, planner boundary tests, and precision sentinels."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic._metal_precision import matmul_fp32
from mlx_atomistic._ozaki.policy import Hardware
from mlx_atomistic._ozaki.reference import GemmInfo
from mlx_atomistic._ozaki.tiles import TILE_K, _padded
from mlx_atomistic._ozaki.workspace import input_usage, tile_usage
from mlx_atomistic.qc import (
    BasisSet,
    MolecularSystem,
    PointChargeField,
    RHFConfig,
    RIIntegrals,
    RIMP2Config,
    RIUMP2Config,
    UHFConfig,
    _dispatch,
    _embedding_metal,
    build_ri_integrals,
    compute_dipole_integrals,
    contract_point_charge_gradients,
    excited,
    grad,
    integrals,
    load_basis,
    run_rhf,
    run_rhf_gradient,
    run_ri_adc2,
    run_ri_cis,
    run_ri_cis_d,
    run_ri_uadc2,
    run_ri_ucis,
    run_rimp2_gradient,
    run_uhf,
)
from mlx_atomistic.qc._backend import ozaki_effective_budget, ozaki_gemm_fits
from mlx_atomistic.qc._excited_metal import (
    _transform_dipole_ao_blocks,
    _transform_dipole_ao_ov,
    gpu_matmul_fp32,
    gpu_matmul_nt_fp32,
    transform_b_mo_block_metal,
)
from mlx_atomistic.qc._mp2_metal import (
    _PACK_CAP_BYTES,
    _max_abs_without_copy,
    _ozaki_padded_extent,
    _ozaki_single_tile_fits,
)


def _load_benchmark_qc_dispatch():
    script_path = (
        Path(__file__).resolve().parent.parent / "scripts" / "benchmark_qc_dispatch.py"
    )
    spec = importlib.util.spec_from_file_location("_benchmark_qc_dispatch_test", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def _h2_system(*, spin: int = 0, charge: int = 0, bond_bohr: float = 1.4) -> MolecularSystem:
    return MolecularSystem(
        symbols=("H", "H"),
        atomic_numbers=np.array([1, 1], dtype=np.int32),
        positions_bohr=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, bond_bohr]], dtype=np.float64),
        charge=charge,
        spin=spin,
    )


def _h2_321g_rhf_and_ints():
    sys_h2 = _h2_system()
    basis = load_basis(sys_h2, "6-31g*")
    ri_ints = build_ri_integrals(sys_h2, basis)
    rhf = run_rhf(ri_ints, config=RHFConfig(backend="cpu"))
    assert rhf.converged
    dip_ao = compute_dipole_integrals(basis)
    return sys_h2, basis, ri_ints, rhf, dip_ao


def _h2_321g_uhf_and_ints(*, spin: int = 0, charge: int = 0):
    sys_h2 = _h2_system(spin=spin, charge=charge)
    basis = load_basis(sys_h2, "6-31g*")
    ri_ints = build_ri_integrals(sys_h2, basis)
    uhf = run_uhf(ri_ints, spin=spin, config=UHFConfig(backend="cpu"))
    assert uhf.converged
    dip_ao = compute_dipole_integrals(basis)
    return sys_h2, basis, ri_ints, uhf, dip_ao


def _fake_apple10(recommended_bytes: int = 32 << 30) -> Hardware:
    return Hardware(
        system="darwin",
        gpu_stream=True,
        metal=True,
        macos_major=26,
        apple_family=10,
        recommended_bytes=recommended_bytes,
    )


# ---------------------------------------------------------------------------
# 1. Quick Win 1: Hoisted dipole AO->MO transforms and binary GEMMs
# ---------------------------------------------------------------------------


def test_dipole_ao_to_mo_helpers_match_einsum() -> None:
    rng = np.random.default_rng(17)
    n_ao, n_occ, n_vir = 12, 4, 8
    dip_ao = rng.standard_normal((3, n_ao, n_ao))
    dip_ao = 0.5 * (dip_ao + dip_ao.transpose(0, 2, 1))
    c_occ = rng.standard_normal((n_ao, n_occ))
    c_vir = rng.standard_normal((n_ao, n_vir))

    r_ov_ref = np.einsum("xuv,ui,va->xia", dip_ao, c_occ, c_vir)
    r_oo_ref = np.einsum("xuv,ui,vj->xij", dip_ao, c_occ, c_occ)
    r_vv_ref = np.einsum("xuv,ua,vb->xab", dip_ao, c_vir, c_vir)

    r_ov = _transform_dipole_ao_ov(dip_ao, c_occ, c_vir)
    r_oo, r_ov_blk, r_vv = _transform_dipole_ao_blocks(dip_ao, c_occ, c_vir)
    assert np.max(np.abs(r_ov - r_ov_ref)) < 1e-13
    assert np.max(np.abs(r_oo - r_oo_ref)) < 1e-13
    assert np.max(np.abs(r_ov_blk - r_ov_ref)) < 1e-13
    assert np.max(np.abs(r_vv - r_vv_ref)) < 1e-13

    # Also exercise occ > virt branch and empty-axis guards.
    r_ov_rev = _transform_dipole_ao_ov(dip_ao, c_vir, c_occ)
    assert np.max(np.abs(r_ov_rev - np.einsum("xuv,ui,va->xia", dip_ao, c_vir, c_occ))) < 1e-13
    empty = np.empty((n_ao, 0), dtype=np.float64)
    assert _transform_dipole_ao_ov(dip_ao, empty, c_vir).shape == (3, 0, n_vir)
    z_oo, z_ov, z_vv = _transform_dipole_ao_blocks(dip_ao, empty, c_vir)
    assert z_oo.shape == (3, 0, 0) and z_ov.shape == (3, 0, n_vir)
    assert np.max(np.abs(z_vv - r_vv_ref)) < 1e-13


def test_multi_root_dipole_transforms_are_hoisted_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, ri_ints, rhf, dip_ao = _h2_321g_rhf_and_ints()
    _, _, ri_u, uhf, dip_ao_u = _h2_321g_uhf_and_ints(spin=0)

    ov_calls = 0
    blk_calls = 0

    def spy_ov(d, co, cv):
        nonlocal ov_calls
        ov_calls += 1
        return _transform_dipole_ao_ov(d, co, cv)

    def spy_blk(d, co, cv):
        nonlocal blk_calls
        blk_calls += 1
        return _transform_dipole_ao_blocks(d, co, cv)

    monkeypatch.setattr(excited, "_transform_dipole_ao_ov", spy_ov)
    monkeypatch.setattr(excited, "_transform_dipole_ao_blocks", spy_blk)

    cis = run_ri_cis(rhf, ri_ints, n_roots=2, dipole_ao=dip_ao, backend="cpu")
    assert ov_calls == 1 and blk_calls == 0
    c_act = rhf.mo_coefficients[:, : rhf.n_occ]
    c_vir = rhf.mo_coefficients[:, rhf.n_occ :]
    r_ov_ref = np.einsum("xuv,ui,va->xia", dip_ao, c_act, c_vir)
    tdip_ref = np.sqrt(2.0) * np.einsum("nia,xia->nx", cis.amplitudes, r_ov_ref)
    assert cis.transition_dipoles is not None
    assert np.max(np.abs(cis.transition_dipoles - tdip_ref)) < 1e-13

    ov_calls = 0
    blk_calls = 0
    adc2 = run_ri_adc2(rhf, ri_ints, n_roots=2, dipole_ao=dip_ao, backend="cpu")
    assert ov_calls == 0 and blk_calls == 1
    assert adc2.transition_dipoles is not None
    assert adc2.transition_dipoles.shape == (2, 3)

    ov_calls = 0
    blk_calls = 0
    ucis = run_ri_ucis(uhf, ri_u, n_roots=2, dipole_ao=dip_ao_u, backend="cpu")
    assert ov_calls == 2 and blk_calls == 0
    assert ucis.transition_dipoles is not None
    assert ucis.transition_dipoles.shape == (2, 3)

    ov_calls = 0
    blk_calls = 0
    uadc2 = run_ri_uadc2(uhf, ri_u, n_roots=2, dipole_ao=dip_ao_u, backend="cpu")
    assert ov_calls == 0 and blk_calls == 2
    assert uadc2.transition_dipoles is not None
    assert uadc2.transition_dipoles.shape == (2, 3)


@pytest.mark.gpu
def test_multi_root_dipole_transforms_are_hoisted_metal(monkeypatch: pytest.MonkeyPatch) -> None:
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")
    _, _, ri_ints, rhf, dip_ao = _h2_321g_rhf_and_ints()
    _, _, ri_u, uhf, dip_ao_u = _h2_321g_uhf_and_ints(spin=0)

    blk_calls = 0

    def spy_blk(d, co, cv):
        nonlocal blk_calls
        blk_calls += 1
        return _transform_dipole_ao_blocks(d, co, cv)

    monkeypatch.setattr(excited, "_transform_dipole_ao_blocks", spy_blk)

    adc2 = run_ri_adc2(rhf, ri_ints, n_roots=2, dipole_ao=dip_ao, backend="metal")
    assert blk_calls == 1
    assert adc2.transition_dipoles is not None

    blk_calls = 0
    uadc2 = run_ri_uadc2(uhf, ri_u, n_roots=2, dipole_ao=dip_ao_u, backend="metal")
    assert blk_calls == 2
    assert uadc2.transition_dipoles is not None


# ---------------------------------------------------------------------------
# 2. Quick Win 2: Reuse warm-start B transforms and keep Metal slabs in FP32
# ---------------------------------------------------------------------------


def test_warm_start_reuses_b_transforms_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, ri_ints, rhf, dip_ao = _h2_321g_rhf_and_ints()
    _, _, ri_u_cs, uhf_cs, _ = _h2_321g_uhf_and_ints(spin=0)
    _, _, ri_u_trip, uhf_trip, _ = _h2_321g_uhf_and_ints(spin=2)

    orig_transform = excited._transform_b_mo_block
    transform_calls = 0

    def spy_transform(*args, **kwargs):
        nonlocal transform_calls
        transform_calls += 1
        return orig_transform(*args, **kwargs)

    monkeypatch.setattr(excited, "_transform_b_mo_block", spy_transform)

    transform_calls = 0
    cisd_auto = run_ri_cis_d(rhf, ri_ints, n_roots=2, dipole_ao=dip_ao, backend="cpu")
    assert transform_calls == 3

    cis_ref = run_ri_cis(rhf, ri_ints, n_roots=2, dipole_ao=dip_ao, backend="cpu")
    cisd_ref = run_ri_cis_d(
        rhf, ri_ints, n_roots=2, cis_result=cis_ref, dipole_ao=dip_ao, backend="cpu"
    )
    assert np.max(np.abs(cisd_auto.excitation_energies - cisd_ref.excitation_energies)) < 1e-13

    transform_calls = 0
    run_ri_adc2(rhf, ri_ints, n_roots=2, dipole_ao=dip_ao, backend="cpu")
    assert transform_calls == 3

    # Closed-shell H2 spin=0 in UHF executes 6 transforms instead of 12.
    transform_calls = 0
    run_ri_uadc2(uhf_cs, ri_u_cs, n_roots=2, backend="cpu")
    assert transform_calls == 6

    # Triplet H2 (n_alpha=2, n_beta=0) executes 3 transforms and skips unused beta.
    transform_calls = 0
    run_ri_uadc2(uhf_trip, ri_u_trip, n_roots=2, backend="cpu")
    assert transform_calls == 3


@pytest.mark.gpu
def test_metal_transform_returns_fp32_and_adc2_reuses_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")
    _, _, ri_ints, rhf, dip_ao = _h2_321g_rhf_and_ints()
    c_occ = np.ascontiguousarray(rhf.mo_coefficients[:, : rhf.n_occ], dtype=np.float64)
    c_vir = np.ascontiguousarray(rhf.mo_coefficients[:, rhf.n_occ :], dtype=np.float64)
    b_copy = ri_ints.b_tensor.copy()
    b_orig = b_copy.copy()

    out_gpu = transform_b_mo_block_metal(b_copy, c_occ, c_vir)
    assert out_gpu.dtype == np.float32
    assert out_gpu.flags.c_contiguous
    assert np.array_equal(b_copy, b_orig)
    out_cpu = excited._transform_b_mo_block(b_orig, c_occ, c_vir, backend="cpu")
    assert np.max(np.abs(out_gpu.astype(np.float64) - out_cpu)) < 1e-5

    orig_transform = excited._transform_b_mo_block
    transform_calls = 0

    def spy_transform(*args, **kwargs):
        nonlocal transform_calls
        transform_calls += 1
        return orig_transform(*args, **kwargs)

    monkeypatch.setattr(excited, "_transform_b_mo_block", spy_transform)
    run_ri_adc2(rhf, ri_ints, n_roots=2, dipole_ao=dip_ao, backend="metal")
    assert transform_calls == 3


# ---------------------------------------------------------------------------
# 3. Quick Win 3: Zero full abs(ERI) temporary and zero avoidable B copies
# ---------------------------------------------------------------------------


def test_max_abs_without_copy_and_no_full_eri_abs_alloc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _max_abs_without_copy(np.array([], dtype=np.float64)) == 0.0
    assert _max_abs_without_copy(np.array([-7.5, 2.0, -1.0])) == 7.5
    assert _max_abs_without_copy(np.array([1.0, 9.25, -3.0])) == 9.25
    assert np.isnan(_max_abs_without_copy(np.array([1.0, np.nan, -np.inf])))
    assert np.isinf(_max_abs_without_copy(np.array([1.0, -np.inf])))
    assert np.isinf(_max_abs_without_copy(np.array([1.0, np.inf])))

    rng = np.random.default_rng(19)
    n_aux, n_ao = 80, 16
    raw = rng.standard_normal((n_aux, n_ao, n_ao)) * 0.1
    eri = 0.5 * (raw + raw.transpose(0, 2, 1))
    j2c = np.eye(n_aux) * 2.0
    eri_size = eri.size

    orig_abs = np.abs
    oversized_abs_calls: list[int] = []

    def spy_abs(x, *args, **kwargs):
        arr = np.asarray(x)
        if arr.size >= eri_size:
            oversized_abs_calls.append(int(arr.size))
        return orig_abs(x, *args, **kwargs)

    monkeypatch.setattr(np, "abs", spy_abs)
    assert integrals._fp32_contraction_operands_safe(j2c, eri)
    b_out = integrals.build_ri_b_tensor(j2c, eri, backend="cpu")
    assert b_out.shape == (n_aux, n_ao, n_ao)
    assert oversized_abs_calls == []


def test_grad_local_ri_integrals_shares_read_only_b_without_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sys_h2 = _h2_system()
    basis = load_basis(sys_h2, "sto-3g")
    aux = load_basis(sys_h2, "sto-3g")
    n_ao = basis.n_ao
    rng = np.random.default_rng(23)
    raw = rng.standard_normal((4, n_ao, n_ao))
    b_arr = np.ascontiguousarray(0.5 * (raw + raw.transpose(0, 2, 1)), dtype=np.float64)
    b_before = b_arr.copy()
    eye = np.eye(n_ao, dtype=np.float64)

    local_ints = grad._make_local_ri_integrals(
        sys_h2,
        basis,
        aux,
        overlap=eye,
        kinetic=eye,
        nuclear=-eye,
        b_scf=b_arr,
        nuclear_repulsion_energy=sys_h2.nuclear_repulsion_energy,
        point_charges=None,
        eri_precision="fp64",
    )
    assert np.shares_memory(local_ints.b_tensor, b_arr)
    assert local_ints.b_tensor.ctypes.data == b_arr.ctypes.data
    assert not local_ints.b_tensor.flags.writeable
    assert b_arr.flags.writeable
    assert np.array_equal(b_arr, b_before)

    # Owned read-only C-contiguous symmetric float64 B is reused by RIIntegrals directly.
    b_owned_ro = b_arr.copy()
    b_owned_ro.setflags(write=False)
    ri_ro = RIIntegrals(
        overlap=eye,
        kinetic=eye,
        nuclear=-eye,
        b_tensor=b_owned_ro,
        nuclear_repulsion_energy=sys_h2.nuclear_repulsion_energy,
        n_electrons=sys_h2.n_electrons,
    )
    assert ri_ro.b_tensor is b_owned_ro

    # Verify gradient path shares b_scf when integrals=None and keeps caller B immutable.
    orig_make = grad._make_local_ri_integrals
    shared_flags: list[bool] = []

    def spy_make(*args, **kwargs):
        b_arg = kwargs["b_scf"]
        res = orig_make(*args, **kwargs)
        shared_flags.append(bool(np.shares_memory(res.b_tensor, b_arg)))
        return res

    monkeypatch.setattr(grad, "_make_local_ri_integrals", spy_make)
    run_rhf_gradient(sys_h2, basis, aux_basis=aux, backend="cpu")
    run_rimp2_gradient(sys_h2, basis, aux_basis=aux, backend="cpu")
    assert shared_flags and all(shared_flags)

    ri_ints = build_ri_integrals(sys_h2, basis, aux_basis=aux)
    caller_b_bytes = ri_ints.b_tensor.tobytes()
    run_rhf_gradient(sys_h2, basis, aux_basis=aux, integrals=ri_ints, backend="cpu")
    assert ri_ints.b_tensor.tobytes() == caller_b_bytes


# ---------------------------------------------------------------------------
# 4. Shape-only planner boundary tests (frozen #115 thresholds)
# ---------------------------------------------------------------------------


def test_planner_frozen_thresholds_and_exchange_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _dispatch._MIN_EXCHANGE_ROWS == 1024
    assert _dispatch._MIN_CORRELATION_ROWS == 1536

    host = _fake_apple10(32 << 30)
    free_bytes = 24 << 30
    monkeypatch.setattr(_dispatch, "_auto_host", lambda ws: (host, free_bytes))

    cfg = RHFConfig(backend="auto")
    # 1023 / 1024 / 1025 exchange rows.
    for n_ao, expected in ((1023, "cpu"), (1024, "ozaki"), (1025, "ozaki")):
        choice, blocks = _dispatch.plan_exchange(cfg, n_ao, 8, (256,))
        assert choice == expected
        if choice == "ozaki":
            budget = min(
                ozaki_effective_budget(cfg.ozaki_workspace_bytes, host.recommended_bytes),
                free_bytes - 8 * 8 * n_ao**2,
            )
            k = 256 * blocks[0]
            inp = input_usage(n_ao, n_ao, k, False, shared=True).peak_bytes
            tile = tile_usage(n_ao, n_ao, k, (cfg.ozaki_target_prefix,)).peak_bytes
            assert inp + tile <= budget

    # occ = 255 / 256 / 257 and asymmetric UHF channels.
    # At n_aux=1, k=occ and 2 * 2048^2 * 256 == 2^31 hits both min_dim and min_ops.
    assert _dispatch.plan_exchange(cfg, 2048, 1, (255,))[0] == "cpu"
    assert _dispatch.plan_exchange(cfg, 2048, 1, (256,))[0] == "ozaki"
    assert _dispatch.plan_exchange(cfg, 2048, 1, (257,))[0] == "ozaki"

    ucfg = UHFConfig(backend="auto")
    assert _dispatch.plan_exchange(ucfg, 2048, 1, (257, 255))[0] == "cpu"
    assert _dispatch.plan_exchange(ucfg, 2048, 1, (256, 1))[0] == "cpu"
    assert _dispatch.plan_exchange(ucfg, 2048, 1, (256, 0))[0] == "ozaki"
    assert _dispatch.plan_exchange(ucfg, 2048, 1, (257, 256))[0] == "ozaki"

    # At n_aux=8, occ=255 admits exchange (k=2040) while half-transform stays < min_dim=256.
    assert _dispatch.plan_exchange(cfg, 1024, 8, (255,))[0] == "ozaki"
    assert min(1024, 255) < cfg.ozaki_min_dim
    assert min(1024, 256) >= cfg.ozaki_min_dim

    # Nonzero initial_density: 96 MiB tiles density-exchange within budget,
    # 512 MiB fits the full aux batch, and 16 MiB rejects to CPU.
    cfg_96 = RHFConfig(backend="auto", ozaki_workspace_bytes=96 << 20)
    assert (
        _dispatch.plan_exchange(cfg_96, 1024, 8, (128,), has_initial_density=False)[0]
        == "ozaki"
    )
    assert (
        _dispatch.plan_exchange(cfg_96, 1024, 8, (128,), has_initial_density=True)[0]
        == "ozaki"
    )
    d_blk_96 = _dispatch._density_exchange_block(
        1024, 8, budget=96 << 20, prefix=cfg_96.ozaki_target_prefix
    )
    assert 1 <= d_blk_96 < 8
    assert ozaki_gemm_fits(
        d_blk_96 * 1024,
        1024,
        1024,
        budget=96 << 20,
        prefix=cfg_96.ozaki_target_prefix,
        shared=False,
    )
    assert ozaki_gemm_fits(
        1024,
        1024,
        d_blk_96 * 1024,
        budget=96 << 20,
        prefix=cfg_96.ozaki_target_prefix,
        shared=False,
    )
    cfg_512 = RHFConfig(backend="auto", ozaki_workspace_bytes=512 << 20)
    assert (
        _dispatch.plan_exchange(cfg_512, 1024, 8, (128,), has_initial_density=True)[0]
        == "ozaki"
    )
    assert (
        _dispatch._density_exchange_block(
            1024, 8, budget=512 << 20, prefix=cfg_512.ozaki_target_prefix
        )
        == 8
    )
    cfg_16 = RHFConfig(
        backend="auto",
        ozaki_workspace_bytes=16 << 20,
        ozaki_min_dim=0,
        ozaki_min_ops=0,
    )
    assert (
        _dispatch.plan_exchange(cfg_16, 1024, 8, (128,), has_initial_density=True)[0]
        == "cpu"
    )

    # Tight tolerances force CPU binary64.
    assert (
        _dispatch.plan_exchange(RHFConfig(backend="auto", energy_tol=1e-11), 1024, 8, (256,))[0]
        == "cpu"
    )
    assert (
        _dispatch.plan_exchange(RHFConfig(backend="auto", density_tol=1e-9), 1024, 8, (256,))[0]
        == "cpu"
    )
    assert (
        _dispatch.plan_exchange(
            RHFConfig(backend="auto", energy_tol=1e-10, density_tol=1e-8), 1024, 8, (256,)
        )[0]
        == "ozaki"
    )

    # KB-scale initial_density execution and proportionally scaled KB budget check.
    n_ao_kb, n_aux_kb, n_occ_kb = 16, 8, 4
    assert _dispatch._density_exchange_block(n_ao_kb, n_aux_kb, budget=64 << 10, prefix=18) == 0
    d_blk_kb = _dispatch._density_exchange_block(n_ao_kb, n_aux_kb, budget=256 << 10, prefix=18)
    assert 1 <= d_blk_kb < n_aux_kb
    assert (
        _dispatch._density_exchange_block(n_ao_kb, n_aux_kb, budget=512 << 10, prefix=18)
        == n_aux_kb
    )
    rng = np.random.default_rng(71)
    raw_kb = rng.standard_normal((n_aux_kb, n_ao_kb, n_ao_kb)) * 0.01
    b_kb = 0.5 * (raw_kb + raw_kb.transpose(0, 2, 1))
    ints_kb = RIIntegrals(
        overlap=np.eye(n_ao_kb),
        kinetic=np.diag(np.linspace(-2.0, 2.0, n_ao_kb)),
        nuclear=np.zeros((n_ao_kb, n_ao_kb)),
        b_tensor=b_kb,
        nuclear_repulsion_energy=0.0,
        n_electrons=2 * n_occ_kb,
    )
    c0_kb = np.eye(n_ao_kb, n_occ_kb, dtype=np.float64)
    p0_kb = 2.0 * (c0_kb @ c0_kb.T)
    res_kb = run_rhf(
        ints_kb,
        config=RHFConfig(backend="cpu", max_iterations=1),
        initial_density=p0_kb,
    )
    assert np.isfinite(res_kb.total_energy)


class _FactorDescriptor:
    """Zero-allocation stand-in exposing only ``nbytes`` for shape-only planning."""

    __slots__ = ("nbytes",)

    def __init__(self, n_occ: int, n_virt: int, n_aux: int) -> None:
        self.nbytes = n_occ * n_virt * n_aux * 8


def test_planner_correlation_boundaries_and_fallback_before_rounding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _fake_apple10(32 << 30)
    free_bytes = 24 << 30
    monkeypatch.setattr(_dispatch, "_auto_host", lambda ws: (host, free_bytes))

    cfg = RIMP2Config(backend="auto")
    n_aux = 512
    e_o = np.array([-0.5], dtype=np.float64)

    # Zero-allocation shape-only checks for 1535 / 1536 / 1537 active rows and tail channel.
    with monkeypatch.context() as mp:
        mp.setattr(_dispatch, "_safe_reduction", lambda *a, **k: True)
        for n_virt, expect_gpu in ((1535, False), (1536, True), (1537, True)):
            desc = _FactorDescriptor(1, n_virt, n_aux)
            e_v = np.linspace(0.5, 1.5, n_virt, dtype=np.float64)
            picked_host, block = _dispatch.plan_auto_correlation(
                cfg,
                n_aux,
                ((desc, e_o, e_v),),  # type: ignore[arg-type]
            )
            assert (picked_host is not None) == expect_gpu
            if picked_host is not None:
                assert block == 1
                side = block * n_virt
                depth = _padded(n_aux, TILE_K)
                padded = _ozaki_padded_extent(side, depth)
                stripe = padded * depth * cfg.ozaki_target_prefix
                budget = ozaki_effective_budget(cfg.ozaki_workspace_bytes, host.recommended_bytes)
                cap = max(budget, min(_PACK_CAP_BYTES, host.recommended_bytes // 4))
                tile_budget = min(budget, free_bytes - desc.nbytes - min(stripe, cap))
                assert _ozaki_single_tile_fits(
                    side, side, n_aux, cfg.ozaki_target_prefix, tile_budget
                )

        # Tail / frozen channel: drop active occ*virt below 1536 after freezing.
        ucfg = RIUMP2Config(backend="auto")
        e_oa_big = np.linspace(-1.0, -0.5, 12, dtype=np.float64)
        e_ob_small = np.linspace(-1.0, -0.5, 11, dtype=np.float64)
        e_v_128 = np.linspace(0.5, 1.5, 128, dtype=np.float64)
        desc_a = _FactorDescriptor(12, 128, n_aux)
        desc_b = _FactorDescriptor(11, 128, n_aux)
        # 11 * 128 = 1408 < 1536 rejects asymmetric tail channel.
        assert (
            _dispatch.plan_auto_correlation(
                ucfg,
                n_aux,
                (
                    (desc_a, e_oa_big, e_v_128),  # type: ignore[arg-type]
                    (desc_b, e_ob_small, e_v_128),  # type: ignore[arg-type]
                ),
            )[0]
            is None
        )

    # Fallback before rounding on a KB-scale (2, 8, 16) array (2 KiB).
    monkeypatch.setattr(_dispatch, "_MIN_CORRELATION_ROWS", 16)
    kb_cfg = RIMP2Config(backend="auto", ozaki_min_dim=1, ozaki_min_ops=1)
    b_adv = np.full((2, 8, 16), 1e-3, dtype=np.float64)
    b_adv[0, 0, 0] = 2.0**20
    b_adv_orig = b_adv.copy()
    e_o_kb = np.array([-0.6, -0.4], dtype=np.float64)
    e_v_kb = np.linspace(0.5, 1.5, 8, dtype=np.float64)
    with patch("mlx_atomistic.qc._backend.round_rows_for_ozaki") as mock_round:
        picked_host, _ = _dispatch.plan_auto_correlation(kb_cfg, 16, ((b_adv, e_o_kb, e_v_kb),))
    assert picked_host is None
    assert mock_round.call_count == 0
    assert np.array_equal(b_adv, b_adv_orig)


# ---------------------------------------------------------------------------
# 5. Tiny Metal precision and memory sentinels
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_metal_tf32_discriminators_regular_skinny_batched() -> None:
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")

    def check_case(a_shape: tuple[int, ...], b_shape: tuple[int, ...], val: float, expected: float):
        a = mx.full(a_shape, val, dtype=mx.float32)
        b = mx.ones(b_shape, dtype=mx.float32)
        b_t = mx.swapaxes(b, -2, -1)
        with mx.stream(mx.gpu):
            out_nn = gpu_matmul_fp32(a, b)
            out_nt = gpu_matmul_nt_fp32(a, b_t)
            out_mp = matmul_fp32(a, b)
            mx.eval(out_nn, out_nt, out_mp)
        assert float(np.asarray(out_nn).flat[0]) == expected
        assert float(np.asarray(out_nt).flat[0]) == expected
        assert float(np.asarray(out_mp).flat[0]) == expected

    v12 = 1.0 + 2.0**-12
    v20 = 1.0 + 2.0**-20
    # Compute exact sequential IEEE-754 FP32 sum for k=64 with v20 (TF32 gives 64.0).
    seq_v20 = np.float32(0.0)
    for _ in range(64):
        seq_v20 = np.float32(seq_v20 + np.float32(v20))
    expected_v20 = float(seq_v20)
    assert expected_v20 > 64.0
    # Regular 2D, skinny 2D, and batched 3D.
    check_case((64, 128), (128, 64), v12, 128.03125)
    check_case((1, 128), (128, 64), v12, 128.03125)
    check_case((64, 128), (128, 1), v12, 128.03125)
    check_case((4, 128), (128, 7), v12, 128.03125)
    check_case((3, 16, 128), (3, 128, 16), v12, 128.03125)
    check_case((64, 64), (64, 64), v20, expected_v20)
    check_case((2, 8, 64), (2, 64, 8), v20, expected_v20)
    # Full 24-bit mantissa probe: 1.0 + 2^-23 must not round to 1.0.
    v23 = 1.0 + 2.0**-23
    a_full = np.zeros((64, 64), dtype=np.float32)
    b_full = np.zeros((64, 64), dtype=np.float32)
    a_full[:, 0] = np.float32(v23)
    b_full[0, :] = np.float32(1.0)
    with mx.stream(mx.gpu):
        a_mx = mx.array(a_full, dtype=mx.float32)
        b_mx = mx.array(b_full, dtype=mx.float32)
        o_nn = gpu_matmul_fp32(a_mx, b_mx)
        o_nt = gpu_matmul_nt_fp32(a_mx, mx.swapaxes(b_mx, 0, 1))
        o_mp = matmul_fp32(a_mx, b_mx)
        mx.eval(o_nn, o_nt, o_mp)
    assert float(o_nn[0, 0].item()) == v23
    assert float(o_nt[0, 0].item()) == v23
    assert float(o_mp[0, 0].item()) == v23


@pytest.mark.gpu
def test_metal_embedding_sentinels_and_cache_restoration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")

    sys_h2 = _h2_system()
    basis: BasisSet = load_basis(sys_h2, "6-31g*")
    rng = np.random.default_rng(101)

    # Small non-dyadic embedding V_mm and gradient parity, neutrality, translation sum.
    n_small = 17
    coords_small = rng.uniform(-6.0, 6.0, size=(n_small, 3))
    coords_small[:, 2] += np.where(coords_small[:, 2] >= 0, 2.5, -2.5)
    charges_small = rng.uniform(-0.7, 0.7, size=(n_small,))
    field_small = PointChargeField(coords_bohr=coords_small, charges=charges_small)
    v_cpu = _embedding_metal.compute_nuclear_matrix(charges_small, coords_small, basis)
    v_gpu = _embedding_metal.compute_point_charge_attraction_metal(field_small, basis)
    assert np.max(np.abs(v_gpu - v_cpu)) < 1e-6

    zero_field = PointChargeField(coords_bohr=coords_small, charges=np.zeros(n_small))
    assert np.all(_embedding_metal.compute_point_charge_attraction_metal(zero_field, basis) == 0.0)

    d_rand = rng.standard_normal((basis.n_ao, basis.n_ao))
    d_sym = 0.5 * (d_rand + d_rand.T)
    g_qm_cpu, g_mm_cpu = contract_point_charge_gradients(
        sys_h2, basis, field_small, d_sym, backend="cpu"
    )
    g_qm_gpu, g_mm_gpu = contract_point_charge_gradients(
        sys_h2, basis, field_small, d_sym, backend="metal"
    )
    assert np.max(np.abs(g_qm_gpu - g_qm_cpu)) < 1e-5
    assert np.max(np.abs(g_mm_gpu - g_mm_cpu)) < 1e-5
    trans_sum = np.sum(g_qm_gpu, axis=0) + np.sum(g_mm_gpu, axis=0)
    assert np.max(np.abs(trans_sum)) < 1e-5

    # Double-float q_hi + q_lo preserves sub-FP32 charge increments (2^-26).
    c_pair = np.array([[0.0, 0.0, 5.0], [0.0, 0.0, -5.0]], dtype=np.float64)
    v_base = _embedding_metal.compute_point_charge_attraction_metal(
        PointChargeField(coords_bohr=c_pair, charges=np.array([1.0, 1.0])), basis
    )
    v_bump = _embedding_metal.compute_point_charge_attraction_metal(
        PointChargeField(coords_bohr=c_pair, charges=np.array([1.0 + 2.0**-26, 1.0])), basis
    )
    assert np.max(np.abs(v_bump - v_base)) > 0.0

    # 128 KiB chunk cap gives mm_upload_cap = 1638: verify 1638 (1) and 2325 (2) uploads.
    chunk_128k = 128 << 10
    assert max(1, (chunk_128k // 4) // 20) == 1638

    orig_eval = _embedding_metal._eval_r_hat_sum_metal
    observed_preloaded: list[bool] = []
    observed_chunk_sizes: list[int] = []

    def spy_eval(*args, **kwargs):
        observed_preloaded.append(kwargs.get("preloaded_mm") is not None)
        return orig_eval(*args, **kwargs)

    orig_kernel_fn = _embedding_metal._emb_r_sum_kernel

    def spy_kernel(l_max):
        inner = orig_kernel_fn(l_max)

        def wrapped(*args, **kwargs):
            dims = kwargs["inputs"][-1]
            mx.eval(dims)
            observed_chunk_sizes.append(int(np.asarray(dims)[1]))
            return inner(*args, **kwargs)

        return wrapped

    sentinel_cache = 77 << 20
    prev_cache = mx.set_cache_limit(sentinel_cache)
    try:
        monkeypatch.setattr(_embedding_metal, "_eval_r_hat_sum_metal", spy_eval)
        monkeypatch.setattr(_embedding_metal, "_emb_r_sum_kernel", spy_kernel)

        for n_mm, expect_preloaded, expect_chunks in (
            (1638, True, [1638]),
            (2325, False, [1638, 687]),
        ):
            mx.clear_cache()
            mx.reset_peak_memory()
            mem_before = mx.get_active_memory() + mx.get_cache_memory()
            observed_preloaded.clear()
            observed_chunk_sizes.clear()
            coords = rng.uniform(-10.0, 10.0, size=(n_mm, 3))
            coords[:, 2] += np.where(coords[:, 2] >= 0, 3.0, -3.0)
            charges = rng.uniform(-0.5, 0.5, size=(n_mm,))
            field = PointChargeField(coords_bohr=coords, charges=charges)
            v_gpu_n = _embedding_metal.compute_point_charge_attraction_metal(
                field, basis, chunk_bytes=chunk_128k
            )
            v_cpu_n = _embedding_metal.compute_nuclear_matrix(charges, coords, basis)
            mem_after = mx.get_active_memory() + mx.get_cache_memory()
            assert np.max(np.abs(v_gpu_n - v_cpu_n)) < 1e-5
            assert mem_before >= 0 and mem_after >= 0
            assert all(flag is expect_preloaded for flag in observed_preloaded)
            # Every bucket calls the kernel with the exact same upload chunk plan.
            assert observed_chunk_sizes[: len(expect_chunks)] == expect_chunks
            assert mx.set_cache_limit(sentinel_cache) == sentinel_cache

        # Spy 39,999 = 24 * 1,638 + 687 chunk geometry without allocating a 40k field.
        n_virtual = 39_999
        mm_pos_v = np.broadcast_to(np.array([[1.0, 0.0, 5.0]]), (n_virtual, 3))
        q_hi_v = np.broadcast_to(np.array([1.0], dtype=np.float32), (n_virtual,))
        q_lo_v = np.broadcast_to(np.array([0.0], dtype=np.float32), (n_virtual,))
        seen_virtual: list[int] = []

        def stub_kernel(l_max):
            def runner(*args, **kwargs):
                dims = kwargs["inputs"][-1]
                mx.eval(dims)
                seen_virtual.append(int(np.asarray(dims)[1]))
                n_tiles = int(np.asarray(dims)[2])
                n_tuv = int(np.asarray(dims)[4])
                n_p = int(np.asarray(dims)[0])
                zeros = mx.zeros((n_tiles, n_tuv, n_p), dtype=mx.float32)
                return zeros, zeros

            return runner

        monkeypatch.setattr(_embedding_metal, "_emb_r_sum_kernel", stub_kernel)
        with mx.stream(mx.gpu):
            p_gpu = mx.array(np.array([1.0], dtype=np.float32))
            p_pos_gpu = mx.array(np.array([0.0, 0.0, 0.0], dtype=np.float32))
            orig_eval(
                0,
                p_gpu,
                p_pos_gpu,
                1,
                mm_pos_v,
                q_hi_v,
                q_lo_v,
                q_scale=1.0,
                preloaded_mm=None,
                mm_upload_cap=1638,
                chunk_bytes=chunk_128k,
            )
        assert seen_virtual == [1638] * 24 + [687]

        # Verify cache limit restoration in finally when the kernel raises.
        def boom_kernel(l_max):
            def runner(*args, **kwargs):
                raise RuntimeError("injected embedding failure")

            return runner

        monkeypatch.setattr(_embedding_metal, "_emb_r_sum_kernel", boom_kernel)
        with pytest.raises(RuntimeError, match="injected embedding failure"):
            _embedding_metal.compute_point_charge_attraction_metal(
                field_small, basis, chunk_bytes=chunk_128k
            )
        assert mx.set_cache_limit(sentinel_cache) == sentinel_cache
    finally:
        mx.set_cache_limit(prev_cache)


# ---------------------------------------------------------------------------
# 6. benchmark_qc_dispatch.py Step 3a CLI dev-mode checks
# ---------------------------------------------------------------------------


def test_benchmark_qc_dispatch_structural_only_zero_alloc_and_no_solvers(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bench = _load_benchmark_qc_dispatch()

    def _forbidden(name: str):
        def _boom(*_args, **_kwargs):
            raise AssertionError(f"{name} must not be called in --structural-only mode")

        return _boom

    monkeypatch.setattr(bench, "_make_case", _forbidden("_make_case"))
    monkeypatch.setattr(bench._admission, "admit", _forbidden("admit"))
    monkeypatch.setattr(bench, "run_rhf", _forbidden("run_rhf"))
    monkeypatch.setattr(bench, "run_uhf", _forbidden("run_uhf"))
    monkeypatch.setattr(bench, "_run_rimp2_impl", _forbidden("_run_rimp2_impl"))
    monkeypatch.setattr(bench, "_run_riump2_impl", _forbidden("_run_riump2_impl"))
    monkeypatch.setattr(bench, "qc_gemm", _forbidden("qc_gemm"))
    monkeypatch.setattr(bench, "ensure_ozaki_available", _forbidden("ensure_ozaki_available"))
    monkeypatch.setattr(bench.mx, "device_info", _forbidden("mx.device_info"))
    monkeypatch.setattr(bench.mx, "set_cache_limit", _forbidden("mx.set_cache_limit"))
    monkeypatch.setattr(bench.mx, "clear_cache", _forbidden("mx.clear_cache"))
    monkeypatch.setattr(bench.mx, "reset_peak_memory", _forbidden("mx.reset_peak_memory"))

    for method, case_name in (
        ("mp2", "68_258_1080_f19"),
        ("rhf", "occ256_init_density"),
        ("ump2", "tail_frozen"),
        ("exchange", "4096x512"),
    ):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "benchmark_qc_dispatch.py",
                "--mode",
                "dev",
                "--method",
                method,
                "--case",
                case_name,
                "--structural-only",
            ],
        )
        bench.main()
        lines = [ln for ln in capsys.readouterr().out.strip().splitlines() if ln]
        assert len(lines) == 2
        header = json.loads(lines[0])
        row = json.loads(lines[1])
        assert header["execution_kind"] == "structural-only"
        assert header["device"] == "not-probed"
        assert header["power_mode"] is None
        assert header["ozaki_available"] is None
        assert header["evidence_status"] == "unverified"
        assert header["calibration_eligible"] is False

        assert row["method"] == method
        assert row["execution_kind"] == "structural-only"
        assert row["executed_route"] is None
        assert row["auto_backend"] is None
        assert row["comparison_status"] == "not_compared"
        assert row["compared_backends"] == []
        assert row["parity_checked"] is False
        assert row["parity_passed"] is None
        assert row["max_abs_error"] is None
        assert row["max_abs_difference"] is None
        assert row["check_passed"] is None
        assert row["seconds"] is None
        assert row["calibration_eligible"] is False
        assert row["evidence_status"] == "unverified"
        assert row["calibration_disqualifications"]

        assumptions = row["assumptions"]
        assert assumptions == row["planner"]["assumptions"]
        assert assumptions["hardware_probed"] is False
        assert assumptions["operands_materialized"] is False
        assert assumptions["actual_route_observed"] is False
        assert assumptions["actual_parity_observed"] is False
        assert assumptions["assumed_hardware"]
        assert assumptions["assumed_operand_value_bounds"]
        assert row["planner"]["plan_basis"] == "metadata-shape-only"

        if method == "mp2":
            planner = row["planner"]
            assert planner["planned_backend"] == "ozaki"
            assert isinstance(planner["block_size"], int) and planner["block_size"] >= 1
            assert planner["resident_factor_bytes"] == 8 * (1080 + 1) * 326 * 326
        elif method == "exchange":
            planner = row["planner"]
            assert planner["route_policy"] == "forced-explicit-backends"
            assert planner["forced_routes"] == ["cpu", "ozaki"]
            assert "planned_backend" not in planner
            assert "workspace_fit" in planner
            assert "hypothetical_auto_gates" in planner
        assert row["memory_checked"] is False
        assert row["memory_gate_passed"] is None


def test_benchmark_qc_dispatch_dev_bounds_reject_oversized_before_alloc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench = _load_benchmark_qc_dispatch()

    def _no_alloc(*_args, **_kwargs):
        raise AssertionError("_make_case must not run for oversized dev requests")

    monkeypatch.setattr(bench, "_make_case", _no_alloc)

    for argv in (
        [
            "benchmark_qc_dispatch.py",
            "--mode",
            "dev",
            "--method",
            "mp2",
            "--case",
            "68_258_1080_f19",
        ],
        [
            "benchmark_qc_dispatch.py",
            "--mode",
            "dev",
            "--method",
            "exchange",
            "--case",
            "1024x1024",
        ],
        [
            "benchmark_qc_dispatch.py",
            "--mode",
            "dev",
            "--method",
            "exchange",
            "--case",
            "4096x1",
        ],
        [
            "benchmark_qc_dispatch.py",
            "--mode",
            "dev",
            "--method",
            "rhf",
            "--case",
            "720,1,1",
        ],
        [
            "benchmark_qc_dispatch.py",
            "--mode",
            "dev",
            "--method",
            "uhf",
            "--case",
            "720,1,1",
        ],
        [
            "benchmark_qc_dispatch.py",
            "--mode",
            "dev",
            "--method",
            "mp2",
            "--case",
            "511,1,1,510",
        ],
        [
            "benchmark_qc_dispatch.py",
            "--mode",
            "dev",
            "--method",
            "ump2",
            "--case",
            "511,1,1,510",
        ],
        [
            "benchmark_qc_dispatch.py",
            "--mode",
            "dev",
            "--method",
            "ump2",
            "--case",
            "510,2,1,508",
        ],
        ["benchmark_qc_dispatch.py", "--mode", "dev", "--method", "mp2", "--case", "32,128,512,0"],
        ["benchmark_qc_dispatch.py", "--mode", "dev", "--method", "rhf", "--case", "occ256"],
        [
            "benchmark_qc_dispatch.py",
            "--mode",
            "dev",
            "--method",
            "mp2",
            "--case",
            "dev_small",
            "--repeats",
            "6",
        ],
    ):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as exc:
            bench.main()
        assert exc.value.code != 0

    for method, shape in (
        ("exchange", (4096, 1)),
        ("rhf", (720, 1, 1)),
        ("uhf", (720, 1, 1)),
        ("mp2", (511, 1, 1, 510)),
        ("ump2", (510, 2, 1, 508)),
    ):
        with pytest.raises(ValueError, match="exceeds --mode dev"):
            bench._validate_dev_numerical_budget(method, bench._BenchCase("leak", shape), 1)
    with pytest.raises(ValueError, match="limits --repeats"):
        bench._validate_dev_numerical_budget(
            "mp2", bench._BenchCase("dev_small", (8, 12, 32, 2), dev_only=True), 3
        )


def test_benchmark_qc_dispatch_dev_numerical_smoke_and_missing_candidate(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bench = _load_benchmark_qc_dispatch()
    monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "cpu")

    # Tiny per-channel numerical smoke runs stay unverified and non-calibrating.
    for argv, method, extra_key in (
        (
            ["benchmark_qc_dispatch.py", "--mode", "dev", "--method", "mp2", "--case", "dev_small"],
            "mp2",
            "same_spin_max_abs_diff",
        ),
        (
            [
                "benchmark_qc_dispatch.py",
                "--mode",
                "dev",
                "--method",
                "rhf",
                "--case",
                "dev_init_density",
            ],
            "rhf",
            "fock_max_abs_diff",
        ),
        (
            ["benchmark_qc_dispatch.py", "--mode", "dev", "--method", "uhf", "--case", "dev_small"],
            "uhf",
            "fock_alpha_max_abs_diff",
        ),
        (
            [
                "benchmark_qc_dispatch.py",
                "--mode",
                "dev",
                "--method",
                "ump2",
                "--case",
                "dev_tail_frozen",
            ],
            "ump2",
            "alpha_alpha_max_abs_diff",
        ),
    ):
        monkeypatch.setattr(sys, "argv", argv)
        bench.main()
        lines = [ln for ln in capsys.readouterr().out.strip().splitlines() if ln]
        assert len(lines) == 2
        header = json.loads(lines[0])
        row = json.loads(lines[1])
        assert header["workload"] == "non-quiescent/dev-qualitative"
        assert header["calibration_eligible"] is False
        assert header["evidence_status"] == "unverified"
        assert row["method"] == method
        assert row["execution_kind"] == "dev-numerical-smoke"
        assert row["calibration_eligible"] is False
        assert row["evidence_status"] == "unverified"
        assert row["comparison_status"] == "compared"
        assert row["compared_backends"] == ["auto"]
        assert row["parity_checked"] is True
        assert row["parity_passed"] is True
        assert row["max_abs_error"] <= 1e-10
        assert row["check_passed"] is True
        assert row["ozaki_available"] is False
        assert row["source_sha"] and row["source_sha256"] and row["fixture_digest"]
        assert extra_key in row
        assert "stage_telemetry" in row
        if method in ("mp2", "ump2"):
            assert row["transform_seconds"] is not None
            assert row["contraction_seconds"] is not None
            assert len(row["transform_seconds"]["cpu"]) == 1
            assert len(row["contraction_seconds"]["cpu"]) == 1

    # Single-backend run without a candidate reports not_compared (no self-comparison).
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_qc_dispatch.py",
            "--mode",
            "dev",
            "--method",
            "exchange",
            "--case",
            "dev_small",
        ],
    )
    bench.main()
    ex_lines = [ln for ln in capsys.readouterr().out.strip().splitlines() if ln]
    assert len(ex_lines) == 2
    ex_row = json.loads(ex_lines[1])
    assert ex_row["comparison_status"] == "not_compared"
    assert ex_row["compared_backends"] == []
    assert ex_row["parity_checked"] is False
    assert ex_row["parity_passed"] is None
    assert ex_row["max_abs_error"] is None
    assert ex_row["max_abs_difference"] is None
    assert ex_row["check_passed"] is None

    # Unavailable Metal memory counters report None / memory_checked=False.
    with monkeypatch.context() as mp:
        mp.setattr(bench.mx.metal, "is_available", lambda: False)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "benchmark_qc_dispatch.py",
                "--mode",
                "dev",
                "--method",
                "exchange",
                "--case",
                "dev_small",
            ],
        )
        bench.main()
        nm_lines = [ln for ln in capsys.readouterr().out.strip().splitlines() if ln]
        nm_row = json.loads(nm_lines[1])
        assert nm_row["memory_checked"] is False
        assert nm_row["memory_gate_passed"] is None
        assert nm_row["sampled_active_plus_cache_bytes"] is None
        assert nm_row["peak_active_bytes"] is None

    def _mem_boom():
        raise RuntimeError("no memory counter")

    with monkeypatch.context() as mp:
        mp.setattr(bench.mx, "get_active_memory", _mem_boom)
        assert bench._active_plus_cache_bytes() is None

    # Route verifier allows mixed BLAS and GPU on Ozaki, rejects all-BLAS
    # Ozaki fallback, and raises on GPU contractions under CPU routing.
    mixed = (
        GemmInfo("blas", "exact cpu coulomb j"),
        GemmInfo("gpu", "prepacked Metal 4"),
    )
    assert bench._verify_route("mp2", "auto", "ozaki", mixed) == (True, None)
    assert bench._verify_route(
        "rhf", "ozaki", "ozaki", (GemmInfo("blas", "small half-transform"),)
    ) == (False, "ozaki_fell_back_to_blas")
    with pytest.raises(RuntimeError, match="Unexpected GPU contraction"):
        bench._verify_route("mp2", "cpu", "cpu", (GemmInfo("gpu", "bad"),))


def test_benchmark_qc_dispatch_formal_intent_and_eligibility_gate(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bench = _load_benchmark_qc_dispatch()

    for argv in (
        ["benchmark_qc_dispatch.py", "--mode", "dev", "--method", "mp2", "--crossover"],
        ["benchmark_qc_dispatch.py", "--mode", "dev"],
        ["benchmark_qc_dispatch.py", "--mode", "formal", "--method", "mp2", "--case", "dev_small"],
        [
            "benchmark_qc_dispatch.py",
            "--mode",
            "formal",
            "--method",
            "mp2",
            "--case",
            "8_64_256_f0",
            "--structural-only",
        ],
    ):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as exc:
            bench.main()
        assert exc.value.code != 0
    capsys.readouterr()

    base = {
        "mode": "formal",
        "structural_only": False,
        "dev_only_case": False,
        "repeats": 6,
        "counterbalanced": True,
        "parity_checked": True,
        "parity_passed": True,
        "compared_backends": ["ozaki"],
        "route_checks_passed": True,
        "memory_checks_passed": True,
        "power_mode": "powermode 0",
        "memory_cap_bytes": 512 << 20,
        "ac_power_verified": True,
        "quiescent_host_verified": True,
        "calibration_window_approved": True,
    }
    assert bench._evaluate_formal_row_eligibility(**base) == (True, "current-verified", [])

    # Raw powermode string alone cannot authorize calibration eligibility.
    for missing_gate in (
        {"ac_power_verified": False},
        {"quiescent_host_verified": False},
        {"calibration_window_approved": False},
        {"repeats": 5},
        {"power_mode": "powermode 1"},
        {"power_mode": None},
        {"parity_checked": False},
        {"compared_backends": ["auto"]},
        {"counterbalanced": False},
        {"structural_only": True},
        {"memory_checked": False, "memory_checks_passed": None},
        {"memory_cap_bytes": None},
        {"memory_cap_bytes": 0},
        {"memory_checks_passed": False},
    ):
        eligible, status, reasons = bench._evaluate_formal_row_eligibility(**(base | missing_gate))
        assert eligible is False
        assert status == "unverified"
        assert reasons

    assert "memory_cap_undeclared" in bench._evaluate_formal_row_eligibility(
        **(base | {"memory_cap_bytes": None})
    )[2]
    assert "memory_exceeded_declared_cap" in bench._evaluate_formal_row_eligibility(
        **(base | {"memory_checks_passed": False})
    )[2]

    for bad_cap in ("0", "-1"):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "benchmark_qc_dispatch.py",
                "--mode",
                "dev",
                "--method",
                "exchange",
                "--case",
                "dev_small",
                "--memory-cap-bytes",
                bad_cap,
            ],
        )
        with pytest.raises(SystemExit) as exc:
            bench.main()
        assert exc.value.code != 0
    capsys.readouterr()

    # CLI --mode formal records intent only and stays unverified even with 6 paired repeats.
    monkeypatch.setattr(bench, "ensure_ozaki_available", lambda: None)
    monkeypatch.setattr(bench, "_power_mode", lambda: "powermode 0")

    def _stub_gemm(a, b, *, op_b="T", backend="cpu", allow_cpu_fallback_for_small=False):
        del op_b, allow_cpu_fallback_for_small
        route = "gpu" if backend == "ozaki" else "blas"
        return a @ b.T, GemmInfo(route, "stubbed test contraction")

    monkeypatch.setattr(bench, "qc_gemm", _stub_gemm)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_qc_dispatch.py",
            "--mode",
            "formal",
            "--method",
            "exchange",
            "--case",
            "16x16",
            "--repeats",
            "6",
        ],
    )
    bench.main()
    lines = [ln for ln in capsys.readouterr().out.strip().splitlines() if ln]
    assert len(lines) == 2
    header = json.loads(lines[0])
    row = json.loads(lines[1])
    assert header["evidence_status"] == "unverified"
    assert header["calibration_eligible"] is False
    assert header["workload"] == "formal-calibration-intent"
    assert header["declared_memory_cap_bytes"] == 512 << 20
    assert row["declared_memory_cap_bytes"] == 512 << 20
    assert row["evidence_status"] == "unverified"
    assert row["calibration_eligible"] is False
    assert row["comparison_status"] == "compared"
    assert row["parity_passed"] is True
    assert "AC power supply is unverified" in row["calibration_disqualifications"]
    assert "quiescent host state is unverified" in row["calibration_disqualifications"]
    assert "approved calibration window is unverified" in row["calibration_disqualifications"]

    # Dev mode without a cap records counters without claiming a cap pass.
    with monkeypatch.context() as mp:
        mp.setattr(bench, "_active_plus_cache_bytes", lambda: 2048)
        mp.setattr(bench, "_peak_memory_bytes", lambda: 4096)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "benchmark_qc_dispatch.py",
                "--mode",
                "dev",
                "--method",
                "exchange",
                "--case",
                "dev_small",
            ],
        )
        bench.main()
        dev_lines = [ln for ln in capsys.readouterr().out.strip().splitlines() if ln]
        dev_row = json.loads(dev_lines[1])
        assert dev_row["memory_checked"] is True
        assert dev_row["declared_memory_cap_bytes"] is None
        assert dev_row["memory_gate_passed"] is None

        # Explicit dev cap passes when both counters fit and fails when either exceeds it.
        for cap_str, expected_pass in (("4096", True), ("3000", False), ("1024", False)):
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "benchmark_qc_dispatch.py",
                    "--mode",
                    "dev",
                    "--method",
                    "exchange",
                    "--case",
                    "dev_small",
                    "--memory-cap-bytes",
                    cap_str,
                ],
            )
            bench.main()
            cap_lines = [ln for ln in capsys.readouterr().out.strip().splitlines() if ln]
            cap_row = json.loads(cap_lines[1])
            assert cap_row["memory_checked"] is True
            assert cap_row["declared_memory_cap_bytes"] == int(cap_str)
            assert cap_row["memory_gate_passed"] is expected_pass
            if not expected_pass:
                assert "memory_exceeded_declared_cap" in cap_row["calibration_disqualifications"]

        # Formal mode disqualifies when sampled or peak memory exceeds the declared cap.
        mp.setattr(bench, "_active_plus_cache_bytes", lambda: (512 << 20) + 1)
        mp.setattr(bench, "_peak_memory_bytes", lambda: 1024)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "benchmark_qc_dispatch.py",
                "--mode",
                "formal",
                "--method",
                "exchange",
                "--case",
                "16x16",
                "--repeats",
                "6",
            ],
        )
        bench.main()
        over_lines = [ln for ln in capsys.readouterr().out.strip().splitlines() if ln]
        over_row = json.loads(over_lines[1])
        assert over_row["declared_memory_cap_bytes"] == 512 << 20
        assert over_row["memory_gate_passed"] is False
        assert "memory_exceeded_declared_cap" in over_row["calibration_disqualifications"]

        mp.setattr(bench, "_active_plus_cache_bytes", lambda: 1024)
        mp.setattr(bench, "_peak_memory_bytes", lambda: (512 << 20) + 1)
        bench.main()
        peak_lines = [ln for ln in capsys.readouterr().out.strip().splitlines() if ln]
        peak_row = json.loads(peak_lines[1])
        assert peak_row["memory_gate_passed"] is False
        assert "memory_exceeded_declared_cap" in peak_row["calibration_disqualifications"]


def test_benchmark_qc_dispatch_rejects_silent_ozaki_blas_fallback_all_methods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench = _load_benchmark_qc_dispatch()
    blas_only = (GemmInfo("blas", "fell back to host BLAS"),)

    for method in ("exchange", "rhf", "uhf", "mp2", "ump2"):
        assert bench._verify_route(method, "ozaki", "ozaki", blas_only) == (
            False,
            "ozaki_fell_back_to_blas",
        )
        assert bench._verify_route(method, "ozaki", "ozaki", ()) == (
            False,
            "ozaki_fell_back_to_blas",
        )
        assert bench._verify_route(method, "auto", "ozaki", blas_only) == (
            False,
            "ozaki_fell_back_to_blas",
        )

    # Spy RHF returning backend_used="ozaki" while every GEMM fell back to BLAS.
    fock_stub = np.eye(8, dtype=np.float64)

    def _spy_run_rhf(integrals, *, config, initial_density=None):
        del integrals, initial_density
        if config.backend == "ozaki":
            return SimpleNamespace(
                total_energy=-1.25,
                fock_matrix=fock_stub,
                gemm_info=blas_only,
                backend_used="ozaki",
                converged=True,
            )
        return SimpleNamespace(
            total_energy=-1.25,
            fock_matrix=fock_stub,
            gemm_info=(),
            backend_used="cpu",
            converged=True,
        )

    monkeypatch.setattr(bench, "run_rhf", _spy_run_rhf)
    rhf_row = bench._measure(
        "rhf",
        bench._BenchCase("spy_rhf", (8, 4, 8)),
        1,
        mode="dev",
        include_ozaki=True,
        power_mode="powermode 0",
        source_sha="deadbeef",
        source_sha256="0" * 64,
        memory_cap_bytes=512 << 20,
    )
    assert rhf_row["route_checks_passed"] is False
    assert rhf_row["ozaki_gpu_executed"] is False
    assert rhf_row["calibration_eligible"] is False
    assert rhf_row["speedup"] is None
    assert rhf_row["executed_route"] == "cpu"
    assert "ozaki_fell_back_to_blas" in rhf_row["route_failure_reasons"]
    assert "route verification did not pass" in rhf_row["calibration_disqualifications"]
    assert "ozaki_fell_back_to_blas" in rhf_row["calibration_disqualifications"]

    # Spy MP2 returning backend_used="ozaki" with all-BLAS GemmInfo.
    def _spy_rimp2(reference, integrals, *, config, profile=None):
        del reference, integrals
        if profile is not None:
            profile["b_iap_transform_s"] = 0.001
            profile["prepack_s"] = 0.001
            profile["contract_reduce_s"] = 0.002
        if config.backend == "ozaki":
            return SimpleNamespace(
                same_spin_energy=-0.1,
                opposite_spin_energy=-0.2,
                correlation_energy=-0.3,
                gemm_info=blas_only,
                backend_used="ozaki",
            )
        return SimpleNamespace(
            same_spin_energy=-0.1,
            opposite_spin_energy=-0.2,
            correlation_energy=-0.3,
            gemm_info=(),
            backend_used="cpu",
        )

    monkeypatch.setattr(bench, "_run_rimp2_impl", _spy_rimp2)
    mp2_row = bench._measure(
        "mp2",
        bench._BenchCase("spy_mp2", (4, 4, 8, 0)),
        1,
        mode="dev",
        include_ozaki=True,
        power_mode="powermode 0",
        source_sha="deadbeef",
        source_sha256="0" * 64,
        memory_cap_bytes=512 << 20,
    )
    assert mp2_row["route_checks_passed"] is False
    assert mp2_row["ozaki_gpu_executed"] is False
    assert mp2_row["calibration_eligible"] is False
    assert mp2_row["speedup"] is None
    assert mp2_row["executed_route"] == "cpu"
    assert "ozaki_fell_back_to_blas" in mp2_row["route_failure_reasons"]
    assert "route verification did not pass" in mp2_row["calibration_disqualifications"]


def test_benchmark_qc_dispatch_ozaki_gpu_flag_and_per_backend_peak_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench = _load_benchmark_qc_dispatch()
    fock_stub = np.eye(8, dtype=np.float64)
    current_peak = {"value": 0}
    reset_count = {"value": 0}
    call_index = {"value": 0}

    def _spy_reset() -> None:
        reset_count["value"] += 1
        current_peak["value"] = 0

    def _spy_run_rhf(integrals, *, config, initial_density=None):
        del integrals, initial_density
        idx = call_index["value"]
        call_index["value"] += 1
        # Warmup (first 3 calls for 3 backends) spikes memory high.
        if idx < 3:
            current_peak["value"] = max(current_peak["value"], 999_999)
        elif config.backend == "ozaki":
            current_peak["value"] = max(current_peak["value"], 4096)
        else:
            current_peak["value"] = max(current_peak["value"], 1024)
        if config.backend == "ozaki":
            return SimpleNamespace(
                total_energy=-1.25,
                fock_matrix=fock_stub,
                gemm_info=(
                    GemmInfo("blas", "exact cpu coulomb j"),
                    GemmInfo("gpu", "ozaki metal"),
                ),
                backend_used="ozaki",
                converged=True,
            )
        return SimpleNamespace(
            total_energy=-1.25,
            fock_matrix=fock_stub,
            gemm_info=(),
            backend_used="cpu",
            converged=True,
        )

    monkeypatch.setattr(bench, "run_rhf", _spy_run_rhf)
    monkeypatch.setattr(bench, "_reset_peak_memory", _spy_reset)
    monkeypatch.setattr(bench, "_peak_memory_bytes", lambda: current_peak["value"])
    monkeypatch.setattr(bench, "_active_plus_cache_bytes", lambda: current_peak["value"])

    row = bench._measure(
        "rhf",
        bench._BenchCase("spy_rhf_gpu", (8, 4, 8)),
        6,
        mode="formal",
        include_ozaki=True,
        power_mode="powermode 0",
        source_sha="deadbeef",
        source_sha256="0" * 64,
        memory_cap_bytes=512 << 20,
    )
    assert row["route_checks_passed"] is True
    assert row["ozaki_gpu_executed"] is True
    assert row["auto_backend"] == "cpu"
    assert row["executed_route"] == "ozaki"
    assert row["speedup"] is not None
    # 6 measured repeats across 3 backends reset peak memory 18 times after warmup.
    assert reset_count["value"] == 18
    assert row["peak_active_bytes"] == 4096
    assert row["peak_active_bytes_by_backend"] == {
        "cpu": 1024,
        "auto": 1024,
        "ozaki": 4096,
    }
