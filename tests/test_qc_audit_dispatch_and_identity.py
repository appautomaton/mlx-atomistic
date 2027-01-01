"""Regression tests for QC identity validation, Ozaki dispatch, dynamic range, and telemetry."""

from __future__ import annotations

import math
import struct
from contextlib import nullcontext
from dataclasses import replace

import numpy as np
import pytest

from mlx_atomistic._ozaki import GemmInfo
from mlx_atomistic._ozaki.policy import MAX_WORKSPACE, Hardware
from mlx_atomistic._ozaki.workspace import input_usage, tile_usage
from mlx_atomistic.qc import (
    BasisSet,
    BasisShell,
    MolecularSystem,
    PointChargeField,
    RHFConfig,
    RHFResult,
    RIIntegrals,
    RIUMP2Config,
    UHFConfig,
    UHFResult,
    _backend,
    _dispatch,
    _eri_metal,
    _mp2_metal,
    _ump2_metal,
    _validation,
    build_ri_b_tensor,
    build_ri_integrals,
    load_basis,
    run_rhf,
    run_rimp2,
    run_riump2,
    run_uhf,
)
from mlx_atomistic.qc import integrals as _integrals_mod
from mlx_atomistic.qc import rhf as _rhf_mod
from mlx_atomistic.qc import rohf as _rohf_mod
from mlx_atomistic.qc import uhf as _uhf_mod
from mlx_atomistic.qc import ump2 as _ump2_mod

_FAKE_APPLE10 = Hardware("darwin", True, True, 27, 10, 32 << 30)


def _fake_ozaki_available(workspace: int = MAX_WORKSPACE) -> Hardware:
    _ = workspace
    return _FAKE_APPLE10


def _h2_system(z_bond: float = 1.4, *, axis: str = "z", swap: bool = False) -> MolecularSystem:
    if axis == "z":
        coords = [[0.0, 0.0, 0.0], [0.0, 0.0, z_bond]]
    else:
        coords = [[0.0, 0.0, 0.0], [z_bond, 0.0, 0.0]]
    if swap:
        coords = [coords[1], coords[0]]
    return MolecularSystem.from_positions(["H", "H"], coords, unit="bohr")


def _astra_symmetric_pc(*, include_nuc_mm: bool) -> PointChargeField:
    # Symmetric +/-0.25 e field on H2(0,0,0)-(0,0,1.4) has exact E_nuc_mm == 0.0
    # even when include_nuc_mm=True, while strongly polarizing V_mm.
    return PointChargeField(
        coords_bohr=np.array([[1.3, 0.0, 2.7], [1.3, 0.0, -1.3]], dtype=np.float64),
        charges=np.array([0.25, -0.25], dtype=np.float64),
        include_nuc_mm=include_nuc_mm,
    )


def _make_budget_checked_ozaki_spy(
    budget: int,
    calls: list[tuple[int, int, int, bool]],
):
    """Spy on ozaki_gemm enforcing the exact _ozaki/metal.py:889-893 workspace bounds."""

    def _spy(
        a: np.ndarray,
        b: np.ndarray,
        *,
        op_b: str = "N",
        backend: str = "gpu",
        workspace: int = MAX_WORKSPACE,
        return_info: bool = False,
        **kwargs,
    ):
        _ = backend, kwargs
        right = b.T if op_b == "T" else b
        m, k = a.shape
        n = right.shape[1]
        shared = (a is b and op_b == "T") or (
            op_b == "T" and a.shape == b.shape and np.shares_memory(a, b)
        )
        eff = min(workspace, MAX_WORKSPACE, budget)
        inputs = input_usage(m, n, k, False, shared=shared)
        if inputs.peak_bytes >= eff:
            raise MemoryError("Resident binary64 inputs exceed the workspace budget")
        minimum = tile_usage(1, 1, k, (18,))
        if inputs.peak_bytes + minimum.peak_bytes > eff:
            raise MemoryError("Workspace cannot fit one padded output tile")
        calls.append((m, n, k, shared))
        out = np.asarray(a @ right, dtype=np.float64)
        info = GemmInfo(
            "gpu",
            "budget-checked spy",
            prefixes=(18,),
            slabs=1,
            tiles=1,
            peak_bytes=inputs.peak_bytes + minimum.peak_bytes,
            copy_bytes=inputs.copy_bytes,
        )
        return (out, info) if return_info else out

    return _spy


def test_p1b_validation_fingerprints_and_mp2_ump2_identity_rejection() -> None:
    """Verify P1-B identity fingerprints and MP2/UMP2 stale/swapped/embedding rejection."""

    h2_z = _h2_system(1.4, axis="z")
    h2_x = _h2_system(1.4, axis="x")
    h2_swap = _h2_system(1.4, axis="z", swap=True)

    pc_true = _astra_symmetric_pc(include_nuc_mm=True)
    pc_false = _astra_symmetric_pc(include_nuc_mm=False)
    pc_empty = PointChargeField(
        np.empty((0, 3), dtype=np.float64),
        np.empty((0,), dtype=np.float64),
    )
    pc_zero = PointChargeField(
        np.array([[1.3, 0.0, 2.7]], dtype=np.float64),
        np.array([0.0], dtype=np.float64),
    )

    # Electronic embedding fingerprint is invariant to include_nuc_mm and distinguishes vacuum.
    fp_true = _validation.compute_electronic_embedding_fingerprint(pc_true)
    fp_false = _validation.compute_electronic_embedding_fingerprint(pc_false)
    assert fp_true == fp_false
    assert fp_true != _validation.VACUUM_EMBEDDING_FINGERPRINT
    assert _validation.compute_electronic_embedding_fingerprint(None) == (
        _validation.VACUUM_EMBEDDING_FINGERPRINT
    )
    assert _validation.compute_electronic_embedding_fingerprint(pc_empty) == (
        _validation.VACUUM_EMBEDDING_FINGERPRINT
    )
    assert _validation.compute_electronic_embedding_fingerprint(pc_zero) == (
        _validation.VACUUM_EMBEDDING_FINGERPRINT
    )
    assert _validation.is_embedded_fingerprint(fp_true)
    assert not _validation.is_embedded_fingerprint(_validation.VACUUM_EMBEDDING_FINGERPRINT)
    assert not _validation.is_embedded_fingerprint(None)

    # Swapped-frame H2 STO-3G has identical overlap and nuclear_repulsion_energy
    # yet distinct geometry/basis fingerprints.
    ri_z = build_ri_integrals(h2_z, "sto-3g", aux_basis="def2-svp-jkfit")
    ri_x = build_ri_integrals(h2_x, "sto-3g", aux_basis="def2-svp-jkfit")
    ri_swap = build_ri_integrals(h2_swap, "sto-3g", aux_basis="def2-svp-jkfit")
    np.testing.assert_allclose(ri_z.overlap, ri_x.overlap, atol=1e-15)
    assert ri_z.nuclear_repulsion_energy == pytest.approx(ri_x.nuclear_repulsion_energy)
    assert ri_z.geometry_basis_fingerprint != ri_x.geometry_basis_fingerprint
    assert ri_z.geometry_basis_fingerprint != ri_swap.geometry_basis_fingerprint

    rhf_z = run_rhf(ri_z, config=RHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10))
    uhf_z = run_uhf(
        ri_z, spin=0, config=UHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)
    )

    # Swapped-frame rejection in both run_rimp2 and run_riump2.
    with pytest.raises(ValueError, match="fingerprint"):
        run_rimp2(rhf_z, ri_x)
    with pytest.raises(ValueError, match="fingerprint"):
        run_rimp2(rhf_z, ri_swap)
    with pytest.raises(ValueError, match="fingerprint"):
        run_rimp2(rhf_z, ri_z, system=h2_x)
    with pytest.raises(ValueError, match="fingerprint"):
        run_rimp2(rhf_z, b_tensor=ri_z.b_tensor, system=h2_x)
    with pytest.raises(ValueError, match="fingerprint"):
        run_riump2(uhf_z, ri_x)
    with pytest.raises(ValueError, match="fingerprint"):
        run_riump2(uhf_z, ri_z, system=h2_x)

    # Vacuum vs embedded rejection for both include_nuc_mm=True and include_nuc_mm=False.
    for pc in (pc_true, pc_false):
        ri_emb = build_ri_integrals(h2_z, "sto-3g", aux_basis="def2-svp-jkfit", point_charges=pc)
        assert ri_emb.nuclear_repulsion_energy == pytest.approx(ri_z.nuclear_repulsion_energy)
        rhf_emb = run_rhf(
            ri_emb, config=RHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)
        )
        uhf_emb = run_uhf(
            ri_emb, spin=0, config=UHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)
        )
        with pytest.raises(ValueError, match="embedding"):
            run_rimp2(rhf_z, ri_emb)
        with pytest.raises(ValueError, match="embedding"):
            run_rimp2(rhf_emb, ri_z)
        with pytest.raises(ValueError, match="embedding"):
            run_riump2(uhf_z, ri_emb)
        with pytest.raises(ValueError, match="embedding"):
            run_riump2(uhf_emb, ri_z)
        with pytest.raises(ValueError, match="embedding"):
            run_riump2(uhf_z, b_tensor=ri_emb.b_tensor, system=h2_z, point_charges=pc)

        # Missing embedding metadata on manually built SCF results is rejected for embedded runs.
        manual_rhf = RHFResult(
            converged=True,
            iterations=1,
            total_energy=rhf_emb.total_energy,
            electronic_energy=rhf_emb.electronic_energy,
            nuclear_repulsion_energy=rhf_emb.nuclear_repulsion_energy,
            orbital_energies=rhf_emb.orbital_energies,
            mo_coefficients=rhf_emb.mo_coefficients,
            density_matrix=rhf_emb.density_matrix,
            overlap_matrix=rhf_emb.overlap_matrix,
            fock_matrix=rhf_emb.fock_matrix,
            n_occ=rhf_emb.n_occ,
            n_mo=rhf_emb.n_mo,
            backend_used="cpu",
            gemm_info=(),
            max_diis_error=0.0,
        )
        manual_uhf = UHFResult(
            converged=True,
            iterations=1,
            total_energy=uhf_emb.total_energy,
            electronic_energy=uhf_emb.electronic_energy,
            nuclear_repulsion_energy=uhf_emb.nuclear_repulsion_energy,
            mo_energies_alpha=uhf_emb.mo_energies_alpha,
            mo_energies_beta=uhf_emb.mo_energies_beta,
            mo_coefficients_alpha=uhf_emb.mo_coefficients_alpha,
            mo_coefficients_beta=uhf_emb.mo_coefficients_beta,
            density_matrix_alpha=uhf_emb.density_matrix_alpha,
            density_matrix_beta=uhf_emb.density_matrix_beta,
            overlap_matrix=uhf_emb.overlap_matrix,
            fock_matrix_alpha=uhf_emb.fock_matrix_alpha,
            fock_matrix_beta=uhf_emb.fock_matrix_beta,
            n_alpha=uhf_emb.n_alpha,
            n_beta=uhf_emb.n_beta,
            n_mo=uhf_emb.n_mo,
            spin=0,
            s_squared=0.0,
            spin_contamination=0.0,
            multiplicity=1.0,
            max_diis_error=0.0,
        )
        with pytest.raises(ValueError, match="missing electronic embedding metadata"):
            run_rimp2(manual_rhf, ri_emb)
        with pytest.raises(ValueError, match="missing electronic embedding metadata"):
            run_riump2(manual_uhf, ri_emb)

    # RIIntegrals.replace recomputes embedding and core Hamiltonian fingerprints cleanly.
    ri_replaced = replace(ri_z, point_charges=pc_false)
    assert ri_replaced.electronic_embedding_fingerprint == fp_false
    with pytest.raises(ValueError, match="embedding"):
        run_rimp2(rhf_z, ri_replaced)

    # Validation helper checks aux_basis mismatch when requested.
    aux_ri = load_basis(h2_z, "def2-svp-ri")
    with pytest.raises(ValueError, match="auxiliary basis"):
        _validation.validate_integrals_identity(
            ri_z,
            system=h2_z,
            basis=load_basis(h2_z, "sto-3g"),
            aux_basis=aux_ri,
            point_charges=None,
        )


@pytest.mark.parametrize(
    "module,config,build",
    [
        (_rhf_mod, RHFConfig, _rhf_mod._build_exchange_half),
        (_uhf_mod, UHFConfig, _uhf_mod._build_spin_exchange_from_mo_ozaki),
        (_rohf_mod, _rohf_mod.ROHFConfig, _rohf_mod._build_spin_exchange_ozaki),
    ],
    ids=["rhf", "uhf", "rohf"],
)
def test_exchange_reports_blas_half_transforms_before_each_gram(monkeypatch, module, config, build):
    """Use the real crossover check and execute only the admitted Gram products on a CPU spy."""
    calls = []
    monkeypatch.setattr(module, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_backend, "ensure_ozaki_available", _fake_ozaki_available)
    spy = _make_budget_checked_ozaki_spy(MAX_WORKSPACE, calls)
    monkeypatch.setattr(_backend, "ozaki_gemm", spy)
    monkeypatch.setattr(_backend.mx, "stream", lambda dev: nullcontext())
    # The first panel needs two half-transforms. Its shorter successor fits in one.
    monkeypatch.setattr(module, "_half_transform_block", lambda *args, **kwargs: 2)
    b = np.arange(80.0).reshape(5, 4, 4)
    b = b + b.swapaxes(1, 2)
    cfg = config(backend="ozaki", ozaki_min_dim=2, ozaki_min_ops=0)
    exchange, infos = build(b, np.eye(4, 1), p_blk=3, config=cfg)
    np.testing.assert_array_equal(exchange, b[:, :, 0].T @ b[:, :, 0])
    assert calls == [(4, 4, 3, True), (4, 4, 2, True)]
    assert [info.route for info in infos] == ["blas", "blas", "gpu", "blas", "gpu"]
    for info in infos:
        if info.route == "blas":
            assert info.reason == "below ozaki crossover [occupied half-transform]"
            assert info.blas and info.copy_bytes == 0
        else:
            assert info.reason == "budget-checked spy"
            assert info.prefixes == (18,) and info.copy_bytes > 0


@pytest.mark.parametrize(
    "module,config,build",
    [
        (_rhf_mod, RHFConfig, _rhf_mod._build_exchange_half_from_density_ozaki),
        (_uhf_mod, UHFConfig, _uhf_mod._build_spin_exchange_from_density_ozaki),
    ],
    ids=["rhf", "uhf"],
)
def test_exchange_reports_both_density_products_on_blas(monkeypatch, module, config, build):
    monkeypatch.setattr(module, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_backend, "ensure_ozaki_available", _fake_ozaki_available)
    _, infos = build(np.eye(3)[None, :, :], np.eye(3), config=config(backend="ozaki"))
    assert [info.route for info in infos] == ["blas", "blas"]
    assert [info.reason for info in infos] == [
        "below ozaki crossover [density half-transform]",
        "below ozaki crossover",
    ]


def test_p1f_density_exchange_preflight_and_tiling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify P1-F Shape 1: (1024, 8, 128) at 96 MiB workspace never overflows Ozaki budget."""

    n_ao, n_aux, n_occ = 1024, 8, 128
    workspace = 96 << 20

    # Confirm the un-tiled second density-exchange GEMM alone exceeds 96 MiB.
    untiled_second = input_usage(n_ao, n_ao, n_aux * n_ao, False, shared=False)
    assert untiled_second.peak_bytes > workspace

    # Density-exchange slab planner shrinks bp so both GEMMs stay strictly inside 96 MiB.
    d_blk = _dispatch._density_exchange_block(n_ao, n_aux, budget=workspace, prefix=18)
    assert 1 <= d_blk < n_aux
    assert _backend.ozaki_gemm_fits(
        d_blk * n_ao, n_ao, n_ao, budget=workspace, prefix=18, shared=False
    )
    assert _backend.ozaki_gemm_fits(
        n_ao, n_ao, d_blk * n_ao, budget=workspace, prefix=18, shared=False
    )

    # When workspace cannot fit even 1 aux density slab, plan_exchange falls back to CPU.
    monkeypatch.setattr(_dispatch, "_auto_host", lambda ws: (_FAKE_APPLE10, 24 << 30))
    tiny_ws_cfg = RHFConfig(
        backend="auto",
        ozaki_workspace_bytes=16 << 20,
        ozaki_min_dim=0,
        ozaki_min_ops=0,
    )
    assert (
        _dispatch.plan_exchange(
            tiny_ws_cfg, n_ao, n_aux, (n_occ,), has_initial_density=True
        )[0]
        == "cpu"
    )

    # Execute both RHF and UHF density-exchange builders with strict budget enforcement.
    rng = np.random.default_rng(11)
    b_tensor = np.zeros((n_aux, n_ao, n_ao), dtype=np.float64)
    idx = np.arange(n_ao)
    for p in range(n_aux):
        b_tensor[p, idx, idx] = 0.25 + 0.05 * p
        b_tensor[p, 0, p + 1] = b_tensor[p, p + 1, 0] = 0.1 * (p + 1)
    d_half = rng.standard_normal((n_ao, 4)) * 0.05
    density = d_half @ d_half.T
    density = 0.5 * density + 0.5 * density.T

    calls: list[tuple[int, int, int, bool]] = []
    spy = _make_budget_checked_ozaki_spy(workspace, calls)
    monkeypatch.setattr(_backend, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_rhf_mod, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_uhf_mod, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_backend, "ozaki_gemm", spy)
    monkeypatch.setattr(_backend.mx, "stream", lambda dev: nullcontext())

    rhf_cfg = RHFConfig(
        backend="ozaki",
        ozaki_workspace_bytes=workspace,
        ozaki_min_dim=0,
        ozaki_min_ops=0,
    )
    k_rhf_oz, infos_rhf = _rhf_mod._build_exchange_half_from_density_ozaki(
        b_tensor, density, config=rhf_cfg
    )
    k_rhf_cpu = _rhf_mod._build_exchange_half_from_density(b_tensor, density)
    assert calls
    assert all(info.route == "gpu" for info in infos_rhf)
    np.testing.assert_allclose(k_rhf_oz, k_rhf_cpu, rtol=0.0, atol=1e-12)

    calls.clear()
    uhf_cfg = UHFConfig(
        backend="ozaki",
        ozaki_workspace_bytes=workspace,
        ozaki_min_dim=0,
        ozaki_min_ops=0,
    )
    k_uhf_oz, infos_uhf = _uhf_mod._build_spin_exchange_from_density_ozaki(
        b_tensor, density, config=uhf_cfg
    )
    k_uhf_cpu = _uhf_mod._build_spin_exchange_from_density(b_tensor, density)
    assert calls
    assert all(info.route == "gpu" for info in infos_uhf)
    np.testing.assert_allclose(k_uhf_oz, k_uhf_cpu, rtol=0.0, atol=1e-12)

    # Direct qc_gemm on the exact 128.02 MiB GEMM-2 shape tiles cleanly within 96 MiB.
    calls.clear()
    w_small = np.zeros((n_aux * n_ao, n_ao), dtype=np.float64)
    w_small[:16, :16] = rng.standard_normal((16, 16))
    b_small = np.zeros((n_aux * n_ao, n_ao), dtype=np.float64)
    b_small[:16, :16] = rng.standard_normal((16, 16))
    prod_tiled, info_tiled = _backend.qc_gemm(
        w_small,
        b_small,
        op_a="T",
        op_b="N",
        backend="ozaki",
        workspace=workspace,
        min_dim=0,
        min_ops=0,
    )
    assert info_tiled.route == "gpu"
    assert len(calls) > 1
    np.testing.assert_allclose(prod_tiled, w_small.T @ b_small, rtol=0.0, atol=1e-12)


def test_p1f_eigh_b_contraction_row_and_column_tiling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify P1-F Shape 2 planner math at 512 MiB and row/column tiling execution."""

    n_aux, n_eff, n_ao = 8192, 8191, 32
    n_cols = n_ao * n_ao
    workspace = MAX_WORKSPACE

    # Confirm the old un-tiled 1024-column chunk exceeded 512 MiB (576.04 MiB).
    untiled = input_usage(n_eff, n_cols, n_aux, False, shared=False)
    assert untiled.peak_bytes > workspace

    tiled = _backend.ozaki_tile_dims(n_eff, n_cols, n_aux, budget=workspace, prefix=18)
    assert tiled is not None
    row_blk, col_blk = tiled
    assert row_blk < n_eff
    assert _backend.ozaki_gemm_fits(
        row_blk, col_blk, n_aux, budget=workspace, prefix=18, shared=False
    )

    # Exercise contract_ri_b_metal on a small seeded dyadic shape where both row and
    # column dimensions split into full tiles plus tails under a 384 KiB budget.
    small_eff, small_aux, small_cols = 127, 128, 121
    small_workspace = 384 * 1024
    assert not _backend.ozaki_gemm_fits(
        small_eff, small_cols, small_aux, budget=small_workspace, prefix=18, shared=False
    )
    small_tiled = _backend.ozaki_tile_dims(
        small_eff, small_cols, small_aux, budget=small_workspace, prefix=18
    )
    assert small_tiled is not None
    small_row_blk, small_col_blk = small_tiled
    assert small_row_blk < small_eff
    assert small_col_blk < small_cols

    rng = np.random.default_rng(771)
    proj = rng.integers(-64, 65, size=(small_eff, small_aux)).astype(np.float64) * 2.0**-6
    eri_2d = rng.integers(-64, 65, size=(small_aux, small_cols)).astype(np.float64) * 2.0**-6

    calls: list[tuple[int, int, int, bool]] = []
    spy = _make_budget_checked_ozaki_spy(small_workspace, calls)
    monkeypatch.setattr(_backend, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_mp2_metal, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_mp2_metal, "bounded_qc_allocator", nullcontext)
    monkeypatch.setattr(_backend, "ozaki_gemm", spy)
    monkeypatch.setattr(_backend.mx, "stream", lambda dev: nullcontext())

    got = _mp2_metal.contract_ri_b_metal(
        proj,
        eri_2d,
        precision="fp64",
        workspace=small_workspace,
        min_dim=0,
        min_ops=0,
    )
    assert len(calls) >= 4
    assert any(m < small_eff for m, _, _, _ in calls)
    assert any(n < small_cols for _, n, _, _ in calls)
    assert len({m for m, _, _, _ in calls}) > 1
    assert len({n for _, n, _, _ in calls}) > 1
    assert sum(m * n for m, n, _, _ in calls) == small_eff * small_cols
    np.testing.assert_allclose(got, proj @ eri_2d, rtol=0.0, atol=1e-13)

    # Tiny workspace below a single (1, 1, 64) tile routes cleanly to CPU without crashing.
    calls.clear()
    got_tiny = _mp2_metal.contract_ri_b_metal(
        proj[:32, :64],
        eri_2d[:64, :16],
        precision="fp64",
        workspace=1024,
        min_dim=0,
        min_ops=0,
    )
    assert not calls
    np.testing.assert_allclose(got_tiny, proj[:32, :64] @ eri_2d[:64, :16], rtol=0.0, atol=1e-13)


def test_p1g_astra_replay_1_rhf_intra_row_dynamic_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify P1-G Replay 1: RHF (1024, 4, 256) with 2**90 null-space outlier keeps K[-1,-1]==1."""

    n_ao, n_aux, n_occ = 1024, 4, 256
    b_tensor = np.zeros((n_aux, n_ao, n_ao), dtype=np.float64)
    b_tensor[0, -1, 0] = 1.0
    b_tensor[0, 0, -1] = 1.0
    b_tensor[0, -1, -1] = float(2**90)
    c_occ = np.eye(n_ao, n_occ, dtype=np.float64)

    calls: list[tuple[int, int, int, bool]] = []
    spy = _make_budget_checked_ozaki_spy(MAX_WORKSPACE, calls)
    monkeypatch.setattr(_backend, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_rhf_mod, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_uhf_mod, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_backend, "ozaki_gemm", spy)
    monkeypatch.setattr(_backend.mx, "stream", lambda dev: nullcontext())

    cfg = RHFConfig(backend="ozaki", ozaki_min_dim=0, ozaki_min_ops=0)
    k_half, _ = _rhf_mod._build_exchange_half(b_tensor, c_occ, p_blk=n_aux, config=cfg)
    assert k_half[-1, -1] == pytest.approx(1.0, abs=1e-14)

    # Confirm UHF spin exchange also preserves K[-1, -1] == 1.0.
    uhf_cfg = UHFConfig(backend="ozaki", ozaki_min_dim=0, ozaki_min_ops=0)
    k_uhf, _ = _uhf_mod._build_spin_exchange_from_mo_ozaki(
        b_tensor, c_occ, p_blk=n_aux, config=uhf_cfg
    )
    assert k_uhf[-1, -1] == pytest.approx(1.0, abs=1e-14)

    # Direct qc_gemm rejects pre-rounding on B[0] @ C and routes to CPU binary64.
    l_res, info = _backend.qc_gemm(
        b_tensor[0],
        c_occ,
        backend="ozaki",
        min_dim=0,
        min_ops=0,
    )
    assert info.route == "blas"
    assert l_res[-1, 0] == pytest.approx(1.0, abs=1e-14)


def test_p1g_astra_replay_2_j2c_eigh_dynamic_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify P1-G Replay 2: J2c=diag(1*1023, 1e-14), 33 AO, E[0]=1, E[-1]=2**90 keeps B norm 1."""

    n_aux, n_ao = 1024, 33
    j2c = np.diag(np.concatenate([np.ones(n_aux - 1, dtype=np.float64), [1e-14]]))
    eri = np.zeros((n_aux, n_ao, n_ao), dtype=np.float64)
    eri[0, 0, 0] = 1.0
    eri[-1, 0, 0] = float(2**90)

    def _fail_if_ozaki_called(*args, **kwargs):
        pytest.fail("Adversarial dynamic-range J2c projection must fall back to CPU before Ozaki")

    monkeypatch.setattr(_integrals_mod.mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(_integrals_mod, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_integrals_mod, "contract_ri_b_metal", _fail_if_ozaki_called)

    b_tensor = build_ri_b_tensor(j2c, eri, lindep=1e-12, backend="metal", precision="fp64")
    assert b_tensor.shape == (n_aux - 1, n_ao, n_ao)
    assert float(np.linalg.norm(b_tensor)) == pytest.approx(1.0, rel=0.0, abs=1e-14)
    assert float(np.linalg.norm(b_tensor[:, 0, 0])) == pytest.approx(1.0, rel=0.0, abs=1e-14)

    # Also verify contract_ri_b_metal directly falls back to CPU before pre-rounding.
    proj = np.zeros((n_aux - 1, n_aux), dtype=np.float64)
    proj[np.arange(n_aux - 1), np.arange(n_aux - 1)] = 1.0
    monkeypatch.setattr(_backend, "ozaki_gemm", _fail_if_ozaki_called)
    b_2d = _mp2_metal.contract_ri_b_metal(
        proj,
        eri.reshape(n_aux, n_ao * n_ao),
        precision="fp64",
        min_dim=0,
        min_ops=0,
    )
    assert float(np.linalg.norm(b_2d)) == pytest.approx(1.0, rel=0.0, abs=1e-14)


def _df_sub_f64_words_mirror(x: float, y: float) -> tuple[float, float]:
    """Bit-exact Python mirror of Metal df_sub_f64_words in _mp2_metal._DF_HEADER."""

    u1 = struct.unpack("<Q", struct.pack("<d", x))[0]
    u2 = struct.unpack("<Q", struct.pack("<d", y))[0]
    lo1, hi1 = u1 & 0xFFFFFFFF, u1 >> 32
    lo2, hi2 = u2 & 0xFFFFFFFF, u2 >> 32
    s1, e1, f1 = hi1 >> 31, (hi1 >> 20) & 0x7FF, hi1 & 0xFFFFF
    s2, e2, f2 = hi2 >> 31, (hi2 >> 20) & 0x7FF, hi2 & 0xFFFFF
    assert s1 == s2 and abs(e1 - e2) <= 1 and 0 < e1 < 2047 and 0 < e2 < 2047
    m1 = (1 << 52) | (f1 << 32) | lo1
    m2 = (1 << 52) | (f2 << 32) | lo2
    if e1 == e2:
        base_exp = e1 - 1075
    elif e1 == e2 + 1:
        m1 <<= 1
        base_exp = e2 - 1075
    else:
        m2 <<= 1
        base_exp = e1 - 1075
    if m1 >= m2:
        mag, sign = m1 - m2, s1
    else:
        mag, sign = m2 - m1, s1 ^ 1
    if mag == 0:
        return 0.0, 0.0
    lz = 64 - mag.bit_length()
    norm = (mag << lz) & 0xFFFFFFFFFFFFFFFF
    exp_unbiased = base_exp + 63 - lz
    f32_exp = exp_unbiased + 127
    top23 = (norm >> 40) & 0x7FFFFF
    df_hi = struct.unpack("<f", struct.pack("<I", (sign << 31) | (f32_exp << 23) | top23))[0]
    rem40 = norm & 0xFFFFFFFFFF
    df_lo = 0.0
    if rem40 != 0:
        lz_r = 64 - rem40.bit_length()
        norm_r = (rem40 << lz_r) & 0xFFFFFFFFFFFFFFFF
        top24_r = norm_r >> 40
        round_bit = (norm_r >> 39) & 1
        sticky = 1 if (norm_r & 0x7FFFFFFFFF) != 0 else 0
        if round_bit and (sticky or (top24_r & 1)):
            top24_r += 1
        exp_r = exp_unbiased - lz_r
        if top24_r == (1 << 24):
            top24_r >>= 1
            exp_r += 1
        lo_f32_exp = exp_r + 127
        if 1 <= lo_f32_exp < 255:
            df_lo = struct.unpack(
                "<f",
                struct.pack("<I", (sign << 31) | (lo_f32_exp << 23) | (top24_r & 0x7FFFFF)),
            )[0]
    a_f, b_f = np.float32(df_hi), np.float32(df_lo)
    s_f = np.float32(a_f + b_f)
    v_f = np.float32(s_f - a_f)
    e_f = np.float32(np.float32(a_f - np.float32(s_f - v_f)) + np.float32(b_f - v_f))
    return float(s_f), float(e_f)


def test_p1g_astra_replay_3_same_spin_double_float_decode_and_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify P1-G Replay 3: alpha-only (192, 48, 8192) X and X + 2**-21 never lose SS energy."""

    # 1. Exact Astra shape (O, V, P) = (192, 48, 8192), block 32, amplitude ~ 8192 * 255**2.
    # Use a broadcast view so the CPU test stays fast and uses minimal memory.
    o_dim, v_dim, p_dim = 192, 48, 8192
    row_base = np.full((1, 1, p_dim), 255.0, dtype=np.float64)
    b_alpha_large = np.broadcast_to(row_base, (o_dim, v_dim, p_dim))
    eps_o = np.zeros(o_dim, dtype=np.float64)
    eps_v = np.full(v_dim, 0.5, dtype=np.float64)

    monkeypatch.setattr(_dispatch, "_auto_host", lambda ws: (_FAKE_APPLE10, 24 << 30))
    cfg_auto = RIUMP2Config(block_size=32)
    assert _dispatch.plan_auto_correlation(cfg_auto, p_dim, ((b_alpha_large, eps_o, eps_v),)) == (
        None,
        32,
    )

    # 2. Metal reduction kernel stores exact uint2 binary64 words in tile_t and calls
    # df_sub_f64_words before double-float conversion so X and X + 2**-21 never collapse.
    assert "threadgroup uint2 tile_t[16][17]" in _mp2_metal._MP2_REDUCE_U64_SOURCE
    assert "df_sub_f64_words(w1, w2)" in _mp2_metal._MP2_REDUCE_U64_SOURCE
    x_val = 8192.0 * (255.0**2) + 23.90625
    y_val = x_val + (2.0**-21)
    diff_hi, diff_lo = _df_sub_f64_words_mirror(x_val, y_val)
    assert (diff_hi + diff_lo) == pytest.approx(-(2.0**-21), rel=0.0, abs=0.0)

    # 3. End-to-end explicit backend="ozaki" run_riump2 on an alpha-only system realizing
    # exact X = 8192 * 255**2 + 23.90625 and Y = X + 2**-21 must fall back to CPU binary64
    # before pre-rounding and preserve the exact same-spin correlation energy.
    n_occ, n_vir = 2, 2
    n_ao = n_occ + n_vir
    b_iap_exact = np.zeros((n_occ, n_vir, p_dim), dtype=np.float64)
    b_iap_exact[:, :, : p_dim - 2] = 255.0
    base_rest = float(p_dim - 2) * (255.0**2)
    target_rem = x_val - base_rest
    s_base = math.sqrt(target_rem)
    delta_step = (2.0**-21) / s_base
    b_iap_exact[0, 0, p_dim - 2] = s_base
    b_iap_exact[1, 1, p_dim - 2] = s_base
    b_iap_exact[0, 1, p_dim - 2] = s_base
    b_iap_exact[1, 0, p_dim - 2] = s_base + delta_step

    b_ao = np.zeros((p_dim, n_ao, n_ao), dtype=np.float64)
    for i in range(n_occ):
        for a in range(n_vir):
            b_ao[:, i, n_occ + a] = b_iap_exact[i, a]
            b_ao[:, n_occ + a, i] = b_iap_exact[i, a]

    eps_a = np.array([-0.5, -0.5, 0.5, 0.5], dtype=np.float64)
    uhf_alpha_only = UHFResult(
        converged=True,
        iterations=1,
        total_energy=-1.0,
        electronic_energy=-1.0,
        nuclear_repulsion_energy=0.0,
        mo_energies_alpha=eps_a,
        mo_energies_beta=eps_a,
        mo_coefficients_alpha=np.eye(n_ao, dtype=np.float64),
        mo_coefficients_beta=np.eye(n_ao, dtype=np.float64),
        density_matrix_alpha=np.diag([1.0, 1.0, 0.0, 0.0]),
        density_matrix_beta=np.zeros((n_ao, n_ao), dtype=np.float64),
        overlap_matrix=np.eye(n_ao, dtype=np.float64),
        fock_matrix_alpha=np.diag(eps_a),
        fock_matrix_beta=np.diag(eps_a),
        n_alpha=n_occ,
        n_beta=0,
        n_mo=n_ao,
        spin=n_occ,
        s_squared=2.0,
        spin_contamination=0.0,
        multiplicity=3.0,
        max_diis_error=0.0,
    )

    ref_cpu = run_riump2(uhf_alpha_only, b_tensor=b_ao, config=RIUMP2Config(backend="cpu"))
    assert ref_cpu.alpha_alpha_energy < 0.0
    # Four ordered antisymmetric spin-orbital pairs (i!=j, a!=b) each contribute 0.25.
    expected_e_aa = -((2.0**-21) ** 2) / 2.0
    assert ref_cpu.alpha_alpha_energy == pytest.approx(expected_e_aa, rel=1e-12, abs=1e-24)

    def _fail_if_metal_called(*args, **kwargs):
        pytest.fail("Large-amplitude same-spin UMP2 must fall back to CPU before Metal decode")

    ht_calls: list[tuple[int, int, int, bool]] = []
    monkeypatch.setattr(_ump2_mod, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_backend, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_mp2_metal, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_ump2_mod, "_preround_b_iap_inplace", _fail_if_metal_called)
    monkeypatch.setattr(_ump2_mod, "run_rimp2_ozaki_metal", _fail_if_metal_called)
    monkeypatch.setattr(
        _backend,
        "ozaki_gemm",
        _make_budget_checked_ozaki_spy(MAX_WORKSPACE, ht_calls),
    )
    monkeypatch.setattr(_backend.mx, "stream", lambda dev: nullcontext())

    got_oz = run_riump2(
        uhf_alpha_only,
        b_tensor=b_ao,
        config=RIUMP2Config(backend="ozaki", block_size=2, ozaki_min_dim=0, ozaki_min_ops=0),
    )
    assert got_oz.alpha_alpha_energy == pytest.approx(
        ref_cpu.alpha_alpha_energy, rel=0.0, abs=1e-20
    )
    assert all(info.route == "blas" for info in got_oz.gemm_info)


def test_p2_1_eri_precision_records_actual_per_bucket_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify P2 #1: RIIntegrals.eri_precision and eri_schwarz_tol come from actual execution."""

    h2 = _h2_system(1.4, axis="z")
    aux_norm = load_basis(h2, "def2-svp-jkfit")
    orb_norm = load_basis(h2, "sto-3g")

    # Build an s-only orbital basis whose exponents exceed _FP32_SAFE_EXP_MAX (1e15).
    # Real compute_eri_3c_metal_with_info runs every bucket via CPU FP64 fallback while
    # still applying Schwarz screening.
    extreme_shells = tuple(
        BasisShell.from_raw(
            atom_index=idx,
            center_bohr=h2.positions_bohr[idx],
            angular_momentum=0,
            exponents=np.array([2.0e15], dtype=np.float64),
            raw_coefficients=np.array([1.0], dtype=np.float64),
            spherical=True,
        )
        for idx in range(h2.n_atoms)
    )
    orb_extreme = BasisSet(
        name="extreme-s",
        role="orbital",
        spherical=True,
        shells=extreme_shells,
        n_ao=2,
        max_l=0,
    )

    assert not hasattr(_integrals_mod, "_eri_3c_executes_fp32_bucket")

    # Allow real compute_eri_3c_metal_with_info to enter its bucket loop on CPU without
    # executing any Metal GPU kernel (every bucket either falls back to CPU or is screened).
    monkeypatch.setattr(_integrals_mod, "can_use_metal_eri_3c", lambda b, a, **kw: True)
    monkeypatch.setattr(_eri_metal, "can_use_metal_eri_3c", lambda b, a, **kw: True)
    monkeypatch.setattr(_eri_metal, "_bounded_eri_metal_allocator", lambda cap: nullcontext())
    monkeypatch.setattr(_eri_metal.mx, "stream", lambda dev: nullcontext())
    monkeypatch.setattr(_integrals_mod.mx.metal, "is_available", lambda: False)

    # 1. Extreme exponents: real compute_eri_3c_metal_with_info executes CPU FP64 fallback
    # buckets -> eri_precision="fp64" while still recording applied schwarz_tol.
    ri_extreme = build_ri_integrals(
        h2,
        orb_extreme,
        aux_basis=aux_norm,
        eri_precision="fp32",
        eri_backend="metal",
        schwarz_tol=1e-12,
    )
    assert ri_extreme.eri_precision == "fp64"
    assert ri_extreme.eri_schwarz_tol == pytest.approx(1e-12)

    # 2. All buckets screened out by Schwarz (schwarz_tol=1e30) -> eri_precision="fp64"
    # AND eri_schwarz_tol=1e30 (independent of eri_precision).
    ri_screened = build_ri_integrals(
        h2,
        orb_norm,
        aux_basis=aux_norm,
        eri_precision="fp32",
        eri_backend="metal",
        schwarz_tol=1e30,
    )
    assert ri_screened.eri_precision == "fp64"
    assert ri_screened.eri_schwarz_tol == pytest.approx(1e30)

    # 3. When compute_eri_3c_metal_with_info reports actual used_fp32=True, build_ri_integrals
    # records eri_precision="fp32" and propagates b_prec="fp32" + eri_schwarz_tol.
    def _fake_with_info(b, a, **kw):
        s_tol = float(kw.get("schwarz_tol", 0.0))
        return (
            _integrals_mod.compute_eri_3c_tensor(
                b, a, pair_screen_tol=kw.get("pair_screen_tol", 1e-15)
            ),
            _eri_metal.Eri3cExecutionInfo(
                used_fp32=True,
                schwarz_applied=s_tol > 0.0,
                schwarz_tol=s_tol if s_tol > 0.0 else 0.0,
            ),
        )

    monkeypatch.setattr(_integrals_mod, "compute_eri_3c_metal_with_info", _fake_with_info)
    ri_fp32 = build_ri_integrals(
        h2,
        orb_norm,
        aux_basis=aux_norm,
        eri_precision="fp32",
        eri_backend="metal",
        schwarz_tol=1e-12,
    )
    assert ri_fp32.eri_precision == "fp32"
    assert ri_fp32.eri_schwarz_tol == pytest.approx(1e-12)

    # 4. Split-aux where SCF enters Metal FP32 and MP2 falls back to CPU FP64 tracks
    # eri_schwarz_tol and eri_schwarz_tol_mp2 independently.
    aux_ri = load_basis(h2, "def2-svp-ri")
    monkeypatch.setattr(
        _integrals_mod,
        "can_use_metal_eri_3c",
        lambda b, a, **kw: a.shells == aux_norm.shells,
    )
    ri_split = build_ri_integrals(
        h2,
        orb_norm,
        aux_basis=aux_norm,
        aux_basis_mp2=aux_ri,
        eri_precision="fp32",
        eri_backend="metal",
        schwarz_tol=4.0,
    )
    assert ri_split.eri_precision == "fp32"
    assert ri_split.eri_schwarz_tol == pytest.approx(4.0)
    assert ri_split.eri_schwarz_tol_mp2 == 0.0


def test_mp2_and_ump2_lhs_transfer_bytes_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify LHS host-to-GPU upload bytes are counted exactly once per block in MP2/UMP2."""

    class _DummyArray:
        def __init__(self, nbytes: int, shape: tuple[int, ...] = (1, 1)) -> None:
            self.nbytes = int(nbytes)
            self.shape = shape

    pack_bytes_seen: list[int] = []

    def _fake_pack(
        b_2d: np.ndarray,
        *,
        padded_m: int,
        depth: int,
        planes: int,
        column: bool = False,
    ):
        upload_bytes = int(b_2d.nbytes + 12 * b_2d.shape[0])
        pack_bytes_seen.append(upload_bytes)
        shape = (planes, depth, padded_m) if column else (planes, padded_m, depth)
        return _mp2_metal._PackedOzakiBlock(
            lhs=_DummyArray(planes * padded_m * depth, shape=shape),
            exp_gpu=_DummyArray(4 * padded_m, shape=(padded_m,)),
            m=int(b_2d.shape[0]),
            padded_m=padded_m,
            width=12,
            planes=planes,
            upload_bytes=upload_bytes,
        )

    partials_bytes = 64

    def _fake_kernel(*args, **kwargs):
        def _launch(*l_args, **l_kwargs):
            return (_DummyArray(128),)

        return _launch

    monkeypatch.setattr(_mp2_metal.mx, "stream", lambda dev: nullcontext())
    monkeypatch.setattr(_mp2_metal.mx, "eval", lambda *args: None)
    monkeypatch.setattr(_mp2_metal, "_split_f64_to_df_gpu", lambda arr: _DummyArray(8 * arr.size))
    monkeypatch.setattr(_mp2_metal, "_pack_ozaki_block", _fake_pack)
    monkeypatch.setattr(_mp2_metal, "_transpose_ozaki_planes", lambda lhs: lhs)
    monkeypatch.setattr(_mp2_metal._ozaki_metal, "kernel", _fake_kernel)
    monkeypatch.setattr(
        _mp2_metal,
        "_dispatch_mp2_reduce",
        lambda *args, **kwargs: _DummyArray(partials_bytes),
    )
    monkeypatch.setattr(_mp2_metal, "_sum_partials_host", lambda p: (0.0, 0.0))

    monkeypatch.setattr(_ump2_metal.mx, "stream", lambda dev: nullcontext())
    monkeypatch.setattr(_ump2_metal.mx, "eval", lambda *args: None)
    monkeypatch.setattr(_ump2_metal, "_split_f64_to_df_gpu", lambda arr: _DummyArray(8 * arr.size))
    monkeypatch.setattr(_ump2_metal, "_pack_ozaki_block", _fake_pack)
    monkeypatch.setattr(_ump2_metal._ozaki_metal, "kernel", _fake_kernel)
    monkeypatch.setattr(
        _ump2_metal,
        "_dispatch_ump2_os_reduce",
        lambda *args, **kwargs: _DummyArray(partials_bytes),
    )
    monkeypatch.setattr(_ump2_metal, "_sum_partials_host", lambda p: (0.0, 0.0))

    # 1. Closed-shell Ozaki MP2: single stripe (3 blocks -> 6 pairs, jb always in stripe_set).
    n_occ, n_virt, n_aux = 6, 4, 64
    b_iap = np.ones((n_occ, n_virt, n_aux), dtype=np.float64)
    eps_o = np.full(n_occ, -0.5, dtype=np.float64)
    eps_v = np.full(n_virt, 0.5, dtype=np.float64)
    _, _, infos_single = _mp2_metal.run_rimp2_ozaki_metal(
        b_iap,
        eps_o,
        eps_v,
        block_size=2,
        target_prefix=18,
        workspace=MAX_WORKSPACE,
        min_dim=0,
        min_ops=0,
        host=_FAKE_APPLE10,
    )
    blk_upload = 2 * n_virt * n_aux * 8 + 12 * (2 * n_virt)
    assert len(infos_single) == 6
    expected_single = 3 * blk_upload + 6 * partials_bytes
    assert sum(info.copy_bytes for info in infos_single) == expected_single

    # 2. Closed-shell Ozaki MP2: multi-stripe (_pack_cap_bytes=1 forces 1 block per stripe).
    # Stripe 0 uploads LHS 0 + RHS 1 + RHS 2, stripe 1 uploads LHS 1 + RHS 2,
    # and stripe 2 uploads LHS 2.
    _, _, infos_multi = _mp2_metal.run_rimp2_ozaki_metal(
        b_iap,
        eps_o,
        eps_v,
        block_size=2,
        target_prefix=18,
        workspace=MAX_WORKSPACE,
        min_dim=0,
        min_ops=0,
        host=_FAKE_APPLE10,
        _pack_cap_bytes=1,
    )
    assert len(infos_multi) == 6
    expected_multi = 6 * blk_upload + 6 * partials_bytes
    assert sum(info.copy_bytes for info in infos_multi) == expected_multi

    # 3. Closed-shell Ozaki MP2 with small tail block used ONLY as RHS in stripe:
    # pairs (0, 0) and (0, 1) run on GPU while (1, 1) (ops=2048 < 4096) is cpu_small.
    # Block 1 LHS upload must still be billed once when transposed for (0, 1).
    b_tail = np.ones((3, 4, n_aux), dtype=np.float64)
    pack_bytes_seen.clear()
    _, _, infos_tail = _mp2_metal.run_rimp2_ozaki_metal(
        b_tail,
        eps_o[:3],
        eps_v,
        block_size=2,
        target_prefix=18,
        workspace=MAX_WORKSPACE,
        min_dim=4,
        min_ops=4096,
        host=_FAKE_APPLE10,
    )
    gpu_tail_infos = [info for info in infos_tail if info.route == "gpu"]
    assert len(gpu_tail_infos) == 2
    blk0_up = 2 * n_virt * n_aux * 8 + 12 * (2 * n_virt)
    blk1_up = 1 * n_virt * n_aux * 8 + 12 * (1 * n_virt)
    assert sum(info.copy_bytes for info in gpu_tail_infos) == (
        blk0_up + blk1_up + 2 * partials_bytes
    )
    assert sum(pack_bytes_seen) == blk0_up + blk1_up

    # 3b. Same small-tail setup with _pack_cap_bytes=1 (multi-stripe): block 1 is packed
    # once as RHS in stripe 0 and must NOT be redundantly packed as LHS in stripe 1.
    pack_bytes_seen.clear()
    _, _, infos_tail_ms = _mp2_metal.run_rimp2_ozaki_metal(
        b_tail,
        eps_o[:3],
        eps_v,
        block_size=2,
        target_prefix=18,
        workspace=MAX_WORKSPACE,
        min_dim=4,
        min_ops=4096,
        host=_FAKE_APPLE10,
        _pack_cap_bytes=1,
    )
    gpu_tail_ms = [info for info in infos_tail_ms if info.route == "gpu"]
    assert len(gpu_tail_ms) == 2
    assert len(pack_bytes_seen) == 2
    spy_total = sum(pack_bytes_seen) + 2 * partials_bytes
    reported_total = sum(info.copy_bytes for info in gpu_tail_ms)
    assert reported_total == spy_total == blk0_up + blk1_up + 2 * partials_bytes

    # 4. Opposite-spin UMP2 Ozaki: single stripe (2 alpha blocks x 2 beta blocks = 4 pairs).
    b_a = np.ones((4, 4, n_aux), dtype=np.float64)
    b_b = np.ones((4, 4, n_aux), dtype=np.float64)
    _, infos_os = _ump2_metal.run_riump2_os_ozaki_metal(
        b_a,
        b_b,
        eps_o[:4],
        eps_v,
        eps_o[:4],
        eps_v,
        block_a=2,
        block_b=2,
        target_prefix=18,
        workspace=MAX_WORKSPACE,
        min_dim=0,
        min_ops=0,
        host=_FAKE_APPLE10,
    )
    assert len(infos_os) == 4
    expected_os = (2 + 2) * blk_upload + 4 * partials_bytes
    assert sum(info.copy_bytes for info in infos_os) == expected_os

    # 5. FP32 MP2 and UMP2 OS host-array paths also bill LHS upload bytes once per block.
    def _fake_swapaxes(arr, x: int, y: int) -> _DummyArray:
        _ = x, y
        return _DummyArray(arr.nbytes, (arr.shape[1], arr.shape[0]))

    monkeypatch.setattr(_mp2_metal, "_supports_mpp_fp32", lambda: False)
    monkeypatch.setattr(_ump2_metal, "_supports_mpp_fp32", lambda: False)
    monkeypatch.setattr(
        _mp2_metal,
        "_mp2_gpu_matmul_fp32",
        lambda a, b: _DummyArray(4 * a.shape[0] * b.shape[1]),
    )
    monkeypatch.setattr(
        _ump2_metal,
        "_gpu_matmul_fp32",
        lambda a, b: _DummyArray(4 * a.shape[0] * b.shape[1]),
    )
    monkeypatch.setattr(_mp2_metal.mx, "swapaxes", _fake_swapaxes)
    monkeypatch.setattr(_ump2_metal.mx, "swapaxes", _fake_swapaxes)

    _, _, infos_fp32_ss = _mp2_metal.run_rimp2_mlx_fp32(
        b_iap,
        eps_o,
        eps_v,
        block_size=2,
        working_set_bytes=1 << 30,
    )
    fp32_blk = 2 * n_virt * n_aux * 4
    assert len(infos_fp32_ss) == 6
    assert sum(info.copy_bytes for info in infos_fp32_ss) == 3 * fp32_blk + 6 * partials_bytes

    _, infos_fp32_os = _ump2_metal.run_riump2_os_mlx_fp32(
        b_a,
        b_b,
        eps_o[:4],
        eps_v,
        eps_o[:4],
        eps_v,
        block_a=2,
        block_b=2,
        working_set_bytes=1 << 30,
    )
    assert len(infos_fp32_os) == 4
    assert sum(info.copy_bytes for info in infos_fp32_os) == (2 + 2) * fp32_blk + 4 * partials_bytes


def test_p1g_orthonormal_cancelling_outliers_counterexample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify P1-G rejects cancelling +-2**90 outliers against orthonormal C and Gram."""

    n_ao = 1024
    c_occ = np.zeros((n_ao, 256), dtype=np.float64)
    c_occ[0, 0] = 1.0
    c_occ[1:5, 1] = 0.5
    c_occ[5:259, 2:] = np.eye(254, dtype=np.float64)
    np.testing.assert_allclose(c_occ.T @ c_occ, np.eye(256), atol=1e-15)

    b_tensor = np.zeros((4, n_ao, n_ao), dtype=np.float64)
    b_tensor[0, -1, :3] = [1.0, float(2**90), -float(2**90)]
    b_tensor[0, :3, -1] = [1.0, float(2**90), -float(2**90)]
    a_mat = b_tensor.reshape(-1, n_ao)

    # Exact Oracle counterexample: must be rejected before pre-rounding.
    assert not _backend.ozaki_operands_safe(a_mat, c_occ, max_width=64)

    # Even when col_max[0] is also inflated to 2**90, Freivalds probe still catches it.
    b_inflated = b_tensor.copy()
    b_inflated[0, 10, 0] = b_inflated[0, 0, 10] = float(2**90)
    assert not _backend.ozaki_operands_safe(b_inflated.reshape(-1, n_ao), c_occ, max_width=64)

    # Adversarial Gram (shared=True) cancelling pair is also rejected.
    l_gram = np.zeros((4, n_ao), dtype=np.float64)
    l_gram[0, :3] = [1.0, float(2**90), -float(2**90)]
    l_gram[1, :3] = [1.0, float(2**90), float(2**90)]
    assert not _backend.ozaki_operands_safe(l_gram, l_gram.T, max_width=64, shared=True)

    # Full RHF and UHF exchange contractions preserve exact K[-1, -1] == 1.0.
    calls: list[tuple[int, int, int, bool]] = []
    spy = _make_budget_checked_ozaki_spy(MAX_WORKSPACE, calls)
    monkeypatch.setattr(_backend, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_rhf_mod, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_uhf_mod, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_backend, "ozaki_gemm", spy)
    monkeypatch.setattr(_backend.mx, "stream", lambda dev: nullcontext())

    k_rhf, _ = _rhf_mod._build_exchange_half(
        b_tensor,
        c_occ,
        p_blk=4,
        config=RHFConfig(backend="ozaki", ozaki_min_dim=0, ozaki_min_ops=0),
    )
    assert k_rhf[-1, -1] == pytest.approx(1.0, abs=1e-14)

    k_uhf, _ = _uhf_mod._build_spin_exchange_from_mo_ozaki(
        b_tensor,
        c_occ,
        p_blk=4,
        config=UHFConfig(backend="ozaki", ozaki_min_dim=0, ozaki_min_ops=0),
    )
    assert k_uhf[-1, -1] == pytest.approx(1.0, abs=1e-14)


def test_eri_schwarz_tol_metadata_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify eri_schwarz_tol and eri_schwarz_tol_mp2 propagation and mismatch rejection."""

    h2 = _h2_system(1.4, axis="z")
    orb = load_basis(h2, "sto-3g")
    aux_jk = load_basis(h2, "def2-svp-jkfit")
    aux_ri = load_basis(h2, "def2-svp-ri")

    # CPU unscreened build stamps eri_schwarz_tol=0.0 on integrals and SCF results.
    ri_cpu = build_ri_integrals(h2, orb, aux_basis=aux_jk, aux_basis_mp2=aux_ri, eri_backend="cpu")
    assert ri_cpu.eri_schwarz_tol == 0.0
    assert ri_cpu.eri_schwarz_tol_mp2 == 0.0
    rhf_cpu = run_rhf(ri_cpu, config=RHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10))
    uhf_cpu = run_uhf(
        ri_cpu, spin=0, config=UHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)
    )
    assert rhf_cpu.eri_schwarz_tol == 0.0
    assert uhf_cpu.eri_schwarz_tol == 0.0

    # All-screened Metal build (schwarz_tol=1e30): real compute_eri_3c_metal_with_info
    # screens every bucket -> eri_precision="fp64" yet eri_schwarz_tol=1e30.
    monkeypatch.setattr(_integrals_mod, "can_use_metal_eri_3c", lambda b, a, **kw: True)
    monkeypatch.setattr(_eri_metal, "can_use_metal_eri_3c", lambda b, a, **kw: True)
    monkeypatch.setattr(_eri_metal, "_bounded_eri_metal_allocator", lambda cap: nullcontext())
    monkeypatch.setattr(_eri_metal.mx, "stream", lambda dev: nullcontext())
    monkeypatch.setattr(_integrals_mod.mx.metal, "is_available", lambda: False)
    ri_scr = build_ri_integrals(
        h2,
        orb,
        aux_basis=aux_jk,
        eri_precision="fp32",
        eri_backend="metal",
        schwarz_tol=1e30,
    )
    assert ri_scr.eri_precision == "fp64"
    assert ri_scr.eri_schwarz_tol == pytest.approx(1e30)
    rhf_scr = run_rhf(ri_scr, config=RHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10))
    uhf_scr = run_uhf(
        ri_scr, spin=0, config=UHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)
    )
    assert rhf_scr.eri_schwarz_tol == pytest.approx(1e30)
    assert uhf_scr.eri_schwarz_tol == pytest.approx(1e30)

    # Validation helpers accept matching schwarz tolerances and reject mismatches (incl 0 vs >0).
    _validation.validate_integrals_identity(
        ri_cpu, expected_schwarz_tol=0.0, expected_schwarz_tol_mp2=0.0, check_embedding=False
    )
    _validation.validate_rhf_identity(
        rhf_scr, integrals=ri_scr, expected_schwarz_tol=1e30, check_embedding=False
    )
    _validation.validate_uhf_identity(
        uhf_scr, integrals=ri_scr, expected_schwarz_tol=1e30, check_embedding=False
    )
    with pytest.raises(ValueError, match="eri_schwarz_tol"):
        _validation.validate_integrals_identity(
            ri_cpu, expected_schwarz_tol=1e-12, check_embedding=False
        )
    with pytest.raises(ValueError, match="eri_schwarz_tol_mp2"):
        _validation.validate_integrals_identity(
            ri_cpu, expected_schwarz_tol=0.0, expected_schwarz_tol_mp2=4.0, check_embedding=False
        )
    with pytest.raises(ValueError, match="eri_schwarz_tol"):
        _validation.validate_rhf_identity(
            rhf_scr, expected_schwarz_tol=0.0, check_embedding=False
        )
    with pytest.raises(ValueError, match="eri_schwarz_tol"):
        _validation.validate_uhf_identity(
            uhf_scr, expected_schwarz_tol=4.0, check_embedding=False
        )
    with pytest.raises(ValueError, match="eri_schwarz_tol"):
        _validation.validate_scf_integrals_pair(rhf_scr, ri_cpu)

    # Invalid negative/bool/nonfinite eri_schwarz_tol rejected on RIIntegrals and UHFResult.
    for bad in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="eri_schwarz_tol"):
            RIIntegrals(
                overlap=ri_cpu.overlap,
                kinetic=ri_cpu.kinetic,
                nuclear=ri_cpu.nuclear,
                b_tensor=ri_cpu.b_tensor,
                nuclear_repulsion_energy=ri_cpu.nuclear_repulsion_energy,
                n_electrons=ri_cpu.n_electrons,
                eri_schwarz_tol=bad,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="eri_schwarz_tol"):
            replace(uhf_cpu, eri_schwarz_tol=bad)  # type: ignore[arg-type]


def test_p1g_hadamard_nullspace_and_signed_single_column_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject Hadamard nullspace and signed ncols==1 attacks without false CO2 fallback."""

    n_ao = 1024
    q_big = 2.0**100
    c_had = np.zeros((n_ao, 256), dtype=np.float64)
    c_had[:4, 0] = 0.5
    cols = [1, 6, 8]
    c_had[4:8, cols] = 0.5 * np.array(
        [[1.0, 1.0, 1.0], [1.0, 1.0, -1.0], [1.0, -1.0, 1.0], [1.0, -1.0, -1.0]],
        dtype=np.float64,
    )
    c_had[8:260, [i for i in range(1, 256) if i not in cols]] = np.eye(252, dtype=np.float64)
    np.testing.assert_allclose(c_had.T @ c_had, np.eye(256), atol=1e-15)

    b_had = np.zeros((4, n_ao, n_ao), dtype=np.float64)
    b_had[0, -1, 0] = b_had[0, 0, -1] = 2.0
    b_had[0, -1, 4:8] = b_had[0, 4:8, -1] = q_big * np.array([1.0, -1.0, -1.0, 1.0])
    b_had[1, :2, :2] = q_big * np.array([[1.0, -1.0], [-1.0, 1.0]])
    a_had = b_had.reshape(-1, n_ao)
    assert not _backend.ozaki_operands_safe(a_had, c_had, max_width=64)

    # Single-column signed cancellation counterexamples (normal and downscaled).
    a_13 = np.array([[float(2**90), -float(2**90), 1.0]], dtype=np.float64)
    b_13 = np.ones((3, 1), dtype=np.float64) / math.sqrt(3.0)
    assert not _backend.ozaki_operands_safe(a_13, b_13, max_width=64)
    assert not _backend.ozaki_operands_safe(a_13 * (2.0**-110), b_13, max_width=64)

    b_small = np.zeros((1, 8, 8), dtype=np.float64)
    c_small = np.zeros((8, 1), dtype=np.float64)
    c_small[:4, 0] = 0.5
    b_small[0, -1, :4] = [float(2**90), 2.0, -float(2**90), 0.0]
    b_small[0, :4, -1] = [float(2**90), 2.0, -float(2**90), 0.0]
    assert not _backend.ozaki_operands_safe(b_small.reshape(-1, 8), c_small, max_width=64)

    # Full RHF exchange contractions preserve exact K[-1, -1] == 1.0.
    calls: list[tuple[int, int, int, bool]] = []
    spy = _make_budget_checked_ozaki_spy(MAX_WORKSPACE, calls)
    monkeypatch.setattr(_backend, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_rhf_mod, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_backend, "ozaki_gemm", spy)
    monkeypatch.setattr(_backend.mx, "stream", lambda dev: nullcontext())

    k_had, _ = _rhf_mod._build_exchange_half(
        b_had,
        c_had,
        p_blk=4,
        config=RHFConfig(backend="ozaki", ozaki_min_dim=0, ozaki_min_ops=0),
    )
    assert k_had[-1, -1] == pytest.approx(1.0, abs=1e-14)

    k_small, _ = _rhf_mod._build_exchange_half(
        b_small,
        c_small,
        p_blk=1,
        config=RHFConfig(backend="ozaki", ozaki_min_dim=0, ozaki_min_ops=0),
    )
    assert k_small[-1, -1] == pytest.approx(1.0, abs=1e-14)

    # Symmetric CO2 in def2-svp and def2-tzvp must pass without false CPU fallback.
    co2 = MolecularSystem.from_positions(
        ["C", "O", "O"],
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.162], [0.0, 0.0, -1.162]], dtype=np.float64),
        unit="angstrom",
    )
    for basis_name in ("def2-svp", "def2-tzvp"):
        ri_co2 = build_ri_integrals(co2, basis_name, eri_backend="cpu")
        rhf_co2 = run_rhf(ri_co2)
        c_occ = rhf_co2.mo_coefficients[:, : rhf_co2.n_occ]
        a_co2 = ri_co2.b_tensor.reshape(-1, ri_co2.b_tensor.shape[-1])
        for mw in (57, 64):
            assert _backend.ozaki_operands_safe(a_co2, c_occ, max_width=mw)


def test_p2_2_run_rimp2_rejects_open_shell_system() -> None:
    """Closed-shell run_rimp2 rejects MolecularSystem with spin != 0 when supplied."""

    h2_closed = _h2_system(1.4, axis="z")
    h2_open = MolecularSystem.from_positions(
        ["H", "H"],
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=np.float64),
        spin=2,
        unit="bohr",
    )
    ri = build_ri_integrals(h2_closed, "sto-3g", eri_backend="cpu")
    rhf = run_rhf(ri, config=RHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10))
    with pytest.raises(ValueError, match="spin == 0"):
        run_rimp2(rhf, ri, system=h2_open)


def test_ump2_opposite_spin_cross_channel_ozaki_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Screen complementary B_alpha and B_beta dynamic range before opposite-spin Ozaki."""

    # 1. Prefix-16 complementary pair where each single-spin Gram check passes while
    # pre-rounding B_alpha wipes out 100% of opposite-spin B_alpha @ B_beta.T.
    n_aux = 512
    mw16 = _backend.max_width_for_ozaki(n_aux, target_prefix=16)
    w16 = mw16 - 1 if mw16 >= 53 else mw16 - 2
    half_grid = math.ldexp(0.5, 5 - w16)

    b_a = np.zeros((2, 2, n_aux), dtype=np.float64)
    b_b = np.zeros((2, 2, n_aux), dtype=np.float64)
    b_a[:, :, 0] = 60.0
    b_a[:, :, 1:] = 0.9 * half_grid
    b_b[:, :, 1:] = 60.0 / math.sqrt(float(n_aux - 1))

    eps_o = np.array([-0.5, -0.4], dtype=np.float64)
    eps_v = np.array([0.5, 0.6], dtype=np.float64)
    assert _dispatch.ozaki_correlation_channel_safe(b_a, eps_o, eps_v, target_prefix=16)
    assert _dispatch.ozaki_correlation_channel_safe(b_b, eps_o, eps_v, target_prefix=16)
    assert not _dispatch.ozaki_opposite_spin_safe(b_a, b_b, target_prefix=16)
    assert not _dispatch.ozaki_opposite_spin_safe(b_b, b_a, target_prefix=16)

    # Confirm pre-rounding b_a alone would zero out the entire opposite-spin contraction.
    fa = b_a.reshape(-1, n_aux)
    fb = b_b.reshape(-1, n_aux)
    assert float(np.linalg.norm(fa @ fb.T)) > 1e-12
    assert float(np.linalg.norm(_backend.round_rows_for_ozaki(fa, max_width=mw16) @ fb.T)) == 0.0

    # 2. Prefix-18 single-row beta partner also fails cross-channel check despite passing per-spin.
    n_aux_18 = 64
    mw18 = _backend.max_width_for_ozaki(n_aux_18, target_prefix=18)
    w18 = mw18 - 1 if mw18 >= 53 else mw18 - 2
    half_grid_18 = math.ldexp(0.5, 5 - w18)
    b_a18 = np.zeros((2, 2, n_aux_18), dtype=np.float64)
    b_b18 = np.zeros((1, 1, n_aux_18), dtype=np.float64)
    b_a18[:, :, 0] = 60.0
    b_a18[:, :, 1] = 0.9 * half_grid_18
    b_b18[0, 0, 1] = 60.0
    assert _dispatch.ozaki_correlation_channel_safe(b_a18, eps_o, eps_v, target_prefix=18)
    assert _dispatch.ozaki_correlation_channel_safe(b_b18, eps_o[:1], eps_v[:1], target_prefix=18)
    assert not _dispatch.ozaki_opposite_spin_safe(b_a18, b_b18, target_prefix=18)
    assert not _dispatch.ozaki_opposite_spin_safe(b_b18, b_a18, target_prefix=18)

    # Well-conditioned open-shell factors pass cross-channel screening cleanly.
    rng = np.random.default_rng(31)
    b_good_a = rng.standard_normal((4, 4, 64)) * 0.1
    b_good_b = rng.standard_normal((4, 4, 64)) * 0.1
    assert _dispatch.ozaki_opposite_spin_safe(b_good_a, b_good_b, target_prefix=18)
    assert _dispatch.ozaki_opposite_spin_safe(b_good_a, b_good_b, target_prefix=16)

    # 3. plan_auto_correlation must reject Ozaki when cross-channel safety fails.
    monkeypatch.setattr(_dispatch, "_auto_host", lambda ws: (_FAKE_APPLE10, 24 << 30))
    monkeypatch.setattr(_dispatch, "_MIN_CORRELATION_ROWS", 1)
    cfg_auto = RIUMP2Config(
        backend="auto",
        ozaki_target_prefix=16,
        ozaki_min_dim=1,
        ozaki_min_ops=1,
    )
    assert _dispatch.plan_auto_correlation(
        cfg_auto,
        n_aux,
        ((b_a, eps_o, eps_v), (b_b, eps_o, eps_v)),
    ) == (None, None)

    # 4. End-to-end run_riump2 with explicit backend="ozaki" falls back opposite-spin to CPU
    # before pre-rounding, never invoking run_riump2_os_ozaki_metal, and preserves exact E_os.
    # Use n_alpha=1, n_beta=1, n_virt=1 per spin (2x2 AO space, pure opposite-spin channel)
    # with distinct alpha and beta MO bases so B_alpha and B_beta realize the complementary pair.
    n_ao = 4
    b_ao = np.zeros((n_aux, n_ao, n_ao), dtype=np.float64)
    # Alpha uses orbitals (0, 1) while beta uses orbitals (2, 3).
    b_ao[:, 0, 1] = b_a[0, 0]
    b_ao[:, 1, 0] = b_a[0, 0]
    b_ao[:, 2, 3] = b_b[0, 0]
    b_ao[:, 3, 2] = b_b[0, 0]

    c_alpha = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    c_beta = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    eps_mo = np.array([-0.5, 0.5, 1.0, 1.5], dtype=np.float64)
    uhf_os = UHFResult(
        converged=True,
        iterations=1,
        total_energy=-1.0,
        electronic_energy=-1.0,
        nuclear_repulsion_energy=0.0,
        mo_energies_alpha=eps_mo,
        mo_energies_beta=eps_mo,
        mo_coefficients_alpha=c_alpha,
        mo_coefficients_beta=c_beta,
        density_matrix_alpha=c_alpha[:, :1] @ c_alpha[:, :1].T,
        density_matrix_beta=c_beta[:, :1] @ c_beta[:, :1].T,
        overlap_matrix=np.eye(n_ao, dtype=np.float64),
        fock_matrix_alpha=c_alpha @ np.diag(eps_mo) @ c_alpha.T,
        fock_matrix_beta=c_beta @ np.diag(eps_mo) @ c_beta.T,
        n_alpha=1,
        n_beta=1,
        n_mo=n_ao,
        spin=0,
        s_squared=0.0,
        spin_contamination=0.0,
        multiplicity=1.0,
        max_diis_error=0.0,
    )

    ref_cpu = run_riump2(uhf_os, b_tensor=b_ao, config=RIUMP2Config(backend="cpu"))
    assert ref_cpu.opposite_spin_energy < 0.0

    def _fail_if_os_metal_called(*args, **kwargs):
        pytest.fail("Opposite-spin Ozaki must fall back to CPU before pre-rounding")

    ht_calls: list[tuple[int, int, int, bool]] = []
    monkeypatch.setattr(_ump2_mod, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_backend, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_mp2_metal, "ensure_ozaki_available", _fake_ozaki_available)
    monkeypatch.setattr(_ump2_mod, "_preround_b_iap_inplace", _fail_if_os_metal_called)
    monkeypatch.setattr(_ump2_mod, "run_riump2_os_ozaki_metal", _fail_if_os_metal_called)
    monkeypatch.setattr(
        _backend,
        "ozaki_gemm",
        _make_budget_checked_ozaki_spy(MAX_WORKSPACE, ht_calls),
    )
    monkeypatch.setattr(_backend.mx, "stream", lambda dev: nullcontext())

    got_oz = run_riump2(
        uhf_os,
        b_tensor=b_ao,
        config=RIUMP2Config(
            backend="ozaki",
            ozaki_target_prefix=16,
            ozaki_min_dim=0,
            ozaki_min_ops=0,
        ),
    )
    assert got_oz.opposite_spin_energy == pytest.approx(
        ref_cpu.opposite_spin_energy, rel=0.0, abs=1e-24
    )
    assert any(info.route == "blas" for info in got_oz.gemm_info)
