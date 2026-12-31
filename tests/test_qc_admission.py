"""Small, allocation-sensitive checks for the molecular solver boundaries."""

from __future__ import annotations

import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.qc import (
    MolecularSystem,
    RHFConfig,
    _memory,
    build_ri_integrals,
    integrals,
    load_basis,
    mol_ks_grad,
    run_rhf,
)
from mlx_atomistic.qc._response_exec import RICPUResponseExecutor
from mlx_atomistic.qc.mol_grids import build_molecular_grid, prepare_grid_ao_cache


@pytest.fixture
def h2():
    return MolecularSystem.from_positions(["H", "H"], [[0, 0, 0], [0, 0, 1.4]], unit="bohr")


@pytest.fixture
def requests(monkeypatch):
    calls = []

    def record(planned_bytes=0, *, additional_bytes=0, refresh=False):
        calls.append((planned_bytes, additional_bytes))
        return 1 << 30

    monkeypatch.setattr(_admission, "admit", record)
    return calls


def test_integral_denial_precedes_first_ao_matrix(h2, monkeypatch):
    def deny(*args, **kwargs):
        assert kwargs["additional_bytes"] > 0
        raise MemoryError("insufficient headroom")

    def unexpected(*args, **kwargs):
        pytest.fail("overlap allocated before the budget check")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(integrals, "compute_overlap_matrix", unexpected)
    with pytest.raises(MemoryError, match="headroom"):
        build_ri_integrals(h2, "sto-3g", aux_basis="def2-svp-jkfit")


def test_raw_integrals_reserve_before_cast_or_contiguous_copy(monkeypatch):
    raw = np.empty((3, 4, 4), dtype=np.float32).transpose(0, 2, 1)
    metric = np.eye(3)

    def deny(*, additional_bytes):
        assert additional_bytes == 8 * (3 * raw.size + 3 * metric.size)
        raise MemoryError("deliberate denial")

    def unexpected(*args, **kwargs):
        pytest.fail("converted an integral before the budget check")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(np, "ascontiguousarray", unexpected)
    with pytest.raises(MemoryError, match="deliberate denial"):
        integrals.build_ri_b_tensor(metric, raw)


def test_separate_auxiliary_bases_only_overlap_at_first_retained_factor(requests):
    # First build: 3 * 5 * 4 + 4 * 25 doubles. Second: 3 * 7 * 4 + 4 * 49.
    _memory.admit_integrals(2, 5, 7)
    assert requests == [(0, 8 * (12 + 20 + 280))]
    requests.clear()
    _memory.admit_integrals(2, 7, 5)
    assert requests == [(0, 8 * (12 + 280))]


def test_long_range_rebuild_reserves_the_raw_tensor_once(h2, requests):
    basis, aux = load_basis(h2, "sto-3g"), load_basis(h2, "def2-svp-jkfit")
    factor, b_lr, raw = mol_ks_grad._prepare_lr_factor_and_b(
        basis, aux, 0.33, lindep=1e-12, screen_tol=1e-15, b_tensor_lr=None
    )
    assert factor is not None and raw is not None
    assert len(requests) == 1 and requests[0][1] >= raw.nbytes + b_lr.nbytes
    # A separate direct call still needs its own grant.
    mol_ks_grad.compute_eri_3c_lr(basis, aux, 0.33)
    assert requests[1:] == [(0, raw.nbytes)]


def test_scf_and_response_pay_once_per_solve(h2, requests):
    ri = build_ri_integrals(h2, "sto-3g", aux_basis="def2-svp-jkfit", eri_backend="cpu")
    assert len(requests) == 1
    requests.clear()
    result = run_rhf(ri, config=RHFConfig(backend="cpu", diis_space=3))
    assert result.converged
    panels = 2 * 8 * ri.n_aux * ri.n_ao * result.n_occ
    scratch = 8 * 2**2 * (6 + 11 + 2 * 3) + panels
    assert requests == [(ri.b_tensor.nbytes + scratch, scratch)]
    requests.clear()
    with RICPUResponseExecutor(ri.b_tensor) as op:
        for _ in range(3):
            action = op.apply(np.eye(2), symmetric=True, c_j=1.0, c_k=-0.5)
            assert np.isfinite(action).all()
        assert len(requests) == 1
        assert op.telemetry.peak_live_bytes <= requests[0][1] < 1 << 20


def test_fp32_fock_residency_and_staging_are_admitted_before_upload(requests, monkeypatch):
    from mlx_atomistic.qc import mol_ks, rhf, uhf

    # A resident copy overlaps its complete host upload. Streaming uses at
    # most one slab and its padded exchange products even for a much larger tensor.
    n, width = 65, 4
    row = 4 * n**2
    opts = {"slab_cap": 5 * row * width, "resident_cap": 128 * row}
    assert _memory.admit_fp32_fock(128, n, **opts) == (width, True)
    assert requests.pop() == (0, 2 * 128 * row)
    for n_aux in (129, 100_000):
        assert _memory.admit_fp32_fock(n_aux, n, **opts) == (width, False)
    assert requests[0] == requests[1]
    assert 2 * width * row + 2 * 4 * 384 * 128 <= requests[0][1] < 2 * 128 * row

    def denied(*, additional_bytes):
        raise MemoryError("before Fock upload")

    def forbidden(*args, **kwargs):
        pytest.fail("staged an FP32 copy before admission")

    factors, overlap = np.ones((2, 4, 4)), np.eye(4)
    monkeypatch.setattr(_admission, "admit", denied)
    monkeypatch.setattr(np, "ascontiguousarray", forbidden)
    for builder in (rhf._MetalFP32RHFFockBuilder, uhf._MetalFP32UHFFockBuilder):
        with pytest.raises(MemoryError, match="before Fock upload"):
            builder(factors, overlap)
    with pytest.raises(MemoryError, match="before Fock upload"):
        mol_ks._MetalFP32KSJKBuilder(factors)


def test_grid_streaming_charges_one_chunk_and_cache_charges_all(h2, requests):
    basis = load_basis(h2, "sto-3g")
    grid = build_molecular_grid(h2, n_radial=6, angular_degree=7)
    for budget in (0, 1 << 20):
        prepare_grid_ao_cache(basis, grid, deriv=1, chunk_size=7, cache_budget_bytes=budget)
    row = 8 * 4 * basis.n_ao
    assert requests == [(0, 7 * row), (0, grid.n_grid * row)]


def test_spin_and_range_channels_and_mp2_tile_limits(requests):
    # One spin pair with full-range ov and two exchange factors.
    _memory.admit_mo_blocks(((2, 5), (1, 6)), exchange_aux=11 + 17, transition_aux=11)
    assert requests.pop() == (0, 8 * (28 * (4 + 25 + 1 + 36) + 11 * (10 + 6)))
    # Shape only. No 4-index array or real large solve.
    _memory.admit_mp2(((128, 256),), 100, None, max_tile_bytes=64 << 20)
    assert requests.pop() == (0, 8 * 128 * 256 * 100 + (64 << 20))
    _memory.admit_mp2(((128, 256),), 100, 2, max_tile_bytes=64 << 20)
    assert requests.pop() == (0, 8 * (128 * 256 * 100 + 512**2))
