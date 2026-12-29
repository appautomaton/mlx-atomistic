"""Small structural checks of excited-state and stability allocation boundaries."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.qc import (
    MolecularSystem,
    RHFConfig,
    _excited_metal,
    build_ri_integrals,
    excited,
    rohf_excited,
    run_rhf,
    stability,
)


def _unexpected(*_args, **_kwargs):
    pytest.fail("work began after admission should have denied it")


def _uhf(n_alpha: int, n_beta: int) -> SimpleNamespace:
    return SimpleNamespace(
        n_alpha=n_alpha, n_beta=n_beta, n_mo=4,
        mo_energies_alpha=np.arange(4.0), mo_energies_beta=np.arange(4.0),
        mo_coefficients_alpha=np.eye(4), mo_coefficients_beta=np.eye(4),
    )


def _integrals() -> SimpleNamespace:
    return SimpleNamespace(
        b_tensor=np.full((2, 4, 4), 0.1),
        b_tensor_mp2=np.full((3, 4, 4), 0.1),
    )


@pytest.fixture
def requests(monkeypatch):
    values = []

    def record(*, additional_bytes=0, refresh=False):
        values.append(additional_bytes)
        return 1 << 30

    monkeypatch.setattr(_admission, "admit", record)
    return values


def test_separate_ump2_basis_is_admitted_before_transform(monkeypatch):
    integrals = _integrals()
    events = []
    transform = excited._transform_b_mo_block

    def record(*, additional_bytes=0, refresh=False):
        events.append(("admit", additional_bytes))
        if len(events) == 8:
            raise MemoryError("separate auxiliary basis denied")
        return 1 << 30

    def scf_only(b_tensor, *args, **kwargs):
        assert b_tensor is integrals.b_tensor
        events.append(("transform", b_tensor.shape[0]))
        return transform(b_tensor, *args, **kwargs)

    monkeypatch.setattr(_admission, "admit", record)
    monkeypatch.setattr(excited, "_transform_b_mo_block", scf_only)
    with pytest.raises(MemoryError, match="separate auxiliary basis"):
        excited._OpenShellUADC2Context(_uhf(2, 1), integrals, n_frozen=0)
    assert [event for event, _ in events] == ["admit", *(["transform"] * 6), "admit"]
    assert events[-1][1] * 2 == events[0][1] * 3


def test_cpu_uadc2_reserves_three_doubles_sectors_once(requests):
    integrals = _integrals()
    with excited._OpenShellUADC2Context(_uhf(2, 1), integrals, n_frozen=0) as context:
        assert len(requests) == 3
        aa, bb, ab = 4**2, 3**2, 4 * 3
        doubles = 3 * (aa + bb + ab) + 5 * (aa + bb) + 6 * ab + 2 * max(aa, bb, ab)
        assert requests[-1] == 8 * (doubles + 3 * (3 * 7 + 4) + 3 * (4 + 4 + 1 + 9))
        for _ in range(2):
            action, norm = context.m_eff_matvec(np.ones(context.n_dim), 0.1)
            assert np.isfinite(action).all() and np.isfinite(norm)
    assert len(requests) == 3


@pytest.mark.parametrize("spin", ["singlet", "triplet"])
def test_closed_shell_adc2_prices_actual_doubles_layout(monkeypatch, requests, spin):
    occ, virt, aux = 4, 6, 7
    n = occ + virt
    rhf = SimpleNamespace(
        n_occ=occ, n_mo=n, orbital_energies=np.arange(float(n)), mo_coefficients=np.eye(n)
    )
    rng = np.random.default_rng(125)
    raw = rng.normal(scale=0.08, size=(aux, n, n))
    ri = SimpleNamespace(b_tensor=raw + raw.transpose(0, 2, 1), b_tensor_mp2=None)
    vec = rng.standard_normal(occ * virt)
    dipole = rng.standard_normal((3, n, n))
    results = []
    charges = []
    for cap in (1 << 20, 1):
        monkeypatch.setattr(excited, "_DENSE_4INDEX_CAP_BYTES", cap)
        requests.clear()
        with excited._ClosedShellADC2Context(rhf, ri, n_frozen=0, spin_state=spin) as ctx:
            assert ctx._dense_4index == (cap > 1)
            charges.append(requests[-1])
            action, norm = ctx.m_eff_matvec(vec, 0.1)
            moment = ctx.isr1_transition_dipole(vec.reshape(occ, virt), 0.1, dipole)
            results.append(np.r_[action, norm, moment, ctx.e_mp2_corr])
        assert len(requests) == 2  # MO transform and one grant for all actions
    np.testing.assert_allclose(*results, atol=1e-13, rtol=1e-13)
    dense, streamed = charges
    retained = 4 if spin == "singlet" else 2
    assert dense >= 8 * ((retained + 6) * vec.size**2 + aux * vec.size)
    assert 8 * (5 * aux * vec.size + 2 * virt**2) <= streamed < dense


def test_closed_shell_cpu_adc_prices_larger_scf_exchange_during_replay(requests):
    occ, virt, scf, corr = 2, 3, 256, 2
    n = occ + virt
    rhf = SimpleNamespace(
        n_occ=occ, n_mo=n, orbital_energies=np.arange(float(n)), mo_coefficients=np.eye(n)
    )
    ri = SimpleNamespace(b_tensor=np.zeros((scf, n, n)), b_tensor_mp2=np.zeros((corr, n, n)))
    with excited._ClosedShellADC2Context(rhf, ri, n_frozen=0, spin_state="singlet") as ctx:
        assert requests[-1] >= 2 * ctx.b_ov_scf.nbytes
        assert len(requests) == 3
        ctx.m_eff_matvec(np.ones(occ * virt), 0.1)
        assert len(requests) == 3


def test_cpu_uadc2_denies_before_reordering_the_correlation_factors(monkeypatch):
    integrals = _integrals()
    reserve = 0
    build_blocks = excited._open_shell_spin_blocks

    class NoReorder(np.ndarray):
        transpose = _unexpected

    def blocks(b_tensor, *args):
        oo, ov, vv = build_blocks(b_tensor, *args)
        return oo, ov.view(NoReorder) if b_tensor is integrals.b_tensor_mp2 else ov, vv

    def deny_third_request(*, additional_bytes=0, refresh=False):
        nonlocal reserve
        reserve += 1
        if reserve == 3:
            raise MemoryError("CPU doubles denied")
        return 1 << 30

    monkeypatch.setattr(excited, "_open_shell_spin_blocks", blocks)
    monkeypatch.setattr(_admission, "admit", deny_third_request)
    with pytest.raises(MemoryError, match="CPU doubles denied"):
        excited._OpenShellUADC2Context(_uhf(2, 1), integrals, n_frozen=0)
    assert reserve == 3


@pytest.mark.parametrize(("alpha", "beta", "inactive"), [(1, 0, 1), (4, 1, 0)])
def test_inactive_spin_keeps_shape_without_owning_unused_ri_arrays(
    requests, alpha, beta, inactive
):
    integrals = _integrals()
    with excited._OpenShellUADC2Context(_uhf(alpha, beta), integrals, n_frozen=0) as ctx:
        oo, ov, vv = (ctx.boo_a, ctx.bov_a, ctx.bvv_a) if inactive == 0 else (
            ctx.boo_b, ctx.bov_b, ctx.bvv_b
        )
        occ = alpha if inactive == 0 else beta
        assert ov.shape == (3, occ, 4 - occ)
        unused = oo if occ else vv
        assert unused.shape == (3, 4, 4)
        assert unused.base.nbytes == unused.itemsize
        action, _ = ctx.m_eff_matvec(np.ones(ctx.n_dim), 0.1)
        assert np.isfinite(action).all()
    assert len(requests) == 3
    # The remaining active channel is 1 occupied by 3 virtuals.
    assert requests[1] == 8 * 3 * (1 + 3 + 9 + 2 * 4 * 3)


def test_metal_admits_cis_and_adc_before_upload_without_recharging_shared_exchange(monkeypatch):
    requested = []

    def deny(*, additional_bytes=0):
        requested.append(additional_bytes)
        raise MemoryError("before upload")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(_excited_metal, "bounded_qc_allocator", _unexpected)
    occupied_a, virtual_a = np.zeros(2), np.ones(3)
    occupied_b, virtual_b = np.zeros(1), np.ones(4)
    factors = tuple(
        np.zeros((4, left, right), np.float32)
        for left, right in ((2, 2), (2, 3), (3, 3), (1, 1), (1, 4), (4, 4))
    )
    energies = (occupied_a, virtual_a, occupied_b, virtual_b)
    with pytest.raises(MemoryError, match="before upload"):
        _excited_metal.OpenShellUCISMetalOperator(*energies, *factors)
    resident_cis = 4 * sum(factor.size for factor in factors)
    assert requested[-1] >= resident_cis

    coeffs = (np.zeros((5, 2)), np.zeros((5, 3)), np.zeros((5, 1)), np.zeros((5, 4)))
    reused = dict.fromkeys(("boo_a_gpu", "bvv_a_gpu"), object())
    for shared in ({}, reused):
        with pytest.raises(MemoryError, match="before upload"):
            _excited_metal.OpenShellUADC2MetalOps(*coeffs, *energies, *factors, **shared)
    assert requested[-2] - requested[-1] == 4 * (factors[0].size + factors[2].size)
    assert requested[-1] > resident_cis
    with pytest.raises(MemoryError, match="before upload"):
        _excited_metal.OpenShellUADC2MetalOps(
            *coeffs, *energies, *factors, cis_workspace_bytes=1 << 20, **reused
        )
    assert 1 << 20 < requested[-1] < 2 << 20

    monkeypatch.setattr(_excited_metal, "_CIS_RESIDENT_CAP_BYTES", 1)
    monkeypatch.setattr(_excited_metal, "_CIS_SLAB_CAP_BYTES", 1)
    with pytest.raises(MemoryError, match="before upload"):
        _excited_metal.OpenShellUCISMetalOperator(*energies, *factors)
    assert 4 * (1 + 16 + 2 * 4) <= requested[-1] < resident_cis


def test_rocis_and_hf_stability_deny_before_transforms(monkeypatch):
    h2 = MolecularSystem.from_positions(["H", "H"], [[0, 0, 0], [0, 0, 1.4]], unit="bohr")
    integrals = build_ri_integrals(h2, "sto-3g", aux_basis="def2-svp-jkfit", eri_backend="cpu")
    result = run_rhf(integrals, config=RHFConfig(backend="cpu"))
    assert result.converged
    product, diagonal = stability.build_rhf_stability_hvp(result, integrals)
    assert np.isfinite(product(np.ones_like(diagonal))).all()

    def deny(*, additional_bytes=0, refresh=False):
        assert additional_bytes > 0
        raise MemoryError("before transform")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(stability, "_build_spin_mo_blocks", _unexpected)
    with pytest.raises(MemoryError, match="before transform"):
        stability.build_rhf_stability_hvp(result, integrals)
    monkeypatch.setattr(rohf_excited, "_transform_b_mo_block", _unexpected)
    reference = SimpleNamespace(n_closed=1, n_open=1, n_mo=2)
    with pytest.raises(MemoryError, match="before transform"):
        rohf_excited._build_rocis_blocks(
            reference, integrals.b_tensor, n_frozen=0, include_cv_triplet=False, backend="cpu"
        )
