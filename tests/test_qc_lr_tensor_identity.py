"""Tests that molecular response solvers verify supplied long-range RI tensors."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest

import mlx_atomistic.qc.mol_tddft as mol_tddft
from mlx_atomistic.qc.basis import BasisSet, default_aux_basis, load_basis
from mlx_atomistic.qc.integrals import RIIntegrals, build_ri_integrals
from mlx_atomistic.qc.mol_grids import MolecularGrid, build_molecular_grid
from mlx_atomistic.qc.mol_ks import (
    RKSConfig,
    RKSResult,
    UKSConfig,
    UKSResult,
    build_ri_b_lr_tensor,
    run_rks,
    run_uks,
)
from mlx_atomistic.qc.mol_tddft import (
    run_ri_sftda,
    run_ri_tda,
    run_ri_tddft,
    run_ri_utda,
)
from mlx_atomistic.qc.mol_xc import FunctionalSpec, resolve_functional
from mlx_atomistic.qc.molecule import MolecularSystem

_CAM = resolve_functional("cam-b3lyp")
_CUSTOM_CAM = replace(_CAM, range_sep_omega_bohr_inv=0.55)


@dataclass(frozen=True)
class _Bundle:
    """Tiny closed-shell and open-shell H2 setup for fast CPU LR tensor checks."""

    closed_sys: MolecularSystem
    open_sys: MolecularSystem
    basis: BasisSet
    aux: BasisSet
    closed_ints: RIIntegrals
    open_ints: RIIntegrals
    grid: MolecularGrid
    b_lr_033: np.ndarray
    b_lr_055: np.ndarray
    rks_cam: RKSResult
    uks_cam: UKSResult


@pytest.fixture(scope="module")
def bundle() -> _Bundle:
    coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]]
    closed_sys = MolecularSystem.from_positions(["H", "H"], coords, spin=0, unit="bohr")
    # Minimal basis H2 has 2 MOs, so triplet H2 (n_alpha=2, n_beta=0) has 0 alpha virtuals
    # and 2 beta virtuals (valid for SF-TDA) while HeH2+ or def2-svp H2 has virtuals in both.
    # Using 6-31g* on H2 gives n_ao=4 (2 MOs per H), keeping all matrices tiny (4x4).
    open_sys = MolecularSystem.from_positions(["H", "H"], coords, spin=2, unit="bohr")
    basis = load_basis(closed_sys, "6-31g*")
    aux = load_basis(closed_sys, default_aux_basis("6-31g*", role="jkfit"))
    closed_ints = build_ri_integrals(closed_sys, basis, aux_basis=aux)
    open_ints = build_ri_integrals(open_sys, basis, aux_basis=aux)
    grid = build_molecular_grid(closed_sys, level="coarse", n_radial=8, angular_degree=5)
    b_lr_033 = build_ri_b_lr_tensor(basis, aux, _CAM.range_sep_omega_bohr_inv)
    b_lr_055 = build_ri_b_lr_tensor(basis, aux, _CUSTOM_CAM.range_sep_omega_bohr_inv)
    assert b_lr_033.shape == b_lr_055.shape

    rks_cam = run_rks(
        closed_ints,
        basis,
        grid,
        functional="cam-b3lyp",
        b_tensor_lr=b_lr_033,
        config=RKSConfig(backend="cpu"),
    )
    uks_cam = run_uks(
        open_ints,
        basis,
        grid,
        spin=2,
        functional="cam-b3lyp",
        b_tensor_lr=b_lr_033,
        config=UKSConfig(backend="cpu"),
    )
    assert rks_cam.converged and uks_cam.converged
    return _Bundle(
        closed_sys=closed_sys,
        open_sys=open_sys,
        basis=basis,
        aux=aux,
        closed_ints=closed_ints,
        open_ints=open_ints,
        grid=grid,
        b_lr_033=b_lr_033,
        b_lr_055=b_lr_055,
        rks_cam=rks_cam,
        uks_cam=uks_cam,
    )


SOLVERS: tuple[tuple[str, Callable[..., Any], bool], ...] = (
    ("tda", run_ri_tda, True),
    ("tddft", run_ri_tddft, True),
    ("utda", run_ri_utda, False),
    ("sftda", run_ri_sftda, False),
)


def _call_solver(
    bundle: _Bundle,
    solver: Callable[..., Any],
    is_closed: bool,
    *,
    n_roots: int = 1,
    scf_override: RKSResult | UKSResult | None = None,
    ints_override: RIIntegrals | None = None,
    basis_override: str | BasisSet | None = None,
    **kwargs: Any,
) -> Any:
    scf = (
        (bundle.rks_cam if is_closed else bundle.uks_cam)
        if scf_override is None
        else scf_override
    )
    ints = (
        (bundle.closed_ints if is_closed else bundle.open_ints)
        if ints_override is None
        else ints_override
    )
    sys = bundle.closed_sys if is_closed else bundle.open_sys
    orb = bundle.basis if basis_override is None else basis_override
    return solver(scf, ints, system=sys, basis=orb, n_roots=n_roots, **kwargs)


@pytest.mark.parametrize(("label", "solver", "is_closed"), SOLVERS, ids=[s[0] for s in SOLVERS])
def test_matching_b_lr_tensor_and_orthogonal_gauge_preserved(
    bundle: _Bundle,
    label: str,
    solver: Callable[..., Any],
    is_closed: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify matching supplied tensors, orthogonal gauges, and single-pass internal builds."""

    del label
    calls_2c = 0
    calls_3c = 0
    orig_2c = mol_tddft.compute_eri_2c_lr
    orig_3c = mol_tddft.compute_eri_3c_lr

    def spy_2c(*args: Any, **kwargs: Any) -> np.ndarray:
        nonlocal calls_2c
        calls_2c += 1
        return orig_2c(*args, **kwargs)

    def spy_3c(*args: Any, **kwargs: Any) -> np.ndarray:
        nonlocal calls_3c
        calls_3c += 1
        return orig_3c(*args, **kwargs)

    monkeypatch.setattr(mol_tddft, "compute_eri_2c_lr", spy_2c)
    monkeypatch.setattr(mol_tddft, "compute_eri_3c_lr", spy_3c)

    # Internal build (b_lr_tensor=None) computes LR integrals inside build_ri_b_lr_tensor only
    # and does not re-probe its own trusted tensor.
    built = _call_solver(bundle, solver, is_closed, aux_basis=bundle.aux)
    assert calls_2c == 0 and calls_3c == 0

    # Supplied tensor with omitted aux_basis (default jkfit) probes once, not per matvec.
    supplied = _call_solver(bundle, solver, is_closed, b_lr_tensor=bundle.b_lr_033)
    assert calls_2c == 1 and calls_3c == 1
    np.testing.assert_allclose(
        supplied.excitation_energies, built.excitation_energies, rtol=0.0, atol=1e-12
    )

    # An orthogonal auxiliary-space gauge rotation represents the exact same 4c LR operator.
    rng = np.random.default_rng(7)
    q_orth, _ = np.linalg.qr(rng.standard_normal((bundle.b_lr_033.shape[0],) * 2))
    b_lr_rot = np.ascontiguousarray(np.einsum("pq,quv->puv", q_orth, bundle.b_lr_033))
    rotated = _call_solver(
        bundle, solver, is_closed, b_lr_tensor=b_lr_rot, aux_basis=bundle.aux
    )
    assert calls_2c == 2 and calls_3c == 2
    np.testing.assert_allclose(
        rotated.excitation_energies, built.excitation_energies, rtol=0.0, atol=1e-11
    )


@pytest.mark.parametrize(("label", "solver", "is_closed"), SOLVERS, ids=[s[0] for s in SOLVERS])
def test_same_shape_wrong_omega_rejected_before_mo_transform(
    bundle: _Bundle,
    label: str,
    solver: Callable[..., Any],
    is_closed: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject same-shape wrong-omega and unattenuated tensors before any MO transform."""

    del label

    def forbid(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("MO transform or eigensolver ran on an invalid b_lr_tensor")

    monkeypatch.setattr(mol_tddft, "_transform_b_mo_block", forbid)
    monkeypatch.setattr(mol_tddft, "davidson_eigensolver", forbid)

    full_range = (bundle.closed_ints if is_closed else bundle.open_ints).b_tensor
    assert full_range.shape == bundle.b_lr_033.shape
    for bad in (bundle.b_lr_055, full_range):
        with pytest.raises(ValueError, match="b_lr_tensor does not match.*omega=0.33"):
            _call_solver(bundle, solver, is_closed, b_lr_tensor=bad)


def test_custom_functional_spec_omega_inheritance_and_override(bundle: _Bundle) -> None:
    """Inherit custom FunctionalSpec omega from SCF and check overrides against new omega."""

    rks_custom = run_rks(
        bundle.closed_ints,
        bundle.basis,
        bundle.grid,
        functional=_CUSTOM_CAM,
        b_tensor_lr=bundle.b_lr_055,
        config=RKSConfig(backend="cpu"),
    )
    assert rks_custom.converged

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        inherited = _call_solver(
            bundle, run_ri_tda, True, scf_override=rks_custom, b_lr_tensor=bundle.b_lr_055
        )
        with pytest.raises(ValueError, match="b_lr_tensor does not match.*omega=0.55"):
            _call_solver(
                bundle, run_ri_tda, True, scf_override=rks_custom, b_lr_tensor=bundle.b_lr_033
            )
        # Explicit override checks b_lr_tensor against 0.33 before warning on model diff.
        with pytest.raises(ValueError, match="b_lr_tensor does not match.*omega=0.33"):
            _call_solver(
                bundle,
                run_ri_tda,
                True,
                scf_override=rks_custom,
                functional="cam-b3lyp",
                b_lr_tensor=bundle.b_lr_055,
            )

    expected = _call_solver(
        bundle, run_ri_tda, True, scf_override=rks_custom, aux_basis=bundle.aux
    )
    np.testing.assert_allclose(
        inherited.excitation_energies, expected.excitation_energies, atol=1e-12
    )

    with pytest.warns(RuntimeWarning, match="uses another Kohn-Sham model"):
        overridden = _call_solver(
            bundle,
            run_ri_tda,
            True,
            scf_override=rks_custom,
            functional="cam-b3lyp",
            b_lr_tensor=bundle.b_lr_033,
        )
    assert overridden.converged


def test_unverifiable_auxiliary_basis_fails_clearly_until_aux_basis_supplied(
    bundle: _Bundle,
) -> None:
    """Fail clearly when aux_basis cannot be inferred or disagrees with SCF/integrals."""

    custom_orb = replace(bundle.basis, name="custom-h2-631gs")
    with pytest.raises(ValueError, match="cannot verify supplied b_lr_tensor.*without aux_basis"):
        _call_solver(
            bundle,
            run_ri_tda,
            True,
            basis_override=custom_orb,
            b_lr_tensor=bundle.b_lr_033,
        )
    ok_custom = _call_solver(
        bundle,
        run_ri_tda,
        True,
        basis_override=custom_orb,
        aux_basis=bundle.aux,
        b_lr_tensor=bundle.b_lr_033,
    )
    assert ok_custom.converged

    alt_aux = load_basis(bundle.closed_sys, "def2-svp-rifit")
    alt_ints = build_ri_integrals(bundle.closed_sys, bundle.basis, aux_basis=alt_aux)
    alt_b_lr = build_ri_b_lr_tensor(bundle.basis, alt_aux, _CAM.range_sep_omega_bohr_inv)
    alt_rks = run_rks(
        alt_ints,
        bundle.basis,
        bundle.grid,
        functional="cam-b3lyp",
        b_tensor_lr=alt_b_lr,
        config=RKSConfig(backend="cpu"),
    )
    with pytest.raises(
        ValueError, match="used another auxiliary basis.*Pass the matching aux_basis"
    ):
        _call_solver(
            bundle,
            run_ri_tda,
            True,
            scf_override=alt_rks,
            ints_override=alt_ints,
            b_lr_tensor=alt_b_lr,
        )
    ok_alt = _call_solver(
        bundle,
        run_ri_tda,
        True,
        scf_override=alt_rks,
        ints_override=alt_ints,
        aux_basis=alt_aux,
        b_lr_tensor=alt_b_lr,
    )
    assert ok_alt.converged


def test_no_range_and_zero_omega_conventions(
    bundle: _Bundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep non-range functionals free of LR work and check empty tensor for omega=0."""

    def forbid_lr(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("LR integrals should not run when LR exchange is inactive")

    rks_pbe0 = run_rks(
        bundle.closed_ints,
        bundle.basis,
        bundle.grid,
        functional="pbe0",
        config=RKSConfig(backend="cpu"),
    )
    zero_omega_spec = FunctionalSpec(
        name="cam-w0",
        is_gga=True,
        hf_exchange_alpha=0.19,
        lr_exchange_beta=0.46,
        range_sep_omega_bohr_inv=0.0,
        b88_x_weight=0.81,
        vwn5_c_weight=0.19,
        lyp_c_weight=0.81,
    )
    empty_lr = build_ri_b_lr_tensor(bundle.basis, bundle.aux, 0.0)
    rks_w0 = run_rks(
        bundle.closed_ints,
        bundle.basis,
        bundle.grid,
        functional=zero_omega_spec,
        b_tensor_lr=empty_lr,
        config=RKSConfig(backend="cpu"),
    )

    monkeypatch.setattr(mol_tddft, "compute_eri_2c_lr", forbid_lr)
    monkeypatch.setattr(mol_tddft, "compute_eri_3c_lr", forbid_lr)

    # lr_exchange_beta == 0.0 ignores unused valid b_lr_tensor without requiring aux_basis.
    res_none = _call_solver(bundle, run_ri_tda, True, scf_override=rks_pbe0)
    res_unused = _call_solver(
        bundle, run_ri_tda, True, scf_override=rks_pbe0, b_lr_tensor=bundle.b_lr_055
    )
    np.testing.assert_array_equal(res_unused.excitation_energies, res_none.excitation_energies)
    with pytest.raises(ValueError, match="b_lr_tensor"):
        _call_solver(
            bundle,
            run_ri_tda,
            True,
            scf_override=rks_pbe0,
            b_lr_tensor=np.zeros((2, 2), dtype=np.float64),
        )

    # Active lr_exchange_beta with omega == 0.0 accepts None or empty (0, n_ao, n_ao) only.
    res_w0_none = _call_solver(bundle, run_ri_tda, True, scf_override=rks_w0)
    res_w0_empty = _call_solver(
        bundle, run_ri_tda, True, scf_override=rks_w0, b_lr_tensor=empty_lr
    )
    np.testing.assert_array_equal(res_w0_empty.excitation_energies, res_w0_none.excitation_energies)
    with pytest.raises(ValueError, match="omega=0.0"):
        _call_solver(
            bundle, run_ri_tda, True, scf_override=rks_w0, b_lr_tensor=bundle.b_lr_033
        )


def test_trusted_wrapper_skips_repeated_probes_and_checks_identity(
    bundle: _Bundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Trusted internal wrapper skips 2c/3c/chunked scans across repeated solves."""

    wrapped = mol_tddft._wrap_trusted_b_lr_tensor(
        bundle.b_lr_033,
        bundle.basis,
        bundle.aux,
        _CAM.range_sep_omega_bohr_inv,
    )

    def forbid_probe(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("trusted wrapper must not recompute LR probe or chunk scan")

    monkeypatch.setattr(mol_tddft, "compute_eri_2c_lr", forbid_probe)
    monkeypatch.setattr(mol_tddft, "compute_eri_3c_lr", forbid_probe)
    monkeypatch.setattr(mol_tddft, "_check_chunked_finite_and_symmetric", forbid_probe)

    res1 = _call_solver(
        bundle, run_ri_tda, True, b_lr_tensor=wrapped, aux_basis=bundle.aux, n_roots=1
    )
    res2 = _call_solver(
        bundle, run_ri_tda, True, b_lr_tensor=wrapped, aux_basis=bundle.aux, n_roots=2
    )
    np.testing.assert_allclose(res1.excitation_energies[0], res2.excitation_energies[0], atol=1e-12)

    wrong_omega = mol_tddft._wrap_trusted_b_lr_tensor(
        bundle.b_lr_055,
        bundle.basis,
        bundle.aux,
        _CUSTOM_CAM.range_sep_omega_bohr_inv,
    )
    with pytest.raises(ValueError, match="trusted b_lr_tensor omega"):
        _call_solver(bundle, run_ri_tda, True, b_lr_tensor=wrong_omega, aux_basis=bundle.aux)

    alt_aux = load_basis(bundle.closed_sys, "def2-svp-rifit")
    wrong_aux = mol_tddft._wrap_trusted_b_lr_tensor(
        bundle.b_lr_033,
        bundle.basis,
        alt_aux,
        _CAM.range_sep_omega_bohr_inv,
    )
    with pytest.raises(ValueError, match="trusted b_lr_tensor auxiliary basis fingerprint"):
        _call_solver(bundle, run_ri_tda, True, b_lr_tensor=wrong_aux, aux_basis=bundle.aux)


def test_strided_probe_on_larger_basis_avoids_full_3c_materialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify n_ao > 24 probes a bounded shell subset without full 3c materialization."""

    water = MolecularSystem.from_positions(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.0, 1.43, 1.11], [0.0, -1.43, 1.11]],
        unit="bohr",
    )
    orb = load_basis(water, "def2-tzvp")
    assert orb.n_ao > mol_tddft._LR_PROBE_MAX_AO
    aux = load_basis(water, default_aux_basis("def2-tzvp", role="jkfit"))
    ints = build_ri_integrals(water, orb, aux_basis=aux)
    grid = build_molecular_grid(water, level="coarse", n_radial=8, angular_degree=5)
    b_lr_ok = build_ri_b_lr_tensor(orb, aux, 0.33)
    b_lr_same_shape_bad = build_ri_b_lr_tensor(orb, aux, 0.335)
    assert b_lr_same_shape_bad.shape == b_lr_ok.shape
    rks = run_rks(
        ints,
        orb,
        grid,
        functional="cam-b3lyp",
        b_tensor_lr=b_lr_ok,
        config=RKSConfig(backend="cpu"),
    )

    probed_n_ao: list[int] = []
    orig_3c = mol_tddft.compute_eri_3c_lr

    def spy_3c(probe_basis: BasisSet, *args: Any, **kwargs: Any) -> np.ndarray:
        probed_n_ao.append(probe_basis.n_ao)
        return orig_3c(probe_basis, *args, **kwargs)

    monkeypatch.setattr(mol_tddft, "compute_eri_3c_lr", spy_3c)

    with pytest.raises(ValueError, match="auxiliary dimension.*expected rank"):
        run_ri_tda(rks, ints, system=water, basis=orb, b_lr_tensor=b_lr_ok[:5], n_roots=1)
    with pytest.raises(ValueError, match="b_lr_tensor does not match.*omega=0.33"):
        run_ri_tda(rks, ints, system=water, basis=orb, b_lr_tensor=b_lr_same_shape_bad, n_roots=1)
    res = run_ri_tda(rks, ints, system=water, basis=orb, b_lr_tensor=b_lr_ok, n_roots=1)
    assert res.converged
    assert len(probed_n_ao) == 2
    assert all(n <= mol_tddft._LR_PROBE_MAX_AO < orb.n_ao for n in probed_n_ao)
