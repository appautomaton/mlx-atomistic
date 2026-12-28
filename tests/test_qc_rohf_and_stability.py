"""Deterministic CPU tests and opt-in GPU parity checks for RI-ROHF and orbital stability."""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, replace

import mlx.core as mx
import numpy as np
import pytest
import scipy.linalg

import mlx_atomistic.qc._dispatch as _dispatch_mod
import mlx_atomistic.qc._rohf_newton as _newton_mod
import mlx_atomistic.qc.rohf as _rohf_mod
import mlx_atomistic.qc.stability as _stability_mod
from mlx_atomistic.qc import (
    MolecularSystem,
    PointChargeField,
    RHFConfig,
    RIIntegrals,
    UHFConfig,
    UHFResult,
    build_ri_integrals,
    default_aux_basis,
    nuclear_mm_repulsion_energy,
    run_rhf,
    run_ri_rhf,
    run_ri_uhf,
    run_uhf,
)
from mlx_atomistic.qc._backend import ensure_ozaki_available
from mlx_atomistic.qc._rohf_newton import (
    build_rohf_hessian_product,
    minimize_rohf_energy,
    rotation_matrix,
    rotation_pairs,
    screen_curvature,
)
from mlx_atomistic.qc.rohf import ROHFConfig, ROHFResult, run_ri_rohf, run_rohf
from mlx_atomistic.qc.stability import (
    OrbitalStabilityResult,
    SpinPurityGateResult,
    analyze_rhf_stability,
    analyze_rohf_stability,
    analyze_uhf_stability,
    build_rhf_stability_hvp,
    build_uhf_stability_hvp,
    evaluate_spin_contamination_gate,
    rotate_rohf_orbitals,
    rotate_uhf_orbitals,
)

_TIGHT_RHF_CFG = RHFConfig(
    max_iterations=150,
    energy_tol=1e-13,
    density_tol=1e-11,
    grad_tol=1e-11,
    backend="cpu",
)
_TIGHT_UHF_CFG = UHFConfig(
    max_iterations=200,
    energy_tol=1e-13,
    density_tol=1e-11,
    grad_tol=1e-11,
    backend="cpu",
)
_TIGHT_ROHF_CFG = ROHFConfig(
    max_iterations=200,
    grad_tol=1e-11,
    backend="cpu",
)

_H2O_ANGSTROM = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, -0.757, 0.587)),
    ("H", (0.0, 0.757, 0.587)),
]
_OH_ANGSTROM = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 0.97)),
]
_O2_ANGSTROM = [
    ("O", (0.0, 0.0, 0.0)),
    ("O", (0.0, 0.0, 1.208)),
]
_CH2_ANGSTROM = [
    ("C", (0.0, 0.0, 0.0)),
    ("H", (0.99, 0.0, 0.35)),
    ("H", (-0.99, 0.0, 0.35)),
]


def _make_system(
    atoms: list[tuple[str, tuple[float, float, float]]],
    *,
    charge: int = 0,
    spin: int = 0,
) -> MolecularSystem:
    symbols = [sym for sym, _ in atoms]
    coords = [pos for _, pos in atoms]
    return MolecularSystem.from_positions(
        symbols,
        coords,
        charge=charge,
        spin=spin,
        unit="angstrom",
    )


def _h2o_cation() -> MolecularSystem:
    return _make_system(
        [("O", (0.0, 0.0, 0.0)), ("H", (0.79, 0.61, 0.0)), ("H", (-0.79, 0.61, 0.0))],
        charge=1,
        spin=1,
    )


def _nh2() -> MolecularSystem:
    return _make_system(
        [("N", (0.0, 0.0, 0.0)), ("H", (0.8, 0.6, 0.0)), ("H", (-0.8, 0.6, 0.0))], spin=1
    )


@dataclass(frozen=True)
class _RIInputKey:
    atomic_numbers: tuple[int, ...]
    positions_bohr: bytes
    charge: int
    spin: int
    basis: str
    aux_basis: str


def _ri_input_key(
    system: MolecularSystem,
    basis: str,
    *,
    aux_basis: str | None = None,
) -> _RIInputKey:
    resolved_aux = default_aux_basis(basis, role="jkfit") if aux_basis is None else aux_basis
    return _RIInputKey(
        atomic_numbers=system.atomic_numbers,
        positions_bohr=np.ascontiguousarray(system.positions_bohr, dtype=np.float64).tobytes(),
        charge=system.charge,
        spin=system.spin,
        basis=basis,
        aux_basis=resolved_aux,
    )


_REUSABLE_RI_INPUTS: frozenset[_RIInputKey] = frozenset(
    _ri_input_key(system, basis, aux_basis="def2-svp-jkfit")
    for system, basis in (
        (_make_system(_OH_ANGSTROM, spin=1), "sto-3g"),
        (_make_system(_H2O_ANGSTROM, spin=0), "sto-3g"),
        (_make_system(_H2O_ANGSTROM, spin=0), "def2-svp"),
        (
            _make_system([("H", (0.0, 0.0, 0.0)), ("Cl", (0.0, 0.0, 8.0))], charge=-1, spin=1),
            "sto-3g",
        ),
        (
            _make_system([("F", (0.0, 0.0, 0.0)), ("F", (0.0, 0.0, 1.95))], charge=-1, spin=1),
            "sto-3g",
        ),
        (
            _make_system([("H", (0.0, 0.0, 0.0)), ("F", (0.0, 0.0, 8.0))], charge=-1, spin=1),
            "def2-svp",
        ),
        (_make_system(_O2_ANGSTROM, spin=2), "sto-3g"),
        (_make_system([("H", (0.0, 0.0, 0.0))], spin=1), "sto-3g"),
        (_make_system([("H", (0.0, 0.0, 0.0))], spin=1), "def2-svp"),
        (_h2o_cation(), "def2-svp"),
        (_nh2(), "sto-3g"),
        (_make_system([("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.74))], spin=0), "sto-3g"),
        (_make_system([("He", (0.0, 0.0, 0.0))], spin=0), "sto-3g"),
    )
)

_ACTIVE_RI_CACHE: dict[_RIInputKey, RIIntegrals] | None = None


@pytest.fixture(scope="module", autouse=True)
def _scoped_ri_input_reuse() -> Iterator[None]:
    """Bound identical immutable small-molecule RI input reuse to this module."""

    global _ACTIVE_RI_CACHE
    cache: dict[_RIInputKey, RIIntegrals] = {}
    _ACTIVE_RI_CACHE = cache
    try:
        yield
    finally:
        cache.clear()
        _ACTIVE_RI_CACHE = None


def _assert_immutable_ri_integrals(integrals: RIIntegrals) -> None:
    for arr in (integrals.overlap, integrals.kinetic, integrals.nuclear, integrals.b_tensor):
        assert not arr.flags.writeable


def _shared_ri_integrals(
    system: MolecularSystem,
    basis: str,
    *,
    aux_basis: str | None = None,
) -> RIIntegrals:
    """Reuse identical frozen RI integrals only for multi-hit allowlisted inputs."""

    cache = _ACTIVE_RI_CACHE
    if cache is None:
        return build_ri_integrals(system, basis, aux_basis=aux_basis)
    key = _ri_input_key(system, basis, aux_basis=aux_basis)
    if key not in _REUSABLE_RI_INPUTS:
        return build_ri_integrals(system, basis, aux_basis=aux_basis)
    cached = cache.get(key)
    if cached is not None:
        _assert_immutable_ri_integrals(cached)
        return cached
    built = build_ri_integrals(system, basis, aux_basis=aux_basis)
    _assert_immutable_ri_integrals(built)
    cache[key] = built
    return built


def _eval_uhf_energy_from_orbitals(
    integrals: RIIntegrals,
    c_alpha: np.ndarray,
    c_beta: np.ndarray,
    n_alpha: int,
    n_beta: int,
) -> float:
    """Evaluate exact RI-UHF total energy for arbitrary S-orthonormal alpha and beta MOs."""

    h_core = integrals.kinetic + integrals.nuclear
    b_tensor = integrals.b_tensor
    n_aux, n_ao, _ = b_tensor.shape
    b_flat = b_tensor.reshape(n_aux, n_ao * n_ao)

    ca_occ = c_alpha[:, :n_alpha]
    cb_occ = c_beta[:, :n_beta]
    d_a = ca_occ @ ca_occ.T if n_alpha > 0 else np.zeros((n_ao, n_ao), dtype=np.float64)
    d_b = cb_occ @ cb_occ.T if n_beta > 0 else np.zeros((n_ao, n_ao), dtype=np.float64)
    d_tot = d_a + d_b

    v_aux = b_flat @ d_tot.ravel()
    j_mat = (v_aux @ b_flat).reshape(n_ao, n_ao)

    if n_alpha > 0:
        la = (b_tensor.reshape(n_aux * n_ao, n_ao) @ ca_occ).reshape(n_aux, n_ao, n_alpha)
        la_2d = np.ascontiguousarray(la.transpose(1, 0, 2)).reshape(n_ao, n_aux * n_alpha)
        k_a = la_2d @ la_2d.T
    else:
        k_a = np.zeros((n_ao, n_ao), dtype=np.float64)

    if n_beta > 0:
        lb = (b_tensor.reshape(n_aux * n_ao, n_ao) @ cb_occ).reshape(n_aux, n_ao, n_beta)
        lb_2d = np.ascontiguousarray(lb.transpose(1, 0, 2)).reshape(n_ao, n_aux * n_beta)
        k_b = lb_2d @ lb_2d.T
    else:
        k_b = np.zeros((n_ao, n_ao), dtype=np.float64)

    f_a = h_core + j_mat - k_a
    f_b = h_core + j_mat - k_b
    e_elec = 0.5 * (float(np.sum(d_a * (h_core + f_a))) + float(np.sum(d_b * (h_core + f_b))))
    return e_elec + integrals.nuclear_repulsion_energy


def _assert_rohf_stationarity_and_invariants(
    result: ROHFResult,
    integrals: RIIntegrals,
    *,
    tol: float = 1e-8,
) -> None:
    assert result.converged
    assert result.max_diis_error <= tol
    expected_s2 = 0.5 * result.n_open * (0.5 * result.n_open + 1.0)
    assert result.s_squared == expected_s2
    assert result.multiplicity == result.n_open + 1
    assert result.n_closed == result.n_beta
    assert result.n_open == result.n_alpha - result.n_beta
    assert result.spin == result.n_open

    c_mat = result.mo_coefficients
    ovlp = integrals.overlap
    gram = c_mat.T @ ovlp @ c_mat
    np.testing.assert_allclose(gram, np.eye(result.n_mo), rtol=0.0, atol=1e-12)

    assert abs(float(np.sum(result.density_alpha * ovlp)) - float(result.n_alpha)) <= 1e-11
    assert abs(float(np.sum(result.density_beta * ovlp)) - float(result.n_beta)) <= 1e-11

    fa_mo = c_mat.T @ result.fock_alpha @ c_mat
    fb_mo = c_mat.T @ result.fock_beta @ c_mat
    fc_mo = 0.5 * (fa_mo + fb_mo)
    feff_mo = c_mat.T @ result.effective_fock @ c_mat

    n_c = result.n_closed
    n_a = result.n_alpha
    n_m = result.n_mo
    if n_c > 0 and n_a > n_c:
        assert float(np.max(np.abs(fb_mo[:n_c, n_c:n_a]))) <= tol
    if n_c > 0 and n_m > n_a:
        assert float(np.max(np.abs(fc_mo[:n_c, n_a:]))) <= tol
    if n_a > n_c and n_m > n_a:
        assert float(np.max(np.abs(fa_mo[n_c:n_a, n_a:]))) <= tol

    np.testing.assert_allclose(
        feff_mo,
        np.diag(result.orbital_energies),
        rtol=0.0,
        atol=1e-7,
    )
    for arr in (
        result.mo_coefficients,
        result.orbital_energies,
        result.fock_alpha,
        result.fock_beta,
        result.effective_fock,
        result.density_alpha,
        result.density_beta,
        result.overlap_matrix,
    ):
        assert not arr.flags.writeable
        assert arr.dtype == np.float64


@pytest.mark.parametrize("basis", ["sto-3g", "def2-svp"])
def test_closed_shell_rohf_matches_rhf(basis: str) -> None:
    """Closed-shell ROHF (n_alpha == n_beta) matches RHF energies and orbitals to < 1e-10 Ha."""

    h2 = _make_system([("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.74))], spin=0)
    h2o = _make_system(_H2O_ANGSTROM, spin=0)

    for system in (h2, h2o):
        ri = _shared_ri_integrals(system, basis, aux_basis="def2-svp-jkfit")
        rhf = run_rhf(ri, config=_TIGHT_RHF_CFG)
        rohf = run_rohf(ri, spin=0, config=_TIGHT_ROHF_CFG)
        rohf_auto = run_ri_rohf(system, basis, aux_basis="def2-svp-jkfit", config=_TIGHT_ROHF_CFG)

        assert rohf == rohf_auto
        _assert_rohf_stationarity_and_invariants(rohf, ri)
        assert rohf.n_open == 0
        assert rohf.s_squared == 0.0
        assert rohf.multiplicity == 1
        assert abs(rohf.total_energy - rhf.total_energy) < 1e-10
        assert abs(rohf.electronic_energy - rhf.electronic_energy) < 1e-10
        np.testing.assert_allclose(
            rohf.orbital_energies,
            rhf.orbital_energies,
            rtol=0.0,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            rohf.density_alpha,
            0.5 * rhf.density_matrix,
            rtol=0.0,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            rohf.density_beta,
            rohf.density_alpha,
            rtol=0.0,
            atol=1e-13,
        )
        assert rohf.geometry_basis_fingerprint == ri.geometry_basis_fingerprint
        assert rohf.core_hamiltonian_fingerprint == ri.core_hamiltonian_fingerprint
        assert rohf.electronic_embedding_fingerprint == ri.electronic_embedding_fingerprint
        assert rohf.eri_precision == ri.eri_precision
        assert rohf.eri_schwarz_tol == ri.eri_schwarz_tol


def test_open_shell_rohf_doublets_triplets_and_embedding_parity() -> None:
    """Verify open-shell ROHF on H, Li, OH, O2, stretched H2 triplet, and MM point charges."""

    # 1. H atom (STO-3G and def2-SVP): exact 1-electron energy and self-interaction cancellation.
    h_atom = _make_system([("H", (0.0, 0.0, 0.0))], spin=1)
    for basis in ("sto-3g", "def2-svp"):
        ri_h = _shared_ri_integrals(h_atom, basis, aux_basis="def2-svp-jkfit")
        rohf_h = run_rohf(ri_h, spin=1, config=_TIGHT_ROHF_CFG)
        uhf_h = run_uhf(ri_h, spin=1, config=_TIGHT_UHF_CFG)
        _assert_rohf_stationarity_and_invariants(rohf_h, ri_h)
        assert rohf_h.iterations == 1
        assert rohf_h.s_squared == 0.75
        assert rohf_h.multiplicity == 2
        assert abs(rohf_h.total_energy - uhf_h.total_energy) < 1e-12
        h_core = ri_h.kinetic + ri_h.nuclear
        e_1e = float(np.sum(rohf_h.density_alpha * h_core))
        assert abs(rohf_h.electronic_energy - e_1e) < 1e-13
        np.testing.assert_array_equal(rohf_h.density_beta, np.zeros_like(ri_h.overlap))

    # 2. Li doublet (def2-SVP), OH doublet (STO-3G), O2 triplet (STO-3G), stretched H2 triplet.
    cases = [
        ("Li", [("Li", (0.0, 0.0, 0.0))], 1, "def2-svp", 0.75, 2),
        ("OH", _OH_ANGSTROM, 1, "sto-3g", 0.75, 2),
        ("O2", _O2_ANGSTROM, 2, "sto-3g", 2.0, 3),
        ("H2_trip", [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 2.5))], 2, "def2-svp", 2.0, 3),
    ]
    for name, atoms, spin, basis, expected_s2, expected_mult in cases:
        sys = _make_system(atoms, spin=spin)
        ri = _shared_ri_integrals(sys, basis, aux_basis="def2-svp-jkfit")
        rohf = run_rohf(ri, spin=spin, config=_TIGHT_ROHF_CFG)
        _assert_rohf_stationarity_and_invariants(rohf, ri)
        assert rohf.s_squared == expected_s2
        assert rohf.multiplicity == expected_mult

        # Restart from converged MOs must certify in 1 iteration with matching energy.
        rohf_restart = run_rohf(
            ri,
            spin=spin,
            config=_TIGHT_ROHF_CFG,
            initial_mo_coefficients=rohf.mo_coefficients,
        )
        assert rohf_restart.converged and rohf_restart.iterations == 1
        assert abs(rohf_restart.total_energy - rohf.total_energy) < 1e-12

        if name == "H2_trip":
            # Fully polarized (n_beta == 0): ROHF and UHF are variationally identical.
            uhf_trip = run_uhf(ri, spin=spin, config=_TIGHT_UHF_CFG)
            assert abs(rohf.total_energy - uhf_trip.total_energy) < 1e-12
        elif name in ("OH", "O2"):
            uhf_ref = run_uhf(ri, spin=spin, config=_TIGHT_UHF_CFG)
            assert rohf.total_energy >= uhf_ref.total_energy - 1e-10

    # 3. QM/MM PointChargeField embedding parity for open-shell and closed-shell systems.
    field_inc = PointChargeField.from_angstrom(
        [(0.0, 2.2, 0.5), (1.8, -1.5, -0.4)],
        [0.45, -0.35],
        include_nuc_mm=True,
    )
    field_no_nuc = PointChargeField.from_angstrom(
        [(0.0, 2.2, 0.5), (1.8, -1.5, -0.4)],
        [0.45, -0.35],
        include_nuc_mm=False,
    )

    oh_sys = _make_system(_OH_ANGSTROM, spin=1)
    ri_oh_emb = build_ri_integrals(
        oh_sys,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        point_charges=field_inc,
    )
    rohf_oh_emb = run_ri_rohf(
        oh_sys,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        point_charges=field_inc,
        config=_TIGHT_ROHF_CFG,
    )
    rohf_oh_direct = run_rohf(ri_oh_emb, spin=1, config=_TIGHT_ROHF_CFG)
    assert rohf_oh_emb == rohf_oh_direct
    _assert_rohf_stationarity_and_invariants(rohf_oh_emb, ri_oh_emb)

    rohf_oh_no_nuc = run_ri_rohf(
        oh_sys,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        point_charges=field_no_nuc,
        config=_TIGHT_ROHF_CFG,
    )
    e_nuc_mm = nuclear_mm_repulsion_energy(oh_sys, field_inc)
    assert abs((rohf_oh_emb.total_energy - rohf_oh_no_nuc.total_energy) - e_nuc_mm) < 1e-12
    assert abs(rohf_oh_emb.electronic_energy - rohf_oh_no_nuc.electronic_energy) < 1e-12
    assert (
        rohf_oh_emb.electronic_embedding_fingerprint
        == rohf_oh_no_nuc.electronic_embedding_fingerprint
    )

    # Embedded closed-shell H2O ROHF matches embedded RHF.
    h2o_sys = _make_system(_H2O_ANGSTROM, spin=0)
    rohf_h2o_emb = run_ri_rohf(
        h2o_sys,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        point_charges=field_inc,
        config=_TIGHT_ROHF_CFG,
    )
    rhf_h2o_emb = run_ri_rhf(
        h2o_sys,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        point_charges=field_inc,
        config=_TIGHT_RHF_CFG,
    )
    assert abs(rohf_h2o_emb.total_energy - rhf_h2o_emb.total_energy) < 1e-10

    # Embedded 1-electron H atom ROHF matches embedded UHF exactly.
    rohf_h_emb = run_ri_rohf(
        h_atom,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        point_charges=field_inc,
        config=_TIGHT_ROHF_CFG,
    )
    uhf_h_emb = run_ri_uhf(
        h_atom,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        point_charges=field_inc,
        config=_TIGHT_UHF_CFG,
    )
    assert abs(rohf_h_emb.total_energy - uhf_h_emb.total_energy) < 1e-12


    # 4. He atom (STO-3G: n_occ=1, n_virt=0) closes out zero-virtual closed-shell ROHF.
    he_sys = _make_system([("He", (0.0, 0.0, 0.0))], spin=0)
    ri_he = _shared_ri_integrals(he_sys, "sto-3g", aux_basis="def2-svp-jkfit")
    rohf_he = run_rohf(ri_he, spin=0, config=_TIGHT_ROHF_CFG)
    rhf_he = run_rhf(ri_he, config=_TIGHT_RHF_CFG)
    _assert_rohf_stationarity_and_invariants(rohf_he, ri_he)
    assert rohf_he.iterations == 1
    assert abs(rohf_he.total_energy - rhf_he.total_energy) < 1e-13

    # 5. ROHF with explicit level_shift and damping converges to the exact same unshifted minimum.
    rohf_oh_plain = run_rohf(
        _shared_ri_integrals(oh_sys, "sto-3g", aux_basis="def2-svp-jkfit"),
        spin=1,
        config=_TIGHT_ROHF_CFG,
    )
    rohf_oh_shifted = run_rohf(
        _shared_ri_integrals(oh_sys, "sto-3g", aux_basis="def2-svp-jkfit"),
        spin=1,
        config=replace(_TIGHT_ROHF_CFG, level_shift=0.3, damping=0.2),
    )
    assert rohf_oh_shifted.converged
    assert abs(rohf_oh_shifted.total_energy - rohf_oh_plain.total_energy) < 1e-11


def test_rohf_validation_and_backend_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ROHF rejects invalid spin parity and fails closed when Metal is absent."""

    h2o = _make_system(_H2O_ANGSTROM, spin=0)
    ri_h2o = _shared_ri_integrals(h2o, "sto-3g", aux_basis="def2-svp-jkfit")

    with pytest.raises(ValueError, match="parity"):
        run_rohf(ri_h2o, spin=1)
    with pytest.raises(ValueError, match="exceed"):
        run_rohf(ri_h2o, spin=12)
    with pytest.raises(ValueError, match="backend"):
        ROHFConfig(backend="bogus")  # type: ignore[arg-type]

    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="Metal"):
        run_rohf(ri_h2o, spin=0, config=ROHFConfig(backend="mlx_fp32"))
    with pytest.raises(RuntimeError, match="Metal|Apple10|Ozaki"):
        run_rohf(ri_h2o, spin=0, config=ROHFConfig(backend="ozaki"))

    # Initial MO coefficients with support in a dropped AO linear-dependence subspace fail closed.
    ovlp_dep = np.diag([1.0, 1.0, 1e-6])
    kin_dep = np.diag([-1.0, -0.5, 0.2])
    nuc_dep = np.zeros((3, 3), dtype=np.float64)
    b_dep = np.zeros((1, 3, 3), dtype=np.float64)
    ri_dep = RIIntegrals(
        overlap=ovlp_dep,
        kinetic=kin_dep,
        nuclear=nuc_dep,
        b_tensor=b_dep,
        nuclear_repulsion_energy=0.0,
        n_electrons=2,
    )
    c_in_dropped = np.array(
        [
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 1e3],
        ],
        dtype=np.float64,
    )
    with pytest.raises(ValueError, match="dropped AO linear-dependence subspace"):
        run_rohf(
            ri_dep,
            spin=0,
            config=ROHFConfig(lindep_ao=1e-4, backend="cpu"),
            initial_mo_coefficients=c_in_dropped,
        )


def test_stability_verdict_checks_the_direct_residual(monkeypatch: pytest.MonkeyPatch) -> None:
    """Independent action validation can reject a nominally converged root."""
    monkeypatch.setattr(
        _stability_mod, "davidson_eigensolver",
        lambda *args, **kwargs: (np.ones(1), np.eye(2, 1), True, 1),
    )
    matrix = np.array([[1.0, 2.0], [2.0, 1.0]])
    result = _stability_mod._solve_stability_channel(
        matrix.__matmul__, matrix.diagonal(), reference_kind="uhf",
        stability_channel="uhf_internal", n_roots=1, tol=1e-7, stability_tol=1e-5, max_iter=1,
    )
    assert result.max_residual == 2.0
    assert not result.converged and result.status == "inconclusive"
    assert result.is_stable is None and result.unstable_rotation_vector is None
    with pytest.raises(ValueError, match="converged channel"):
        replace(result, is_stable=True)
    with pytest.raises(ValueError, match="reference_kind"):
        replace(result, reference_kind="rhf")


def test_stability_hvps_match_second_order_finite_differences() -> None:
    """Verify all three matrix-free stability HVPs against E(t) central second derivatives."""

    rng = np.random.default_rng(20260329)

    def _d2_central(eval_fn, step: float, e0: float) -> float:
        return (eval_fn(step) - 2.0 * e0 + eval_fn(-step)) / (step * step)

    def _d2_richardson(eval_fn, step: float, e0: float) -> float:
        d_h = _d2_central(eval_fn, step, e0)
        d_2h = _d2_central(eval_fn, 2.0 * step, e0)
        return (4.0 * d_h - d_2h) / 3.0

    # 1. Direct 3-point (E(t) - 2 E(0) + E(-t)) / t^2 on H2/def2-SVP (no deep 1s core).
    h2 = _make_system([("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 2.5))], spin=0)
    ri_h2 = build_ri_integrals(h2, "def2-svp", aux_basis="def2-svp-jkfit")
    rhf_h2 = run_rhf(ri_h2, config=_TIGHT_RHF_CFG)
    dim_h2 = rhf_h2.n_occ * (rhf_h2.n_mo - rhf_h2.n_occ)
    vec_h2 = rng.standard_normal(dim_h2)
    vec_h2 /= float(np.linalg.norm(vec_h2))
    e0_h2 = _eval_uhf_energy_from_orbitals(
        ri_h2,
        rhf_h2.mo_coefficients,
        rhf_h2.mo_coefficients,
        rhf_h2.n_occ,
        rhf_h2.n_occ,
    )
    for channel, spin_opposite in (
        ("rhf_internal_singlet", False),
        ("rhf_to_uhf_triplet", True),
    ):
        mv_h2, _ = build_rhf_stability_hvp(rhf_h2, ri_h2, channel=channel)
        d2_an_h2 = 4.0 * float(np.dot(vec_h2, mv_h2(vec_h2)))

        def _eval_h2(t: float, opp: bool = spin_opposite) -> float:
            ca, cb = rotate_uhf_orbitals(rhf_h2, vec_h2, step_size=t, spin_opposite=opp)
            return _eval_uhf_energy_from_orbitals(ri_h2, ca, cb, rhf_h2.n_occ, rhf_h2.n_occ)

        d2_fd_h2 = _d2_central(_eval_h2, 1e-4, e0_h2)
        assert abs(d2_fd_h2 - d2_an_h2) < 1e-7

    # 2. RHF singlet and triplet channels on H2O/STO-3G (n_occ=5, n_virt=2, dim=10).
    h2o = _make_system(_H2O_ANGSTROM, spin=0)
    ri_h2o = _shared_ri_integrals(h2o, "sto-3g", aux_basis="def2-svp-jkfit")
    rhf_h2o = run_rhf(ri_h2o, config=_TIGHT_RHF_CFG)
    n_occ = rhf_h2o.n_occ
    n_virt = rhf_h2o.n_mo - n_occ
    dim_rhf = n_occ * n_virt

    vec_rhf = rng.standard_normal(dim_rhf)
    vec_rhf /= float(np.linalg.norm(vec_rhf))
    vec_rhf_2 = rng.standard_normal(dim_rhf)
    vec_rhf_2 /= float(np.linalg.norm(vec_rhf_2))

    e0_h2o = _eval_uhf_energy_from_orbitals(
        ri_h2o,
        rhf_h2o.mo_coefficients,
        rhf_h2o.mo_coefficients,
        n_occ,
        n_occ,
    )

    for channel, spin_opposite in (
        ("rhf_internal_singlet", False),
        ("rhf_to_uhf_triplet", True),
    ):
        matvec, diag = build_rhf_stability_hvp(rhf_h2o, ri_h2o, channel=channel)
        hv = matvec(vec_rhf)
        # Verify operator symmetry and exact diagonal entries.
        assert abs(float(np.dot(vec_rhf_2, hv)) - float(np.dot(vec_rhf, matvec(vec_rhf_2)))) < 1e-13
        for idx in range(dim_rhf):
            unit = np.zeros(dim_rhf, dtype=np.float64)
            unit[idx] = 1.0
            assert abs(float(matvec(unit)[idx]) - float(diag[idx])) < 1e-13

        def _eval_h2o(t: float, opp: bool = spin_opposite) -> float:
            ca, cb = rotate_uhf_orbitals(rhf_h2o, vec_rhf, step_size=t, spin_opposite=opp)
            return _eval_uhf_energy_from_orbitals(ri_h2o, ca, cb, n_occ, n_occ)

        d2_fd = _d2_richardson(_eval_h2o, 1e-3, e0_h2o)
        d2_analytic = 4.0 * float(np.dot(vec_rhf, hv))
        assert abs(d2_fd - d2_analytic) < 1e-7

    # 3. UHF internal channel on open-shell OH radical (STO-3G: n_a=5, v_a=1, n_b=4, v_b=2).
    oh = _make_system(_OH_ANGSTROM, spin=1)
    ri_oh = _shared_ri_integrals(oh, "sto-3g", aux_basis="def2-svp-jkfit")
    uhf_oh = run_uhf(ri_oh, spin=1, config=_TIGHT_UHF_CFG)
    dim_a = uhf_oh.n_alpha * (uhf_oh.n_mo - uhf_oh.n_alpha)
    dim_b = uhf_oh.n_beta * (uhf_oh.n_mo - uhf_oh.n_beta)
    dim_uhf = dim_a + dim_b
    assert dim_a > 0 and dim_b > 0

    vec_uhf = rng.standard_normal(dim_uhf)
    vec_uhf /= float(np.linalg.norm(vec_uhf))
    vec_uhf_2 = rng.standard_normal(dim_uhf)
    vec_uhf_2 /= float(np.linalg.norm(vec_uhf_2))

    matvec_u, diag_u = build_uhf_stability_hvp(uhf_oh, ri_oh)
    hv_u = matvec_u(vec_uhf)
    assert abs(float(np.dot(vec_uhf_2, hv_u)) - float(np.dot(vec_uhf, matvec_u(vec_uhf_2)))) < 1e-13
    for idx in range(dim_uhf):
        unit = np.zeros(dim_uhf, dtype=np.float64)
        unit[idx] = 1.0
        assert abs(float(matvec_u(unit)[idx]) - float(diag_u[idx])) < 1e-13

    e0_oh = _eval_uhf_energy_from_orbitals(
        ri_oh,
        uhf_oh.mo_coefficients_alpha,
        uhf_oh.mo_coefficients_beta,
        uhf_oh.n_alpha,
        uhf_oh.n_beta,
    )

    def _eval_oh(t: float) -> float:
        ca, cb = rotate_uhf_orbitals(uhf_oh, vec_uhf, step_size=t)
        return _eval_uhf_energy_from_orbitals(ri_oh, ca, cb, uhf_oh.n_alpha, uhf_oh.n_beta)

    d2_fd_u = _d2_richardson(_eval_oh, 1e-3, e0_oh)
    d2_analytic_u = 2.0 * float(np.dot(vec_uhf, hv_u))
    assert abs(d2_fd_u - d2_analytic_u) < 1e-7

    # 4. Exact element-by-element verification against dense 4-index ERI reference on OH/STO-3G.
    ca_oh = uhf_oh.mo_coefficients_alpha
    cb_oh = uhf_oh.mo_coefficients_beta
    b_mo_a = np.einsum("puv,ui,vj->pij", ri_oh.b_tensor, ca_oh, ca_oh)
    b_mo_b = np.einsum("puv,ui,vj->pij", ri_oh.b_tensor, cb_oh, cb_oh)
    eri_aa = np.einsum("pij,pkl->ijkl", b_mo_a, b_mo_a)
    eri_bb = np.einsum("pij,pkl->ijkl", b_mo_b, b_mo_b)
    eri_ab = np.einsum("pij,pkl->ijkl", b_mo_a, b_mo_b)
    oa, ob = uhf_oh.n_alpha, uhf_oh.n_beta
    va, vb = uhf_oh.n_mo - oa, uhf_oh.n_mo - ob
    h_dense = np.zeros((dim_uhf, dim_uhf), dtype=np.float64)
    eps_a = uhf_oh.mo_energies_alpha
    eps_b = uhf_oh.mo_energies_beta
    for i in range(oa):
        for a in range(va):
            r = i * va + a
            for j in range(oa):
                for b in range(va):
                    c = j * va + b
                    val = (eps_a[oa + a] - eps_a[i]) if (i == j and a == b) else 0.0
                    val += 2.0 * eri_aa[i, oa + a, j, oa + b]
                    val -= eri_aa[i, j, oa + a, oa + b] + eri_aa[i, oa + b, oa + a, j]
                    h_dense[r, c] = val
            for j in range(ob):
                for b in range(vb):
                    c = dim_a + j * vb + b
                    val = 2.0 * eri_ab[i, oa + a, j, ob + b]
                    h_dense[r, c] = val
                    h_dense[c, r] = val
    for i in range(ob):
        for a in range(vb):
            r = dim_a + i * vb + a
            for j in range(ob):
                for b in range(vb):
                    c = dim_a + j * vb + b
                    val = (eps_b[ob + a] - eps_b[i]) if (i == j and a == b) else 0.0
                    val += 2.0 * eri_bb[i, ob + a, j, ob + b]
                    val -= eri_bb[i, j, ob + a, ob + b] + eri_bb[i, ob + b, ob + a, j]
                    h_dense[r, c] = val
    h_matfree = np.column_stack(
        [matvec_u(np.eye(dim_uhf, dtype=np.float64)[k]) for k in range(dim_uhf)]
    )
    np.testing.assert_allclose(h_matfree, h_dense, rtol=0.0, atol=1e-13)


def test_stretched_h2_instability_rotation_and_uhf_stabilization() -> None:
    """Detect RHF->UHF instability on stretched H2, rotate orbitals, and stabilize UHF."""

    # Equilibrium H2 (R = 0.74 A, STO-3G) is strictly stable in both channels.
    h2_eq = _make_system([("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.74))], spin=0)
    ri_eq = _shared_ri_integrals(h2_eq, "sto-3g", aux_basis="def2-svp-jkfit")
    rhf_eq = run_rhf(ri_eq, config=_TIGHT_RHF_CFG)
    stab_eq = analyze_rhf_stability(rhf_eq, ri_eq, n_roots=3)
    for chan in ("rhf_internal_singlet", "rhf_to_uhf_triplet"):
        res = stab_eq[chan]
        assert isinstance(res, OrbitalStabilityResult)
        assert res.reference_kind == "rhf"
        assert res.stability_channel == chan
        assert res.converged
        assert res.is_stable
        assert res.min_eigenvalue > 0.0
        assert res.unstable_rotation_vector is None
        assert res.max_residual < 1e-10

    # Stretched H2 (R = 2.5 A, STO-3G) has strong RHF->UHF triplet instability.
    h2_str = _make_system([("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 2.5))], spin=0)
    ri_str = build_ri_integrals(h2_str, "sto-3g", aux_basis="def2-svp-jkfit")
    rhf_str = run_rhf(ri_str, config=_TIGHT_RHF_CFG)
    stab_str = analyze_rhf_stability(rhf_str, ri_str, n_roots=3)

    singlet_res = stab_str["rhf_internal_singlet"]
    triplet_res = stab_str["rhf_to_uhf_triplet"]
    assert singlet_res.converged and singlet_res.is_stable and singlet_res.min_eigenvalue > 0.0
    assert triplet_res.converged
    assert not triplet_res.is_stable
    assert triplet_res.min_eigenvalue < -0.1
    assert triplet_res.unstable_rotation_vector is not None
    assert not triplet_res.unstable_rotation_vector.flags.writeable

    # Exact unitary expm rotation preserves S-orthonormality to < 1e-13 and breaks symmetry.
    c_a_new, c_b_new = rotate_uhf_orbitals(
        rhf_str,
        triplet_res.unstable_rotation_vector,
        step_size=0.25,
    )
    ovlp = ri_str.overlap
    eye_mo = np.eye(rhf_str.n_mo)
    np.testing.assert_allclose(c_a_new.T @ ovlp @ c_a_new, eye_mo, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(c_b_new.T @ ovlp @ c_b_new, eye_mo, rtol=0.0, atol=1e-13)

    e_rotated = _eval_uhf_energy_from_orbitals(ri_str, c_a_new, c_b_new, 1, 1)
    assert e_rotated < rhf_str.total_energy

    p_a_init = c_a_new[:, :1] @ c_a_new[:, :1].T
    p_b_init = c_b_new[:, :1] @ c_b_new[:, :1].T
    uhf_bs = run_uhf(
        ri_str,
        spin=0,
        config=_TIGHT_UHF_CFG,
        initial_density=(p_a_init, p_b_init),
    )
    assert uhf_bs.converged
    assert uhf_bs.total_energy < rhf_str.total_energy - 0.1
    gate_bs = evaluate_spin_contamination_gate(uhf_bs, max_s2_deviation=0.05)
    assert not gate_bs.passed and gate_bs.s2_deviation > 0.5

    uhf_stab = analyze_uhf_stability(uhf_bs, ri_str, n_roots=3)
    assert uhf_stab.reference_kind == "uhf"
    assert uhf_stab.stability_channel == "uhf_internal"
    assert uhf_stab.converged
    assert uhf_stab.is_stable
    assert uhf_stab.min_eigenvalue > 0.0
    assert uhf_stab.unstable_rotation_vector is None
    assert uhf_stab.max_residual < 1e-10

    # Symmetric UHF trapped on the RHF saddle point is also detected and relaxed via UHF rotation.
    uhf_saddle = run_uhf(ri_str, spin=0, config=_TIGHT_UHF_CFG)
    assert abs(uhf_saddle.total_energy - rhf_str.total_energy) < 1e-12
    saddle_stab = analyze_uhf_stability(uhf_saddle, ri_str, n_roots=2)
    assert saddle_stab.converged and not saddle_stab.is_stable
    assert abs(saddle_stab.min_eigenvalue - triplet_res.min_eigenvalue) < 1e-11
    assert saddle_stab.unstable_rotation_vector is not None
    ca_u, cb_u = rotate_uhf_orbitals(
        uhf_saddle,
        saddle_stab.unstable_rotation_vector,
        step_size=0.4,
    )
    np.testing.assert_allclose(ca_u.T @ ovlp @ ca_u, eye_mo, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(cb_u.T @ ovlp @ cb_u, eye_mo, rtol=0.0, atol=1e-13)
    assert _eval_uhf_energy_from_orbitals(ri_str, ca_u, cb_u, 1, 1) < uhf_saddle.total_energy
    uhf_from_saddle = run_uhf(
        ri_str,
        spin=0,
        config=_TIGHT_UHF_CFG,
        initial_density=(ca_u[:, :1] @ ca_u[:, :1].T, cb_u[:, :1] @ cb_u[:, :1].T),
    )
    assert uhf_from_saddle.converged
    assert abs(uhf_from_saddle.total_energy - uhf_bs.total_energy) < 1e-12
    assert analyze_uhf_stability(uhf_from_saddle, ri_str).is_stable


def test_stability_edge_cases_analytic_1e_and_iterative_davidson(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify zero-dim channels, exact 1e H cancellation, and iterative Davidson (dim > 64)."""

    # 1. Completely filled shell (H atom in STO-3G: n_virt_a=0, n_occ_b=0 -> dim=0).
    h_sys = _make_system([("H", (0.0, 0.0, 0.0))], spin=1)
    ri_h_min = _shared_ri_integrals(h_sys, "sto-3g", aux_basis="def2-svp-jkfit")
    uhf_h_min = run_uhf(ri_h_min, spin=1, config=_TIGHT_UHF_CFG)
    stab_h_min = analyze_uhf_stability(uhf_h_min, ri_h_min)
    assert stab_h_min.converged
    assert stab_h_min.is_stable
    assert stab_h_min.lowest_eigenvalues.size == 0
    assert math.isinf(stab_h_min.min_eigenvalue) and stab_h_min.min_eigenvalue > 0.0
    assert stab_h_min.unstable_rotation_vector is None
    assert stab_h_min.iterations == 0

    # 2. H atom in def2-SVP (n_occ_a=1, n_virt_a=4, n_occ_b=0): exact 1e cancellation.
    ri_h_svp = _shared_ri_integrals(h_sys, "def2-svp", aux_basis="def2-svp-jkfit")
    uhf_h_svp = run_uhf(ri_h_svp, spin=1, config=_TIGHT_UHF_CFG)
    stab_h_svp = analyze_uhf_stability(uhf_h_svp, ri_h_svp, n_roots=4)
    h_core = ri_h_svp.kinetic + ri_h_svp.nuclear
    h_evals = scipy.linalg.eigvalsh(h_core, ri_h_svp.overlap)
    expected_1e_gaps = h_evals[1:] - h_evals[0]
    assert stab_h_svp.converged and stab_h_svp.is_stable
    np.testing.assert_allclose(
        stab_h_svp.lowest_eigenvalues,
        expected_1e_gaps,
        rtol=0.0,
        atol=1e-12,
    )

    # 3. H2O in def2-SVP (n_occ=5, n_virt=19 -> dim=95 > 64) exercises iterative Davidson.
    h2o = _make_system(_H2O_ANGSTROM, spin=0)
    ri_h2o = _shared_ri_integrals(h2o, "def2-svp", aux_basis="def2-svp-jkfit")
    rhf_h2o = run_rhf(ri_h2o, config=_TIGHT_RHF_CFG)
    uhf_h2o = run_uhf(ri_h2o, spin=0, config=_TIGHT_UHF_CFG)
    assert rhf_h2o.n_occ * (rhf_h2o.n_mo - rhf_h2o.n_occ) > 64

    rhf_stab = analyze_rhf_stability(rhf_h2o, ri_h2o, n_roots=3, tol=1e-8)
    uhf_stab = analyze_uhf_stability(uhf_h2o, ri_h2o, n_roots=3, tol=1e-8)
    assert rhf_stab["rhf_internal_singlet"].converged
    assert rhf_stab["rhf_to_uhf_triplet"].converged
    assert uhf_stab.converged
    assert rhf_stab["rhf_internal_singlet"].is_stable
    assert rhf_stab["rhf_to_uhf_triplet"].is_stable
    assert uhf_stab.is_stable
    assert uhf_stab.max_residual <= 1e-8

    # At a closed-shell reference, the UHF lowest eigenvalue equals min(singlet, triplet).
    expected_min = min(
        rhf_stab["rhf_internal_singlet"].min_eigenvalue,
        rhf_stab["rhf_to_uhf_triplet"].min_eigenvalue,
    )
    assert abs(uhf_stab.min_eigenvalue - expected_min) < 1e-7

    # 4. Multi-slab chunking in stability contractions matches single-slab results to < 1e-12.
    oh_sys = _make_system(_OH_ANGSTROM, spin=1)
    ri_oh = _shared_ri_integrals(oh_sys, "sto-3g", aux_basis="def2-svp-jkfit")
    uhf_oh = run_uhf(ri_oh, spin=1, config=_TIGHT_UHF_CFG)
    stab_single = analyze_uhf_stability(uhf_oh, ri_oh, n_roots=3)
    with monkeypatch.context() as patch:
        patch.setattr(_stability_mod, "_STABILITY_CHUNK_BYTES", 512)
        stab_chunked = analyze_uhf_stability(uhf_oh, ri_oh, n_roots=3)
    np.testing.assert_allclose(
        stab_chunked.lowest_eigenvalues,
        stab_single.lowest_eigenvalues,
        rtol=0.0,
        atol=1e-12,
    )

    # 5. Vacuous closed-shell RHF (He/STO-3G, n_virt == 0) and mismatched integrals fail closed.
    he_sys = _make_system([("He", (0.0, 0.0, 0.0))], spin=0)
    ri_he = _shared_ri_integrals(he_sys, "sto-3g", aux_basis="def2-svp-jkfit")
    rhf_he = run_rhf(ri_he, config=_TIGHT_RHF_CFG)
    stab_he = analyze_rhf_stability(rhf_he, ri_he)
    for chan in ("rhf_internal_singlet", "rhf_to_uhf_triplet"):
        assert stab_he[chan].is_stable and math.isinf(stab_he[chan].min_eigenvalue)

    with pytest.raises(ValueError, match="overlap_matrix"):
        analyze_rhf_stability(rhf_he, ri_h2o)

    # 6. Unconverged RHF and UHF references fail closed, including zero-dim channels.
    ri_h2o_min = _shared_ri_integrals(h2o, "sto-3g", aux_basis="def2-svp-jkfit")
    rhf_unconv = run_rhf(ri_h2o_min, config=replace(_TIGHT_RHF_CFG, max_iterations=1))
    assert not rhf_unconv.converged
    with pytest.raises(ValueError, match="converged"):
        build_rhf_stability_hvp(rhf_unconv, ri_h2o_min, channel="rhf_internal_singlet")
    with pytest.raises(ValueError, match="converged"):
        analyze_rhf_stability(rhf_unconv, ri_h2o_min)

    rhf_he_unconv = replace(rhf_he, converged=False)
    with pytest.raises(ValueError, match="converged"):
        build_rhf_stability_hvp(rhf_he_unconv, ri_he, channel="rhf_to_uhf_triplet")
    with pytest.raises(ValueError, match="converged"):
        analyze_rhf_stability(rhf_he_unconv, ri_he)

    uhf_unconv = run_uhf(ri_oh, spin=1, config=replace(_TIGHT_UHF_CFG, max_iterations=1))
    assert not uhf_unconv.converged
    with pytest.raises(ValueError, match="converged"):
        build_uhf_stability_hvp(uhf_unconv, ri_oh)
    with pytest.raises(ValueError, match="converged"):
        analyze_uhf_stability(uhf_unconv, ri_oh)

    uhf_h_unconv = replace(uhf_h_min, converged=False)
    with pytest.raises(ValueError, match="converged"):
        build_uhf_stability_hvp(uhf_h_unconv, ri_h_min)
    with pytest.raises(ValueError, match="converged"):
        analyze_uhf_stability(uhf_h_unconv, ri_h_min)


def test_stability_rejects_integrals_from_another_auxiliary_basis() -> None:
    """The orbital Hessian must use the same fitted repulsion as the SCF energy."""

    h2o = _make_system(_H2O_ANGSTROM, spin=0)
    ri = _shared_ri_integrals(h2o, "sto-3g", aux_basis="def2-svp-jkfit")
    other = build_ri_integrals(h2o, "sto-3g", aux_basis="def2-svp-rifit")
    rhf = run_rhf(ri, config=_TIGHT_RHF_CFG)
    uhf = run_uhf(ri, spin=0, config=_TIGHT_UHF_CFG)
    with pytest.raises(ValueError, match="auxiliary basis"):
        analyze_rhf_stability(rhf, other)
    with pytest.raises(ValueError, match="auxiliary basis"):
        build_rhf_stability_hvp(rhf, other)
    with pytest.raises(ValueError, match="auxiliary basis"):
        analyze_uhf_stability(uhf, other)
    with pytest.raises(ValueError, match="auxiliary basis"):
        build_uhf_stability_hvp(uhf, other)


def test_spin_contamination_gate_passes_clean_and_rejects_contaminated() -> None:
    """Verify spin-purity gate passes pure ROHF and clean UHF and rejects contaminated triplets."""

    # 1. Pure ROHF triplet (O2): exact <S^2> == 2.0 passes with zero deviation.
    o2 = _make_system(_O2_ANGSTROM, spin=2)
    ri_o2 = _shared_ri_integrals(o2, "sto-3g", aux_basis="def2-svp-jkfit")
    rohf_o2 = run_rohf(ri_o2, spin=2, config=_TIGHT_ROHF_CFG)
    gate_rohf = evaluate_spin_contamination_gate(rohf_o2, max_s2_deviation=0.05)
    assert isinstance(gate_rohf, SpinPurityGateResult)
    assert gate_rohf.reference_kind == "rohf"
    assert gate_rohf.expected_s2 == 2.0
    assert gate_rohf.observed_s2 == 2.0
    assert gate_rohf.s2_deviation == 0.0
    assert gate_rohf.passed

    # 2. Clean UHF doublet (OH) and clean UHF triplet (O2) pass within 0.05.
    oh = _make_system(_OH_ANGSTROM, spin=1)
    ri_oh = _shared_ri_integrals(oh, "sto-3g", aux_basis="def2-svp-jkfit")
    uhf_oh = run_uhf(ri_oh, spin=1, config=_TIGHT_UHF_CFG)
    gate_oh = evaluate_spin_contamination_gate(uhf_oh, max_s2_deviation=0.05)
    assert gate_oh.reference_kind == "uhf"
    assert gate_oh.expected_s2 == 0.75
    assert gate_oh.passed

    uhf_o2 = run_uhf(ri_o2, spin=2, config=_TIGHT_UHF_CFG)
    gate_o2_clean = evaluate_spin_contamination_gate(uhf_o2, max_s2_deviation=0.05)
    assert gate_o2_clean.expected_s2 == 2.0
    assert gate_o2_clean.passed

    # 3. Contaminated triplet (<S^2> = 3.0825 for S = 1) fails closed with deviation 1.0825.
    contaminated_triplet: UHFResult = replace(
        uhf_o2,
        s_squared=3.0825,
        spin_contamination=1.0825,
        multiplicity=math.sqrt(1.0 + 4.0 * 3.0825),
    )
    gate_bad = evaluate_spin_contamination_gate(contaminated_triplet, max_s2_deviation=0.05)
    assert not gate_bad.passed
    assert gate_bad.expected_s2 == 2.0
    assert gate_bad.observed_s2 == 3.0825
    assert abs(gate_bad.s2_deviation - 1.0825) < 1e-12
    assert "failed" in gate_bad.reason
    assert "1.082500" in gate_bad.reason

    # 4. Unphysical <S^2> strictly below S(S + 1) - 1e-8 raises ValueError.
    unphysical_triplet: UHFResult = replace(
        uhf_o2,
        s_squared=1.9,
        spin_contamination=-0.1,
        multiplicity=math.sqrt(1.0 + 4.0 * 1.9),
    )
    with pytest.raises(ValueError, match="below physical minimum"):
        evaluate_spin_contamination_gate(unphysical_triplet)


def _ion_pair(halogen: str, basis: str) -> tuple[MolecularSystem, RIIntegrals]:
    """Return a hydrogen atom 8 Angstrom from a halide anion."""

    system = MolecularSystem.from_positions(
        ["H", halogen], [[0.0, 0.0, 0.0], [0.0, 0.0, 8.0]], charge=-1, spin=1, unit="angstrom"
    )
    return system, _shared_ri_integrals(system, basis, aux_basis="def2-svp-jkfit")


def _saddle_point(ri: RIIntegrals, spin: int, grad_tol: float = 1e-8) -> ROHFResult:
    """Return the state in which the highest closed orbital and an open one trade places.

    The start is the lower state with these orbitals exchanged. The default guess is not used,
    because its choice among equal levels depends on the linear algebra library.
    """

    lower = run_rohf(ri, spin=spin, config=ROHFConfig(backend="cpu", stability="follow"))
    order = np.arange(lower.n_mo)
    order[[lower.n_closed - 1, lower.n_closed]] = [lower.n_closed, lower.n_closed - 1]
    # The shift holds the orbitals close to the start, and there is no retry.
    config = ROHFConfig(backend="cpu", level_shift=1.0, grad_tol=grad_tol, stability="off")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_rohf_mod, "_is_order_ascending", lambda *_: True)
        saddle = run_rohf(
            ri,
            spin=spin,
            config=config,
            initial_mo_coefficients=lower.mo_coefficients[:, order],
        )
    assert saddle.converged and saddle.total_energy > lower.total_energy + 0.01
    return saddle


def _fluorine_anion_saddle(grad_tol: float = 1e-8) -> tuple[RIIntegrals, ROHFResult]:
    """Return a saddle point of F2- with overlapping levels, which a retry would leave."""

    f2 = _make_system([("F", (0.0, 0.0, 0.0)), ("F", (0.0, 0.0, 1.95))], charge=-1, spin=1)
    ri = _shared_ri_integrals(f2, "sto-3g", aux_basis="def2-svp-jkfit")
    saddle = _saddle_point(ri, 1, grad_tol)
    assert abs(saddle.total_energy + 195.515299) < 1e-5
    assert saddle.orbital_energies[saddle.n_closed] < saddle.orbital_energies[saddle.n_closed - 1]
    return ri, saddle


def _rotated(c_mo: np.ndarray, n_closed: int, n_alpha: int, size: float) -> np.ndarray:
    """Return orbitals rotated by a fixed random step of norm ``size``."""

    pairs = rotation_pairs(c_mo.shape[1], n_closed, n_alpha)
    step = np.random.default_rng(5).standard_normal(pairs[0].size)
    generator = rotation_matrix(size * step / np.linalg.norm(step), pairs, c_mo.shape[1])
    return c_mo @ scipy.linalg.expm(generator)


class _RoundedTensorBuilder:
    """Stand-in for the Metal builder: float64 products with an RI tensor rounded to FP32."""

    n_builds = 0

    def __init__(self, b_tensor: np.ndarray, overlap: np.ndarray) -> None:
        self._b = b_tensor.astype(np.float32).astype(np.float64)

    def build(self, h_core, d_alpha, d_beta, c_alpha, c_beta, e_nuc):
        type(self).n_builds += 1
        b_flat = self._b.reshape(self._b.shape[0], -1)
        spin_orbitals = (d_alpha, d_beta, c_alpha, c_beta)
        build = _rohf_mod._build_spin_focks_and_energy_cpu(
            h_core, self._b, b_flat, *spin_orbitals, e_nuc, is_closed_shell=False
        )
        return *build, ()

    def close(self) -> None:
        pass


def _emulate_fp32_route(monkeypatch: pytest.MonkeyPatch) -> type[_RoundedTensorBuilder]:
    """Let ``backend="mlx_fp32"`` run on the CPU with `_RoundedTensorBuilder`."""

    monkeypatch.setattr(_RoundedTensorBuilder, "n_builds", 0)
    monkeypatch.setattr(_rohf_mod, "_MetalFP32UHFFockBuilder", _RoundedTensorBuilder)
    monkeypatch.setattr(_dispatch_mod, "ensure_metal_fp32_available", lambda: None)
    monkeypatch.setattr(mx, "gpu", mx.cpu)
    return _RoundedTensorBuilder


def _assert_result_describes_one_state(result: ROHFResult, integrals: RIIntegrals) -> None:
    """Rebuild the energy, densities and gradient from the returned orbitals."""

    c_mo = result.mo_coefficients
    rebuilt = _rohf_mod._build_spin_focks_and_energy_cpu(
        integrals.kinetic + integrals.nuclear,
        integrals.b_tensor,
        integrals.b_tensor.reshape(integrals.n_aux, -1),
        c_mo[:, : result.n_alpha] @ c_mo[:, : result.n_alpha].T,
        c_mo[:, : result.n_beta] @ c_mo[:, : result.n_beta].T,
        c_mo[:, : result.n_alpha],
        c_mo[:, : result.n_beta],
        integrals.nuclear_repulsion_energy,
        is_closed_shell=result.n_open == 0,
    )
    assert abs(rebuilt[3] - result.total_energy) < 1e-10
    np.testing.assert_allclose(rebuilt[0], result.fock_alpha, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(rebuilt[1], result.fock_beta, rtol=0.0, atol=1e-10)
    for n_occ, density in (
        (result.n_alpha, result.density_alpha),
        (result.n_beta, result.density_beta),
    ):
        c_occ = c_mo[:, :n_occ]
        np.testing.assert_allclose(c_occ @ c_occ.T, density, rtol=0.0, atol=1e-10)
    f_eff = c_mo.T @ result.effective_fock @ c_mo
    occ = (np.arange(result.n_mo) < result.n_alpha).astype(float)
    occ += np.arange(result.n_mo) < result.n_beta
    u_orth = scipy.linalg.sqrtm(result.overlap_matrix).real @ c_mo
    gradient = u_orth @ (f_eff * occ[None, :] - occ[:, None] * f_eff) @ u_orth.T
    # The largest entry depends on the orthonormal basis, but the norm does not.
    assert result.max_diis_error <= np.linalg.norm(gradient) + 1e-10
    assert np.linalg.norm(gradient) <= result.n_mo * result.max_diis_error + 1e-10


@pytest.mark.parametrize(
    ("halogen", "basis"), [("F", "def2-svp"), ("Cl", "sto-3g"), ("Cl", "def2-svp")]
)
def test_rohf_converges_minima_with_overlapping_levels(halogen: str, basis: str) -> None:
    """Verify H next to a halide, whose open level lies below a closed one at the minimum."""

    system, ri = _ion_pair(halogen, basis)
    rohf = run_rohf(ri, spin=1, config=ROHFConfig(backend="cpu"))
    assert rohf.converged
    assert rohf.orbital_energies[rohf.n_closed] < rohf.orbital_energies[rohf.n_closed - 1]
    _assert_result_describes_one_state(rohf, ri)
    # This state has no spin contamination, so UHF is an independent reference.
    uhf = run_uhf(ri, spin=1, config=_TIGHT_UHF_CFG)
    assert uhf.converged and abs(uhf.s_squared - 0.75) < 1e-9
    assert abs(rohf.total_energy - uhf.total_energy) < 1e-9
    assert system.n_electrons == rohf.n_alpha + rohf.n_beta

    # Rounding errors of this size stop DIIS, and the minimizer has to finish the run.
    for size in (1e-5, 1e-2):
        start = _rotated(rohf.mo_coefficients, rohf.n_closed, rohf.n_alpha, size)
        again = run_rohf(
            ri, spin=1, config=ROHFConfig(backend="cpu"), initial_mo_coefficients=start
        )
        assert again.converged
        assert abs(again.total_energy - rohf.total_energy) < 1e-9


def test_unconverged_rohf_result_describes_one_state() -> None:
    """Verify energy, Fock matrices and orbitals agree when the iterations run out."""

    _, ri = _ion_pair("F", "def2-svp")
    for max_iterations in (1, 10, 32):
        config = ROHFConfig(backend="cpu", max_iterations=max_iterations)
        rohf = run_rohf(ri, spin=1, config=config)
        assert rohf.converged == (rohf.max_diis_error <= config.grad_tol)
        assert rohf.converged or rohf.iterations == max_iterations
        _assert_result_describes_one_state(rohf, ri)


@pytest.mark.parametrize(
    ("symbols", "distance", "charge", "spin", "shift", "damping", "limit"),
    [
        (["H", "F"], 8.0, -1, 1, 0.0, 0.0, -98.145),
        (["F", "F"], 1.95, -1, 1, 0.3, 0.2, -195.671),
        (["O", "O"], 1.208, 0, 2, 0.3, 0.2, -147.632),
    ],
)
def test_rohf_retry_leaves_saddle_points(
    symbols: list[str],
    distance: float,
    charge: int,
    spin: int,
    shift: float,
    damping: float,
    limit: float,
) -> None:
    """Verify runs that would stop at least 0.06 Ha higher without the retry."""

    system = MolecularSystem.from_positions(
        symbols, [[0.0, 0.0, 0.0], [0.0, 0.0, distance]], charge=charge, spin=spin, unit="angstrom"
    )
    ri = _shared_ri_integrals(system, "sto-3g", aux_basis="def2-svp-jkfit")
    config = ROHFConfig(backend="cpu", level_shift=shift, damping=damping)
    result = run_rohf(ri, spin=spin, config=config)
    assert result.converged and result.total_energy < limit
    _assert_result_describes_one_state(result, ri)


def test_rohf_keeps_a_stationary_state_from_the_caller() -> None:
    """Verify a supplied saddle point is returned after one build, without its input error."""

    ri, saddle = _fluorine_anion_saddle()
    # The input checks allow a normalization error of 1e-8, which must not reach the result.
    start = (1.0 + 4e-9) * saddle.mo_coefficients
    kept = run_rohf(
        ri, spin=1, config=ROHFConfig(backend="cpu"), initial_mo_coefficients=start
    )
    assert kept.converged and kept.iterations == 1
    assert abs(kept.total_energy - saddle.total_energy) < 1e-11
    np.testing.assert_allclose(kept.density_alpha, saddle.density_alpha, rtol=0.0, atol=1e-11)
    np.testing.assert_allclose(kept.density_beta, saddle.density_beta, rtol=0.0, atol=1e-11)


def test_rohf_retry_happens_once_and_forgets_the_diis_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that a retry can end in the same state, and that it does not circle the old one."""

    errors, checks = [], []
    build = _rohf_mod._build_roothaan_effective_fock
    ascending = _rohf_mod._is_order_ascending

    def record_error(*args):
        out = build(*args)
        errors.append(float(np.max(np.abs(out[2]))))
        return out

    def record_check(*args):
        checks.append(len(errors))
        return ascending(*args)

    # The minimum of this pair has overlapping levels, so every visit could start a retry.
    _, ri = _ion_pair("Cl", "sto-3g")
    with monkeypatch.context() as patch:
        patch.setattr(_rohf_mod, "_is_order_ascending", record_check)
        result = run_rohf(ri, spin=1, config=ROHFConfig(backend="cpu"))
    assert result.converged and len(checks) <= 1
    assert abs(result.total_energy + 454.947255) < 1e-6

    # Start close to the saddle point, so that the run converges to it first.
    ri, start = _fluorine_anion_saddle(grad_tol=1e-3)
    checks.clear()
    monkeypatch.setattr(_rohf_mod, "_build_roothaan_effective_fock", record_error)
    monkeypatch.setattr(_rohf_mod, "_is_order_ascending", record_check)
    config = ROHFConfig(backend="cpu", level_shift=0.3, damping=0.2)
    result = run_rohf(ri, spin=1, config=config, initial_mo_coefficients=start.mo_coefficients)
    assert result.converged and abs(result.total_energy + 195.671447) < 1e-6
    # The tiny error vectors of the old state would hold the gradient at its first value.
    after = errors[checks[0] :]
    assert after[4] < 0.1 * after[0]


def test_clearly_lower_energies_exceed_the_rounding_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the energy comparison between float64 and FP32 builds."""

    points = []
    compare = _rohf_mod._is_clearly_lower
    monkeypatch.setattr(
        _rohf_mod, "_is_clearly_lower", lambda a, b: points.append(b) or compare(a, b)
    )
    _, ri = _ion_pair("Cl", "sto-3g")
    run_rohf(ri, spin=1, config=ROHFConfig(backend="cpu"))
    point = points[0]
    assert point.energy_error == 0.0

    def lower(change: float, error: float = 0.0) -> bool:
        other = replace(point, e_tot=point.e_tot + change, energy_error=error)
        return compare(other, point)

    assert lower(-1e-6)
    assert not lower(-1e-9)
    assert not lower(1e-6)
    assert not lower(-1e-5, error=5e-5)
    assert lower(-1e-4, error=5e-5)


def test_rohf_never_returns_a_state_above_orbitals_already_seen() -> None:
    """Verify Cu+, whose core guess leads to a stationary state 25 Hartree too high."""

    system = MolecularSystem.from_positions(
        ["Cu"], [[0.0, 0.0, 0.0]], charge=1, spin=0, unit="angstrom"
    )
    ri = build_ri_integrals(system, "def2-svp", aux_basis="def2-svp-jkfit")
    # Without iterations left, the lower orbitals are returned as an unconverged result.
    for max_iterations in (2, 3, 100):
        config = ROHFConfig(backend="cpu", max_iterations=max_iterations)
        result = run_rohf(ri, spin=0, config=config)
        assert result.converged or max_iterations < 100
        # Density-fitted ROHF from PySCF gives this energy.
        assert not result.converged or abs(result.total_energy + 1638.459097) < 1e-6
        _assert_result_describes_one_state(result, ri)


def test_rohf_minimizer_starts_from_the_lowest_orbitals_seen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the handover after the DIIS iterations, and the number of Fock builds."""

    _, ri = _ion_pair("F", "def2-svp")
    # Few enough iterations that no path converges before the handover.
    n_diis = 4
    monkeypatch.setattr(_rohf_mod, "_MAX_DIIS_ITERATIONS", n_diis)
    energies, starts = [], []
    build = _rohf_mod._build_spin_focks_and_energy_cpu
    minimize = _rohf_mod.minimize_rohf_energy

    def record_build(*args, **options):
        out = build(*args, **options)
        energies.append(out[3])
        return out

    def record_start(evaluate, start, *args, **options):
        starts.append((start.e_tot, len(energies)))
        return minimize(evaluate, start, *args, **options)

    monkeypatch.setattr(_rohf_mod, "_build_spin_focks_and_energy_cpu", record_build)
    monkeypatch.setattr(_rohf_mod, "minimize_rohf_energy", record_start)
    result = run_rohf(ri, spin=1, config=ROHFConfig(backend="cpu"))
    assert result.converged
    ((start, n_builds),) = starts
    assert n_builds == n_diis
    assert abs(start - min(energies[:n_diis])) < 1e-8
    assert len(energies) == result.iterations

    # Orbitals from the caller are built once, not again in the first iteration.
    energies.clear()
    c_mo = _rotated(result.mo_coefficients, result.n_closed, result.n_alpha, 0.1)
    again = run_rohf(
        ri, spin=1, config=ROHFConfig(backend="cpu"), initial_mo_coefficients=c_mo
    )
    assert again.converged and len(energies) == again.iterations
    assert abs(energies[1] - energies[0]) > 1e-6


def test_rohf_minimizer_finishes_in_a_flat_valley() -> None:
    """Verify restarts of the nickel atom, where rotations of the open d shell cost no energy."""

    system = _make_system([("Ni", (0.0, 0.0, 0.0))], spin=2)
    ri = build_ri_integrals(system, "def2-svp", aux_basis="def2-svp-jkfit")
    config = ROHFConfig(backend="cpu", max_iterations=200)
    rohf = run_rohf(ri, spin=2, config=config)
    assert rohf.converged
    for size in (0.1, 0.2, 0.3):
        start = _rotated(rohf.mo_coefficients, rohf.n_closed, rohf.n_alpha, size)
        again = run_rohf(ri, spin=2, config=config, initial_mo_coefficients=start)
        assert again.converged


@pytest.mark.parametrize(("size", "judge"), [(1e-3, "energy"), (2e-7, "gradient")])
def test_rohf_minimizer_shortens_every_rejected_step(size: float, judge: str) -> None:
    """Verify that the minimizer does not try the same rejected step again."""

    ri = _shared_ri_integrals(_make_system(_OH_ANGSTROM, spin=1), "sto-3g")
    rohf = run_rohf(ri, spin=1, config=ROHFConfig(backend="cpu", grad_tol=1e-10))
    seen = []

    def record(evaluate, start, *args, **options):
        seen.append(start)
        return start, 0

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_rohf_mod, "minimize_rohf_energy", record)
        patch.setattr(_rohf_mod, "_MAX_DIIS_ITERATIONS", 1)
        displaced = _rotated(rohf.mo_coefficients, rohf.n_closed, rohf.n_alpha, size)
        run_rohf(
            ri, spin=1, config=ROHFConfig(backend="cpu"), initial_mo_coefficients=displaced
        )
    (start,) = seen
    lengths = []

    def reject(u_orth: np.ndarray):
        lengths.append(float(np.linalg.norm(u_orth - start.u_orth)))
        # Close to the minimum the energy change is lost in rounding, and the gradient decides.
        worse = {"energy": start.e_tot + 1.0, "gradient": start.e_tot}[judge]
        return replace(start, e_tot=worse, gradient=2.0 * start.gradient)

    point, n_evaluations = minimize_rohf_energy(
        reject, start, ri.b_tensor, rohf.n_closed, rohf.n_alpha, grad_tol=1e-8, max_evaluations=4
    )
    assert point is start and n_evaluations == 4
    assert lengths[0] < 10.0 * size
    assert all(later < 0.3 * earlier for earlier, later in zip(lengths, lengths[1:], strict=False))


def test_rohf_confirms_fp32_states_in_float64(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that FP32 rounding cannot fake convergence."""

    ri = build_ri_integrals(_make_system(_CH2_ANGSTROM, spin=2), "def2-svp")
    cpu = run_rohf(ri, spin=2, config=ROHFConfig(backend="cpu"))
    builder = _emulate_fp32_route(monkeypatch)
    for max_iterations in (1, 3, 100):
        config = ROHFConfig(backend="mlx_fp32", max_iterations=max_iterations)
        result = run_rohf(ri, spin=2, config=config)
        _assert_result_describes_one_state(result, ri)
        assert result.converged == (max_iterations == 100)
        assert result.converged or result.iterations == max_iterations
    assert builder.n_builds > 5
    assert abs(result.total_energy - cpu.total_energy) < 1e-10

    starts = []

    def stop(evaluate, start, *args, **options):
        starts.append(start)
        return start, 0

    # The FP32 gradient passes at orbitals where the float64 gradient does not.
    config = ROHFConfig(backend="mlx_fp32")
    monkeypatch.setattr(_rohf_mod, "minimize_rohf_energy", stop)
    unfinished = run_rohf(ri, spin=2, config=config)
    assert unfinished.iterations < _rohf_mod._MAX_DIIS_ITERATIONS
    assert not unfinished.converged and 1e-8 < unfinished.max_diis_error < 1e-5
    # A run that stalls in FP32 also hands a float64 build to the minimizer.
    monkeypatch.setattr(_rohf_mod, "_MAX_DIIS_ITERATIONS", 3)
    _assert_result_describes_one_state(run_rohf(ri, spin=2, config=config), ri)
    assert [start.energy_error for start in starts] == [0.0, 0.0]


def test_rohf_fp32_checks_count_as_iterations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that the float64 checks stay within max_iterations, also when a retry follows."""

    _, ri = _ion_pair("Cl", "sto-3g")
    _emulate_fp32_route(monkeypatch)
    for max_iterations in (2, 3, 4):
        config = ROHFConfig(backend="mlx_fp32", max_iterations=max_iterations, grad_tol=1e-6)
        result = run_rohf(ri, spin=1, config=config)
        assert result.converged and result.iterations <= max_iterations
        _assert_result_describes_one_state(result, ri)


def test_rohf_fp32_keeps_a_supplied_saddle_point(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that supplied orbitals are judged in float64 before any FP32 build."""

    ri, saddle = _fluorine_anion_saddle()
    builder = _emulate_fp32_route(monkeypatch)
    with pytest.warns(RuntimeWarning, match="saddle point") as record:
        kept = run_rohf(
            ri,
            spin=1,
            config=ROHFConfig(backend="mlx_fp32", stability="follow"),
            initial_mo_coefficients=saddle.mo_coefficients,
        )
    assert "max_iterations" not in str(record[0].message)
    assert (kept.stability, kept.stability_moves) == ("unstable", 0)
    assert kept.converged and kept.iterations == 1 and builder.n_builds == 0
    assert abs(kept.total_energy - saddle.total_energy) < 1e-11


def test_rohf_retry_keeps_the_saved_state_when_iterations_run_out() -> None:
    """Verify a retry that cannot finish does not discard the stationary state."""

    _, ri = _ion_pair("Cl", "sto-3g")
    # The third build has the energy of the saved state, but its gradient is above 1e-9.
    for grad_tol, max_iterations in ((1e-8, 2), (1e-9, 3)):
        config = ROHFConfig(backend="cpu", grad_tol=grad_tol, max_iterations=max_iterations)
        rohf = run_rohf(ri, spin=1, config=config)
        assert rohf.converged and rohf.iterations <= max_iterations
        _assert_result_describes_one_state(rohf, ri)


@pytest.mark.parametrize(
    ("atoms", "spin"), [(_OH_ANGSTROM, 1), (_CH2_ANGSTROM, 2), (_H2O_ANGSTROM, 0)]
)
def test_rohf_minimizer_alone_and_its_hessian(
    atoms: list, spin: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify the Hessian product at displaced orbitals and a run that uses almost no DIIS."""

    ri = _shared_ri_integrals(_make_system(atoms, spin=spin), "sto-3g", aux_basis="def2-svp-jkfit")
    points = []
    minimize = _rohf_mod.minimize_rohf_energy

    def record(evaluate, start, *args, **options):
        points.append((evaluate, start))
        return minimize(evaluate, start, *args, **options)

    monkeypatch.setattr(_rohf_mod, "_MAX_DIIS_ITERATIONS", 1)
    monkeypatch.setattr(_rohf_mod, "minimize_rohf_energy", record)
    result = run_rohf(ri, spin=spin, config=_TIGHT_ROHF_CFG)
    monkeypatch.undo()
    _assert_rohf_stationarity_and_invariants(result, ri)
    diis = run_rohf(ri, spin=spin, config=_TIGHT_ROHF_CFG)
    assert abs(result.total_energy - diis.total_energy) < 1e-10

    ((evaluate, point),) = points
    assert np.max(np.abs(point.gradient)) > 1e-2
    n_mo = result.n_mo
    pairs = rotation_pairs(n_mo, result.n_closed, result.n_alpha)
    product = build_rohf_hessian_product(
        point.mo_coeff,
        point.f_alpha,
        point.f_beta,
        point.gradient,
        ri.b_tensor,
        result.n_closed,
        result.n_alpha,
    )
    x, y = np.random.default_rng(3).standard_normal((2, pairs[0].size))
    x, y = x / np.linalg.norm(x), y / np.linalg.norm(y)
    assert abs(float(y @ product(x)) - float(x @ product(y))) < 1e-12

    def energy(t: float) -> float:
        return evaluate(point.u_orth @ scipy.linalg.expm(rotation_matrix(t * x, pairs, n_mo))).e_tot

    h = 0.02
    e_1, e_2 = energy(h) + energy(-h), energy(2.0 * h) + energy(-2.0 * h)
    second = (16.0 * e_1 - e_2 - 30.0 * point.e_tot) / (12.0 * h * h)
    assert abs(float(x @ product(x)) - second) < 1e-5
    first = (8.0 * (energy(h) - energy(-h)) - energy(2.0 * h) + energy(-2.0 * h)) / (12.0 * h)
    assert abs(float(point.gradient[pairs] @ x) - first) < 1e-6


def test_rohf_config_deprecates_the_energy_and_density_thresholds() -> None:
    """Verify ignored thresholds warn once when set, and the defaults do not."""

    with pytest.warns(DeprecationWarning, match="use grad_tol") as record:
        config = ROHFConfig(energy_tol=1e-6)
        ri = _shared_ri_integrals(_make_system(_OH_ANGSTROM, spin=1), "sto-3g")
        run_rohf(ri, spin=1, config=config)
    assert len(record) == 1
    with pytest.warns(DeprecationWarning, match="use grad_tol"):
        ROHFConfig(density_tol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ROHFConfig(grad_tol=1e-6)


def test_rohf_dispatch_ignores_the_deprecated_thresholds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify tight values of the ignored thresholds do not reach automatic dispatch."""

    seen = []
    plan = _rohf_mod.plan_exchange

    def record(config, *args, **options):
        seen.append((config.energy_tol, config.density_tol, config.grad_tol))
        return plan(config, *args, **options)

    monkeypatch.setattr(_rohf_mod, "plan_exchange", record)
    ri = _shared_ri_integrals(_make_system(_OH_ANGSTROM, spin=1), "sto-3g")
    with pytest.warns(DeprecationWarning, match="use grad_tol"):
        config = ROHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-7)
    run_rohf(ri, spin=1, config=config)
    assert seen == [(1e-10, 1e-8, 1e-7)]


def _n2_triplet() -> MolecularSystem:
    return _make_system([("N", (0.0, 0.0, 0.0)), ("N", (0.0, 0.0, 1.25))], spin=2)


def _dense_hessian(product, n_dim: int, *, tol: float = 1e-10) -> np.ndarray:
    dense = np.array([product(unit) for unit in np.eye(n_dim)])
    np.testing.assert_allclose(dense, dense.T, rtol=0.0, atol=tol)
    return 0.5 * (dense + dense.T)


def _result_hessian(result: ROHFResult, integrals: RIIntegrals) -> np.ndarray:
    """Return the dense Hessian at a stationary state, leaving out the tiny gradient."""

    pairs = rotation_pairs(result.n_mo, result.n_closed, result.n_alpha)
    product = build_rohf_hessian_product(
        result.mo_coefficients,
        result.fock_alpha,
        result.fock_beta,
        np.zeros((result.n_mo, result.n_mo)),
        integrals.b_tensor,
        result.n_closed,
        result.n_alpha,
    )
    return _dense_hessian(product, pairs[0].size, tol=1e-7)


@pytest.mark.parametrize(
    ("make_system", "basis", "gain"),
    [
        (_h2o_cation, "def2-svp", 0.078661),
        (_nh2, "sto-3g", 0.086917),
        (_n2_triplet, "def2-svp", 0.042541),
    ],
)
def test_rohf_reports_a_saddle_point_and_follows_it_on_request(
    make_system, basis: str, gain: float
) -> None:
    """Verify check keeps the state, and follow reaches one without a negative curvature."""

    system = make_system()
    ri = _shared_ri_integrals(system, basis, aux_basis="def2-svp-jkfit")
    near_saddle = _saddle_point(ri, system.spin, grad_tol=1e-4).mo_coefficients

    def run(stability: str, start: np.ndarray = near_saddle) -> ROHFResult:
        config = ROHFConfig(backend="cpu", stability=stability)  # type: ignore[arg-type]
        return run_rohf(ri, spin=system.spin, config=config, initial_mo_coefficients=start)

    off = run("off")
    assert off.iterations > 1
    assert (off.stability, off.lowest_curvature, off.stability_moves) == ("not_checked", None, 0)
    with pytest.warns(RuntimeWarning, match="saddle point.*stability='follow'"):
        checked = run("check")
    assert checked.converged and checked.stability == "unstable"
    assert replace(checked, stability="not_checked", lowest_curvature=None) == off
    for change in ({"stability": "marginal"}, {"lowest_curvature": 1.0}, {"stability_moves": 1}):
        assert replace(off, **change) != off
    lowest = np.linalg.eigvalsh(_result_hessian(checked, ri))[0]
    assert lowest <= checked.lowest_curvature < -1e-4

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lower = run("follow")
    assert lower.converged and lower.stability_moves == 1
    assert lower.stability in ("marginal", "no_instability_found")
    assert lower.iterations > checked.iterations
    assert abs(checked.total_energy - lower.total_energy - gain) < 1e-6
    assert np.linalg.eigvalsh(_result_hessian(lower, ri))[0] > -1e-4
    _assert_result_describes_one_state(lower, ri)

    # The caller chose this saddle point, so even follow keeps it.
    with pytest.warns(RuntimeWarning, match="saddle point"):
        kept = run("follow", checked.mo_coefficients)
    assert (kept.stability, kept.stability_moves, kept.iterations) == ("unstable", 0, 1)
    assert abs(kept.total_energy - checked.total_energy) < 1e-11


def test_rohf_follow_repairs_the_level_shifted_o2_run() -> None:
    """Verify the run that once stopped 0.26 Ha too high reaches the lowest known state."""

    oxygen = _make_system(_O2_ANGSTROM, spin=2)
    ri = _shared_ri_integrals(oxygen, "sto-3g", aux_basis="def2-svp-jkfit")
    config = ROHFConfig(backend="cpu", level_shift=0.3, damping=0.2, stability="follow")
    result = run_rohf(ri, spin=2, config=config)
    assert result.converged and result.stability != "unstable"
    assert abs(result.total_energy + 147.633636) < 1e-6


def test_projected_stationary_rohf_start_can_follow_a_saddle() -> None:
    from mlx_atomistic.qc import load_basis, project_scf_guess

    system = _nh2()
    ri = _shared_ri_integrals(system, "sto-3g", aux_basis="def2-svp-jkfit")
    basis = load_basis(system, "sto-3g")
    saddle = _saddle_point(ri, system.spin)
    assert saddle.stability == "not_checked"
    guess = project_scf_guess(
        saddle, source_system=system, source_basis=basis, target_system=system,
        target_basis=basis, target_integrals=ri,
    )
    result = run_rohf(
        ri, spin=system.spin, config=ROHFConfig(backend="cpu", stability="follow"),
        initial_guess=guess,
    )
    assert result.converged and result.total_energy < saddle.total_energy - 0.01
    assert result.stability in ("marginal", "no_instability_found")


def test_rohf_follow_without_iterations_left_reports_the_saddle_point() -> None:
    """Verify follow respects max_iterations and still says that the state is unstable."""

    ri = _shared_ri_integrals(_h2o_cation(), "def2-svp", aux_basis="def2-svp-jkfit")
    start = _saddle_point(ri, 1, grad_tol=1e-4).mo_coefficients
    config = ROHFConfig(backend="cpu", stability="off")
    used = run_rohf(ri, spin=1, config=config, initial_mo_coefficients=start)
    for spare in (0, 4):
        config = ROHFConfig(
            backend="cpu", stability="follow", max_iterations=used.iterations + spare
        )
        with pytest.warns(RuntimeWarning, match="larger max_iterations may help") as record:
            result = run_rohf(ri, spin=1, config=config, initial_mo_coefficients=start)
        assert record[0].filename == __file__
        assert result.converged and result.stability == "unstable"
        assert result.stability_moves == 0 and result.iterations <= config.max_iterations
        assert result.total_energy == used.total_energy


def test_rohf_saddle_point_warning_names_the_line_that_called_run_ri_rohf() -> None:
    """Verify the warning does not point into the library."""

    start = _saddle_point(_shared_ri_integrals(_nh2(), "sto-3g"), 1).mo_coefficients
    config = ROHFConfig(backend="cpu", grad_tol=1e-6)
    with pytest.warns(RuntimeWarning, match="saddle point") as record:
        run_ri_rohf(_nh2(), "sto-3g", config=config, initial_mo_coefficients=start)
    assert [entry.filename for entry in record] == [__file__]


def test_rohf_follow_tries_both_directions_along_a_refined_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that the minimizer starts from the lower one of two displaced states."""

    ri = _shared_ri_integrals(_h2o_cation(), "def2-svp", aux_basis="def2-svp-jkfit")
    near_saddle = _saddle_point(ri, 1, grad_tol=1e-4).mo_coefficients
    energies, starts, refined = [], [], []
    build = _rohf_mod._build_spin_focks_and_energy_cpu
    minimize = _rohf_mod.minimize_rohf_energy
    search = _rohf_mod.screen_curvature

    def record_build(*args, **options):
        out = build(*args, **options)
        energies.append(out[3])
        return out

    def record_start(evaluate, start, *args, **options):
        starts.append((start.e_tot, len(energies)))
        return minimize(evaluate, start, *args, **options)

    def record_search(*args, refine_mode: bool):
        refined.append(refine_mode)
        screen = search(*args, refine_mode=refine_mode)
        if screen.mode is None:
            return screen
        # Tilt the mode, because by symmetry both directions would give the same energy.
        tilt = np.random.default_rng(7).standard_normal(screen.mode.size)
        mode = screen.mode + 0.1 * tilt / np.linalg.norm(tilt)
        return replace(screen, mode=mode / np.linalg.norm(mode))

    monkeypatch.setattr(_rohf_mod, "_build_spin_focks_and_energy_cpu", record_build)
    monkeypatch.setattr(_rohf_mod, "minimize_rohf_energy", record_start)
    monkeypatch.setattr(_rohf_mod, "screen_curvature", record_search)
    config = ROHFConfig(backend="cpu", stability="follow")
    lower = run_rohf(ri, spin=1, config=config, initial_mo_coefficients=near_saddle)
    assert lower.converged and lower.stability_moves == 1
    assert refined == [True, True]
    assert len(energies) == lower.iterations
    start, n_builds = starts[-1]
    pair = energies[n_builds - 2 : n_builds]
    assert abs(pair[0] - pair[1]) > 1e-5 and start == min(pair)

    refined.clear()
    with pytest.warns(RuntimeWarning, match="saddle point"):
        run_rohf(
            ri, spin=1, config=ROHFConfig(backend="cpu"), initial_mo_coefficients=near_saddle
        )
    assert refined == [False]


def test_rohf_follow_stops_after_three_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the limit, with a search that never ends and a minimizer that always gains."""

    ri = _shared_ri_integrals(_make_system(_OH_ANGSTROM, spin=1), "sto-3g")
    energies = []

    def gain(evaluate, start, *args, **options):
        base = energies[-1] if energies else start.e_tot
        energies.append(base - 100.0)
        return replace(start, e_tot=energies[-1], max_err=0.0), 1

    def search(point, *args, **options):
        n_modes = rotation_pairs(point.mo_coeff.shape[1], 4, 5)[0].size
        return _newton_mod.CurvatureScreen("unstable", -1.0, np.eye(n_modes)[0], 1)

    monkeypatch.setattr(_rohf_mod, "minimize_rohf_energy", gain)
    monkeypatch.setattr(_rohf_mod, "screen_curvature", search)
    with pytest.warns(RuntimeWarning, match="saddle point") as record:
        result = run_rohf(ri, spin=1, config=ROHFConfig(backend="cpu", stability="follow"))
    assert result.stability == "unstable" and result.stability_moves == 3
    assert "max_iterations" not in str(record[0].message)


@pytest.mark.parametrize(
    ("lowest", "second", "seeds"), [(-1e-3, 5e-4, (13, 14, 21)), (-1.3e-4, -5e-5, (0, 3))]
)
def test_curvature_search_does_not_stop_on_the_second_lowest_mode(
    lowest: float, second: float, seeds: tuple[int, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify matrices whose second mode looks converged before the lowest one appears."""

    values = np.concatenate(([lowest, second], np.linspace(0.3, 3.0, 38)))
    for seed in seeds:
        vectors = np.linalg.qr(np.random.default_rng(seed).standard_normal((40, 40)))[0]
        matrix = (vectors * values) @ vectors.T
        model = (lambda x, matrix=matrix: matrix @ x, np.diag(matrix).copy())
        monkeypatch.setattr(_newton_mod, "_quadratic_model", lambda *_, model=model: model)
        screen = screen_curvature(None, None, 0, 0, refine_mode=False)  # type: ignore[arg-type]
        assert screen.status == "unstable" and lowest - 1e-12 <= screen.curvature < -1e-4


def test_curvature_search_breaks_the_symmetry_of_the_orbitals() -> None:
    """Verify C2-, where a start from the smallest orbital gap misses the unstable mode."""

    system = _make_system([("C", (0.0, 0.0, 0.0)), ("C", (0.0, 0.0, 1.27))], charge=-1, spin=1)
    ri = build_ri_integrals(system, "sto-3g", aux_basis="def2-svp-jkfit")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_rohf(ri, spin=1, config=ROHFConfig(backend="cpu"))
    # The default guess decides which state this is, so compare with its own Hessian.
    is_saddle = np.linalg.eigvalsh(_result_hessian(result, ri))[0] < -1e-3
    assert (result.stability == "unstable") == is_saddle


def test_rohf_curvature_check_does_not_warn_without_an_instability() -> None:
    """Verify zero modes, missing rotations and unconverged runs give no warning."""

    oxygen = [("O", (0.0, 0.0, 0.0))]
    hydrogen = [("H", (0.0, 0.0, 0.0))]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for atoms, spin, status in (
            (_OH_ANGSTROM, 1, "marginal"),
            (oxygen, 2, "marginal"),
            (_H2O_ANGSTROM, 0, "no_instability_found"),
            (hydrogen, 1, "no_instability_found"),
        ):
            ri = _shared_ri_integrals(
                _make_system(atoms, spin=spin), "sto-3g", aux_basis="def2-svp-jkfit"
            )
            result = run_rohf(ri, spin=spin, config=ROHFConfig(backend="cpu"))
            assert result.stability == status
            if atoms is hydrogen:
                assert result.lowest_curvature is None
            else:
                limits = (-1e-4, 1e-4) if status == "marginal" else (0.1, 10.0)
                assert limits[0] <= result.lowest_curvature <= limits[1]
        _, ri = _ion_pair("F", "def2-svp")
        result = run_rohf(ri, spin=1, config=ROHFConfig(backend="cpu", max_iterations=1))
        assert not result.converged
        assert (result.stability, result.lowest_curvature) == ("not_checked", None)
    with pytest.raises(ValueError, match="stability must be"):
        ROHFConfig(stability="always")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stability must be one of"):
        replace(result, stability="stable")  # type: ignore[arg-type]


def test_rohf_curvature_screen_covers_closed_virtual_rotations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the screen finds an instability that does not involve the open shell."""

    hydroxyl = _make_system(_OH_ANGSTROM, spin=1)
    ri = _shared_ri_integrals(hydroxyl, "sto-3g", aux_basis="def2-svp-jkfit")
    points = []
    minimize = _rohf_mod.minimize_rohf_energy

    def record(evaluate, u_orth, *args, **options):
        points.append(evaluate)
        return minimize(evaluate, u_orth, *args, **options)

    monkeypatch.setattr(_rohf_mod, "_MAX_DIIS_ITERATIONS", 1)
    monkeypatch.setattr(_rohf_mod, "minimize_rohf_energy", record)
    result = run_rohf(ri, spin=1, config=ROHFConfig(backend="cpu", stability="off"))
    # Put a closed orbital of the minimum into the virtual space.
    s_val, s_vec = scipy.linalg.eigh(result.overlap_matrix)
    order = np.arange(result.n_mo)
    order[[2, -1]] = order[[-1, 2]]
    u_orth = (s_vec * np.sqrt(s_val)).T @ result.mo_coefficients[:, order]
    point = points[0](u_orth)
    product = build_rohf_hessian_product(
        point.mo_coeff,
        point.f_alpha,
        point.f_beta,
        point.gradient,
        ri.b_tensor,
        result.n_closed,
        result.n_alpha,
    )
    rows, cols = rotation_pairs(result.n_mo, result.n_closed, result.n_alpha)
    values, vectors = np.linalg.eigh(_dense_hessian(product, rows.size))
    closed_virtual = (rows < result.n_closed) & (cols >= result.n_alpha)
    assert values[0] < -0.1 and np.sum(vectors[closed_virtual, 0] ** 2) > 0.9

    screen = screen_curvature(
        point, ri.b_tensor, result.n_closed, result.n_alpha, refine_mode=True
    )
    assert screen.status == "unstable"
    assert values[0] - 1e-10 <= screen.curvature < -1e-4
    image = product(screen.mode)
    assert abs(float(screen.mode @ image) - screen.curvature) < 1e-10
    assert np.linalg.norm(image - screen.curvature * screen.mode) < 0.1 * abs(screen.curvature)


def test_rohf_stability_analysis_matches_dense_hessian_and_energy() -> None:
    """Verify the full analysis at the O2 saddle point, which has two equal unstable modes."""

    oxygen = _make_system(_O2_ANGSTROM, spin=2)
    ri = build_ri_integrals(oxygen, "def2-svp", aux_basis="def2-svp-jkfit")
    result = run_rohf(ri, spin=2, config=replace(_TIGHT_ROHF_CFG, stability="off"))
    dense = _result_hessian(result, ri)
    assert dense.shape[0] > 64
    values, vectors = np.linalg.eigh(dense)
    assert abs(values[0] - values[1]) < 1e-8 and values[2] > values[1] + 0.01

    analysis = analyze_rohf_stability(result, ri)
    assert (analysis.reference_kind, analysis.stability_channel) == ("rohf", "rohf_internal")
    assert analysis.converged and not analysis.is_stable
    np.testing.assert_allclose(analysis.lowest_eigenvalues, values[:3], rtol=0.0, atol=1e-8)
    # Any combination of the two equal modes is a valid answer, so compare with their space.
    mode = analysis.unstable_rotation_vector
    assert abs(np.linalg.norm(vectors[:, :2].T @ mode) - 1.0) < 1e-6

    # The Hessian stays symmetric for a loosely converged state, so the solver still converges.
    config = ROHFConfig(backend="cpu", grad_tol=1e-3, stability="off")
    loose = run_rohf(ri, spin=2, config=config)
    assert loose.max_diis_error > 1e-6
    loose_analysis = analyze_rohf_stability(loose, ri)
    assert loose_analysis.converged and loose_analysis.max_residual < 1e-6

    h = 0.02
    energies = []
    for step in (h, -h, 2.0 * h, -2.0 * h):
        c_mo = rotate_rohf_orbitals(result, mode, step_size=step)
        np.testing.assert_allclose(
            c_mo.T @ ri.overlap @ c_mo, np.eye(result.n_mo), rtol=0.0, atol=1e-11
        )
        energies.append(
            _eval_uhf_energy_from_orbitals(ri, c_mo, c_mo, result.n_alpha, result.n_beta)
        )
    second = 16.0 * sum(energies[:2]) - sum(energies[2:]) - 30.0 * result.total_energy
    assert abs(second / (12.0 * h * h) - values[0]) < 1e-5

    start = rotate_rohf_orbitals(result, mode, step_size=0.3)
    lower = run_rohf(
        ri, spin=2, config=ROHFConfig(backend="cpu"), initial_mo_coefficients=start
    )
    assert lower.converged and lower.total_energy < result.total_energy - 2e-4

    with pytest.raises(ValueError, match="length 185"):
        rotate_rohf_orbitals(result, np.ones(3))
    with pytest.raises(ValueError, match="must be converged"):
        analyze_rohf_stability(replace(result, converged=False), ri)
    with pytest.raises(ValueError, match="must be an ROHFResult"):
        analyze_rohf_stability(ri, ri)  # type: ignore[arg-type]


@pytest.mark.gpu
def test_rohf_mlx_fp32_metal_dispatch_and_cpu_parity() -> None:
    """Opt-in Metal GPU test verifying ROHF mlx_fp32 dispatch route and CPU float64 parity."""

    if not mx.metal.is_available():
        pytest.skip("Apple Silicon Metal GPU unavailable")

    oh = _make_system(_OH_ANGSTROM, spin=1)
    ri_oh = build_ri_integrals(oh, "def2-svp", aux_basis="def2-svp-jkfit")

    rohf_cpu = run_rohf(ri_oh, spin=1, config=_TIGHT_ROHF_CFG)
    rohf_gpu = run_rohf(
        ri_oh,
        spin=1,
        config=ROHFConfig(
            max_iterations=200,
            grad_tol=1e-6,
            backend="mlx_fp32",
        ),
    )
    assert rohf_cpu.converged and rohf_gpu.converged
    assert rohf_gpu.backend_used == "mlx_fp32"
    assert any(info.route == "gpu_fp32" for info in rohf_gpu.gemm_info)
    # The final build is in float64.
    assert abs(rohf_gpu.total_energy - rohf_cpu.total_energy) <= 1e-9
    _assert_result_describes_one_state(rohf_gpu, ri_oh)
    assert rohf_gpu.s_squared == 0.75
    assert rohf_gpu.multiplicity == 2
    # A run that stalls in FP32 uses all 60 DIIS iterations before the CPU finishes it.
    assert rohf_gpu.iterations < _rohf_mod._MAX_DIIS_ITERATIONS


@pytest.mark.gpu
def test_rohf_mlx_fp32_results_hold_in_float64() -> None:
    """Verify the default threshold and a supplied saddle point on the Metal route."""

    if not mx.metal.is_available():
        pytest.skip("Apple Silicon Metal GPU unavailable")

    ethylene = _make_system(
        [
            ("C", (0.7, 0.0, 0.0)),
            ("C", (-0.7, 0.0, 0.0)),
            ("H", (1.27, 0.93, 0.1)),
            ("H", (1.27, -0.93, -0.1)),
            ("H", (-1.27, 0.93, -0.1)),
            ("H", (-1.27, -0.93, 0.1)),
        ],
        charge=1,
        spin=1,
    )
    ri = build_ri_integrals(ethylene, "def2-svp", aux_basis="def2-svp-jkfit")
    cpu = run_rohf(ri, spin=1, config=ROHFConfig(backend="cpu"))
    gpu = run_rohf(ri, spin=1, config=ROHFConfig(backend="mlx_fp32"))
    assert gpu.converged
    assert any(info.route == "gpu_fp32" for info in gpu.gemm_info)
    _assert_result_describes_one_state(gpu, ri)
    assert abs(gpu.total_energy - cpu.total_energy) < 1e-9

    # A supplied saddle point is kept, even on request to follow it.
    ri, saddle = _fluorine_anion_saddle()
    for grad_tol in (1e-8, 1e-6):
        config = ROHFConfig(backend="mlx_fp32", grad_tol=grad_tol, stability="follow")
        with pytest.warns(RuntimeWarning, match="saddle point"):
            kept = run_rohf(
                ri, spin=1, config=config, initial_mo_coefficients=saddle.mo_coefficients
            )
        assert (kept.stability, kept.stability_moves, kept.iterations) == ("unstable", 0, 1)
        assert abs(kept.total_energy - saddle.total_energy) < 1e-11


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["mlx_fp32", "ozaki"])
def test_rohf_gpu_backends_reach_the_cpu_state_after_stalls_and_retries(backend: str) -> None:
    """Verify an ion pair that stalls in DIIS and one that retries, on both GPU routes."""

    if not mx.metal.is_available():
        pytest.skip("Apple Silicon Metal GPU unavailable")
    if backend == "ozaki":
        try:
            ensure_ozaki_available()
        except (RuntimeError, MemoryError) as exc:
            pytest.skip(f"Ozaki Metal 4 unavailable: {exc}")

    expected_route = "gpu" if backend == "ozaki" else "gpu_fp32"
    ozaki_kwargs = {"ozaki_min_dim": 0, "ozaki_min_ops": 0} if backend == "ozaki" else {}

    for basis in ("def2-svp", "sto-3g"):
        _, ri = _ion_pair("F", basis)
        cpu = run_rohf(ri, spin=1, config=ROHFConfig(backend="cpu"))
        config = ROHFConfig(backend=backend, grad_tol=1e-6, **ozaki_kwargs)  # type: ignore[arg-type]
        gpu = run_rohf(ri, spin=1, config=config)
        assert gpu.converged and gpu.backend_used == backend
        assert gpu.gemm_info
        if backend == "ozaki":
            assert all(info.route == expected_route for info in gpu.gemm_info)
        else:
            assert any(info.route == expected_route for info in gpu.gemm_info)
        assert gpu.total_energy == pytest.approx(cpu.total_energy, rel=0.0, abs=1e-8)
        _assert_result_describes_one_state(gpu, ri)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["mlx_fp32", "ozaki"])
def test_rohf_gpu_backends_report_and_follow_a_saddle_point(backend: str) -> None:
    """Verify the curvature check and follow mode after GPU iterations match the CPU."""

    if not mx.metal.is_available():
        pytest.skip("Apple Silicon Metal GPU unavailable")
    if backend == "ozaki":
        try:
            ensure_ozaki_available()
        except (RuntimeError, MemoryError) as exc:
            pytest.skip(f"Ozaki Metal 4 unavailable: {exc}")

    expected_route = "gpu" if backend == "ozaki" else "gpu_fp32"
    ozaki_kwargs = {"ozaki_min_dim": 0, "ozaki_min_ops": 0} if backend == "ozaki" else {}

    ri = build_ri_integrals(_nh2(), "sto-3g", aux_basis="def2-svp-jkfit")
    start = _saddle_point(ri, 1, grad_tol=1e-4).mo_coefficients
    follow = ROHFConfig(backend="cpu", stability="follow")
    cpu = run_rohf(ri, spin=1, config=follow, initial_mo_coefficients=start)
    config = ROHFConfig(backend=backend, grad_tol=1e-6, **ozaki_kwargs)  # type: ignore[arg-type]
    with pytest.warns(RuntimeWarning, match="saddle point"):
        checked = run_rohf(ri, spin=1, config=config, initial_mo_coefficients=start)
    assert checked.converged and checked.stability == "unstable"
    assert checked.gemm_info
    if backend == "ozaki":
        assert all(info.route == expected_route for info in checked.gemm_info)
    else:
        assert any(info.route == expected_route for info in checked.gemm_info)
    follow = replace(config, stability="follow")
    lower = run_rohf(ri, spin=1, config=follow, initial_mo_coefficients=start)
    assert lower.converged and lower.stability == cpu.stability == "no_instability_found"
    assert lower.gemm_info
    if backend == "ozaki":
        assert all(info.route == expected_route for info in lower.gemm_info)
    else:
        assert any(info.route == expected_route for info in lower.gemm_info)
    assert lower.stability_moves == cpu.stability_moves == 1
    assert lower.total_energy == pytest.approx(cpu.total_energy, rel=0.0, abs=1e-8)
