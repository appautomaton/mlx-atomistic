"""Deterministic CPU tests and opt-in GPU parity checks for RI-ROHF and orbital stability."""

from __future__ import annotations

import math
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest
import scipy.linalg

import mlx_atomistic.qc.stability as _stability_mod
from mlx_atomistic.qc import (
    MolecularSystem,
    PointChargeField,
    RHFConfig,
    RIIntegrals,
    UHFConfig,
    UHFResult,
    build_ri_integrals,
    nuclear_mm_repulsion_energy,
    run_rhf,
    run_ri_rhf,
    run_ri_uhf,
    run_uhf,
)
from mlx_atomistic.qc.rohf import ROHFConfig, ROHFResult, run_ri_rohf, run_rohf
from mlx_atomistic.qc.stability import (
    OrbitalStabilityResult,
    SpinPurityGateResult,
    analyze_rhf_stability,
    analyze_uhf_stability,
    build_rhf_stability_hvp,
    build_uhf_stability_hvp,
    evaluate_spin_contamination_gate,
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
    energy_tol=1e-13,
    density_tol=1e-11,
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
        ri = build_ri_integrals(system, basis, aux_basis="def2-svp-jkfit")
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
        ri_h = build_ri_integrals(h_atom, basis, aux_basis="def2-svp-jkfit")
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
        ri = build_ri_integrals(sys, basis, aux_basis="def2-svp-jkfit")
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
    ri_he = build_ri_integrals(he_sys, "sto-3g", aux_basis="def2-svp-jkfit")
    rohf_he = run_rohf(ri_he, spin=0, config=_TIGHT_ROHF_CFG)
    rhf_he = run_rhf(ri_he, config=_TIGHT_RHF_CFG)
    _assert_rohf_stationarity_and_invariants(rohf_he, ri_he)
    assert rohf_he.iterations == 1
    assert abs(rohf_he.total_energy - rhf_he.total_energy) < 1e-13

    # 5. ROHF with explicit level_shift and damping converges to the exact same unshifted minimum.
    rohf_oh_plain = run_rohf(
        build_ri_integrals(oh_sys, "sto-3g", aux_basis="def2-svp-jkfit"),
        spin=1,
        config=_TIGHT_ROHF_CFG,
    )
    rohf_oh_shifted = run_rohf(
        build_ri_integrals(oh_sys, "sto-3g", aux_basis="def2-svp-jkfit"),
        spin=1,
        config=replace(_TIGHT_ROHF_CFG, level_shift=0.3, damping=0.2),
    )
    assert rohf_oh_shifted.converged
    assert abs(rohf_oh_shifted.total_energy - rohf_oh_plain.total_energy) < 1e-11


def test_rohf_validation_and_backend_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ROHF rejects invalid spin parity and fails closed when Metal is absent."""

    h2o = _make_system(_H2O_ANGSTROM, spin=0)
    ri_h2o = build_ri_integrals(h2o, "sto-3g", aux_basis="def2-svp-jkfit")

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
    ri_h2o = build_ri_integrals(h2o, "sto-3g", aux_basis="def2-svp-jkfit")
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
    ri_oh = build_ri_integrals(oh, "sto-3g", aux_basis="def2-svp-jkfit")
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
    ri_eq = build_ri_integrals(h2_eq, "sto-3g", aux_basis="def2-svp-jkfit")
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
    ri_h_min = build_ri_integrals(h_sys, "sto-3g", aux_basis="def2-svp-jkfit")
    uhf_h_min = run_uhf(ri_h_min, spin=1, config=_TIGHT_UHF_CFG)
    stab_h_min = analyze_uhf_stability(uhf_h_min, ri_h_min)
    assert stab_h_min.converged
    assert stab_h_min.is_stable
    assert stab_h_min.lowest_eigenvalues.size == 0
    assert math.isinf(stab_h_min.min_eigenvalue) and stab_h_min.min_eigenvalue > 0.0
    assert stab_h_min.unstable_rotation_vector is None
    assert stab_h_min.iterations == 0

    # 2. H atom in def2-SVP (n_occ_a=1, n_virt_a=4, n_occ_b=0): exact 1e cancellation.
    ri_h_svp = build_ri_integrals(h_sys, "def2-svp", aux_basis="def2-svp-jkfit")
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
    ri_h2o = build_ri_integrals(h2o, "def2-svp", aux_basis="def2-svp-jkfit")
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
    ri_oh = build_ri_integrals(oh_sys, "sto-3g", aux_basis="def2-svp-jkfit")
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
    ri_he = build_ri_integrals(he_sys, "sto-3g", aux_basis="def2-svp-jkfit")
    rhf_he = run_rhf(ri_he, config=_TIGHT_RHF_CFG)
    stab_he = analyze_rhf_stability(rhf_he, ri_he)
    for chan in ("rhf_internal_singlet", "rhf_to_uhf_triplet"):
        assert stab_he[chan].is_stable and math.isinf(stab_he[chan].min_eigenvalue)

    with pytest.raises(ValueError, match="overlap_matrix"):
        analyze_rhf_stability(rhf_he, ri_h2o)

    # 6. Unconverged RHF and UHF references fail closed, including zero-dim channels.
    ri_h2o_min = build_ri_integrals(h2o, "sto-3g", aux_basis="def2-svp-jkfit")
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
    ri = build_ri_integrals(h2o, "sto-3g", aux_basis="def2-svp-jkfit")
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
    ri_o2 = build_ri_integrals(o2, "sto-3g", aux_basis="def2-svp-jkfit")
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
    ri_oh = build_ri_integrals(oh, "sto-3g", aux_basis="def2-svp-jkfit")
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
            energy_tol=1e-9,
            density_tol=1e-7,
            grad_tol=1e-6,
            backend="mlx_fp32",
        ),
    )
    assert rohf_cpu.converged and rohf_gpu.converged
    assert rohf_gpu.backend_used == "mlx_fp32"
    assert any(info.route == "gpu_fp32" for info in rohf_gpu.gemm_info)
    assert abs(rohf_gpu.total_energy - rohf_cpu.total_energy) <= 1e-5
    assert rohf_gpu.s_squared == 0.75
    assert rohf_gpu.multiplicity == 2
