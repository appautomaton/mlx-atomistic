"""Deterministic CPU tests and opt-in GPU parity checks for RI-ROCIS and triplet NIR diagnostics."""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest
import scipy.linalg

import mlx_atomistic.qc.rohf_excited as _rohf_excited_mod
from mlx_atomistic.qc.basis import load_basis
from mlx_atomistic.qc.excited import compute_dipole_integrals, run_ri_cis, run_ri_ucis
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.photophysics import evaluate_spectrum_at_protocol
from mlx_atomistic.qc.rhf import RHFConfig, run_rhf
from mlx_atomistic.qc.rohf import ROHFConfig, run_rohf
from mlx_atomistic.qc.rohf_excited import (
    SUBSPACE_WEIGHT_LABELS,
    ROCISResult,
    TripletNIRDiagnostic,
    TripletReferenceComparison,
    _build_rocis_blocks,
    _ROCISCPUOperator,
    _ROCISMetalOperator,
    compare_triplet_references,
    evaluate_triplet_nir_response,
    run_ri_rocis,
)
from mlx_atomistic.qc.uhf import UHFConfig, run_uhf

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
_OH_ASYM_ANGSTROM = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.14, 0.19, 0.94)),
]
_LIH_ASYM_ANGSTROM = [
    ("Li", (0.0, 0.0, 0.0)),
    ("H", (0.25, -0.15, 1.55)),
]
_CH2_ASYM_ANGSTROM = [
    ("C", (0.0, 0.0, 0.0)),
    ("H", (0.80, 0.60, 0.10)),
    ("H", (-0.70, 0.65, 0.00)),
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
    return MolecularSystem.from_positions(
        [sym for sym, _ in atoms],
        [pos for _, pos in atoms],
        charge=charge,
        spin=spin,
        unit="angstrom",
    )


def _apply_second_quantized_ops(
    occ_tuple: tuple[int, ...],
    ops: list[tuple[bool, int]],
) -> tuple[float, tuple[int, ...] | None]:
    """Apply ``(is_create, spin_orb)`` operators right-to-left on a sorted determinant."""

    occ = list(occ_tuple)
    sign = 1.0
    for is_create, orb in reversed(ops):
        if is_create:
            if orb in occ:
                return 0.0, None
            pos = 0
            while pos < len(occ) and occ[pos] < orb:
                pos += 1
            if pos % 2 == 1:
                sign = -sign
            occ.insert(pos, orb)
        else:
            if orb not in occ:
                return 0.0, None
            pos = occ.index(orb)
            if pos % 2 == 1:
                sign = -sign
            occ.pop(pos)
    return sign, tuple(occ)


def _slater_condon_h(
    det1: tuple[int, ...],
    det2: tuple[int, ...],
    h1_mo: np.ndarray,
    eri_mo: np.ndarray,
) -> float:
    """Evaluate exact ``<det1 | H_elec | det2>`` in spin-orbital index ``2 * p + s``."""

    s1 = set(det1)
    s2 = set(det2)
    diff1 = sorted(s1 - s2)
    diff2 = sorted(s2 - s1)
    ndiff = len(diff1)
    if ndiff > 2:
        return 0.0
    if ndiff == 0:
        val = sum(float(h1_mo[so >> 1, so >> 1]) for so in det1)
        for idx1 in range(len(det1)):
            p_so = det1[idx1]
            p, sp = p_so >> 1, p_so & 1
            for idx2 in range(idx1 + 1, len(det1)):
                q_so = det1[idx2]
                q, sq = q_so >> 1, q_so & 1
                val += float(eri_mo[p, p, q, q])
                if sp == sq:
                    val -= float(eri_mo[p, q, q, p])
        return val
    if ndiff == 1:
        a_so, b_so = diff1[0], diff2[0]
        sgn, res = _apply_second_quantized_ops(det2, [(True, a_so), (False, b_so)])
        assert res == det1
        a, sa = a_so >> 1, a_so & 1
        b, sb = b_so >> 1, b_so & 1
        if sa != sb:
            return 0.0
        val = float(h1_mo[a, b])
        for k_so in s1 & s2:
            k, sk = k_so >> 1, k_so & 1
            val += float(eri_mo[a, b, k, k])
            if sa == sk:
                val -= float(eri_mo[a, k, k, b])
        return sgn * val
    a_so, b_so = diff1
    c_so, d_so = diff2
    sgn, res = _apply_second_quantized_ops(
        det2,
        [(True, a_so), (True, b_so), (False, d_so), (False, c_so)],
    )
    assert res == det1
    a, sa = a_so >> 1, a_so & 1
    b, sb = b_so >> 1, b_so & 1
    c, sc = c_so >> 1, c_so & 1
    d, sd = d_so >> 1, d_so & 1
    val = 0.0
    if sa == sc and sb == sd:
        val += float(eri_mo[a, c, b, d])
    if sa == sd and sb == sc:
        val -= float(eri_mo[a, d, b, c])
    return sgn * val


def _slater_condon_one_body(
    det1: tuple[int, ...],
    det2: tuple[int, ...],
    op_mo: np.ndarray,
) -> float:
    """Evaluate exact spin-independent one-body ``<det1 | O | det2>``."""

    s1 = set(det1)
    s2 = set(det2)
    diff1 = sorted(s1 - s2)
    diff2 = sorted(s2 - s1)
    if len(diff1) == 0:
        return sum(float(op_mo[so >> 1, so >> 1]) for so in det1)
    if len(diff1) == 1:
        a_so, b_so = diff1[0], diff2[0]
        if (a_so & 1) != (b_so & 1):
            return 0.0
        sgn, res = _apply_second_quantized_ops(det2, [(True, a_so), (False, b_so)])
        assert res == det1
        return sgn * float(op_mo[a_so >> 1, b_so >> 1])
    return 0.0


def _build_determinant_rocis_reference(
    rohf_result,
    integrals,
    dipole_ao: np.ndarray,
    *,
    n_frozen: int = 0,
):
    """Build exact Slater-determinant ``H - E_0``, ``S^2``, dipole, and CSF transform ``U``."""

    c_mat = rohf_result.mo_coefficients
    n_mo = rohf_result.n_mo
    n_c_tot = rohf_result.n_closed
    n_o = rohf_result.n_open
    c_idx = list(range(n_frozen, n_c_tot))
    o_idx = list(range(n_c_tot, n_c_tot + n_o))
    v_idx = list(range(n_c_tot + n_o, n_mo))

    h1_mo = c_mat.T @ (integrals.kinetic + integrals.nuclear) @ c_mat
    b_mo = np.einsum("puv,ui,vj->pij", integrals.b_tensor, c_mat, c_mat)
    eri_mo = np.einsum("pij,pkl->ijkl", b_mo, b_mo)
    r_mo = np.einsum("xuv,ui,vj->xij", dipole_ao, c_mat, c_mat)

    occ0: list[int] = []
    for p in range(n_c_tot):
        occ0.extend([2 * p, 2 * p + 1])
    for t in o_idx:
        occ0.append(2 * t)
    det0 = tuple(sorted(occ0))
    e0 = _slater_condon_h(det0, det0, h1_mo, eri_mo)
    assert abs(e0 - rohf_result.electronic_energy) < 1e-12

    # Enumerate all M_S = +S single excitations and open-shell spin-flip coupling determinants.
    det_list: list[tuple[int, ...]] = []
    det_to_idx: dict[tuple[int, ...], int] = {}

    def register_det(ops: list[tuple[bool, int]]) -> tuple[float, int]:
        sgn, det = _apply_second_quantized_ops(det0, ops)
        assert det is not None
        if det not in det_to_idx:
            det_to_idx[det] = len(det_list)
            det_list.append(det)
        return sgn, det_to_idx[det]

    csf_specs: list[tuple[str, list[tuple[float, list[tuple[bool, int]]]]]] = []
    for i in c_idx:
        for t in o_idx:
            csf_specs.append(("co", [(1.0, [(True, 2 * t + 1), (False, 2 * i + 1)])]))
    for t in o_idx:
        for a in v_idx:
            csf_specs.append(("ov", [(1.0, [(True, 2 * a), (False, 2 * t)])]))
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for i in c_idx:
        for a in v_idx:
            csf_specs.append(
                (
                    "cv_singlet",
                    [
                        (inv_sqrt2, [(True, 2 * a), (False, 2 * i)]),
                        (inv_sqrt2, [(True, 2 * a + 1), (False, 2 * i + 1)]),
                    ],
                )
            )
    if n_o >= 1:
        s_val = 0.5 * float(n_o)
        alpha_s = math.sqrt(s_val / (2.0 * (s_val + 1.0)))
        beta_s = 1.0 / math.sqrt(2.0 * s_val * (s_val + 1.0))
        for i in c_idx:
            for a in v_idx:
                terms: list[tuple[float, list[tuple[bool, int]]]] = [
                    (alpha_s, [(True, 2 * a + 1), (False, 2 * i + 1)]),
                    (-alpha_s, [(True, 2 * a), (False, 2 * i)]),
                ]
                for t in o_idx:
                    terms.append(
                        (
                            beta_s,
                            [
                                (True, 2 * a),
                                (False, 2 * t),
                                (True, 2 * t + 1),
                                (False, 2 * i + 1),
                            ],
                        )
                    )
                csf_specs.append(("cv_triplet", terms))

    # Populate det_list first so U has final number of rows.
    resolved_csfs: list[tuple[str, list[tuple[float, int]]]] = []
    for kind, terms in csf_specs:
        entries: list[tuple[float, int]] = []
        for coeff, ops in terms:
            sgn, d_idx = register_det(ops)
            entries.append((coeff * sgn, d_idx))
        resolved_csfs.append((kind, entries))

    n_det = len(det_list)
    n_csf = len(resolved_csfs)
    u_mat = np.zeros((n_det, n_csf), dtype=np.float64)
    kinds: list[str] = []
    for col, (kind, entries) in enumerate(resolved_csfs):
        kinds.append(kind)
        for coeff, d_idx in entries:
            u_mat[d_idx, col] += coeff

    # Exact H_det - E_0 I over all determinants.
    h_det = np.zeros((n_det, n_det), dtype=np.float64)
    for r in range(n_det):
        for c in range(r, n_det):
            val = _slater_condon_h(det_list[r], det_list[c], h1_mo, eri_mo)
            if r == c:
                val -= e0
            h_det[r, c] = val
            h_det[c, r] = val

    # Exact S_+ image of every determinant and S^2 = S_+^T S_+ + M_S(M_S + 1) I.
    ms = 0.5 * float(n_o)
    splus_targets: dict[tuple[int, ...], int] = {}
    splus_rows: list[tuple[int, int, float]] = []
    for col, det in enumerate(det_list):
        for p in range(n_mo):
            sgn, ndet = _apply_second_quantized_ops(det, [(True, 2 * p), (False, 2 * p + 1)])
            if ndet is not None:
                if ndet not in splus_targets:
                    splus_targets[ndet] = len(splus_targets)
                splus_rows.append((splus_targets[ndet], col, sgn))
    splus_mat = np.zeros((len(splus_targets), n_det), dtype=np.float64)
    for row, col, val in splus_rows:
        splus_mat[row, col] += val
    s2_det = (splus_mat.T @ splus_mat) + (ms * (ms + 1.0)) * np.eye(n_det, dtype=np.float64)

    # Exact transition dipole <0 | r_x | det_d> for each determinant.
    r_det = np.zeros((3, n_det), dtype=np.float64)
    for x in range(3):
        for d_idx, det in enumerate(det_list):
            r_det[x, d_idx] = _slater_condon_one_body(det0, det, r_mo[x])

    return h_det, splus_mat, s2_det, r_det, u_mat, kinds


@pytest.mark.parametrize(
    ("label", "atoms", "charge", "spin", "basis", "n_frozen"),
    [
        ("LiH+ doublet", _LIH_ASYM_ANGSTROM, 1, 1, "sto-3g", 0),
        ("OH doublet frozen", _OH_ASYM_ANGSTROM, 0, 1, "sto-3g", 1),
        ("LiH triplet", _LIH_ASYM_ANGSTROM, 0, 2, "sto-3g", 0),
        ("CH2 triplet frozen", _CH2_ASYM_ANGSTROM, 0, 2, "sto-3g", 1),
    ],
)
def test_exact_determinant_hamiltonian_and_spin_projection_doublet_and_triplet(
    label: str,
    atoms: list[tuple[str, tuple[float, float, float]]],
    charge: int,
    spin: int,
    basis: str,
    n_frozen: int,
) -> None:
    """Verify RI-ROCIS eigenvalues, dipoles, and spin purity against exact Slater determinants."""

    del label
    system = _make_system(atoms, charge=charge, spin=spin)
    orb_basis = load_basis(system, basis)
    ri = build_ri_integrals(system, orb_basis, aux_basis="def2-svp-jkfit")
    rohf = run_rohf(ri, spin=spin, config=_TIGHT_ROHF_CFG)
    assert rohf.converged

    dipole_ao = compute_dipole_integrals(orb_basis)
    h_det, splus_mat, s2_det, r_det, u_mat, kinds = _build_determinant_rocis_reference(
        rohf,
        ri,
        dipole_ao,
        n_frozen=n_frozen,
    )

    n_csf = u_mat.shape[1]
    expected_s2 = 0.25 * float(spin) * float(spin + 2)

    # 1. Verify CSF orthonormality, S_+ annihilation, and exact S^2 eigenvalue.
    np.testing.assert_allclose(u_mat.T @ u_mat, np.eye(n_csf), rtol=0.0, atol=1e-14)
    if splus_mat.size > 0:
        assert float(np.max(np.abs(splus_mat @ u_mat))) < 1e-14
    np.testing.assert_allclose(
        u_mat.T @ s2_det @ u_mat,
        expected_s2 * np.eye(n_csf),
        rtol=0.0,
        atol=1e-13,
    )

    # For doublets (n_open == 1), U spans the entire S^2 == 0.75 determinant eigenspace.
    if spin == 1:
        s2_evals, s2_evecs = scipy.linalg.eigh(s2_det)
        pure_mask = np.abs(s2_evals - expected_s2) < 1e-10
        p_pure = s2_evecs[:, pure_mask]
        assert p_pure.shape[1] == n_csf
        evals_pure = scipy.linalg.eigvalsh(p_pure.T @ h_det @ p_pure)
        evals_u = scipy.linalg.eigvalsh(u_mat.T @ h_det @ u_mat)
        np.testing.assert_allclose(evals_u, evals_pure, rtol=0.0, atol=1e-12)

    # 2. Full spin-adapted ROCIS (CO + OV + CV_S + CV_T) matches exact CSF-projected determinant H.
    h_csf = u_mat.T @ h_det @ u_mat
    ref_evals, ref_evecs = scipy.linalg.eigh(h_csf)
    r_csf = r_det @ u_mat
    ref_tdips = (r_csf @ ref_evecs).T
    ref_osc = (2.0 / 3.0) * ref_evals * np.sum(ref_tdips * ref_tdips, axis=1)

    res = run_ri_rocis(
        rohf,
        ri,
        basis=orb_basis,
        n_roots=n_csf,
        n_frozen=n_frozen,
        include_cv_triplet=True,
        tol=1e-12,
        backend="cpu",
        # The OH ground state is spatially degenerate, and this LiH triplet is a saddle point.
        allow_unstable_reference=True,
    )
    assert res.converged
    assert res.backend_used == "cpu"
    assert res.max_residual < 1e-10
    assert res.spin == spin
    assert res.multiplicity == spin + 1
    assert res.subspace_weight_labels == SUBSPACE_WEIGHT_LABELS
    np.testing.assert_allclose(res.s_squared, expected_s2, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(np.sum(res.subspace_weights, axis=1), 1.0, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(res.excitation_energies, ref_evals, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(
        res.total_energies,
        rohf.total_energy + ref_evals,
        rtol=0.0,
        atol=1e-10,
    )
    assert res.transition_dipoles is not None
    assert res.oscillator_strengths is not None
    np.testing.assert_allclose(res.oscillator_strengths, ref_osc, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(
        np.sum(res.transition_dipoles * res.transition_dipoles, axis=1),
        np.sum(ref_tdips * ref_tdips, axis=1),
        rtol=0.0,
        atol=1e-10,
    )

    # 3. Verify include_cv_triplet=False matches the {CO, OV, CV_S} principal submatrix exactly.
    no_t_cols = [idx for idx, kind in enumerate(kinds) if kind != "cv_triplet"]
    h_no_t = h_csf[np.ix_(no_t_cols, no_t_cols)]
    ref_evals_no_t, ref_evecs_no_t = scipy.linalg.eigh(h_no_t)
    ref_tdips_no_t = (r_csf[:, no_t_cols] @ ref_evecs_no_t).T
    ref_osc_no_t = (2.0 / 3.0) * ref_evals_no_t * np.sum(ref_tdips_no_t * ref_tdips_no_t, axis=1)

    res_no_t = run_ri_rocis(
        rohf,
        ri,
        dipole_ao=dipole_ao,
        n_roots=len(no_t_cols),
        n_frozen=n_frozen,
        include_cv_triplet=False,
        tol=1e-12,
        backend="cpu",
        allow_unstable_reference=True,
    )
    assert res_no_t.converged
    np.testing.assert_allclose(res_no_t.excitation_energies, ref_evals_no_t, rtol=0.0, atol=1e-10)
    assert res_no_t.oscillator_strengths is not None
    np.testing.assert_allclose(res_no_t.oscillator_strengths, ref_osc_no_t, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(res_no_t.subspace_weights[:, 3], 0.0, rtol=0.0, atol=1e-15)


def test_rocis_all_closed_frozen_ov_only_space() -> None:
    """Verify ROCIS handles ``n_frozen == n_closed`` (pure open-to-virtual active space)."""

    system = _make_system(_LIH_ASYM_ANGSTROM, charge=1, spin=1)
    orb_basis = load_basis(system, "sto-3g")
    ri = build_ri_integrals(system, orb_basis, aux_basis="def2-svp-jkfit")
    rohf = run_rohf(ri, spin=1, config=_TIGHT_ROHF_CFG)
    dipole_ao = compute_dipole_integrals(orb_basis)

    h_det, _, _, r_det, u_mat, _ = _build_determinant_rocis_reference(
        rohf,
        ri,
        dipole_ao,
        n_frozen=rohf.n_closed,
    )
    ref_evals, ref_evecs = scipy.linalg.eigh(u_mat.T @ h_det @ u_mat)
    ref_tdips = ((r_det @ u_mat) @ ref_evecs).T
    ref_osc = (2.0 / 3.0) * ref_evals * np.sum(ref_tdips * ref_tdips, axis=1)

    res = run_ri_rocis(
        rohf,
        ri,
        basis=orb_basis,
        n_roots=u_mat.shape[1],
        n_frozen=rohf.n_closed,
        tol=1e-12,
    )
    assert res.converged
    assert res.n_closed_active == 0
    assert res.n_open == 1
    np.testing.assert_allclose(res.excitation_energies, ref_evals, rtol=0.0, atol=1e-10)
    assert res.oscillator_strengths is not None
    np.testing.assert_allclose(res.oscillator_strengths, ref_osc, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(res.subspace_weights[:, 1], 1.0, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(res.subspace_weights[:, [0, 2, 3]], 0.0, rtol=0.0, atol=1e-15)


def test_rocis_zero_virtual_co_only_space() -> None:
    """Verify ROCIS handles ``n_virt == 0`` (pure closed-to-open active space)."""

    f_atom = _make_system([("F", (0.0, 0.0, 0.0))], spin=1)
    orb_basis = load_basis(f_atom, "sto-3g")
    ri = build_ri_integrals(f_atom, orb_basis, aux_basis="def2-svp-jkfit")
    rohf = run_rohf(ri, spin=1, config=_TIGHT_ROHF_CFG)
    assert rohf.n_mo == rohf.n_closed + rohf.n_open
    dipole_ao = compute_dipole_integrals(orb_basis)

    h_det, _, _, r_det, u_mat, _ = _build_determinant_rocis_reference(
        rohf,
        ri,
        dipole_ao,
        n_frozen=0,
    )
    ref_evals, ref_evecs = scipy.linalg.eigh(u_mat.T @ h_det @ u_mat)
    ref_tdips = ((r_det @ u_mat) @ ref_evecs).T
    ref_osc = (2.0 / 3.0) * ref_evals * np.sum(ref_tdips * ref_tdips, axis=1)

    res = run_ri_rocis(
        rohf,
        ri,
        basis=orb_basis,
        n_roots=u_mat.shape[1],
        n_frozen=0,
        tol=1e-12,
        # The three p orbitals of the atom are equivalent, so two roots are zero.
        allow_unstable_reference=True,
    )
    assert res.reference_stable_in_subspace is False
    assert res.converged
    assert res.n_virt == 0
    assert res.n_open == 1
    np.testing.assert_allclose(res.excitation_energies, ref_evals, rtol=0.0, atol=1e-10)
    assert res.oscillator_strengths is not None
    np.testing.assert_allclose(res.oscillator_strengths, ref_osc, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(res.subspace_weights[:, 0], 1.0, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(res.subspace_weights[:, [1, 2, 3]], 0.0, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("n_frozen", [0, 1])
def test_closed_shell_singlet_reduction_matches_ri_cis(n_frozen: int) -> None:
    """When ``n_open == 0``, RI-ROCIS matches singlet RI-CIS energies and oscillator strengths."""

    h2o = _make_system(_H2O_ANGSTROM, spin=0)
    orb_basis = load_basis(h2o, "sto-3g")
    ri = build_ri_integrals(h2o, orb_basis, aux_basis="def2-svp-jkfit")
    rhf = run_rhf(ri, config=_TIGHT_RHF_CFG)
    rohf = run_rohf(ri, spin=0, config=_TIGHT_ROHF_CFG)

    cis = run_ri_cis(
        rhf,
        ri,
        n_roots=4,
        spin_state="singlet",
        n_frozen=n_frozen,
        basis=orb_basis,
        tol=1e-12,
        backend="cpu",
    )
    rocis = run_ri_rocis(
        rohf,
        ri,
        basis=orb_basis,
        n_roots=4,
        n_frozen=n_frozen,
        include_cv_triplet=True,
        tol=1e-12,
        backend="cpu",
    )

    assert rocis.converged
    assert rocis.spin == 0
    assert rocis.multiplicity == 1
    np.testing.assert_allclose(rocis.s_squared, 0.0, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(rocis.subspace_weights[:, 2], 1.0, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(rocis.subspace_weights[:, [0, 1, 3]], 0.0, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(
        rocis.excitation_energies,
        cis.excitation_energies,
        rtol=0.0,
        atol=1e-10,
    )
    assert cis.oscillator_strengths is not None and rocis.oscillator_strengths is not None
    assert cis.transition_dipoles is not None and rocis.transition_dipoles is not None
    np.testing.assert_allclose(
        rocis.oscillator_strengths,
        cis.oscillator_strengths,
        rtol=0.0,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        np.sum(rocis.transition_dipoles * rocis.transition_dipoles, axis=1),
        np.sum(cis.transition_dipoles * cis.transition_dipoles, axis=1),
        rtol=0.0,
        atol=1e-10,
    )


def test_iterative_davidson_slab_invariance_and_fp32_operator_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify iterative Davidson (``dim > 64``), P-slab invariance, and FP32 contractions."""

    ch2 = _make_system(_CH2_ASYM_ANGSTROM, spin=2)
    orb_basis = load_basis(ch2, "def2-svp")
    ri = build_ri_integrals(ch2, orb_basis, aux_basis="def2-svp-jkfit")
    rohf = run_rohf(ri, spin=2, config=_TIGHT_ROHF_CFG)

    # CH2 triplet in def2-SVP with n_frozen=1 has n_c=2, n_o=2, n_v=19 -> dim=118 (> 64).
    res = run_ri_rocis(
        rohf,
        ri,
        basis=orb_basis,
        n_roots=4,
        n_frozen=1,
        tol=1e-10,
        backend="cpu",
    )
    assert res.converged
    assert res.amplitudes.shape == (4, 118)
    assert res.max_residual < 1e-9
    np.testing.assert_allclose(res.s_squared, 2.0, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(np.sum(res.subspace_weights, axis=1), 1.0, rtol=0.0, atol=1e-13)

    # Verify multi-slab P-chunking matches single-slab execution to machine precision.
    blocks_cpu = _build_rocis_blocks(
        rohf,
        ri.b_tensor,
        n_frozen=1,
        include_cv_triplet=True,
        backend="cpu",
    )
    op_single = _ROCISCPUOperator(blocks_cpu, chunk_cap_bytes=64 << 20)
    op_chunked = _ROCISCPUOperator(blocks_cpu, chunk_cap_bytes=512)
    assert op_chunked.p_blk < blocks_cpu.n_aux
    rng = np.random.default_rng(42)
    probe_vec = rng.standard_normal(118)
    probe_vec /= float(np.linalg.norm(probe_vec))
    sig_single = op_single.matvec(probe_vec)
    sig_chunked = op_chunked.matvec(probe_vec)
    np.testing.assert_allclose(sig_chunked, sig_single, rtol=0.0, atol=1e-13)

    # Verify _transform_b_mo_block_metal and _ROCISMetalOperator on MLX CPU (no Metal GPU calls).
    monkeypatch.setattr(_rohf_excited_mod, "bounded_qc_allocator", nullcontext)
    monkeypatch.setattr(_rohf_excited_mod.mx, "stream", lambda _dev: nullcontext())
    monkeypatch.setattr(
        _rohf_excited_mod,
        "_gpu_gemm_fp32_nn",
        lambda a, b: mx.matmul(a.astype(mx.float32), b.astype(mx.float32)),
    )
    monkeypatch.setattr(
        _rohf_excited_mod,
        "_gpu_gemm_fp32_nt",
        lambda a, b: mx.matmul(a.astype(mx.float32), mx.swapaxes(b.astype(mx.float32), -2, -1)),
    )
    blocks_fp32 = _build_rocis_blocks(
        rohf,
        ri.b_tensor,
        n_frozen=1,
        include_cv_triplet=True,
        backend="mlx_fp32",
        chunk_cap_bytes=4096,
    )
    np.testing.assert_allclose(blocks_fp32.b_cc, blocks_cpu.b_cc, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(blocks_fp32.b_co, blocks_cpu.b_co, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(blocks_fp32.b_cv, blocks_cpu.b_cv, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(blocks_fp32.b_oo, blocks_cpu.b_oo, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(blocks_fp32.b_ov, blocks_cpu.b_ov, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(blocks_fp32.b_vv, blocks_cpu.b_vv, rtol=0.0, atol=1e-5)
    with _ROCISMetalOperator(blocks_fp32, chunk_cap_bytes=512) as op_fp32:
        assert op_fp32.p_blk < blocks_fp32.n_aux
        sig_fp32 = op_fp32.matvec(probe_vec)
        diag_fp32 = op_fp32.diag()
    np.testing.assert_allclose(diag_fp32, op_single.diag(), rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(sig_fp32, sig_single, rtol=0.0, atol=1e-5)


def test_triplet_nir_diagnostic_separates_700nm_scan_from_830nm_probe() -> None:
    """Verify NIR bright-root detection (> 700 nm) stays separate from 830 nm probe evaluation."""

    def _synthetic_triplet_result(wavelengths_nm: list[float], osc: list[float]) -> ROCISResult:
        wl = np.array(wavelengths_nm, dtype=np.float64)
        e_ev = 1239.8419843320026 / wl
        e_ha = e_ev / 27.211386245988
        n_r = len(wavelengths_nm)
        amps = np.eye(n_r, max(n_r, 4), dtype=np.float64)
        weights = np.tile(np.array([0.2, 0.3, 0.3, 0.2], dtype=np.float64), (n_r, 1))
        tdip_norm = np.sqrt(1.5 * np.array(osc, dtype=np.float64) / e_ha)
        tdips = np.zeros((n_r, 3), dtype=np.float64)
        tdips[:, 0] = tdip_norm
        return ROCISResult(
            ground_energy=-38.5,
            excitation_energies=e_ha,
            excitation_energies_ev=e_ev,
            total_energies=-38.5 + e_ha,
            wavelengths_nm=wl,
            amplitudes=amps,
            subspace_weights=weights,
            transition_dipoles=tdips,
            oscillator_strengths=np.array(osc, dtype=np.float64),
            s_squared=np.full((n_r,), 2.0, dtype=np.float64),
            spin=2,
            multiplicity=3,
            n_closed_active=2,
            n_open=2,
            n_virt=2,
            n_frozen=0,
            converged=True,
            iterations=1,
            max_residual=1e-12,
            backend_used="cpu",
        )

    # Case 1: Strong visible peak at 520 nm plus bright NIR root at 760 nm (> 700 nm).
    res_bright = _synthetic_triplet_result([760.0, 520.0], [0.08, 0.30])
    diag_bright = evaluate_triplet_nir_response(
        res_bright,
        nir_cutoff_nm=700.0,
        bright_oscillator_floor=1e-4,
        probe_wavelength_nm=830.0,
        fwhm_ev=0.25,
        refractive_index=1.333,
    )
    assert isinstance(diag_bright, TripletNIRDiagnostic)
    assert diag_bright.has_bright_nir_root
    assert diag_bright.n_nir_roots == 1
    assert diag_bright.n_bright_nir_roots == 1
    assert diag_bright.brightest_nir_root_index == 0
    assert diag_bright.brightest_nir_wavelength_nm is not None
    assert abs(diag_bright.brightest_nir_wavelength_nm - 760.0) < 1e-10
    assert diag_bright.brightest_nir_oscillator_strength is not None
    assert abs(diag_bright.brightest_nir_oscillator_strength - 0.08) < 1e-12
    assert diag_bright.broadened_peak_wavelength_nm < 600.0

    ref_proto = evaluate_spectrum_at_protocol(
        res_bright.excitation_energies_ev,
        res_bright.oscillator_strengths,
        probe_wavelength_nm=830.0,
        fwhm_ev=0.25,
        refractive_index=1.333,
    )
    assert diag_bright.protocol_summary == ref_proto
    assert abs(diag_bright.probe_cross_section_cm2 - ref_proto.probe_cross_section_cm2) < 1e-25
    assert diag_bright.probe_cross_section_cm2 > 0.0

    # Case 2: Bright root below 700 nm (650 nm) plus dark NIR root (820 nm, f = 1e-6 < 1e-4).
    res_dark = _synthetic_triplet_result([820.0, 650.0], [1e-6, 0.20])
    diag_dark = evaluate_triplet_nir_response(
        res_dark,
        nir_cutoff_nm=700.0,
        bright_oscillator_floor=1e-4,
        probe_wavelength_nm=830.0,
        fwhm_ev=0.25,
        refractive_index=1.333,
    )
    assert not diag_dark.has_bright_nir_root
    assert diag_dark.n_nir_roots == 1
    assert diag_dark.n_bright_nir_roots == 0
    assert diag_dark.brightest_nir_root_index is None
    assert diag_dark.brightest_nir_wavelength_nm is None
    assert diag_dark.brightest_nir_oscillator_strength is None
    assert diag_dark.probe_cross_section_cm2 > 0.0
    assert diag_bright.probe_cross_section_cm2 > diag_dark.probe_cross_section_cm2

    # Case 3: End-to-end real CH2 triplet ROCIS result enters NIR diagnostic cleanly.
    ch2 = _make_system(_CH2_ASYM_ANGSTROM, spin=2)
    orb_basis = load_basis(ch2, "sto-3g")
    ri_ch2 = build_ri_integrals(ch2, orb_basis, aux_basis="def2-svp-jkfit")
    rohf_ch2 = run_rohf(ri_ch2, spin=2, config=_TIGHT_ROHF_CFG)
    rocis_ch2 = run_ri_rocis(rohf_ch2, ri_ch2, basis=orb_basis, n_roots=4)
    diag_ch2 = evaluate_triplet_nir_response(rocis_ch2)
    assert diag_ch2.probe_wavelength_nm == 830.0
    assert diag_ch2.nir_cutoff_nm == 700.0
    assert math.isfinite(diag_ch2.probe_cross_section_cm2)

    # Validation: non-triplet or missing oscillator strengths fail closed.
    rocis_no_dip = run_ri_rocis(rohf_ch2, ri_ch2, n_roots=2)
    with pytest.raises(ValueError, match="oscillator_strengths"):
        evaluate_triplet_nir_response(rocis_no_dip)

    h2o = _make_system(_H2O_ANGSTROM, spin=0)
    h2o_basis = load_basis(h2o, "sto-3g")
    ri_h2o = build_ri_integrals(h2o, h2o_basis, aux_basis="def2-svp-jkfit")
    rohf_h2o = run_rohf(ri_h2o, spin=0, config=_TIGHT_ROHF_CFG)
    rocis_h2o = run_ri_rocis(rohf_h2o, ri_h2o, basis=h2o_basis, n_roots=2)
    with pytest.raises(ValueError, match="triplet ROCISResult"):
        evaluate_triplet_nir_response(rocis_h2o)


def test_compare_triplet_references_rohf_control_vs_contaminated_uhf() -> None:
    """Verify ROHF passes spin-purity control while spin-contaminated UHF/UCIS is flagged."""

    ch2 = _make_system(_CH2_ASYM_ANGSTROM, spin=2)
    orb_basis = load_basis(ch2, "sto-3g")
    ri = build_ri_integrals(ch2, orb_basis, aux_basis="def2-svp-jkfit")
    rohf = run_rohf(ri, spin=2, config=_TIGHT_ROHF_CFG)
    uhf = run_uhf(ri, spin=2, config=_TIGHT_UHF_CFG)
    rocis = run_ri_rocis(rohf, ri, basis=orb_basis, n_roots=4, tol=1e-11)
    ucis = run_ri_ucis(uhf, ri, basis=orb_basis, n_roots=4, tol=1e-11, backend="cpu")

    # 1. Clean triplet reference comparison with excited states matched in common AO basis.
    comp_clean = compare_triplet_references(
        rohf,
        uhf,
        rocis_result=rocis,
        ucis_result=ucis,
        max_s2_deviation=0.05,
    )
    assert isinstance(comp_clean, TripletReferenceComparison)
    assert comp_clean.rohf_passed
    assert comp_clean.rohf_gate.observed_s2 == 2.0
    assert comp_clean.rohf_gate.s2_deviation == 0.0
    assert comp_clean.uhf_passed
    assert comp_clean.energy_gap_uhf_minus_rohf_ha <= 1e-10
    assert len(comp_clean.matched_rocis_indices) == 4
    assert len(comp_clean.matched_ucis_indices) == 4
    assert comp_clean.matched_overlaps is not None
    assert comp_clean.matched_excitation_diffs_ha is not None
    assert comp_clean.matched_excitation_diffs_ev is not None
    assert comp_clean.max_abs_excitation_diff_ha is not None
    assert not comp_clean.matched_overlaps.flags.writeable
    assert not comp_clean.matched_excitation_diffs_ha.flags.writeable
    assert float(np.min(comp_clean.matched_overlaps)) > 0.5
    assert comp_clean == compare_triplet_references(
        rohf,
        uhf,
        rocis_result=rocis,
        ucis_result=ucis,
        max_s2_deviation=0.05,
    )

    # 2. Spin-contaminated UHF reference (<S^2> = 3.0825) and contaminated UCIS root fail gate.
    contaminated_uhf = replace(
        uhf,
        s_squared=3.0825,
        spin_contamination=1.0825,
        multiplicity=math.sqrt(1.0 + 4.0 * 3.0825),
    )
    contaminated_s2 = np.array([2.01, 2.85, 2.02, 3.15], dtype=np.float64)
    contaminated_ucis = replace(
        ucis,
        excited_s_squared=contaminated_s2,
        delta_s_squared=contaminated_s2 - contaminated_uhf.s_squared,
        reference_s_squared=contaminated_uhf.s_squared,
    )
    comp_bad = compare_triplet_references(
        rohf,
        contaminated_uhf,
        rocis_result=rocis,
        ucis_result=contaminated_ucis,
        max_s2_deviation=0.05,
    )
    assert comp_bad.rohf_passed
    assert comp_bad.rohf_gate.observed_s2 == 2.0
    assert not comp_bad.uhf_passed
    assert abs(comp_bad.uhf_gate.s2_deviation - 1.0825) < 1e-12
    assert comp_bad.ucis_has_spin_contaminated_roots
    assert comp_bad.ucis_contaminated_root_indices == (1, 3)
    assert comp_bad.ucis_max_s2_deviation is not None
    assert abs(comp_bad.ucis_max_s2_deviation - 1.15) < 1e-12

    # 3. Reference-only comparison (without excited states) leaves matched arrays None.
    comp_ref_only = compare_triplet_references(rohf, contaminated_uhf, max_s2_deviation=0.05)
    assert comp_ref_only.rohf_passed
    assert not comp_ref_only.uhf_passed
    assert comp_ref_only.ucis_max_s2_deviation is None
    assert not comp_ref_only.ucis_has_spin_contaminated_roots
    assert comp_ref_only.matched_excitation_diffs_ha is None


def test_rocis_backend_fallback_immutability_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify clean CPU fallback for ``mlx_fp32``, immutability, equality, and input guards."""

    o2 = _make_system(_O2_ANGSTROM, spin=2)
    orb_basis = load_basis(o2, "sto-3g")
    ri_o2 = build_ri_integrals(o2, orb_basis, aux_basis="def2-svp-jkfit")
    rohf_o2 = run_rohf(ri_o2, spin=2, config=replace(_TIGHT_ROHF_CFG, stability="off"))
    rohf_o2 = replace(rohf_o2, stability="unstable")

    res_cpu = run_ri_rocis(rohf_o2, ri_o2, basis=orb_basis, n_roots=3, backend="cpu")
    assert res_cpu.reference_stability == rohf_o2.stability == "unstable"
    assert res_cpu != replace(res_cpu, reference_stability="not_checked")

    # Simulate host without Metal: explicit mlx_fp32 falls back cleanly to cpu.
    monkeypatch.setattr(_rohf_excited_mod.mx.metal, "is_available", lambda: False)
    res_fallback = run_ri_rocis(rohf_o2, ri_o2, basis=orb_basis, n_roots=3, backend="mlx_fp32")
    assert res_fallback.backend_used == "cpu"
    assert res_fallback == res_cpu

    # Verify read-only array flags across ROCISResult.
    for arr in (
        res_cpu.excitation_energies,
        res_cpu.excitation_energies_ev,
        res_cpu.total_energies,
        res_cpu.wavelengths_nm,
        res_cpu.amplitudes,
        res_cpu.subspace_weights,
        res_cpu.s_squared,
        res_cpu.transition_dipoles,
        res_cpu.oscillator_strengths,
    ):
        assert arr is not None
        assert not arr.flags.writeable
        assert arr.dtype == np.float64

    with pytest.raises(ValueError, match="read-only"):
        res_cpu.amplitudes[0, 0] = 0.0

    # Input validation guards.
    with pytest.raises(ValueError, match="backend must be"):
        run_ri_rocis(rohf_o2, ri_o2, backend="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="n_frozen"):
        run_ri_rocis(rohf_o2, ri_o2, n_frozen=rohf_o2.n_closed + 1)

    with pytest.raises(ValueError, match="exceeds ROCIS dimension"):
        run_ri_rocis(rohf_o2, ri_o2, n_roots=500)

    unconv = replace(rohf_o2, converged=False)
    with pytest.raises(ValueError, match="converged ROHFResult"):
        run_ri_rocis(unconv, ri_o2)

    he_sys = _make_system([("He", (0.0, 0.0, 0.0))], spin=0)
    ri_he = build_ri_integrals(he_sys, "sto-3g", aux_basis="def2-svp-jkfit")
    rohf_he = run_rohf(ri_he, spin=0, config=_TIGHT_ROHF_CFG)
    with pytest.raises(ValueError, match="empty"):
        run_ri_rocis(rohf_he, ri_he, n_roots=1)


@pytest.mark.gpu
def test_rocis_mlx_fp32_metal_parity() -> None:
    """Opt-in Metal GPU test verifying ``backend='mlx_fp32'`` parity with float64 CPU."""

    if not mx.metal.is_available():
        pytest.skip("Apple Silicon Metal GPU unavailable")

    ch2 = _make_system(_CH2_ASYM_ANGSTROM, spin=2)
    orb_basis = load_basis(ch2, "def2-svp")
    ri = build_ri_integrals(ch2, orb_basis, aux_basis="def2-svp-jkfit")
    rohf = run_rohf(ri, spin=2, config=_TIGHT_ROHF_CFG)

    sentinel_cache = 123_456_789
    prev_cache_limit = mx.set_cache_limit(sentinel_cache)
    try:
        res_cpu = run_ri_rocis(
            rohf,
            ri,
            basis=orb_basis,
            n_roots=4,
            n_frozen=1,
            tol=1e-10,
            backend="cpu",
        )
        res_gpu = run_ri_rocis(
            rohf,
            ri,
            basis=orb_basis,
            n_roots=4,
            n_frozen=1,
            tol=1e-6,
            backend="mlx_fp32",
        )
        restored_cache = mx.set_cache_limit(prev_cache_limit)
    finally:
        mx.set_cache_limit(prev_cache_limit)

    assert restored_cache == sentinel_cache
    assert res_cpu.converged and res_gpu.converged
    assert res_gpu.backend_used == "mlx_fp32"
    np.testing.assert_allclose(res_gpu.s_squared, 2.0, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(
        res_gpu.excitation_energies,
        res_cpu.excitation_energies,
        rtol=0.0,
        atol=1e-5,
    )
    assert res_cpu.oscillator_strengths is not None and res_gpu.oscillator_strengths is not None
    np.testing.assert_allclose(
        res_gpu.oscillator_strengths,
        res_cpu.oscillator_strengths,
        rtol=0.0,
        atol=1e-4,
    )
