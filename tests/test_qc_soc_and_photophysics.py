"""Unit and PySCF reference tests for 1e Breit-Pauli SOC and photophysics kinetics."""

from __future__ import annotations

import importlib
import itertools
import math

import numpy as np
import pytest
import scipy.linalg

from mlx_atomistic.qc import (
    BasisSet,
    BasisShell,
    MolecularSystem,
    RHFConfig,
    build_ri_integrals,
    load_basis,
    run_rhf,
)
from mlx_atomistic.qc._spherical import common_fac_sp, gto_radial_norm
from mlx_atomistic.qc.photophysics import (
    AVOGADRO_MOL_INV,
    EV_NM_PRODUCT,
    KB_EV_PER_K,
    SIGMA_EV_CM2_PREFACTOR,
    PhotophysicalRates,
    broadened_spectrum,
    build_rate_matrix,
    compute_optical_modulation_curve,
    einstein_radiative_rate,
    marcus_jortner_isc_rate,
    solve_master_equation,
)
from mlx_atomistic.qc.soc import (
    FINE_STRUCTURE_ALPHA,
    HARTREE_TO_CM_INV,
    KOSEKI_EFFECTIVE_CHARGES,
    compute_cis_soc,
    compute_excited_soc,
    compute_s0_triplet_soc,
    compute_soc_1e_integrals,
    koseki_effective_charge,
)

_H2O_ANGSTROM = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, -0.757, 0.587)),
    ("H", (0.0, 0.757, 0.587)),
]
_H2CO_ANGSTROM = [
    ("C", (0.0, 0.0, -0.5300)),
    ("O", (0.0, 0.0, 0.6780)),
    ("H", (0.0, 0.9390, -1.1120)),
    ("H", (0.0, -0.9390, -1.1120)),
]
_ZNH2_ANGSTROM = [
    ("Zn", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 1.55)),
    ("H", (0.0, 0.0, -1.55)),
]


def _sys_from_angstrom(atoms: list[tuple[str, tuple[float, float, float]]]) -> MolecularSystem:
    return MolecularSystem.from_positions(
        [sym for sym, _ in atoms],
        [pos for _, pos in atoms],
        unit="angstrom",
    )


def _random_so3(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = scipy.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return q


def _solve_small_ri_cis(
    system: MolecularSystem,
    basis_name: str,
    *,
    spherical: bool | None = None,
    n_roots: int = 5,
):
    """Self-contained RI-CIS solver for small test molecules (no excited.py dependency)."""

    orb = load_basis(system, basis_name, spherical=spherical)
    ri = build_ri_integrals(system, orb)
    rhf = run_rhf(
        ri,
        config=RHFConfig(energy_tol=1e-13, density_tol=1e-11, grad_tol=1e-11),
    )
    assert rhf.converged

    n_occ = rhf.n_occ
    n_mo = rhf.n_mo
    n_virt = n_mo - n_occ
    c_occ = rhf.mo_coefficients[:, :n_occ]
    c_virt = rhf.mo_coefficients[:, n_occ:]
    eps_occ = rhf.orbital_energies[:n_occ]
    eps_virt = rhf.orbital_energies[n_occ:]

    b_ao = ri.b_tensor
    b_oo = np.einsum("pmn,mi,nj->pij", b_ao, c_occ, c_occ)
    b_ov = np.einsum("pmn,mi,na->pia", b_ao, c_occ, c_virt)
    b_vv = np.einsum("pmn,ma,nb->pab", b_ao, c_virt, c_virt)

    # Coulomb (ia|jb) and exchange (ij|ab) in (o, v, o, v) layout.
    j_iajb = np.einsum("pia,pjb->iajb", b_ov, b_ov)
    k_ijab = np.einsum("pij,pab->iajb", b_oo, b_vv)

    n_ov = n_occ * n_virt
    diag = (eps_virt[None, :] - eps_occ[:, None]).reshape(n_ov)
    a_singlet = np.diag(diag) + (2.0 * j_iajb - k_ijab).reshape(n_ov, n_ov)
    a_triplet = np.diag(diag) - k_ijab.reshape(n_ov, n_ov)
    a_singlet = 0.5 * (a_singlet + a_singlet.T)
    a_triplet = 0.5 * (a_triplet + a_triplet.T)

    e_s, v_s = scipy.linalg.eigh(a_singlet)
    e_t, v_t = scipy.linalg.eigh(a_triplet)
    n_keep = min(n_roots, n_ov)
    x_s = [v_s[:, k].reshape(n_occ, n_virt) for k in range(n_keep)]
    x_t = [v_t[:, k].reshape(n_occ, n_virt) for k in range(n_keep)]
    return orb, rhf, e_s[:n_keep], x_s, e_t[:n_keep], x_t


def _apply_excitation_det(
    det: tuple[int, ...],
    create_so: int,
    annihilate_so: int,
) -> tuple[float, tuple[int, ...]] | None:
    """Apply ``a_{create}^+ a_{annihilate} |det>`` with exact fermionic sign."""

    if annihilate_so not in det:
        return None
    pos_a = det.index(annihilate_so)
    sign = -1.0 if (pos_a & 1) else 1.0
    reduced = det[:pos_a] + det[pos_a + 1 :]
    if create_so in reduced:
        return None
    pos_c = 0
    while pos_c < len(reduced) and reduced[pos_c] < create_so:
        pos_c += 1
    if pos_c & 1:
        sign = -sign
    new_det = reduced[:pos_c] + (create_so,) + reduced[pos_c:]
    return sign, new_det


def _slater_1e_operator_matrix(
    dets: list[tuple[int, ...]],
    h_so: np.ndarray,
) -> np.ndarray:
    """Build exact N-electron matrix of a 1-electron spin-orbital operator ``h_so``."""

    det_index = {d: idx for idx, d in enumerate(dets)}
    n_det = len(dets)
    n_so = h_so.shape[0]
    mat = np.zeros((n_det, n_det), dtype=np.complex128)
    for j_idx, det in enumerate(dets):
        for p in range(n_so):
            for q in det:
                val = h_so[p, q]
                if val == 0.0:
                    continue
                res = _apply_excitation_det(det, p, q)
                if res is None:
                    continue
                sign, new_det = res
                i_idx = det_index[new_det]
                mat[i_idx, j_idx] += sign * val
    return mat


def test_third_row_effective_charges_match_the_published_inputs_and_formula():
    # The GAMESS group's inputs give rounded values. qc/soc.py pins both files.
    assert round(koseki_effective_charge(11), 2) == 10.04
    assert round(koseki_effective_charge(18), 2) == 14.85
    # Si and P lie below S, Cl above. S is the element that did not change.
    expected = {13: 11.5375, 14: 12.25, 15: 12.9375, 16: 13.60, 17: 14.2375}
    assert {z: koseki_effective_charge(z) for z in expected} == expected
    for z in range(11, 19):
        assert koseki_effective_charge(z) == pytest.approx(z * (1.05 - 0.0125 * z), rel=1e-15)
    # Neighboring rows are untouched.
    neighbors = {8: 5.60, 10: 8.00, 19: 12.35, 20: 14.00, 21: 8.61, 31: 23.25, 32: 25.60}
    assert {z: koseki_effective_charge(z) for z in neighbors} == neighbors


@pytest.mark.parametrize(("symbol", "z"), [("Si", 14), ("Cl", 17)])
def test_one_centre_coupling_is_proportional_to_the_effective_charge(symbol: str, z: int):
    atom = MolecularSystem.from_positions([symbol], [[0.0, 0.0, 0.0]], spin=z % 2, unit="bohr")
    basis = load_basis(atom, "sto-3g")
    nuclear = compute_soc_1e_integrals(atom, basis, effective_charges="nuclear")
    screened = compute_soc_1e_integrals(atom, basis)
    assert np.max(np.abs(nuclear)) > 0.0
    np.testing.assert_allclose(screened, (koseki_effective_charge(z) / z) * nuclear, rtol=1e-13)

    # Charges chosen by the caller are used as given.
    unit = compute_soc_1e_integrals(atom, basis, effective_charges=[1.0])
    np.testing.assert_allclose(nuclear, z * unit, rtol=1e-13)
    chosen = compute_soc_1e_integrals(atom, basis, effective_charges=[9.5])
    np.testing.assert_allclose(chosen, 9.5 * unit, rtol=1e-13)


def test_soc_1e_integrals_antisymmetry_hermiticity_and_charges():
    # Koseki table checks across Z = 1..36.
    assert len(KOSEKI_EFFECTIVE_CHARGES) == 36
    assert koseki_effective_charge(1) == pytest.approx(1.0)
    assert koseki_effective_charge(6) == pytest.approx(3.60)
    assert koseki_effective_charge(7) == pytest.approx(4.55)
    assert koseki_effective_charge(8) == pytest.approx(5.60)
    assert koseki_effective_charge(16) == pytest.approx(13.60)
    assert koseki_effective_charge(35) == pytest.approx(33.25)
    for z in range(1, 37):
        z_eff = koseki_effective_charge(z)
        assert 0.0 < z_eff <= float(z)
    with pytest.raises(TypeError):
        KOSEKI_EFFECTIVE_CHARGES[1] = 2.0  # type: ignore[index]

    # Single-primitive analytical verification for O p-shell at the origin.
    alpha = 2.0
    o_sys = MolecularSystem.from_positions(["O"], [[0.0, 0.0, 0.0]], unit="bohr")
    sh = BasisShell.from_raw(
        atom_index=0,
        center_bohr=np.zeros(3),
        angular_momentum=1,
        exponents=np.array([alpha]),
        raw_coefficients=np.array([1.0]),
        spherical=True,
    )
    bs_o = BasisSet("custom-p", "orbital", True, (sh,), 3, 1)
    h_nuc = compute_soc_1e_integrals(o_sys, bs_o, effective_charges="nuclear")
    h_kos = compute_soc_1e_integrals(o_sys, bs_o, effective_charges="koseki")
    norm_p = float(gto_radial_norm(1, np.array([alpha]))[0]) * common_fac_sp(1)
    expected = (
        0.5
        * FINE_STRUCTURE_ALPHA
        * FINE_STRUCTURE_ALPHA
        * 8.0
        * (norm_p**2)
        * (math.pi / (3.0 * alpha))
    )
    assert h_nuc[2, 0, 1] == pytest.approx(expected, rel=1e-14, abs=1e-18)
    assert h_nuc[2, 1, 0] == pytest.approx(-expected, rel=1e-14, abs=1e-18)
    assert h_nuc[0, 1, 2] == pytest.approx(expected, rel=1e-14, abs=1e-18)
    assert h_nuc[1, 2, 0] == pytest.approx(expected, rel=1e-14, abs=1e-18)
    np.testing.assert_allclose(h_kos, (5.60 / 8.0) * h_nuc, rtol=1e-14, atol=1e-18)

    # Antisymmetry, Hermiticity of -i * h_so, and additive linearity across atoms on H2O.
    h2o = _sys_from_angstrom(_H2O_ANGSTROM)
    for bname, sph in [("def2-svp", True), ("6-31g*", False)]:
        bs = load_basis(h2o, bname, spherical=sph)
        h_so = compute_soc_1e_integrals(h2o, bs, effective_charges="koseki")
        assert h_so.shape == (3, bs.n_ao, bs.n_ao)
        assert h_so.dtype == np.float64
        np.testing.assert_allclose(h_so + h_so.transpose(0, 2, 1), 0.0, atol=1e-15)
        h_herm = -1j * h_so
        np.testing.assert_allclose(h_herm, h_herm.conj().transpose(0, 2, 1), atol=1e-15)

        h_o_only = compute_soc_1e_integrals(h2o, bs, effective_charges=[5.60, 0.0, 0.0])
        h_h1_only = compute_soc_1e_integrals(h2o, bs, effective_charges=[0.0, 1.0, 0.0])
        h_h2_only = compute_soc_1e_integrals(h2o, bs, effective_charges=[0.0, 0.0, 1.0])
        np.testing.assert_allclose(h_o_only + h_h1_only + h_h2_only, h_so, rtol=1e-13, atol=1e-16)
        h_zero = compute_soc_1e_integrals(h2o, bs, effective_charges=[0.0, 0.0, 0.0])
        np.testing.assert_array_equal(h_zero, np.zeros_like(h_so))


def test_slater_determinant_brute_force_soc_exact_match():
    # Prove exact signs, 1/2, 1/sqrt(2), and M_s = (-1, 0, +1) formulas against full Fock space.
    rng = np.random.default_rng(2026)
    n_ao = 4
    n_occ = 2
    n_virt = 2
    c_mo, _ = scipy.linalg.qr(rng.standard_normal((n_ao, n_ao)))

    l_ao = np.empty((3, n_ao, n_ao), dtype=np.float64)
    for k in range(3):
        raw = rng.standard_normal((n_ao, n_ao)) * 1e-4
        l_ao[k] = 0.5 * (raw - raw.T)

    x_s = rng.standard_normal((n_occ, n_virt))
    x_s /= np.linalg.norm(x_s)
    x_t = rng.standard_normal((n_occ, n_virt))
    x_t /= np.linalg.norm(x_t)

    # Transform to MO spin-orbital basis: spin-orbital index 2*p is (p, alpha), 2*p+1 is (p, beta).
    l_mo = np.einsum("mi,kmn,nj->kij", c_mo, l_ao, c_mo)
    sigma_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sigma_y = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sigma_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    spin_ops = (0.5 * sigma_x, 0.5 * sigma_y, 0.5 * sigma_z)

    n_so = 2 * n_ao
    h_so_1e = np.zeros((n_so, n_so), dtype=np.complex128)
    for k in range(3):
        h_so_1e += np.kron(-1j * l_mo[k], spin_ops[k])
    np.testing.assert_allclose(h_so_1e, h_so_1e.conj().T, atol=1e-15)

    dets = list(itertools.combinations(range(n_so), 2 * n_occ))
    det_index = {d: idx for idx, d in enumerate(dets)}
    n_det = len(dets)
    h_fock = _slater_1e_operator_matrix(dets, h_so_1e)
    np.testing.assert_allclose(h_fock, h_fock.conj().T, atol=1e-14)

    # Build total spin operators S_z, S_+, S_- to verify exact spin eigenstates and phases.
    s_z_mat = _slater_1e_operator_matrix(dets, np.kron(np.eye(n_ao), spin_ops[2]))
    s_plus_1e = np.kron(np.eye(n_ao), np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128))
    s_minus_1e = np.kron(np.eye(n_ao), np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128))
    s_plus = _slater_1e_operator_matrix(dets, s_plus_1e)
    s_minus = _slater_1e_operator_matrix(dets, s_minus_1e)
    s2_mat = s_minus @ s_plus + s_z_mat @ s_z_mat + s_z_mat

    ref_det = tuple(range(2 * n_occ))
    vec_s0 = np.zeros(n_det, dtype=np.complex128)
    vec_s0[det_index[ref_det]] = 1.0

    vec_sm = np.zeros(n_det, dtype=np.complex128)
    vec_t0 = np.zeros(n_det, dtype=np.complex128)
    vec_tp = np.zeros(n_det, dtype=np.complex128)
    vec_tm = np.zeros(n_det, dtype=np.complex128)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    for i in range(n_occ):
        for a_rel in range(n_virt):
            a = n_occ + a_rel
            ia_aa = _apply_excitation_det(ref_det, 2 * a, 2 * i)
            ia_bb = _apply_excitation_det(ref_det, 2 * a + 1, 2 * i + 1)
            ia_ab = _apply_excitation_det(ref_det, 2 * a, 2 * i + 1)
            ia_ba = _apply_excitation_det(ref_det, 2 * a + 1, 2 * i)
            assert ia_aa is not None and ia_bb is not None
            assert ia_ab is not None and ia_ba is not None

            vec_sm[det_index[ia_aa[1]]] += inv_sqrt2 * x_s[i, a_rel] * ia_aa[0]
            vec_sm[det_index[ia_bb[1]]] += inv_sqrt2 * x_s[i, a_rel] * ia_bb[0]

            vec_t0[det_index[ia_aa[1]]] += inv_sqrt2 * x_t[i, a_rel] * ia_aa[0]
            vec_t0[det_index[ia_bb[1]]] -= inv_sqrt2 * x_t[i, a_rel] * ia_bb[0]

            vec_tp[det_index[ia_ab[1]]] -= x_t[i, a_rel] * ia_ab[0]
            vec_tm[det_index[ia_ba[1]]] += x_t[i, a_rel] * ia_ba[0]

    # Verify spin eigenvalues and Condon-Shortley ladder phases.
    np.testing.assert_allclose(s2_mat @ vec_sm, 0.0, atol=1e-14)
    for vec_t, ms in [(vec_tm, -1.0), (vec_t0, 0.0), (vec_tp, 1.0)]:
        np.testing.assert_allclose(s2_mat @ vec_t, 2.0 * vec_t, atol=1e-14)
        np.testing.assert_allclose(s_z_mat @ vec_t, ms * vec_t, atol=1e-14)
    np.testing.assert_allclose(s_plus @ vec_tm, math.sqrt(2.0) * vec_t0, atol=1e-14)
    np.testing.assert_allclose(s_plus @ vec_t0, math.sqrt(2.0) * vec_tp, atol=1e-14)
    np.testing.assert_allclose(s_minus @ vec_tp, math.sqrt(2.0) * vec_t0, atol=1e-14)
    np.testing.assert_allclose(s_minus @ vec_t0, math.sqrt(2.0) * vec_tm, atol=1e-14)

    # Compare brute-force matrix elements with compute_cis_soc and compute_s0_triplet_soc.
    ref_cis = np.array(
        [
            np.vdot(vec_sm, h_fock @ vec_tm),
            np.vdot(vec_sm, h_fock @ vec_t0),
            np.vdot(vec_sm, h_fock @ vec_tp),
        ],
        dtype=np.complex128,
    )
    res_cis = compute_cis_soc(c_mo, n_occ, x_s, x_t, l_ao)
    np.testing.assert_allclose(res_cis.elements_hartree, ref_cis, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(
        res_cis.elements_cm_inv, ref_cis * HARTREE_TO_CM_INV, rtol=1e-13, atol=1e-13
    )
    assert res_cis.rms_hartree == pytest.approx(float(np.linalg.norm(ref_cis)), rel=1e-13, abs=0.0)
    assert res_cis.rms_cm_inv == pytest.approx(
        float(np.linalg.norm(res_cis.cartesian_cm_inv)), rel=1e-13, abs=0.0
    )

    # Time-reversal symmetries for real amplitudes and real spatial orbitals.
    assert res_cis.elements_hartree[1].real == pytest.approx(0.0, abs=1e-15)
    assert res_cis.elements_hartree[2].conjugate() == pytest.approx(
        res_cis.elements_hartree[0], rel=1e-14, abs=1e-15
    )

    ref_s0 = np.array(
        [
            np.vdot(vec_s0, h_fock @ vec_tm),
            np.vdot(vec_s0, h_fock @ vec_t0),
            np.vdot(vec_s0, h_fock @ vec_tp),
        ],
        dtype=np.complex128,
    )
    res_s0 = compute_s0_triplet_soc(c_mo, n_occ, x_t, l_ao)
    np.testing.assert_allclose(res_s0.elements_hartree, ref_s0, rtol=1e-13, atol=1e-15)
    assert res_s0.elements_hartree[1].real == pytest.approx(0.0, abs=1e-15)
    assert res_s0.elements_hartree[2].conjugate() == pytest.approx(
        res_s0.elements_hartree[0], rel=1e-14, abs=1e-15
    )

    # Diagonal El-Sayed nullity: identical spatial singlet and triplet amplitudes give zero SOC.
    res_diag = compute_cis_soc(c_mo, n_occ, x_s, x_s, l_ao)
    assert res_diag.rms_cm_inv < 1e-13

    # Frozen-core consistency: zeroing the frozen row in full-space amplitudes matches n_frozen=1.
    x_s_full = np.vstack([np.zeros((1, n_virt)), x_s[1:]])
    x_t_full = np.vstack([np.zeros((1, n_virt)), x_t[1:]])
    res_frz = compute_cis_soc(c_mo, n_occ, x_s[1:], x_t[1:], l_ao, n_frozen=1)
    res_full = compute_cis_soc(c_mo, n_occ, x_s_full, x_t_full, l_ao, n_frozen=0)
    np.testing.assert_allclose(res_frz.elements_hartree, res_full.elements_hartree, atol=1e-15)
    res_s0_frz = compute_s0_triplet_soc(c_mo, n_occ, x_t[1:], l_ao, n_frozen=1)
    res_s0_full = compute_s0_triplet_soc(c_mo, n_occ, x_t_full, l_ao, n_frozen=0)
    np.testing.assert_allclose(
        res_s0_frz.elements_hartree, res_s0_full.elements_hartree, atol=1e-15
    )


def test_soc_3d_rotational_invariance_h2co():
    base_sys = _sys_from_angstrom(_H2CO_ANGSTROM)
    orb0, rhf0, _, x_s0, _, x_t0 = _solve_small_ri_cis(base_sys, "sto-3g", n_roots=3)
    h_so0 = compute_soc_1e_integrals(base_sys, orb0, effective_charges="koseki")
    ref_s1_t2 = compute_excited_soc(
        base_sys, orb0, rhf0, x_s0[0], x_t0[1], soc_integrals=h_so0
    )
    ref_s0_t1 = compute_excited_soc(
        base_sys, orb0, rhf0, None, x_t0[0], soc_integrals=h_so0
    )
    assert ref_s1_t2.rms_cm_inv > 20.0
    assert ref_s0_t1.rms_cm_inv > 20.0

    for seed in (7, 42, 1337):
        rot = _random_so3(seed)
        rot_coords = base_sys.positions_bohr @ rot.T
        rot_sys = MolecularSystem.from_positions(base_sys.symbols, rot_coords, unit="bohr")
        orb_r, rhf_r, _, x_sr, _, x_tr = _solve_small_ri_cis(rot_sys, "sto-3g", n_roots=3)
        res_s1_t2 = compute_excited_soc(rot_sys, orb_r, rhf_r, x_sr[0], x_tr[1])
        res_s0_t1 = compute_excited_soc(rot_sys, orb_r, rhf_r, None, x_tr[0])
        assert abs(res_s1_t2.rms_cm_inv - ref_s1_t2.rms_cm_inv) < 1e-9
        assert abs(res_s0_t1.rms_cm_inv - ref_s0_t1.rms_cm_inv) < 1e-9


def test_h2co_el_sayed_selection_rules():
    # Formaldehyde (C2v): S1 (1 A2, n->pi*), T1 (3 A2, n->pi*), T2 (3 A1, pi->pi*).
    h2co = _sys_from_angstrom(_H2CO_ANGSTROM)
    orb, rhf, _, x_s, _, x_t = _solve_small_ri_cis(h2co, "def2-svp", n_roots=4)
    h_so = compute_soc_1e_integrals(h2co, orb, effective_charges="koseki")

    soc_s1_t1 = compute_cis_soc(rhf.mo_coefficients, rhf.n_occ, x_s[0], x_t[0], h_so)
    soc_s1_t2 = compute_cis_soc(rhf.mo_coefficients, rhf.n_occ, x_s[0], x_t[1], h_so)
    soc_s0_t1 = compute_s0_triplet_soc(rhf.mo_coefficients, rhf.n_occ, x_t[0], h_so)

    # El-Sayed and C2v symmetry forbidden: <S1(n->pi*) | H_SO | T1(n->pi*)> == 0.
    assert soc_s1_t1.rms_cm_inv < 1e-6
    # El-Sayed allowed: <S1(n->pi*) | H_SO | T2(pi->pi*)> is strong (~40-60 cm^-1).
    assert 30.0 < soc_s1_t2.rms_cm_inv < 70.0
    # Ground state A1 to T1 A2 couples via L_z (A2 irrep in C2v).
    assert soc_s0_t1.rms_cm_inv > 20.0
    assert abs(soc_s0_t1.cartesian_cm_inv[0]) < 1e-6
    assert abs(soc_s0_t1.cartesian_cm_inv[1]) < 1e-6
    assert abs(soc_s0_t1.cartesian_cm_inv[2]) == pytest.approx(soc_s0_t1.rms_cm_inv, rel=1e-12)


def test_einstein_radiative_rate_mvenus_and_scaling():
    # mVenus-like emission at 528 nm, f = 0.70, aqueous refractive index n = 1.33.
    de_ev = EV_NM_PRODUCT / 528.0
    k_r, tau_rad = einstein_radiative_rate(de_ev, 0.70, refractive_index=1.33)
    nu_cm_inv = 1e7 / 528.0
    expected_kr = 0.6670267 * (1.33**2) * (nu_cm_inv**2) * 0.70
    assert k_r == pytest.approx(expected_kr, rel=1e-5, abs=0.0)
    assert 3.0e-9 < tau_rad < 4.0e-9
    assert tau_rad == pytest.approx(1.0 / k_r, rel=1e-14, abs=0.0)

    # Exact scaling laws and dark-transition limit.
    k_vac, _ = einstein_radiative_rate(de_ev, 0.70, refractive_index=1.0)
    assert k_r == pytest.approx((1.33**2) * k_vac, rel=1e-14, abs=0.0)
    k_2e, _ = einstein_radiative_rate(2.0 * de_ev, 0.70, refractive_index=1.0)
    assert k_2e == pytest.approx(4.0 * k_vac, rel=1e-14, abs=0.0)
    k_zero, tau_zero = einstein_radiative_rate(de_ev, 0.0, refractive_index=1.33)
    assert k_zero == 0.0
    assert math.isinf(tau_zero)


@pytest.mark.parametrize("lineshape", ["gaussian", "lorentzian"])
@pytest.mark.parametrize("refractive_index", [1.0, 1.33])
@pytest.mark.parametrize("local_field", ["strickler_berg", "none", "lorentz"])
def test_broadened_spectrum_oscillator_strength_sum_rule(
    lineshape, refractive_index, local_field
):
    energies = [2.40, 3.15]
    osc = [0.70, 0.25]
    # Build a dense uniform energy grid mapped to wavelength for accurate quadrature.
    if lineshape == "gaussian":
        e_grid = np.linspace(0.5, 5.5, 8000)
        fwhm = 0.20
    else:
        # Concentrate points near the narrow Lorentzian peaks while spanning wide tails.
        fwhm = 5.0e-4
        gamma = 0.5 * fwhm
        theta = np.linspace(-0.49995 * math.pi, 0.49995 * math.pi, 16000)
        grids = [e0 + gamma * np.tan(theta) for e0 in energies]
        e_merged = np.unique(np.concatenate(grids))
        e_grid = e_merged[(e_merged > 1e-3) & (e_merged < 500.0)]
    wl_grid = EV_NM_PRODUCT / e_grid

    spec = broadened_spectrum(
        energies,
        osc,
        wl_grid,
        fwhm_ev=fwhm,
        lineshape=lineshape,
        refractive_index=refractive_index,
        local_field=local_field,
    )
    assert spec.cross_section_cm2.shape == wl_grid.shape
    assert np.all(spec.cross_section_cm2 >= 0.0)
    assert spec.local_field == local_field

    if local_field == "strickler_berg":
        abs_scale = 1.0
    elif local_field == "none":
        abs_scale = 1.0 / refractive_index
    else:
        l_fac = (refractive_index * refractive_index + 2.0) / 3.0
        abs_scale = (l_fac * l_fac) / refractive_index

    # Check integrated oscillator strength sum rule int sigma(E) dE with abs=0.0.
    integral_cm2_ev = float(np.trapezoid(spec.cross_section_cm2, spec.energies_ev))
    expected = SIGMA_EV_CM2_PREFACTOR * abs_scale * sum(osc)
    rel_err = abs(integral_cm2_ev - expected) / expected
    assert rel_err < (1e-6 if lineshape == "gaussian" else 1e-4)

    # Check exact Beer-Lambert conversion between sigma [cm^2] and epsilon [M^-1 cm^-1].
    ratio = 1e-3 * AVOGADRO_MOL_INV / math.log(10.0)
    np.testing.assert_allclose(
        spec.molar_extinction, ratio * spec.cross_section_cm2, rtol=1e-13, atol=0.0
    )


@pytest.mark.parametrize("refractive_index", [1.0, 1.333, 1.50])
@pytest.mark.parametrize("local_field", ["strickler_berg", "none", "lorentz"])
def test_einstein_ab_relation_across_refractive_index_and_local_field(
    refractive_index, local_field
):
    from mlx_atomistic.qc.photophysics import (
        ELEMENTARY_CHARGE_C,
        PLANCK_J_S,
        SPEED_OF_LIGHT_M_S,
    )

    de_ev = 2.40
    osc = 0.68
    k_r, _ = einstein_radiative_rate(
        de_ev,
        osc,
        refractive_index=refractive_index,
        local_field=local_field,
    )

    e_grid = np.linspace(0.5, 4.5, 16000)
    wl_grid = EV_NM_PRODUCT / e_grid
    spec = broadened_spectrum(
        [de_ev],
        [osc],
        wl_grid,
        fwhm_ev=0.15,
        lineshape="gaussian",
        refractive_index=refractive_index,
        local_field=local_field,
    )
    # Convert int sigma(E) [cm^2 * eV] to int sigma(nu) [m^2 * Hz] = (1e-4 * e / h) * int sigma dE.
    int_sigma_dnu_si = (
        1e-4
        * (ELEMENTARY_CHARGE_C / PLANCK_J_S)
        * float(np.trapezoid(spec.cross_section_cm2, spec.energies_ev))
    )
    nu_hz = de_ev * ELEMENTARY_CHARGE_C / PLANCK_J_S
    expected_kr = (
        8.0 * math.pi * (refractive_index**2) * (nu_hz**2) / (SPEED_OF_LIGHT_M_S**2)
    ) * int_sigma_dnu_si
    assert k_r == pytest.approx(expected_kr, rel=1e-7, abs=0.0)


def test_extreme_stiffness_dark_lifetime_and_defective_jordan_stability():
    # Extreme 1e15 stiffness: k_tn_ic = 1e13 s^-1 alongside k_t1_decay = 1e-2 s^-1.
    stiff_rates = PhotophysicalRates(
        k_r=3.0e8,
        k_ic=1.0e7,
        k_isc=1.0e5,
        k_t1_decay=1.0e-2,
        k_tn_ic=1.0e13,
        k_risc=1.0e10,
        sigma_s0_s1_cm2=2.0e-16,
        sigma_t1_tn_cm2=5.0e-17,
        primary_wavelength_nm=515.0,
        secondary_wavelength_nm=800.0,
    )
    # Dark relaxation (I_1 = 0): exact T1 eigenvalue is -k_t1_decay = -1e-2 s^-1 -> tau = 100 s.
    k_dark = build_rate_matrix(stiff_rates, primary_intensity_w_cm2=0.0)
    kin_dark = solve_master_equation(
        k_dark,
        [0.0, 0.2, 0.7, 0.1],
        [0.0, 1e-13, 1e-9, 1.0, 100.0, 1e5],
    )
    assert kin_dark.dark_state_lifetime_s == pytest.approx(100.0, rel=1e-11, abs=0.0)
    np.testing.assert_allclose(np.sum(kin_dark.populations, axis=1), 1.0, rtol=0.0, atol=1e-12)
    assert kin_dark.populations[-1, 0] == pytest.approx(1.0, abs=1e-12)

    # Illuminated stiff regime: slow T1 mode remains resolved and matches the
    # exact two-timescale analytical rate k_eff = k_t1 + k_exc1 * phi_isc.
    k_lit = build_rate_matrix(stiff_rates, primary_intensity_w_cm2=1e-2)
    kin_lit = solve_master_equation(
        k_lit,
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1e-13, 1e-9, 1e-3, 1.0, 1e4],
    )
    k_exc1 = -k_lit[0, 0]
    phi_isc = stiff_rates.k_isc / (stiff_rates.k_r + stiff_rates.k_ic + stiff_rates.k_isc)
    expected_tau_lit = 1.0 / (stiff_rates.k_t1_decay + k_exc1 * phi_isc)
    assert kin_lit.dark_state_lifetime_s == pytest.approx(expected_tau_lit, rel=1e-5, abs=0.0)
    np.testing.assert_allclose(np.sum(kin_lit.populations, axis=1), 1.0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(kin_lit.populations[-1], kin_lit.steady_state, rtol=0.0, atol=1e-10)

    # Defective 3-state Jordan cascade S2 -> S1 -> S0 with identical rate k = 1e6 s^-1.
    rate_k = 1.0e6
    k_jordan = np.array(
        [
            [0.0, rate_k, 0.0],
            [0.0, -rate_k, rate_k],
            [0.0, 0.0, -rate_k],
        ],
        dtype=np.float64,
    )
    times = np.array([0.0, 1.0e-6, 5.0e-6, 1.0e6], dtype=np.float64)
    kin_j = solve_master_equation(k_jordan, [0.0, 0.0, 1.0], times)
    assert kin_j.dark_state_lifetime_s == pytest.approx(1.0 / rate_k, rel=1e-11, abs=0.0)
    # Exact Jordan-block solution: p2(t) = e^(-kt), p1(t) = kt e^(-kt), p0(t) = 1 - (1+kt)e^(-kt).
    assert kin_j.populations[1, 2] == pytest.approx(math.exp(-1.0), rel=1e-11)
    assert kin_j.populations[1, 1] == pytest.approx(1.0 * math.exp(-1.0), rel=1e-11)
    assert kin_j.populations[1, 0] == pytest.approx(1.0 - 2.0 * math.exp(-1.0), rel=1e-11)
    # At huge t = 1e6 (k*t = 1e12), asymptotic cutoff returns exact steady state without overflow.
    np.testing.assert_allclose(kin_j.populations[-1], [1.0, 0.0, 0.0], rtol=0.0, atol=1e-12)


def test_stiff_connected_disconnected_branching_and_export_parity():
    import mlx_atomistic.qc as qc_pkg
    import mlx_atomistic.qc.photophysics as photophysics_mod
    import mlx_atomistic.qc.soc as soc_mod

    # 1. Connected 4-state stiff graph: S1->S0 = 1e8, T1->S0 = 1e-2, T1<->Tn = 1e12/1e13.
    # Exact slow decay rate is (10/11) * 1e-2 = 1/110 s^-1 -> tau_dark = 110.0 s.
    k_conn = np.array(
        [
            [0.0, 1.0e8, 1.0e-2, 0.0],
            [0.0, -1.0e8, 0.0, 0.0],
            [0.0, 0.0, -(1.0e12 + 1.0e-2), 1.0e13],
            [0.0, 0.0, 1.0e12, -1.0e13],
        ],
        dtype=np.float64,
    )
    kin_conn = solve_master_equation(
        k_conn,
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0e-13, 1.0e-8, 110.0, 1.0e4],
    )
    np.testing.assert_allclose(kin_conn.steady_state, [1.0, 0.0, 0.0, 0.0], rtol=0.0, atol=1e-14)
    assert kin_conn.dark_state_lifetime_s == pytest.approx(110.0, rel=1e-11, abs=0.0)
    # Fast equilibration at t = 1e-13 s and slow relaxation at t = 110 s both exact.
    expected_tn_fast = (1.0 / 11.0) * (1.0 - math.exp(-1.1))
    assert kin_conn.populations[1, 3] == pytest.approx(expected_tn_fast, rel=1e-10, abs=0.0)
    p_dark_110 = float(kin_conn.populations[3, 2] + kin_conn.populations[3, 3])
    assert p_dark_110 == pytest.approx(math.exp(-1.0), rel=1e-11, abs=0.0)
    np.testing.assert_allclose(kin_conn.populations[-1], [1.0, 0.0, 0.0, 0.0], rtol=0.0, atol=1e-12)

    # 2. Disconnected stiff 4-state graph: diag(K_fast(1e12), K_slow(1e-2)).
    k_disc = np.array(
        [
            [-1.0e12, 1.0e12, 0.0, 0.0],
            [1.0e12, -1.0e12, 0.0, 0.0],
            [0.0, 0.0, -1.0e-2, 1.0e-2],
            [0.0, 0.0, 1.0e-2, -1.0e-2],
        ],
        dtype=np.float64,
    )
    kin_disc = solve_master_equation(
        k_disc,
        [0.5, 0.0, 0.5, 0.0],
        [0.0, 1.0e-12, 50.0, 1000.0, 1.0e4],
    )
    assert kin_disc.dark_state_lifetime_s == pytest.approx(50.0, rel=1e-12, abs=0.0)
    np.testing.assert_allclose(
        kin_disc.steady_state, [0.25, 0.25, 0.25, 0.25], rtol=0.0, atol=1e-14
    )
    assert kin_disc.populations[2, 2] == pytest.approx(
        0.25 * (1.0 + math.exp(-1.0)), rel=1e-12, abs=0.0
    )
    assert kin_disc.populations[2, 3] == pytest.approx(
        0.25 * (1.0 - math.exp(-1.0)), rel=1e-12, abs=0.0
    )
    np.testing.assert_allclose(
        kin_disc.populations[3],
        [0.25, 0.25, 0.25 * (1.0 + math.exp(-20.0)), 0.25 * (1.0 - math.exp(-20.0))],
        rtol=0.0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        kin_disc.populations[-1], [0.25, 0.25, 0.25, 0.25], rtol=0.0, atol=1e-14
    )

    # 3. Connected multi-sink branching WCC: S1 decays to A (3.0) and B (1.0).
    k_branch = np.array(
        [
            [0.0, 0.0, 3.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -4.0],
        ],
        dtype=np.float64,
    )
    kin_b = solve_master_equation(k_branch, [0.0, 0.0, 1.0], [0.0, 0.25, 100.0])
    assert kin_b.dark_state_lifetime_s == pytest.approx(0.25, rel=1e-12, abs=0.0)
    np.testing.assert_allclose(kin_b.steady_state, [0.75, 0.25, 0.0], rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(kin_b.populations[-1], [0.75, 0.25, 0.0], rtol=0.0, atol=1e-12)

    # 4. Exact 1:1 export parity between photophysics.__all__, soc.__all__, and qc.__all__.
    for mod in (photophysics_mod, soc_mod):
        for name in mod.__all__:
            assert name in qc_pkg.__all__, f"{name} missing from mlx_atomistic.qc.__all__"
            assert getattr(qc_pkg, name) is getattr(mod, name)

    # 5. Small-p_ss[argmin(col_norm)] irreducible chain: root = argmax(p_ss) prevents cancellation.
    k_tiny_root = np.array(
        [
            [-1.3, 1.3e-16, 0.0],
            [1.3, -(1.7e12 + 1.3e-16), 2.3e12],
            [0.0, 1.7e12, -2.3e12],
        ],
        dtype=np.float64,
    )
    kin_tiny = solve_master_equation(
        k_tiny_root, [1.0, 0.0, 0.0], [0.0, 1.0 / 1.3, 100.0, 1.0e6]
    )
    assert kin_tiny.dark_state_lifetime_s == pytest.approx(1.0 / 1.3, rel=1e-11, abs=0.0)
    assert kin_tiny.populations[1, 0] == pytest.approx(math.exp(-1.0), rel=1e-11, abs=0.0)
    assert float(np.min(kin_tiny.populations)) >= 0.0
    np.testing.assert_allclose(
        kin_tiny.populations[-1], [0.0, 23.0 / 40.0, 17.0 / 40.0], rtol=0.0, atol=1e-12
    )

    # 6. Stiff 4-state chain with 1 slow mode + 2 coupled fast modes (1e24 stiffness).
    k_multi_fast = np.array(
        [
            [-1.0e-12, 1.0e-12, 0.0, 0.0],
            [1.0e-12, -(1.0e-12 + 1.0e12), 2.0e12, 0.0],
            [0.0, 1.0e12, -(2.0e12 + 5.0e12), 7.0e12],
            [0.0, 0.0, 5.0e12, -7.0e12],
        ],
        dtype=np.float64,
    )
    kin_mf = solve_master_equation(k_multi_fast, [0.0, 1.0, 0.0, 0.0], [0.0, 1.0e-13, 1.0e15])
    # At t = 1e-13 s, fast 3-state block {1,2,3} evolves independently of 1e-12 leak.
    k_fast3 = np.array(
        [
            [-1.0e12, 2.0e12, 0.0],
            [1.0e12, -7.0e12, 7.0e12],
            [0.0, 5.0e12, -7.0e12],
        ],
        dtype=np.float64,
    )
    ref_fast = scipy.linalg.expm(k_fast3 * 1.0e-13) @ np.array([1.0, 0.0, 0.0])
    np.testing.assert_allclose(kin_mf.populations[1, 1:], ref_fast, rtol=0.0, atol=1e-12)
    assert float(np.min(kin_mf.populations)) >= 0.0
    np.testing.assert_allclose(
        kin_mf.populations[-1], kin_mf.steady_state, rtol=0.0, atol=1e-12
    )

    # 7. Stiff 4-state cyclic complex-mode chain (1e14 stiffness).
    k_cyc = np.array(
        [
            [-1.0e-2, 1.0e-2, 0.0, 0.0],
            [1.0e-2, -(1.0e-2 + 1.0e12), 0.0, 1.0e12],
            [0.0, 1.0e12, -1.0e12, 0.0],
            [0.0, 0.0, 1.0e12, -1.0e12],
        ],
        dtype=np.float64,
    )
    kin_cyc = solve_master_equation(k_cyc, [0.0, 1.0, 0.0, 0.0], [0.0, 1.0e-12, 1.0e4])
    k_ring = np.array(
        [
            [-1.0e12, 0.0, 1.0e12],
            [1.0e12, -1.0e12, 0.0],
            [0.0, 1.0e12, -1.0e12],
        ],
        dtype=np.float64,
    )
    ref_ring = scipy.linalg.expm(k_ring * 1.0e-12) @ np.array([1.0, 0.0, 0.0])
    np.testing.assert_allclose(kin_cyc.populations[1, 1:], ref_ring, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(kin_cyc.steady_state, [0.25, 0.25, 0.25, 0.25], rtol=0.0, atol=1e-13)

    # 8. Stiff multi-sink branching WCC (2<->3 at 1e12/1e13, 2->0 at 3e-2, 2->1 at 1e-2).
    # Exact tau_dark = 1 / ((10/11) * 4e-2) = 27.5 s, branching ratio 3:1 into sinks 0 and 1.
    k_stiff_branch = np.array(
        [
            [0.0, 0.0, 3.0e-2, 0.0],
            [0.0, 0.0, 1.0e-2, 0.0],
            [0.0, 0.0, -(1.0e12 + 4.0e-2), 1.0e13],
            [0.0, 0.0, 1.0e12, -1.0e13],
        ],
        dtype=np.float64,
    )
    kin_sb = solve_master_equation(
        k_stiff_branch, [0.0, 0.0, 1.0, 0.0], [0.0, 27.5, 1.0e4]
    )
    assert kin_sb.dark_state_lifetime_s == pytest.approx(27.5, rel=1e-11, abs=0.0)
    np.testing.assert_allclose(kin_sb.steady_state, [0.75, 0.25, 0.0, 0.0], rtol=0.0, atol=1e-14)
    # At t = tau_dark = 27.5 s, exact absorbed mass is 1 - exp(-1), split 3:1 between sinks 0 and 1.
    absorbed = 1.0 - math.exp(-1.0)
    assert kin_sb.populations[1, 0] == pytest.approx(0.75 * absorbed, rel=1e-11, abs=0.0)
    assert kin_sb.populations[1, 1] == pytest.approx(0.25 * absorbed, rel=1e-11, abs=0.0)
    np.testing.assert_allclose(kin_sb.populations[-1], [0.75, 0.25, 0.0, 0.0], rtol=0.0, atol=1e-12)

    # 9. Zero-mass disconnected component and zero generator K = 0.
    kin_zmass = solve_master_equation(k_disc, [1.0, 0.0, 0.0, 0.0], [0.0, 1.0])
    assert kin_zmass.dark_state_lifetime_s == pytest.approx(50.0, rel=1e-12, abs=0.0)
    np.testing.assert_allclose(kin_zmass.steady_state, [0.5, 0.5, 0.0, 0.0], rtol=0.0, atol=1e-14)

    kin_zero = solve_master_equation(np.zeros((3, 3)), [0.2, 0.3, 0.5], [0.0, 10.0])
    assert math.isinf(kin_zero.dark_state_lifetime_s)
    np.testing.assert_allclose(kin_zero.steady_state, [0.2, 0.3, 0.5], rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(kin_zero.populations[-1], [0.2, 0.3, 0.5], rtol=0.0, atol=1e-14)

    # 10. Strongly connected defective 3-state SCC falls back to exact expm propagation.
    k_sc_def = np.array(
        [
            [-2.0, 0.0, 1.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, -1.0],
        ],
        dtype=np.float64,
    )
    kin_sc_def = solve_master_equation(k_sc_def, [1.0, 0.0, 0.0], [0.0, 0.5, 50.0])
    ref_sc_def = scipy.linalg.expm(k_sc_def * 0.5) @ np.array([1.0, 0.0, 0.0])
    np.testing.assert_allclose(kin_sc_def.populations[1], ref_sc_def, rtol=0.0, atol=1e-13)


def test_three_timescale_chains_stiff_defective_scc_and_duhamel_overflow():
    from mlx_atomistic.qc.photophysics import _duhamel_integral

    # 1. 3-scale reversible chain (1e-6, 1e3, 1e12) at t = 1e-12, 1e-3, 1e6.
    k_3a = np.array(
        [
            [-1.0e-6, 1.0e-6, 0.0, 0.0],
            [1.0e-6, -(1.0e-6 + 1.0e3), 1.0e3, 0.0],
            [0.0, 1.0e3, -(1.0e3 + 1.0e12), 1.0e12],
            [0.0, 0.0, 1.0e12, -1.0e12],
        ],
        dtype=np.float64,
    )
    kin_3a = solve_master_equation(k_3a, [1.0, 0.0, 0.0, 0.0], [0.0, 1.0e-12, 1.0e-3, 1.0e6])
    assert kin_3a.dark_state_lifetime_s == pytest.approx(0.75e6, rel=1e-8, abs=0.0)
    assert float(np.min(kin_3a.populations)) >= 0.0
    np.testing.assert_allclose(np.sum(kin_3a.populations, axis=1), 1.0, rtol=0.0, atol=1e-12)
    assert kin_3a.populations[3, 0] == pytest.approx(
        0.25 + 0.75 * math.exp(-4.0 / 3.0), rel=1e-8, abs=0.0
    )
    np.testing.assert_allclose(kin_3a.steady_state, [0.25, 0.25, 0.25, 0.25], rtol=0.0, atol=1e-13)

    # 2. 3-scale reversible chain (1e-12, 1.0, 1e12) spanning 1e24 stiffness at t = 1.0 and 1e12.
    k_3b = np.array(
        [
            [-1.0e-12, 1.0e-12, 0.0, 0.0],
            [1.0e-12, -(1.0e-12 + 1.0), 1.0, 0.0],
            [0.0, 1.0, -(1.0 + 1.0e12), 1.0e12],
            [0.0, 0.0, 1.0e12, -1.0e12],
        ],
        dtype=np.float64,
    )
    kin_3b = solve_master_equation(k_3b, [0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 1.0e12])
    assert kin_3b.dark_state_lifetime_s == pytest.approx(0.75e12, rel=1e-10, abs=0.0)
    assert float(np.min(kin_3b.populations)) >= 0.0
    np.testing.assert_allclose(np.sum(kin_3b.populations, axis=1), 1.0, rtol=0.0, atol=1e-12)
    assert kin_3b.populations[1, 1] == pytest.approx(
        (1.0 / 3.0) + (2.0 / 3.0) * math.exp(-1.5), rel=1e-10, abs=0.0
    )
    assert kin_3b.populations[2, 0] == pytest.approx(
        0.25 * (1.0 - math.exp(-4.0 / 3.0)), rel=1e-10, abs=0.0
    )

    # 3. 5-state multi-sink 3-scale (1e-6, 1e3, 1e12) branching into sinks 0 and 4 (ratio 3:1).
    k_5s = np.array(
        [
            [0.0, 3.0e-6, 0.0, 0.0, 0.0],
            [0.0, -(4.0e-6 + 1.0e3), 1.0e3, 0.0, 0.0],
            [0.0, 1.0e3, -(1.0e3 + 1.0e12), 1.0e12, 0.0],
            [0.0, 0.0, 1.0e12, -1.0e12, 0.0],
            [0.0, 1.0e-6, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    kin_5s = solve_master_equation(
        k_5s, [0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 1.0e-3, 0.75e6, 1.0e9]
    )
    assert kin_5s.dark_state_lifetime_s == pytest.approx(0.75e6, rel=1e-8, abs=0.0)
    assert float(np.min(kin_5s.populations)) >= 0.0
    np.testing.assert_allclose(np.sum(kin_5s.populations, axis=1), 1.0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        kin_5s.steady_state, [0.75, 0.0, 0.0, 0.0, 0.25], rtol=0.0, atol=1e-14
    )
    assert kin_5s.populations[1, 1] == pytest.approx(
        (1.0 / 3.0) + (2.0 / 3.0) * math.exp(-1.5), rel=1e-8, abs=0.0
    )
    absorbed = 1.0 - math.exp(-1.0)
    assert kin_5s.populations[2, 0] == pytest.approx(0.75 * absorbed, rel=1e-8, abs=0.0)
    assert kin_5s.populations[2, 4] == pytest.approx(0.25 * absorbed, rel=1e-8, abs=0.0)

    # 4. 4-state stiff defective SCC (1e12 defective 3-block coupled to state 0 at 1e-6).
    k_stiff_def = np.array(
        [
            [-1.0e-6, 1.0e-6, 0.0, 0.0],
            [1.0e-6, -(1.0e-6 + 2.0e12), 0.0, 1.0e12],
            [0.0, 1.0e12, -1.0e12, 0.0],
            [0.0, 1.0e12, 1.0e12, -1.0e12],
        ],
        dtype=np.float64,
    )
    kin_sd = solve_master_equation(
        k_stiff_def, [1.0, 0.0, 0.0, 0.0], [0.0, 1.0e-12, 1.0e6, 1.0e9]
    )
    assert kin_sd.dark_state_lifetime_s == pytest.approx(0.8e6, rel=1e-9, abs=0.0)
    assert float(np.min(kin_sd.populations)) >= 0.0
    np.testing.assert_allclose(np.sum(kin_sd.populations, axis=1), 1.0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(kin_sd.steady_state, [0.2, 0.2, 0.2, 0.4], rtol=0.0, atol=1e-13)
    assert kin_sd.populations[2, 0] == pytest.approx(
        0.2 + 0.8 * math.exp(-1.25), rel=1e-9, abs=0.0
    )
    np.testing.assert_allclose(kin_sd.populations[-1], [0.2, 0.2, 0.2, 0.4], rtol=0.0, atol=1e-12)

    # 5. _duhamel_integral avoids nan+nanj when mu * t overflows to -inf + inf*j.
    lam_slow = complex(-1.0e-300, 0.0)
    mu_fast_osc = complex(-1.0e12, 1.0e12)
    val = _duhamel_integral(lam_slow, mu_fast_osc, 1.0e300)
    assert np.isfinite(val)
    expected_val = complex(math.exp(-1.0), 0.0) / (lam_slow - mu_fast_osc)
    assert abs(val - expected_val) <= 1e-15 * abs(expected_val)


def test_result_dataclass_equality_and_unconverged_rhf_soc():
    h2o = _sys_from_angstrom(_H2O_ANGSTROM)
    bs = load_basis(h2o, "sto-3g")
    h_so = compute_soc_1e_integrals(h2o, bs)
    c_id = np.eye(bs.n_ao)
    amp = np.zeros((2, bs.n_ao - 2))
    amp[0, 0] = 1.0
    soc_a = compute_s0_triplet_soc(c_id, 2, amp, h_so)
    soc_b = compute_s0_triplet_soc(c_id, 2, amp, h_so)
    soc_c = compute_s0_triplet_soc(c_id, 2, 0.5 * amp, h_so)
    assert soc_a == soc_b
    assert soc_a != soc_c

    spec_a = broadened_spectrum([2.4], [0.5], [500.0, 520.0])
    spec_b = broadened_spectrum([2.4], [0.5], [500.0, 520.0])
    spec_c = broadened_spectrum([2.4], [0.6], [500.0, 520.0])
    assert spec_a == spec_b
    assert spec_a != spec_c

    rates = _mvenus_like_rates()
    k_mat = build_rate_matrix(rates, primary_intensity_w_cm2=1e3)
    kin_a = solve_master_equation(k_mat, [1.0, 0.0, 0.0, 0.0], [0.0, 1e-6])
    kin_b = solve_master_equation(k_mat, [1.0, 0.0, 0.0, 0.0], [0.0, 1e-6])
    kin_c = solve_master_equation(k_mat, [1.0, 0.0, 0.0, 0.0], [0.0, 2e-6])
    assert kin_a == kin_b
    assert kin_a != kin_c

    mod_a = compute_optical_modulation_curve(rates, 1e3, [0.0, 1e4])
    mod_b = compute_optical_modulation_curve(rates, 1e3, [0.0, 1e4])
    mod_c = compute_optical_modulation_curve(rates, 1e3, [0.0, 2e4])
    assert mod_a == mod_b
    assert mod_a != mod_c

    # compute_excited_soc must reject an unconverged RHFResult.
    from dataclasses import replace

    ints = build_ri_integrals(h2o, bs)
    rhf_ok = run_rhf(
        ints,
        config=RHFConfig(energy_tol=1e-12, density_tol=1e-11, max_iterations=100),
    )
    rhf_bad = replace(rhf_ok, converged=False)
    n_virt = rhf_ok.mo_coefficients.shape[1] - rhf_ok.n_occ
    with pytest.raises(ValueError, match="converged RHFResult"):
        compute_excited_soc(
            h2o,
            bs,
            rhf_bad,
            None,
            np.zeros((rhf_ok.n_occ, n_virt)),
            soc_integrals=h_so,
        )


def test_marcus_jortner_detailed_balance_and_limits():
    # Exact detailed balance k(dE) / k(-dE) == exp(-dE / (k_B * T)) when huang_rhys == 0.
    for de_ev, lam_ev, temp_k in [
        (-0.20, 0.30, 298.15),
        (-0.45, 0.25, 350.0),
        (0.15, 0.40, 250.0),
    ]:
        k_fwd = marcus_jortner_isc_rate(
            de_ev,
            soc_cm_inv=2.5,
            reorganization_energy_ev=lam_ev,
            temperature_k=temp_k,
            huang_rhys=0.0,
        )
        k_rev = marcus_jortner_isc_rate(
            -de_ev,
            soc_cm_inv=2.5,
            reorganization_energy_ev=lam_ev,
            temperature_k=temp_k,
            huang_rhys=0.0,
        )
        assert k_fwd > 0.0 and k_rev > 0.0
        expected_ratio = math.exp(-de_ev / (KB_EV_PER_K * temp_k))
        assert (k_fwd / k_rev) == pytest.approx(expected_ratio, rel=1e-12)

    # Exact quadratic SOC scaling and zero-SOC behavior.
    k1 = marcus_jortner_isc_rate(-0.3, 1.0, 0.3, huang_rhys=0.8)
    k2 = marcus_jortner_isc_rate(-0.3, 3.0, 0.3, huang_rhys=0.8)
    assert k2 == pytest.approx(9.0 * k1, rel=1e-14)
    assert marcus_jortner_isc_rate(-0.3, 0.0, 0.3, huang_rhys=0.8) == 0.0

    # Deep inverted region: quantized high-frequency acceptor mode dramatically boosts rate.
    k_classical = marcus_jortner_isc_rate(-1.5, 5.0, 0.2, huang_rhys=0.0)
    k_quantum = marcus_jortner_isc_rate(
        -1.5, 5.0, 0.2, high_freq_mode_ev=0.17, huang_rhys=1.2, max_quanta=30
    )
    assert k_quantum > 1e5 * max(k_classical, 1e-300)
    assert np.isfinite(k_quantum)

    # Extreme barrier must underflow cleanly to 0.0 without NaN or Inf.
    k_extreme = marcus_jortner_isc_rate(-10.0, 1.0, 0.1, temperature_k=100.0, huang_rhys=0.0)
    assert k_extreme == 0.0


def _mvenus_like_rates() -> PhotophysicalRates:
    """Representative mVenus-like 4-state SAFIRe photophysical parameters."""

    return PhotophysicalRates(
        k_r=2.0e8,
        k_ic=1.0e8,
        k_isc=1.0e6,
        k_t1_decay=4.0e4,  # 25 us intrinsic dark-state lifetime
        k_tn_ic=1.0e11,
        k_risc=1.0e10,
        sigma_s0_s1_cm2=2.0e-16,
        sigma_t1_tn_cm2=5.0e-17,
        primary_wavelength_nm=515.0,
        secondary_wavelength_nm=800.0,
    )


def test_master_equation_conservation_stiffness_and_lifetimes():
    rates = _mvenus_like_rates()
    assert rates.quantum_yield_s1 == pytest.approx(2.0e8 / 3.01e8, rel=1e-14, abs=0.0)
    assert rates.triplet_yield == pytest.approx(1.0e6 / 3.01e8, rel=1e-14, abs=0.0)
    assert rates.s1_lifetime_s == pytest.approx(1.0 / 3.01e8, rel=1e-14, abs=0.0)
    assert rates.risc_efficiency == pytest.approx(1.0e10 / 1.1e11, rel=1e-14, abs=0.0)

    # Stiff 4-state matrix with both lasers on (eigenvalues spanning 1e5..1e11 s^-1).
    k_mat = build_rate_matrix(
        rates,
        primary_intensity_w_cm2=1.0e4,
        secondary_intensity_w_cm2=5.0e4,
    )
    np.testing.assert_allclose(np.sum(k_mat, axis=0), 0.0, atol=1e-12)

    p0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    times = np.array([0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0, 10.0], dtype=np.float64)
    res = solve_master_equation(k_mat, p0, times)

    np.testing.assert_array_equal(res.populations[0], p0)
    np.testing.assert_allclose(np.sum(res.populations, axis=1), 1.0, rtol=0.0, atol=1e-13)
    assert float(np.min(res.populations)) >= 0.0
    assert float(np.sum(res.steady_state)) == pytest.approx(1.0, abs=1e-14)
    assert float(np.min(res.steady_state)) >= 0.0
    assert float(np.linalg.norm(k_mat @ res.steady_state)) <= 1e-14 * float(np.linalg.norm(k_mat))
    np.testing.assert_allclose(res.populations[-1], res.steady_state, rtol=1e-12, atol=1e-13)

    # Direct expm parity at moderate times where scaling-and-squaring is exact.
    for idx, t in [(2, 1e-10), (3, 1e-8), (4, 1e-6)]:
        p_ref = scipy.linalg.expm(k_mat * t) @ p0
        np.testing.assert_allclose(res.populations[idx], p_ref, rtol=1e-11, atol=1e-13)

    # Low-power single-laser dark-state lifetime recovers intrinsic 1 / k_t1_decay = 25 us.
    k_low = build_rate_matrix(rates, primary_intensity_w_cm2=1.0, secondary_intensity_w_cm2=0.0)
    res_low = solve_master_equation(k_low, p0, [0.0, 25e-6])
    assert res_low.dark_state_lifetime_s == pytest.approx(25.0e-6, rel=1e-3, abs=0.0)

    # Stimulated emission option reduces S1 population at high primary power.
    k_no_stim = build_rate_matrix(
        rates, primary_intensity_w_cm2=1.0e6, include_stimulated_emission=False
    )
    k_stim = build_rate_matrix(
        rates, primary_intensity_w_cm2=1.0e6, include_stimulated_emission=True
    )
    p_no_stim = solve_master_equation(k_no_stim, p0, [0.0]).steady_state
    p_stim = solve_master_equation(k_stim, p0, [0.0]).steady_state
    assert p_stim[1] < p_no_stim[1]

    # Defective (Jordan-block) generator and multi-nullity (two absorbing states) fallback checks.
    k_defective = np.array(
        [
            [-1.0, 0.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    res_def = solve_master_equation(k_defective, [1.0, 0.0, 0.0], [0.0, 1.0, 100.0])
    expected_t1 = np.array([math.exp(-1.0), math.exp(-1.0), 1.0 - 2.0 * math.exp(-1.0)])
    np.testing.assert_allclose(res_def.populations[1], expected_t1, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(res_def.steady_state, [0.0, 0.0, 1.0], atol=1e-13)

    k_multi = np.array(
        [
            [0.0, 2.0, 0.0],
            [0.0, -5.0, 0.0],
            [0.0, 3.0, 0.0],
        ],
        dtype=np.float64,
    )
    res_multi = solve_master_equation(k_multi, [0.2, 0.5, 0.3], [0.0, 1.0, 50.0])
    np.testing.assert_allclose(res_multi.steady_state, [0.4, 0.0, 0.6], atol=1e-12)
    assert res_multi.dark_state_lifetime_s == pytest.approx(0.2, rel=1e-12)


def test_mvenus_safire_optical_modulation_curve():
    rates = _mvenus_like_rates()
    i2_grid = np.array([0.0, 1e2, 1e3, 5e3, 2e4, 1e5, 5e5], dtype=np.float64)
    mod = compute_optical_modulation_curve(
        rates,
        primary_intensity_w_cm2=1.0e4,
        secondary_intensities_w_cm2=i2_grid,
        wavelengths_nm=800.0,
    )

    assert mod.primary_intensity_w_cm2 == pytest.approx(1.0e4)
    assert mod.enhancement_percent[0] == pytest.approx(0.0, abs=1e-12)
    assert 10.0e-6 < mod.dark_state_lifetimes_s[0] < 30.0e-6
    assert mod.dark_state_fractions[0] > 0.2

    # Monotonic positive fluorescence enhancement and dark-state depletion under 800 nm co-pumping.
    assert np.all(np.diff(mod.fluorescence_rates) > 0.0)
    assert np.all(np.diff(mod.enhancement_percent) > 0.0)
    assert np.all(np.diff(mod.dark_state_fractions) < 0.0)
    assert np.all(np.diff(mod.dark_state_lifetimes_s) < 0.0)
    assert mod.enhancement_percent[-1] > 35.0
    # Saturation: upper decade adds much less enhancement than the initial transition regime.
    assert (mod.enhancement_percent[-1] - mod.enhancement_percent[-2]) < (
        mod.enhancement_percent[4] - mod.enhancement_percent[2]
    )
    np.testing.assert_allclose(np.sum(mod.steady_state_populations, axis=1), 1.0, atol=1e-13)

    # Wavelength-dependent NIR sweep (> 700 nm) with Lorentzian-peaked T1->Tn cross sections.
    wls = np.array([720.0, 760.0, 800.0, 840.0, 880.0], dtype=np.float64)
    sigmas = np.array([1.0e-17, 3.0e-17, 5.0e-17, 2.5e-17, 0.8e-17], dtype=np.float64)
    mod_wl = compute_optical_modulation_curve(
        rates,
        primary_intensity_w_cm2=1.0e4,
        secondary_intensities_w_cm2=np.full_like(wls, 1.0e4),
        wavelengths_nm=wls,
        secondary_cross_sections_cm2=sigmas,
    )
    assert int(np.argmax(mod_wl.enhancement_percent)) == 2

    # Zero primary intensity gives zero fluorescence and zero enhancement without NaN.
    mod_dark = compute_optical_modulation_curve(rates, 0.0, [0.0, 1e4])
    np.testing.assert_array_equal(mod_dark.fluorescence_rates, np.zeros(2))
    np.testing.assert_array_equal(mod_dark.enhancement_percent, np.zeros(2))


def test_soc_and_photophysics_input_validation():
    h2o = _sys_from_angstrom(_H2O_ANGSTROM)
    bs = load_basis(h2o, "sto-3g")

    with pytest.raises(ValueError, match="Z=1..36"):
        koseki_effective_charge(37)
    with pytest.raises(ValueError, match="integer"):
        koseki_effective_charge(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="koseki"):
        compute_soc_1e_integrals(h2o, bs, effective_charges="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        compute_soc_1e_integrals(h2o, bs, effective_charges=[1.0, 2.0])
    with pytest.raises(ValueError, match="nonnegative"):
        compute_soc_1e_integrals(h2o, bs, effective_charges=[5.6, -1.0, 1.0])

    c_id = np.eye(4)
    bad_soc = np.ones((3, 4, 4))
    with pytest.raises(ValueError, match="antisymmetric"):
        compute_cis_soc(c_id, 2, np.eye(2), np.eye(2), bad_soc)
    zero_soc = np.zeros((3, 4, 4))
    with pytest.raises(ValueError, match="n_frozen"):
        compute_cis_soc(c_id, 2, np.zeros((1, 2)), np.zeros((1, 2)), zero_soc, n_frozen=2)
    with pytest.raises(ValueError, match="RHFResult"):
        compute_excited_soc(h2o, bs, "not-rhf", None, np.zeros((1, 1)))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="strictly positive"):
        einstein_radiative_rate(0.0, 0.5)
    with pytest.raises(ValueError, match="nonnegative"):
        einstein_radiative_rate(2.0, -0.1)
    with pytest.raises(ValueError, match="local_field"):
        einstein_radiative_rate(2.0, 0.5, local_field="onsager")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="lineshape"):
        broadened_spectrum([2.0], [0.5], [500.0], lineshape="voigt")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="local_field"):
        broadened_spectrum([2.0], [0.5], [500.0], local_field="onsager")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="matching lengths"):
        broadened_spectrum([2.0, 3.0], [0.5], [500.0])
    with pytest.raises(ValueError, match="strictly positive"):
        marcus_jortner_isc_rate(-0.2, 1.0, 0.0)
    with pytest.raises(ValueError, match="nonnegative"):
        marcus_jortner_isc_rate(-0.2, -1.0, 0.3)

    rates = _mvenus_like_rates()
    with pytest.raises(ValueError, match="strictly positive"):
        PhotophysicalRates(
            k_r=1e8,
            k_ic=1e8,
            k_isc=1e6,
            k_t1_decay=4e4,
            k_tn_ic=1e11,
            k_risc=1e10,
            sigma_s0_s1_cm2=2e-16,
            sigma_t1_tn_cm2=5e-17,
            primary_wavelength_nm=0.0,
            secondary_wavelength_nm=800.0,
        )
    with pytest.raises(ValueError, match="columns must sum to zero"):
        solve_master_equation(np.eye(2), [1.0, 0.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="off-diagonal"):
        solve_master_equation(np.array([[1.0, 1.0], [-1.0, -1.0]]), [1.0, 0.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="sum to 1.0"):
        solve_master_equation(
            build_rate_matrix(rates, primary_intensity_w_cm2=1e3),
            [0.5, 0.0, 0.0, 0.0],
            [0.0],
        )
    with pytest.raises(ValueError, match="nonnegative"):
        compute_optical_modulation_curve(rates, 1e3, [-1.0, 1.0])


@pytest.mark.reference
@pytest.mark.parametrize(
    ("atoms", "basis_name", "spherical"),
    [
        (_H2O_ANGSTROM, "sto-3g", True),
        (_H2O_ANGSTROM, "def2-svp", True),
        (_H2O_ANGSTROM, "6-31g*", False),
        (_H2O_ANGSTROM, "6-31g*", True),
        (_H2CO_ANGSTROM, "sto-3g", True),
        (_H2CO_ANGSTROM, "def2-svp", True),
        (_H2CO_ANGSTROM, "6-31g*", False),
        (_H2CO_ANGSTROM, "def2-tzvp", True),
        (_ZNH2_ANGSTROM, "def2-svp", True),
        (_ZNH2_ANGSTROM, "def2-svp", False),
    ],
)
def test_pyscf_reference_soc_1e_integrals_parity(atoms, basis_name, spherical):
    pytest.importorskip("pyscf")
    gto_mod = importlib.import_module("pyscf.gto")

    mol = gto_mod.M(
        atom=atoms,
        basis=basis_name,
        unit="Angstrom",
        cart=not spherical,
        verbose=0,
    )
    coords_bohr = mol.atom_coords(unit="Bohr")
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
    system = MolecularSystem.from_positions(symbols, coords_bohr, unit="bohr")
    orb = load_basis(system, basis_name, spherical=spherical)

    h_so = compute_soc_1e_integrals(system, orb, effective_charges="nuclear")
    prefactor = 0.5 * FINE_STRUCTURE_ALPHA * FINE_STRUCTURE_ALPHA
    ref_raw = -mol.intor("int1e_pnucxp")

    # Verify both raw GTO spin-orbit integrals and Hartree-scaled matrices to <= 1e-12.
    raw_actual = h_so / prefactor
    np.testing.assert_allclose(raw_actual, ref_raw, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(h_so, prefactor * ref_raw, rtol=1e-12, atol=1e-15)
