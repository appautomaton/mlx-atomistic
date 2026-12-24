"""Regression tests for QC audit findings P1-B (excited), P1-C, and P1-D."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.linalg

from mlx_atomistic.qc import (
    MolecularSystem,
    PointChargeField,
    RHFConfig,
    UHFConfig,
    build_ri_integrals,
    load_basis,
    run_rhf,
    run_uhf,
)
from mlx_atomistic.qc.excited import (
    _solve_folded_adc2_roots,
    davidson_eigensolver,
    run_ri_adc2,
    run_ri_cis,
    run_ri_cis_d,
    run_ri_uadc2,
    run_ri_ucis,
)


def _h2_system(*, spin: int = 0, bond_bohr: float = 1.4) -> MolecularSystem:
    return MolecularSystem.from_positions(
        ["H", "H"],
        [(0.0, 0.0, 0.0), (0.0, 0.0, bond_bohr)],
        spin=spin,
        unit="bohr",
    )


def test_p1b_closed_shell_excited_drivers_reject_nonzero_spin() -> None:
    """Closed-shell CIS, CIS(D), and ADC(2) must reject H2 spin=2 and odd spin."""

    h2_triplet = _h2_system(spin=2)
    h2_cation = MolecularSystem.from_positions(
        ["H", "H"],
        [(0.0, 0.0, 0.0), (0.0, 0.0, 1.4)],
        charge=1,
        spin=1,
        unit="bohr",
    )

    for driver in (run_ri_cis, run_ri_cis_d, run_ri_adc2):
        with pytest.raises(ValueError, match="spin == 0"):
            driver(h2_triplet, "sto-3g", n_roots=1, backend="cpu")
        with pytest.raises(ValueError, match="spin == 0"):
            driver(system=h2_triplet, basis="sto-3g", n_roots=1, backend="cpu")
        with pytest.raises(ValueError, match="spin == 0"):
            driver(h2_cation, "sto-3g", n_roots=1, backend="cpu")


def test_p1c_davidson_direct_path_rejects_nonsymmetric_operators() -> None:
    """Direct path must verify symmetry and true action residuals."""

    # Exact audit counterexample: symmetrized eigh gives evals [1, 2] with
    # true action residual ||A v - lambda v|| = 1.0.
    mat_asym = np.array([[1.0, 1.0], [-1.0, 2.0]], dtype=np.float64)
    for n_roots in (1, 2):
        evals, evecs, conv, iters = davidson_eigensolver(
            lambda v: mat_asym @ v,
            np.diag(mat_asym),
            n_roots,
            tol=1e-8,
        )
        assert iters == 1
        assert not conv
        res = mat_asym @ evecs - evecs * evals[None, :]
        assert float(np.max(np.linalg.norm(res, axis=0))) > 0.9

        _, _, conv_anti, _ = davidson_eigensolver(
            lambda v: mat_asym @ v,
            np.diag(mat_asym),
            n_roots,
            tol=1e-6,
            antisymmetry_tol=1e-4,
        )
        assert not conv_anti

    # Upper triangular non-symmetric operator.
    mat_tri = np.array([[1.0, 1.0], [0.0, 2.0]], dtype=np.float64)
    _, _, conv_tri, _ = davidson_eigensolver(
        lambda v: mat_tri @ v,
        np.diag(mat_tri),
        1,
        tol=1e-8,
    )
    assert not conv_tri

    # Globally non-symmetric operator even when the first block is symmetric.
    mat_block = np.array(
        [[1.0, 0.0, 0.0], [0.0, 2.0, 1.0], [0.0, -1.0, 2.0]],
        dtype=np.float64,
    )
    _, _, conv_blk, _ = davidson_eigensolver(
        lambda v: mat_block @ v,
        np.diag(mat_block),
        1,
        tol=1e-8,
    )
    assert not conv_blk

    # Bounded small asymmetry mimicking FP32 Metal rounding: fails exact check,
    # passes only when antisymmetry_tol covers it.
    mat_mild = np.array([[1.0, 1e-5], [-1e-5, 2.0]], dtype=np.float64)
    _, _, conv_mild_exact, _ = davidson_eigensolver(
        lambda v: mat_mild @ v,
        np.diag(mat_mild),
        1,
        tol=1e-8,
    )
    assert not conv_mild_exact
    _, _, conv_mild_fp32, _ = davidson_eigensolver(
        lambda v: mat_mild @ v,
        np.diag(mat_mild),
        1,
        tol=1e-6,
        antisymmetry_tol=1e-4,
    )
    assert conv_mild_fp32


def test_p1c_davidson_iterative_probe_finds_block_decoupled_lower_eigenvalues() -> None:
    """Iterative Davidson must discover decoupled lower eigenvalues outside V_sub."""

    # Exact audit counterexample: diag(linspace(1, 2, 65)) with symmetric
    # off-diagonal -1.2 in the last 2x2 block (true lowest eval ~ 0.792162).
    diag_65 = np.linspace(1.0, 2.0, 65)
    for off_diag in (-1.2, 1.2):
        mat = np.diag(diag_65)
        mat[63, 64] = off_diag
        mat[64, 63] = off_diag
        ref_evals = scipy.linalg.eigvalsh(mat)
        assert math.isclose(float(ref_evals[0]), 0.79216206895437, rel_tol=0.0, abs_tol=1e-12)

        evals, evecs, conv, _ = davidson_eigensolver(
            lambda v, m=mat: m @ v,
            diag_65,
            1,
            tol=1e-8,
            max_iter=50,
        )
        assert conv
        np.testing.assert_allclose(evals, ref_evals[:1], rtol=0.0, atol=1e-10)
        res = mat @ evecs - evecs * evals[None, :]
        assert float(np.max(np.linalg.norm(res, axis=0))) <= 1e-8

    # With max_iter=1 on the decoupled counterexample, must not falsely certify 1.0.
    mat_neg = np.diag(diag_65)
    mat_neg[63, 64] = -1.2
    mat_neg[64, 63] = -1.2
    _, _, conv_1, _ = davidson_eigensolver(
        lambda v: mat_neg @ v,
        diag_65,
        1,
        tol=1e-8,
        max_iter=1,
    )
    assert not conv_1

    # Even with tight max_subspace == n_roots == 1, probe replaces the higher root.
    evals_tight, evecs_tight, conv_tight, _ = davidson_eigensolver(
        lambda v: mat_neg @ v,
        diag_65,
        1,
        tol=1e-8,
        max_iter=20,
        max_subspace=1,
    )
    assert conv_tight
    np.testing.assert_allclose(
        evals_tight,
        scipy.linalg.eigvalsh(mat_neg)[:1],
        rtol=0.0,
        atol=1e-10,
    )
    res_tight = mat_neg @ evecs_tight[:, 0] - evals_tight[0] * evecs_tight[:, 0]
    assert float(np.linalg.norm(res_tight)) <= 1e-8

    # Dense decoupled hidden 20x20 block whose diagonals all exceed 1.5 but
    # whose lowest eigenvalue is 0.65 < 1.0.
    rng = np.random.default_rng(1234)
    mat_dense = np.diag(np.linspace(1.0, 2.5, 100))
    q_orth, _ = np.linalg.qr(rng.standard_normal((20, 20)))
    block_b = q_orth @ np.diag(np.linspace(0.65, 3.5, 20)) @ q_orth.T
    block_b = 0.5 * (block_b + block_b.T)
    assert float(np.min(np.diag(block_b))) > 1.5
    mat_dense[80:, 80:] = block_b
    ref_dense = scipy.linalg.eigvalsh(mat_dense)

    evals_d, evecs_d, conv_d, _ = davidson_eigensolver(
        lambda v: mat_dense @ v,
        np.diag(mat_dense),
        2,
        tol=1e-8,
        max_iter=60,
    )
    assert conv_d
    np.testing.assert_allclose(evals_d, ref_dense[:2], rtol=0.0, atol=1e-8)
    res_d = mat_dense @ evecs_d - evecs_d * evals_d[None, :]
    assert float(np.max(np.linalg.norm(res_d, axis=0))) <= 1e-8

    # Warm start pinned to a higher exact eigenvector with min_init_subspace=1
    # must still discover the lower diagonal eigenvector.
    diag_ws = np.linspace(1.0, 3.0, 80)
    guess_hi = np.zeros((80, 1), dtype=np.float64)
    guess_hi[10, 0] = 1.0
    evals_ws, _, conv_ws, _ = davidson_eigensolver(
        lambda v: diag_ws * v,
        diag_ws,
        1,
        tol=1e-8,
        max_iter=20,
        initial_guess=guess_hi,
        min_init_subspace=1,
    )
    assert conv_ws
    np.testing.assert_allclose(evals_ws, np.array([1.0]), rtol=0.0, atol=1e-12)


def test_p1d_folded_adc2_scalar_residual_and_singles_norm_certification() -> None:
    """Folded ADC(2) must certify residual and singles norm at returned omega."""

    # Exact audit counterexample: lambda(omega) = 1.0990005 - 1e-4 / (1 - omega)
    # starting at omega = 0.999 with tol = 1e-6.
    d2_min = 1.0
    tol = 1e-6

    def scalar_matvec(v: np.ndarray, omega: float) -> tuple[np.ndarray, float]:
        denom = d2_min - omega
        lam = 1.0990005 - 1e-4 / denom
        x2_n2 = float((1e-4 / (denom * denom)) * np.dot(v, v))
        return np.array([lam * v[0]], dtype=np.float64), x2_n2

    roots, x1_vecs, s2_norms, conv, _ = _solve_folded_adc2_roots(
        scalar_matvec,
        np.array([1.0990005], dtype=np.float64),
        1,
        np.array([0.999], dtype=np.float64),
        np.array([[1.0]], dtype=np.float64),
        d2_min,
        tol=tol,
        max_iter=20,
    )
    assert conv
    omega_ret = float(roots[0])
    assert omega_ret < d2_min

    # Exact fixed point satisfies u^2 + 0.0990005 u - 1e-4 = 0 with u = 1 - omega.
    u_exact = 0.5 * (-0.0990005 + math.sqrt(0.0990005**2 + 4e-4))
    omega_exact = 1.0 - u_exact
    assert abs(omega_ret - omega_exact) <= tol

    # Re-evaluate at the returned frequency omega_ret and certify residual + norm.
    x1 = x1_vecs[:, 0]
    x1_unit = x1 / float(np.linalg.norm(x1))
    sig_ret, x2_ret = scalar_matvec(x1_unit, omega_ret)
    fp_res = float(np.linalg.norm(sig_ret - omega_ret * x1_unit))
    assert fp_res <= tol
    assert math.isclose(float(s2_norms[0]), 1.0 / (1.0 + x2_ret), rel_tol=0.0, abs_tol=1e-13)
    assert math.isclose(float(np.dot(x1, x1)), float(s2_norms[0]), rel_tol=0.0, abs_tol=1e-13)


def test_p1d_folded_adc2_partner_root_pole_guard_and_certification() -> None:
    """Partner roots above d2_min must never be certified and valid partners stay consistent."""

    d2_min = 1.0

    # Exact audit partner pole counterexample (both direct 2D and iterative 80D):
    # primary root at 0.9998 < safe_upper, partner at 1.0001 > d2_min within tol=1e-3.
    for n_dim in (2, 80):
        diag = np.linspace(1.2, 3.0, n_dim)
        diag[0] = 0.9998
        diag[1] = 1.0001
        init_vecs = np.zeros((n_dim, 2), dtype=np.float64)
        init_vecs[0, 0] = 1.0
        init_vecs[1, 1] = 1.0

        roots, _, _, conv, _ = _solve_folded_adc2_roots(
            lambda v, _om, d=diag: (d * v, 0.0),
            diag,
            2,
            np.array([0.9998, 0.99985], dtype=np.float64),
            init_vecs,
            d2_min,
            tol=1e-3,
            max_iter=20,
        )
        assert not conv
        assert float(np.max(roots)) < d2_min

    # Partner root in the unsafe strip (safe_upper, d2_min) must also not certify.
    diag_strip = np.array([0.9998, 0.99995], dtype=np.float64)
    _, _, _, conv_strip, _ = _solve_folded_adc2_roots(
        lambda v, _om: (diag_strip * v, 0.0),
        diag_strip,
        2,
        np.array([0.9998, 0.99985], dtype=np.float64),
        np.eye(2, dtype=np.float64),
        d2_min,
        tol=1e-3,
        max_iter=20,
    )
    assert not conv_strip

    # Valid near-degenerate partner below safe_upper with steep doubles slope
    # must have certified residual and exact singles norm at its returned frequency.
    tol_p = 1e-6

    def steep_partner_matvec(v: np.ndarray, omega: float) -> tuple[np.ndarray, float]:
        denom = d2_min - omega
        l0 = 1.0990002 - 1e-4 / denom
        l1 = 1.0990005 - 1e-4 / denom
        out = np.array([l0 * v[0], l1 * v[1]], dtype=np.float64)
        x2_n2 = float((1e-4 / (denom * denom)) * np.dot(v, v))
        return out, x2_n2

    roots_p, x1_p, s2_p, conv_p, _ = _solve_folded_adc2_roots(
        steep_partner_matvec,
        np.array([1.0990002, 1.0990005], dtype=np.float64),
        2,
        np.array([0.999, 0.999], dtype=np.float64),
        np.eye(2, dtype=np.float64),
        d2_min,
        tol=tol_p,
        max_iter=20,
    )
    assert conv_p
    for k in range(2):
        wk = float(roots_p[k])
        assert wk < d2_min
        xk = x1_p[:, k]
        uk = xk / float(np.linalg.norm(xk))
        sig_k, x2_k = steep_partner_matvec(uk, wk)
        assert float(np.linalg.norm(sig_k - wk * uk)) <= tol_p
        assert math.isclose(float(s2_p[k]), 1.0 / (1.0 + x2_k), rel_tol=0.0, abs_tol=1e-13)
        assert math.isclose(float(np.dot(xk, xk)), float(s2_p[k]), rel_tol=0.0, abs_tol=1e-13)

    # Non-converged max_iter=1 exit still pairs roots[0] with matching singles_n2[0].
    roots_nc, x1_nc, s2_nc, conv_nc, _ = _solve_folded_adc2_roots(
        lambda v, om: (
            np.array([(1.0990005 - 1e-4 / (1.0 - om)) * v[0]], dtype=np.float64),
            float((1e-4 / (1.0 - om) ** 2) * np.dot(v, v)),
        ),
        np.array([1.0990005], dtype=np.float64),
        1,
        np.array([0.95], dtype=np.float64),
        np.array([[1.0]], dtype=np.float64),
        d2_min,
        tol=1e-6,
        max_iter=1,
    )
    assert not conv_nc
    w_nc = float(roots_nc[0])
    x2_nc = 1e-4 / ((1.0 - w_nc) ** 2)
    assert math.isclose(float(s2_nc[0]), 1.0 / (1.0 + x2_nc), rel_tol=0.0, abs_tol=1e-13)
    assert math.isclose(
        float(np.dot(x1_nc[:, 0], x1_nc[:, 0])),
        float(s2_nc[0]),
        rel_tol=0.0,
        abs_tol=1e-13,
    )


def test_p1b_closed_shell_rejects_swapped_frame_and_embedding_mismatches() -> None:
    """Closed-shell excited drivers must reject stale frame, basis, and embedding pairs."""

    rhf_cfg = RHFConfig(max_iterations=100, energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)
    h2_a = _h2_system(spin=0, bond_bohr=1.4)
    # Swapped atom order (identical S, T, V, E_nuc, n_ao, n_electrons).
    h2_swapped = MolecularSystem.from_positions(
        ["H", "H"],
        [(0.0, 0.0, 1.4), (0.0, 0.0, 0.0)],
        spin=0,
        unit="bohr",
    )
    # Rotated/translated frame at identical bond length R = 1.4 Bohr.
    h2_rot = MolecularSystem.from_positions(
        ["H", "H"],
        [(2.0, 0.0, 0.0), (3.4, 0.0, 0.0)],
        spin=0,
        unit="bohr",
    )
    # Stretched bond length.
    h2_stretch = _h2_system(spin=0, bond_bohr=1.8)

    bas_a = load_basis(h2_a, "sto-3g")
    bas_swapped = load_basis(h2_swapped, "sto-3g")
    bas_rot = load_basis(h2_rot, "sto-3g")
    bas_stretch = load_basis(h2_stretch, "sto-3g")

    ints_a = build_ri_integrals(h2_a, bas_a)
    ints_swapped = build_ri_integrals(h2_swapped, bas_swapped)
    ints_rot = build_ri_integrals(h2_rot, bas_rot)
    ints_stretch = build_ri_integrals(h2_stretch, bas_stretch)
    rhf_a = run_rhf(ints_a, config=rhf_cfg)

    for driver in (run_ri_cis, run_ri_cis_d, run_ri_adc2):
        # Swapped-frame integrals (atom-swapped, rotated/translated, stretched).
        for stale_ints in (ints_swapped, ints_rot, ints_stretch):
            with pytest.raises(ValueError, match="does not match"):
                driver(rhf_a, stale_ints, n_roots=1, backend="cpu")

        # Mismatched orbital basis supplied alongside valid (rhf, ints).
        with pytest.raises(ValueError, match="basis"):
            driver(rhf_a, ints_a, n_roots=1, basis=bas_rot, backend="cpu")

    # Exact audit H2 STO-3G +/-0.25 e point charges for both include_nuc_mm settings.
    pc_coords = np.array([[1.3, 0.0, 2.7], [1.3, 0.0, -1.3]], dtype=np.float64)
    pc_charges = np.array([0.25, -0.25], dtype=np.float64)
    pc_other = PointChargeField(
        coords_bohr=pc_coords,
        charges=np.array([0.15, -0.15], dtype=np.float64),
        include_nuc_mm=False,
    )
    ints_other = build_ri_integrals(h2_a, bas_a, point_charges=pc_other)

    for include_nuc_mm in (True, False):
        pc_field = PointChargeField(
            coords_bohr=pc_coords,
            charges=pc_charges,
            include_nuc_mm=include_nuc_mm,
        )
        ints_emb = build_ri_integrals(h2_a, bas_a, point_charges=pc_field)
        rhf_emb = run_rhf(ints_emb, config=rhf_cfg)

        for driver in (run_ri_cis, run_ri_cis_d, run_ri_adc2):
            # Vacuum SCF paired with embedded integrals.
            with pytest.raises(ValueError, match="embedding|nuclear_repulsion"):
                driver(rhf_a, ints_emb, n_roots=1, backend="cpu")
            # Embedded SCF paired with vacuum integrals.
            with pytest.raises(ValueError, match="embedding|nuclear_repulsion"):
                driver(rhf_emb, ints_a, n_roots=1, backend="cpu")
            # Embedded SCF paired with differently embedded integrals.
            with pytest.raises(ValueError, match="embedding|nuclear_repulsion"):
                driver(rhf_emb, ints_other, n_roots=1, backend="cpu")

        # Consistent embedded (rhf_emb, ints_emb) succeeds and matches autonomous run.
        cis_pre = run_ri_cis(rhf_emb, ints_emb, n_roots=1, basis=bas_a, backend="cpu")
        cis_auto = run_ri_cis(h2_a, "sto-3g", n_roots=1, point_charges=pc_field, backend="cpu")
        assert cis_pre.converged and cis_auto.converged
        np.testing.assert_allclose(
            cis_pre.excitation_energies,
            cis_auto.excitation_energies,
            rtol=0.0,
            atol=1e-10,
        )

    # Mismatched SCF auxiliary basis between RHF and integrals must be rejected.
    ints_aux_jk = build_ri_integrals(h2_a, bas_a, aux_basis="def2-svp-jkfit")
    ints_aux_ri = build_ri_integrals(h2_a, bas_a, aux_basis="def2-svp-rifit")
    rhf_aux_jk = run_rhf(ints_aux_jk, config=rhf_cfg)
    with pytest.raises(ValueError, match="auxiliary basis"):
        run_ri_cis(rhf_aux_jk, ints_aux_ri, n_roots=1, backend="cpu")

    # Separate aux_basis_mp2 on matching integrals remains accepted.
    ints_dual_aux = build_ri_integrals(
        h2_a,
        bas_a,
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-rifit",
    )
    rhf_dual = run_rhf(ints_dual_aux, config=rhf_cfg)
    adc_dual = run_ri_adc2(rhf_dual, ints_dual_aux, n_roots=1, backend="cpu")
    assert adc_dual.converged


def test_p1b_open_shell_rejects_swapped_frame_and_embedding_mismatches() -> None:
    """Open-shell UCIS and UADC(2) must reject stale frame, basis, and embedding pairs."""

    uhf_cfg = UHFConfig(max_iterations=100, energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)
    # Use H2 spin=2 in 6-31g* (2 alpha occupied, 2 alpha virtual, 0 beta occupied)
    # so both UCIS and UADC(2) are genuinely open-shell and sub-10ms on CPU.
    h2_a = _h2_system(spin=2, bond_bohr=1.4)
    h2_swapped = MolecularSystem.from_positions(
        ["H", "H"],
        [(0.0, 0.0, 1.4), (0.0, 0.0, 0.0)],
        spin=2,
        unit="bohr",
    )
    h2_rot = MolecularSystem.from_positions(
        ["H", "H"],
        [(2.0, 0.0, 0.0), (3.4, 0.0, 0.0)],
        spin=2,
        unit="bohr",
    )
    h2_stretch = _h2_system(spin=2, bond_bohr=1.8)

    bas_a = load_basis(h2_a, "6-31g*")
    bas_swapped = load_basis(h2_swapped, "6-31g*")
    bas_rot = load_basis(h2_rot, "6-31g*")
    bas_stretch = load_basis(h2_stretch, "6-31g*")

    ints_a = build_ri_integrals(h2_a, bas_a)
    ints_swapped = build_ri_integrals(h2_swapped, bas_swapped)
    ints_rot = build_ri_integrals(h2_rot, bas_rot)
    ints_stretch = build_ri_integrals(h2_stretch, bas_stretch)
    uhf_a = run_uhf(ints_a, spin=2, config=uhf_cfg)

    for driver in (run_ri_ucis, run_ri_uadc2):
        for stale_ints in (ints_swapped, ints_rot, ints_stretch):
            with pytest.raises(ValueError, match="does not match"):
                driver(uhf_a, stale_ints, n_roots=1, backend="cpu")
        with pytest.raises(ValueError, match="basis"):
            driver(uhf_a, ints_a, n_roots=1, basis=bas_rot, backend="cpu")

    pc_coords = np.array([[1.3, 0.0, 2.7], [1.3, 0.0, -1.3]], dtype=np.float64)
    pc_charges = np.array([0.25, -0.25], dtype=np.float64)
    for include_nuc_mm in (True, False):
        pc_field = PointChargeField(
            coords_bohr=pc_coords,
            charges=pc_charges,
            include_nuc_mm=include_nuc_mm,
        )
        ints_emb = build_ri_integrals(h2_a, bas_a, point_charges=pc_field)
        uhf_emb = run_uhf(ints_emb, spin=2, config=uhf_cfg)

        for driver in (run_ri_ucis, run_ri_uadc2):
            with pytest.raises(ValueError, match="embedding|nuclear_repulsion"):
                driver(uhf_a, ints_emb, n_roots=1, backend="cpu")
            with pytest.raises(ValueError, match="embedding|nuclear_repulsion"):
                driver(uhf_emb, ints_a, n_roots=1, backend="cpu")

        ucis_pre = run_ri_ucis(uhf_emb, ints_emb, n_roots=1, basis=bas_a, backend="cpu")
        ucis_auto = run_ri_ucis(h2_a, "6-31g*", n_roots=1, point_charges=pc_field, backend="cpu")
        assert ucis_pre.converged and ucis_auto.converged
        np.testing.assert_allclose(
            ucis_pre.excitation_energies,
            ucis_auto.excitation_energies,
            rtol=0.0,
            atol=1e-10,
        )

