"""Autonomous GTO integral engine, bundled basis, PySCF reference, and GPU tests."""

from __future__ import annotations

import importlib
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg
import scipy.special

from mlx_atomistic.qc import (
    BasisSet,
    BasisShell,
    MolecularSystem,
    RHFConfig,
    RIMP2Config,
    available_basis_sets,
    build_ri_integrals,
    compute_eri_2c,
    compute_eri_3c,
    compute_kinetic,
    compute_nuclear_attraction,
    compute_overlap,
    default_aux_basis,
    load_basis,
    run_rhf,
    run_rimp2,
)
from mlx_atomistic.qc._boys import boys_f
from mlx_atomistic.qc._gto_grad_kernels import (
    _expand_basis_grad,
    contract_1e_gradients,
    contract_eri_2c_gradient,
    contract_eri_3c_gradient,
)
from mlx_atomistic.qc._gto_kernels import _expand_basis
from mlx_atomistic.qc._spherical import (
    cart_exponents,
    cart_to_sph_matrix,
    common_fac_sp,
    gto_radial_norm,
    n_cart,
    n_sph,
)

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "qc" / "h2o_sto3g_ri.npz"

_H2O_ANGSTROM = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, -0.757, 0.587)),
    ("H", (0.0, 0.757, 0.587)),
]
_CO_ANGSTROM = [("C", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 1.1282))]
_NH3_ANGSTROM = [
    ("N", (0.0, 0.0, 0.0)),
    ("H", (0.0, -0.9377, -0.3816)),
    ("H", (0.8121, 0.4689, -0.3816)),
    ("H", (-0.8121, 0.4689, -0.3816)),
]
_H2S_ANGSTROM = [
    ("S", (0.0, 0.0, 0.0)),
    ("H", (0.0, -0.9616, 0.9277)),
    ("H", (0.0, 0.9616, 0.9277)),
]
_C2H4_ANGSTROM = [
    ("C", (0.0, 0.0, -0.6695)),
    ("C", (0.0, 0.0, 0.6695)),
    ("H", (0.0, 0.9289, -1.2321)),
    ("H", (0.0, -0.9289, -1.2321)),
    ("H", (0.0, 0.9289, 1.2321)),
    ("H", (0.0, -0.9289, 1.2321)),
]
_ZNH2_ANGSTROM = [
    ("Zn", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 1.55)),
    ("H", (0.0, 0.0, -1.55)),
]
_SCH_ANGSTROM = [("Sc", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.77))]
_ALA2_ANGSTROM = [
    ("C", (-2.4694, -0.3114, 0.1942)),
    ("H", (-2.5078, -1.1583, 0.8805)),
    ("H", (-3.0928, -0.5469, -0.6689)),
    ("H", (-2.8936, 0.5628, 0.6929)),
    ("C", (-1.0598, 0.0110, -0.2512)),
    ("O", (-0.6844, 1.1687, -0.4150)),
    ("N", (-0.2335, -1.0528, -0.4437)),
    ("H", (-0.6064, -1.9788, -0.2810)),
    ("C", (1.1642, -0.8902, -0.8109)),
    ("H", (1.2116, -0.0681, -1.5290)),
    ("C", (1.7623, -2.1656, -1.4041)),
    ("H", (1.7145, -2.9873, -0.6869)),
    ("H", (2.8058, -2.0113, -1.6852)),
    ("H", (1.2179, -2.4449, -2.3086)),
    ("C", (1.9810, -0.4472, 0.4090)),
    ("O", (2.0209, -1.1686, 1.4029)),
    ("N", (2.6423, 0.7277, 0.3212)),
    ("H", (2.5877, 1.2584, -0.5389)),
    ("C", (3.4480, 1.2500, 1.4106)),
    ("H", (4.4366, 0.7931, 1.4028)),
    ("H", (2.9830, 1.0457, 2.3765)),
    ("H", (3.5419, 2.3284, 1.2812)),
]


def _sys_from_angstrom(atoms: list[tuple[str, tuple[float, float, float]]]) -> MolecularSystem:
    symbols = [sym for sym, _ in atoms]
    coords = [pos for _, pos in atoms]
    return MolecularSystem.from_positions(symbols, coords, unit="angstrom")


def _random_so3(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = scipy.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return q


def _load_pyscf_modules():
    pytest.importorskip("pyscf")
    return (
        importlib.import_module("pyscf.df"),
        importlib.import_module("pyscf.gto"),
        importlib.import_module("pyscf.mp"),
        importlib.import_module("pyscf.scf"),
    )


def test_boys_function_regimes_continuity_recurrence_and_validation():
    t_grid = np.array(
        [
            0.0,
            1e-12,
            1e-6,
            0.25,
            0.999999,
            1.0,
            1.000001,
            5.0,
            11.999999,
            12.0,
            12.000001,
            15.999999,
            16.0,
            16.000001,
            24.0,
            35.999999,
            36.0,
            36.000001,
            80.0,
            500.0,
            1e5,
        ],
        dtype=np.float64,
    )
    vals = boys_f(14, t_grid)
    assert vals.shape == (15, t_grid.size)
    assert np.all(np.isfinite(vals))

    # Exact T == 0 values.
    expected_zero = np.array([1.0 / (2 * m + 1) for m in range(15)], dtype=np.float64)
    np.testing.assert_array_equal(vals[:, 0], expected_zero)

    # Exact downward/upward recurrence identity across all T >= 0.
    lhs = 2.0 * t_grid[None, :] * vals[1:] + np.exp(-t_grid)[None, :]
    rhs = (2 * np.arange(14)[:, None] + 1) * vals[:-1]
    rel_rec = np.max(np.abs(lhs - rhs) / np.maximum(1e-300, np.abs(rhs)))
    assert rel_rec < 1e-14

    # Independent check against SciPy incomplete gamma on T >= 0.5.
    mask_ref = t_grid >= 0.5
    ts = t_grid[mask_ref]
    for m in range(15):
        a = m + 0.5
        ref_m = 0.5 * (math.gamma(a) / np.power(ts, a)) * scipy.special.gammainc(a, ts)
        rel_err = np.max(np.abs(vals[m, mask_ref] - ref_m) / np.maximum(1e-300, np.abs(ref_m)))
        assert rel_err < 1e-14

    # Continuity across regime switches T = 1, 12, 16, 36.
    eps = 1e-10
    for boundary in (1.0, 12.0, 16.0, 36.0):
        pair = boys_f(14, np.array([boundary - eps, boundary + eps]))
        rel_jump = np.max(np.abs(pair[:, 1] - pair[:, 0]) / np.maximum(1e-300, np.abs(pair[:, 0])))
        assert rel_jump < 1e-8

    # Scalar, 2D, and empty inputs.
    scalar_out = boys_f(3, 0.5)
    assert scalar_out.shape == (4,)
    assert boys_f(4, np.zeros((2, 3))).shape == (5, 2, 3)
    assert boys_f(4, np.empty((0, 2))).shape == (5, 0, 2)

    # Input validation.
    with pytest.raises(ValueError, match="nonnegative"):
        boys_f(-1, 0.0)
    with pytest.raises(ValueError, match="nonnegative"):
        boys_f(True, 0.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="nonnegative"):
        boys_f(2, -1e-12)
    with pytest.raises(ValueError, match="finite"):
        boys_f(2, np.nan)
    with pytest.raises(ValueError, match="real-valued"):
        boys_f(2, np.array([1.0 + 0.0j]))  # type: ignore[arg-type]


def test_real_solid_harmonics_unit_overlap_and_so3_invariance():
    # Rank, shape, read-only, and unit spherical diagonal overlap for l = 0..6.
    for ang in range(7):
        c2s = cart_to_sph_matrix(ang)
        assert c2s.shape == (2 * ang + 1, n_cart(ang))
        assert not c2s.flags.writeable
        assert np.linalg.matrix_rank(c2s) == 2 * ang + 1
        assert len(cart_exponents(ang)) == n_cart(ang)

        sh = BasisShell.from_raw(
            atom_index=0,
            center_bohr=np.zeros(3),
            angular_momentum=ang,
            exponents=np.array([1.35]),
            raw_coefficients=np.array([1.0]),
            spherical=True,
        )
        bs = BasisSet(
            name=f"single-l{ang}",
            role="orbital",
            spherical=True,
            shells=(sh,),
            n_ao=2 * ang + 1,
            max_l=ang,
        )
        ovlp = compute_overlap(bs)
        np.testing.assert_allclose(ovlp, np.eye(2 * ang + 1), rtol=0.0, atol=1e-14)

    # SO(3) rotational invariance of S, T, V, J_2c spectra on H2O / def2-svp.
    h2o = _sys_from_angstrom(_H2O_ANGSTROM)
    rot = _random_so3(2026)
    h2o_rot = MolecularSystem.from_positions(
        h2o.symbols,
        h2o.positions_bohr @ rot.T + np.array([1.7, -2.3, 0.9]),
        unit="bohr",
    )
    bs0 = load_basis(h2o, "def2-svp")
    bs1 = load_basis(h2o_rot, "def2-svp")
    aux0 = load_basis(h2o, "def2-svp-jkfit")
    aux1 = load_basis(h2o_rot, "def2-svp-jkfit")

    for m0, m1 in (
        (compute_overlap(bs0), compute_overlap(bs1)),
        (compute_kinetic(bs0), compute_kinetic(bs1)),
        (compute_nuclear_attraction(h2o, bs0), compute_nuclear_attraction(h2o_rot, bs1)),
        (compute_eri_2c(aux0), compute_eri_2c(aux1)),
    ):
        np.testing.assert_allclose(
            scipy.linalg.eigvalsh(m0),
            scipy.linalg.eigvalsh(m1),
            rtol=1e-12,
            atol=1e-12,
        )


def test_basis_bundle_coverage_aliases_general_contractions_and_validation():
    bases = available_basis_sets()
    assert set(bases) == {
        "sto-3g",
        "6-31g*",
        "def2-svp",
        "def2-tzvp",
        "def2-tzvpd",
        "def2-svp-jkfit",
        "def2-tzvp-jkfit",
        "def2-svp-ri",
        "def2-tzvp-ri",
        "def2-tzvpd-ri",
    }

    # Every basis covers all Z = 1..36 cleanly.
    for b_name in bases:
        for z in range(1, 37):
            atom_sys = MolecularSystem.from_positions([z], [[0.0, 0.0, 0.0]], spin=z % 2)
            bs = load_basis(atom_sys, b_name)
            assert bs.n_ao >= 1 and bs.n_shells >= 1

    # Alias canonicalization and default spherical conventions.
    h2o = _sys_from_angstrom(_H2O_ANGSTROM)
    assert load_basis(h2o, "STO-3G").name == "sto-3g"
    assert load_basis(h2o, "6-31G(d)").name == "6-31g*"
    assert load_basis(h2o, "6-31g_star").spherical is False
    assert load_basis(h2o, "6-31G*", spherical=True).spherical is True
    assert load_basis(h2o, "def2-SVP").spherical is True
    assert load_basis(h2o, "def2-universal-jkfit").name == "def2-svp-jkfit"
    assert load_basis(h2o, "def2-TZVP-RI").name == "def2-tzvp-ri"

    # Default auxiliary resolution.
    assert default_aux_basis("sto-3g") == "def2-svp-jkfit"
    assert default_aux_basis("sto-3g", role="rifit") == "def2-svp-ri"
    assert default_aux_basis("6-31G*") == "def2-svp-jkfit"
    assert default_aux_basis("def2-SVP", role="rifit") == "def2-svp-ri"
    assert default_aux_basis("def2-TZVP", role="jkfit") == "def2-tzvp-jkfit"
    assert default_aux_basis("def2-tzvp", role="rifit") == "def2-tzvp-ri"

    # Immutability and equality.
    bs_h2o = load_basis(h2o, "def2-svp")
    bs_h2o_2 = load_basis(h2o, "def2-svp")
    assert bs_h2o == bs_h2o_2
    assert not bs_h2o.shells[0].center_bohr.flags.writeable
    assert not bs_h2o.shells[0].exponents.flags.writeable
    assert not bs_h2o.shells[0].coefficients.flags.writeable

    # General contraction (n_contr == 2) matches two separate shells identically.
    exps = np.array([3.0, 0.8, 0.25])
    c_gen = np.array([[0.6, 0.2], [0.4, -0.5], [0.1, 0.8]])
    sh_gen = BasisShell.from_raw(
        atom_index=0,
        center_bohr=np.zeros(3),
        angular_momentum=1,
        exponents=exps,
        raw_coefficients=c_gen,
        spherical=True,
    )
    sh_a = BasisShell.from_raw(
        atom_index=0,
        center_bohr=np.zeros(3),
        angular_momentum=1,
        exponents=exps,
        raw_coefficients=c_gen[:, 0],
        spherical=True,
    )
    sh_b = BasisShell.from_raw(
        atom_index=0,
        center_bohr=np.zeros(3),
        angular_momentum=1,
        exponents=exps,
        raw_coefficients=c_gen[:, 1],
        spherical=True,
    )
    bs_gen = BasisSet("gen", "orbital", True, (sh_gen,), 6, 1)
    bs_sep = BasisSet("sep", "orbital", True, (sh_a, sh_b), 6, 1)
    np.testing.assert_allclose(compute_overlap(bs_gen), compute_overlap(bs_sep), atol=1e-15)
    np.testing.assert_allclose(compute_kinetic(bs_gen), compute_kinetic(bs_sep), atol=1e-15)
    np.testing.assert_allclose(compute_eri_2c(bs_gen), compute_eri_2c(bs_sep), atol=1e-15)

    # Error handling for invalid bases, elements beyond Z=36, and mismatched geometries.
    with pytest.raises(ValueError, match="unsupported basis"):
        load_basis(h2o, "cc-pvdz")
    with pytest.raises(ValueError, match="not an orbital basis"):
        default_aux_basis("def2-svp-jkfit")
    with pytest.raises(ValueError, match="role"):
        default_aux_basis("def2-svp", role="bad")  # type: ignore[arg-type]
    rb = MolecularSystem.from_positions(["Rb"], [[0.0, 0.0, 0.0]], spin=1)
    with pytest.raises(ValueError, match="Z=37"):
        load_basis(rb, "def2-svp")
    h2o_shifted = MolecularSystem.from_positions(
        h2o.symbols,
        h2o.positions_bohr + np.array([0.0, 0.0, 0.5]),
        unit="bohr",
    )
    with pytest.raises(ValueError, match="disagrees"):
        build_ri_integrals(h2o_shifted, bs_h2o)
    with pytest.raises(ValueError, match="conflicts"):
        build_ri_integrals(h2o, bs_h2o, spherical=False)


def test_autonomous_end_to_end_cpu_fixture_invariants_and_transition_metal():
    # 1. H2 / sto-3g exact sanity check.
    h2 = MolecularSystem.from_positions(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], unit="bohr")
    int_h2 = build_ri_integrals(h2, "sto-3g")
    assert int_h2.n_ao == 2
    assert math.isclose(int_h2.overlap[0, 0], 1.0, abs_tol=1e-14)
    assert math.isclose(int_h2.overlap[1, 1], 1.0, abs_tol=1e-14)
    rhf_h2 = run_rhf(int_h2, config=RHFConfig(energy_tol=1e-13, grad_tol=1e-11))
    mp2_h2 = run_rimp2(rhf_h2, int_h2)
    assert rhf_h2.converged
    assert -1.12 < rhf_h2.total_energy < -1.11
    assert mp2_h2.correlation_energy < -0.01

    # 2. H2O / sto-3g + def2-svp-ri matches Phase 1 committed fixture <= 1e-12.
    with np.load(FIXTURE_PATH, allow_pickle=False) as data:
        h2o_fix = MolecularSystem.from_positions(
            [int(z) for z in data["atomic_numbers"]],
            data["positions_bohr"],
            unit="bohr",
        )
        int_auto = build_ri_integrals(h2o_fix, "sto-3g", aux_basis="def2-svp-ri")
        np.testing.assert_allclose(int_auto.overlap, data["overlap"], rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(int_auto.kinetic, data["kinetic"], rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(int_auto.nuclear, data["nuclear"], rtol=0.0, atol=1e-12)

        cfg = RHFConfig(energy_tol=1e-13, density_tol=1e-11, grad_tol=1e-11)
        rhf_auto = run_rhf(int_auto, config=cfg)
        assert rhf_auto.converged
        assert abs(rhf_auto.total_energy - float(data["ref_e_rhf"])) <= 1e-12

        mp2_ae = run_rimp2(rhf_auto, int_auto)
        assert abs(mp2_ae.correlation_energy - float(data["ref_e_mp2_corr"])) <= 1e-12
        assert abs(mp2_ae.opposite_spin_energy - float(data["ref_e_mp2_os"])) <= 1e-12
        assert abs(mp2_ae.same_spin_energy - float(data["ref_e_mp2_ss"])) <= 1e-12

        mp2_fc = run_rimp2(rhf_auto, int_auto, system=h2o_fix, config=RIMP2Config(frozen_core=True))
        assert abs(mp2_fc.correlation_energy - float(data["ref_e_mp2_fc_corr"])) <= 1e-12

    # 3. Rotational & translational invariance on 6-31g* (cart & sph) and def2-svp.
    h2o = _sys_from_angstrom(_H2O_ANGSTROM)
    rot = _random_so3(99)
    h2o_rot = MolecularSystem.from_positions(
        h2o.symbols,
        h2o.positions_bohr @ rot.T + np.array([-3.1, 2.4, 1.2]),
        unit="bohr",
    )
    cfg = RHFConfig(energy_tol=1e-13, density_tol=1e-11, grad_tol=1e-11)
    for b_name, sph in (("6-31g*", False), ("6-31g*", True), ("def2-svp", True)):
        int0 = build_ri_integrals(
            h2o,
            b_name,
            aux_basis="def2-svp-jkfit",
            aux_basis_mp2="def2-svp-ri",
            spherical=sph,
        )
        int1 = build_ri_integrals(
            h2o_rot,
            b_name,
            aux_basis="def2-svp-jkfit",
            aux_basis_mp2="def2-svp-ri",
            spherical=sph,
        )
        assert int0.b_tensor_mp2 is not None
        rhf0 = run_rhf(int0, config=cfg)
        rhf1 = run_rhf(int1, config=cfg)
        mp20 = run_rimp2(rhf0, int0)
        mp21 = run_rimp2(rhf1, int1)
        assert abs(rhf0.total_energy - rhf1.total_energy) <= 1e-12
        assert abs(mp20.correlation_energy - mp21.correlation_energy) <= 1e-12

    # Identical aux_basis and aux_basis_mp2 (including universal JKFIT alias) reuse b_tensor.
    int_reuse = build_ri_integrals(
        h2o,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-tzvp-jkfit",
    )
    assert int_reuse.b_tensor_mp2 is None

    # Pair screening matches unscreened eri_3c within 1e-13.
    bs_h2o = load_basis(h2o, "def2-svp")
    aux_h2o = load_basis(h2o, "def2-svp-ri")
    e3_scr = compute_eri_3c(bs_h2o, aux_h2o, pair_screen_tol=1e-15)
    e3_full = compute_eri_3c(bs_h2o, aux_h2o, pair_screen_tol=0.0)
    np.testing.assert_allclose(e3_scr, e3_full, rtol=0.0, atol=1e-13)

    # 4. High-l transition-metal smoke test: ZnH2 with l=6 aux shells (m_max=12 Boys).
    znh2 = _sys_from_angstrom(_ZNH2_ANGSTROM)
    aux_zn = load_basis(znh2, "def2-svp-jkfit")
    assert aux_zn.max_l == 6
    int_zn = build_ri_integrals(znh2, "def2-svp", aux_basis="def2-svp-jkfit")
    np.testing.assert_allclose(np.diag(int_zn.overlap), 1.0, rtol=0.0, atol=1e-13)
    j_zn = compute_eri_2c(aux_zn)
    assert float(np.min(scipy.linalg.eigvalsh(j_zn))) > 0.0
    rhf_zn = run_rhf(int_zn, config=RHFConfig(energy_tol=1e-11, grad_tol=1e-9))
    assert rhf_zn.converged


def test_cartesian_aux_high_l_and_partial_atom_coverage_rejection():
    h2 = MolecularSystem.from_positions(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], unit="bohr")
    orb = load_basis(h2, "sto-3g")

    # Compact Cartesian aux basis exercising high-l (l=6) plus bundled Cartesian aux.
    cart_shells = (
        BasisShell.from_raw(
            atom_index=0,
            center_bohr=h2.positions_bohr[0],
            angular_momentum=0,
            exponents=np.array([1.2]),
            raw_coefficients=np.array([1.0]),
            spherical=False,
        ),
        BasisShell.from_raw(
            atom_index=0,
            center_bohr=h2.positions_bohr[0],
            angular_momentum=6,
            exponents=np.array([1.8]),
            raw_coefficients=np.array([1.0]),
            spherical=False,
        ),
        BasisShell.from_raw(
            atom_index=1,
            center_bohr=h2.positions_bohr[1],
            angular_momentum=0,
            exponents=np.array([0.9]),
            raw_coefficients=np.array([1.0]),
            spherical=False,
        ),
        BasisShell.from_raw(
            atom_index=1,
            center_bohr=h2.positions_bohr[1],
            angular_momentum=2,
            exponents=np.array([1.5]),
            raw_coefficients=np.array([1.0]),
            spherical=False,
        ),
    )
    cart_aux = BasisSet(
        name="custom-cart-l6",
        role="jkfit",
        spherical=False,
        shells=cart_shells,
        n_ao=sum(sh.n_functions for sh in cart_shells),
        max_l=6,
    )
    cart_ri = load_basis(h2, "def2-svp-ri", spherical=False)

    j2c = compute_eri_2c(cart_aux)
    assert j2c.shape == (cart_aux.n_ao, cart_aux.n_ao)
    np.testing.assert_array_equal(j2c, j2c.T)
    assert float(np.min(scipy.linalg.eigvalsh(j2c))) > 0.0

    e3_scr = compute_eri_3c(orb, cart_aux, pair_screen_tol=1e-15)
    e3_full = compute_eri_3c(orb, cart_aux, pair_screen_tol=0.0)
    assert e3_scr.shape == (cart_aux.n_ao, orb.n_ao, orb.n_ao)
    np.testing.assert_array_equal(e3_scr, e3_scr.transpose(0, 2, 1))
    np.testing.assert_allclose(e3_scr, e3_full, rtol=0.0, atol=1e-13)

    ri_cart = build_ri_integrals(h2, orb, aux_basis=cart_aux, aux_basis_mp2=cart_ri)
    assert ri_cart.b_tensor_mp2 is not None
    rhf_cart = run_rhf(ri_cart, config=RHFConfig(energy_tol=1e-12, grad_tol=1e-10))
    mp2_cart = run_rimp2(rhf_cart, ri_cart)
    assert rhf_cart.converged
    assert np.isfinite(mp2_cart.correlation_energy) and mp2_cart.correlation_energy < 0.0

    # Partial atom coverage (missing atom 1) must be rejected everywhere.
    atom0_orb_shells = tuple(sh for sh in orb.shells if sh.atom_index == 0)
    partial_orb = BasisSet(
        name="partial-orb",
        role="orbital",
        spherical=orb.spherical,
        shells=atom0_orb_shells,
        n_ao=sum(sh.n_functions for sh in atom0_orb_shells),
        max_l=max(sh.angular_momentum for sh in atom0_orb_shells),
    )
    atom0_aux_shells = tuple(sh for sh in cart_ri.shells if sh.atom_index == 0)
    partial_aux = BasisSet(
        name="partial-aux",
        role="rifit",
        spherical=cart_ri.spherical,
        shells=atom0_aux_shells,
        n_ao=sum(sh.n_functions for sh in atom0_aux_shells),
        max_l=max(sh.angular_momentum for sh in atom0_aux_shells),
    )
    with pytest.raises(ValueError, match=r"does not cover all atoms.*\[1\]"):
        compute_nuclear_attraction(h2, partial_orb)
    with pytest.raises(ValueError, match=r"does not cover all atoms.*\[1\]"):
        build_ri_integrals(h2, partial_orb)
    with pytest.raises(ValueError, match=r"does not cover all atoms.*\[1\]"):
        build_ri_integrals(h2, "sto-3g", aux_basis=partial_aux)
    with pytest.raises(ValueError, match=r"does not cover all atoms.*\[1\]"):
        build_ri_integrals(h2, "sto-3g", aux_basis="def2-svp-jkfit", aux_basis_mp2=partial_aux)


def test_boys_high_order_screening_and_asymmetric_kinetic_hardening():
    # High-order Boys stability at m_max=150 and m_max=175 across T=1.0, 120.0, 720.0.
    ts = np.array([1.0, 120.0, 720.0], dtype=np.float64)
    for m_max in (150, 175):
        vals = boys_f(m_max, ts)
        assert vals.shape == (m_max + 1, ts.size)
        assert np.all(np.isfinite(vals))
        assert np.all(vals[:, :2] > 0.0)
        ts_rec = ts[:2]
        lhs = 2.0 * ts_rec[None, :] * vals[1:, :2] + np.exp(-ts_rec)[None, :]
        rhs = (2 * np.arange(m_max)[:, None] + 1) * vals[:-1, :2]
        rel_err = float(np.max(np.abs(lhs - rhs) / np.maximum(1e-300, np.abs(rhs))))
        assert rel_err < 1e-13
        # T = 720.0 is in [700, 745) and must match asymptotic F_0 without premature zeroing.
        assert math.isclose(vals[0, 2], 0.5 * math.sqrt(math.pi / 720.0), rel_tol=1e-14)

    # Diffuse normalized s-aux (q = 1e-6) must not be over-screened at pair_screen_tol=1e-15.
    # At r = 8.5 Bohr, bare k_ab * max(1, 2*pi/p) ~ 6.4e-16 < 1e-15, while the true
    # diffuse-aux three-center integral is ~ 2.9e-14 >> 1e-15.
    r_sep = 8.5
    s_a = BasisShell.from_raw(
        atom_index=0,
        center_bohr=np.array([0.0, 0.0, 0.0]),
        angular_momentum=0,
        exponents=np.array([1.0]),
        raw_coefficients=np.array([1.0]),
        spherical=True,
    )
    s_b = BasisShell.from_raw(
        atom_index=1,
        center_bohr=np.array([0.0, 0.0, r_sep]),
        angular_momentum=0,
        exponents=np.array([1.0]),
        raw_coefficients=np.array([1.0]),
        spherical=True,
    )
    orb_sep = BasisSet("sep-s", "orbital", True, (s_a, s_b), 2, 0)
    aux_diff = BasisSet(
        "diff-s-aux",
        "rifit",
        True,
        (
            BasisShell.from_raw(
                atom_index=0,
                center_bohr=np.array([0.0, 0.0, 0.0]),
                angular_momentum=0,
                exponents=np.array([1e-6]),
                raw_coefficients=np.array([1.0]),
                spherical=True,
            ),
        ),
        1,
        0,
    )
    e3_scr = compute_eri_3c(orb_sep, aux_diff, pair_screen_tol=1e-15)
    e3_full = compute_eri_3c(orb_sep, aux_diff, pair_screen_tol=0.0)
    assert abs(e3_full[0, 0, 1]) > 1e-14
    np.testing.assert_allclose(e3_scr, e3_full, rtol=1e-14, atol=1e-15)

    # Huge separation r = 1e31 Bohr with high-l shells must not raise OverflowError.
    sh_far_0 = BasisShell.from_raw(
        atom_index=0,
        center_bohr=np.array([0.0, 0.0, 0.0]),
        angular_momentum=6,
        exponents=np.array([1.0]),
        raw_coefficients=np.array([1.0]),
        spherical=True,
    )
    sh_far_1 = BasisShell.from_raw(
        atom_index=1,
        center_bohr=np.array([0.0, 0.0, 1e31]),
        angular_momentum=6,
        exponents=np.array([1.0]),
        raw_coefficients=np.array([1.0]),
        spherical=True,
    )
    orb_far = BasisSet("far-l6", "orbital", True, (sh_far_0, sh_far_1), 26, 6)
    aux_far = BasisSet(
        "far-s-aux",
        "rifit",
        True,
        (
            BasisShell.from_raw(
                atom_index=0,
                center_bohr=np.array([0.0, 0.0, 0.0]),
                angular_momentum=0,
                exponents=np.array([1.0]),
                raw_coefficients=np.array([1.0]),
                spherical=True,
            ),
        ),
        1,
        0,
    )
    e3_far = compute_eri_3c(orb_far, aux_far, pair_screen_tol=1e-15)
    assert np.all(np.isfinite(e3_far))
    np.testing.assert_array_equal(e3_far[:, :13, 13:], 0.0)

    # Asymmetric kinetic exponents (alpha=1e-4, beta=1e12) must match exact 3 * mu * S.
    alpha_val, beta_val = 1e-4, 1e12
    mu_exact = (alpha_val / (alpha_val + beta_val)) * beta_val
    for e0, e1 in ((alpha_val, beta_val), (beta_val, alpha_val)):
        sh0 = BasisShell.from_raw(
            atom_index=0,
            center_bohr=np.zeros(3),
            angular_momentum=0,
            exponents=np.array([e0]),
            raw_coefficients=np.array([1.0]),
            spherical=True,
        )
        sh1 = BasisShell.from_raw(
            atom_index=0,
            center_bohr=np.zeros(3),
            angular_momentum=0,
            exponents=np.array([e1]),
            raw_coefficients=np.array([1.0]),
            spherical=True,
        )
        bs_asym = BasisSet("asym-s", "orbital", True, (sh0, sh1), 2, 0)
        ovlp = compute_overlap(bs_asym)
        kin = compute_kinetic(bs_asym)
        expected_t01 = 3.0 * mu_exact * ovlp[0, 1]
        assert math.isclose(kin[0, 1], expected_t01, rel_tol=1e-14, abs_tol=0.0)
        assert kin[0, 1] == kin[1, 0]


def test_angular_bounds_extreme_exponents_mutation_and_input_validation():
    # Angular momentum bound l <= 15 enforced across spherical helpers and BasisShell.
    for bad_l in (16, 200):
        with pytest.raises(ValueError, match=r"\[0, 15\]"):
            cart_exponents(bad_l)
        with pytest.raises(ValueError, match=r"\[0, 15\]"):
            cart_to_sph_matrix(bad_l)
        with pytest.raises(ValueError, match=r"\[0, 15\]"):
            n_cart(bad_l)
        with pytest.raises(ValueError, match=r"\[0, 15\]"):
            n_sph(bad_l)
        with pytest.raises(ValueError, match=r"\[0, 15\]"):
            common_fac_sp(bad_l)
        with pytest.raises(ValueError, match=r"\[0, 15\]"):
            gto_radial_norm(bad_l, np.array([1.0]))
        with pytest.raises(ValueError, match=r"\[0, 15\]"):
            BasisShell(
                atom_index=0,
                center_bohr=np.zeros(3),
                angular_momentum=bad_l,
                exponents=np.array([1.0]),
                coefficients=np.array([1.0]),
            )
        with pytest.raises(ValueError, match=r"\[0, 15\]"):
            BasisShell.from_raw(
                atom_index=0,
                center_bohr=np.zeros(3),
                angular_momentum=bad_l,
                exponents=np.array([1.0]),
                raw_coefficients=np.array([1.0]),
            )

    # 0-D exponent array and extreme exponents 1e300 / 1e-300 fail cleanly with ValueError.
    with pytest.raises(ValueError, match="1D"):
        gto_radial_norm(0, np.array(1.0))
    for extreme_exp in (1e300, 1e-300):
        with pytest.raises(ValueError, match="overflowed or underflowed"):
            BasisShell.from_raw(
                atom_index=0,
                center_bohr=np.zeros(3),
                angular_momentum=0,
                exponents=np.array([extreme_exp]),
                raw_coefficients=np.array([1.0]),
            )

    h_atom = MolecularSystem.from_positions(["H"], [[0.0, 0.0, 0.0]], spin=1)
    sh_huge = BasisShell(
        atom_index=0,
        center_bohr=np.zeros(3),
        angular_momentum=0,
        exponents=np.array([1e300]),
        coefficients=np.array([1.0]),
    )
    bs_huge = BasisSet("huge", "orbital", True, (sh_huge,), 1, 0)
    # r2 == 0.0 with huge exponent must not produce NaN in overlap, and kinetic must fail cleanly.
    ovlp_huge = compute_overlap(bs_huge)
    assert np.all(np.isfinite(ovlp_huge))
    with pytest.raises(ValueError, match="non-finite"):
        compute_kinetic(bs_huge)

    sh_tiny = BasisShell(
        atom_index=0,
        center_bohr=np.zeros(3),
        angular_momentum=0,
        exponents=np.array([1e-300]),
        coefficients=np.array([1.0]),
    )
    bs_tiny = BasisSet("tiny", "orbital", True, (sh_tiny,), 1, 0)
    with pytest.raises(ValueError, match="non-finite"):
        compute_overlap(bs_tiny)
    with pytest.raises(ValueError, match="non-finite"):
        compute_kinetic(bs_tiny)
    assert np.all(np.isfinite(compute_nuclear_attraction(h_atom, bs_tiny)))
    with pytest.raises(ValueError, match="non-finite"):
        compute_eri_2c(bs_tiny)
    with pytest.raises(ValueError, match="non-finite"):
        compute_eri_3c(bs_tiny, bs_tiny)

    sh_subtiny = BasisShell(
        atom_index=0,
        center_bohr=np.zeros(3),
        angular_momentum=0,
        exponents=np.array([1e-308]),
        coefficients=np.array([1.0]),
    )
    bs_subtiny = BasisSet("subtiny", "orbital", True, (sh_subtiny,), 1, 0)
    with pytest.raises(ValueError, match="non-finite"):
        compute_nuclear_attraction(h_atom, bs_subtiny)

    # Defensive copy and immutability on BasisShell and BasisShell.from_raw.
    center = np.array([1.0, 2.0, 3.0])
    exps = np.array([2.5, 0.5])
    coeffs = np.array([0.7, 0.3])
    sh_direct = BasisShell(
        atom_index=0,
        center_bohr=center,
        angular_momentum=0,
        exponents=exps,
        coefficients=coeffs,
    )
    sh_raw = BasisShell.from_raw(
        atom_index=0,
        center_bohr=center,
        angular_momentum=0,
        exponents=exps,
        raw_coefficients=coeffs,
    )
    center[:] = -99.0
    exps[:] = 999.0
    coeffs[:] = -42.0
    np.testing.assert_array_equal(sh_direct.center_bohr, np.array([1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(sh_direct.exponents, np.array([2.5, 0.5]))
    np.testing.assert_array_equal(sh_direct.coefficients[:, 0], np.array([0.7, 0.3]))
    np.testing.assert_array_equal(sh_raw.center_bohr, np.array([1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(sh_raw.exponents, np.array([2.5, 0.5]))
    with pytest.raises(ValueError, match="read-only"):
        sh_direct.exponents[0] = 5.0

    # Negative validation on BasisShell, BasisShell.from_raw, and BasisSet.
    with pytest.raises(ValueError, match="nonnegative"):
        BasisShell(-1, np.zeros(3), 0, np.array([1.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="nonnegative"):
        BasisShell(True, np.zeros(3), 0, np.array([1.0]), np.array([1.0]))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        BasisShell(0, np.zeros(3), 0, np.array([1.0]), np.array([1.0]), spherical=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive"):
        BasisShell(0, np.zeros(3), 0, np.array([0.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="nonzero"):
        BasisShell(0, np.zeros(3), 0, np.array([1.0]), np.array([0.0]))
    with pytest.raises(ValueError, match="nonpositive"):
        BasisShell.from_raw(
            atom_index=0,
            center_bohr=np.zeros(3),
            angular_momentum=0,
            exponents=np.array([1.0]),
            raw_coefficients=np.array([0.0]),
        )
    with pytest.raises(ValueError, match="str or bytes"):
        BasisSet("bad", "orbital", True, "abc", 1, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="str or bytes"):
        BasisSet("bad", "orbital", True, b"abc", 1, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="iterable"):
        BasisSet("bad", "orbital", True, 123, 1, 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one"):
        BasisSet("bad", "orbital", True, (), 0, 0)

    # Custom BasisSet name without aux_basis instructs caller to pass aux_basis explicitly.
    h2 = MolecularSystem.from_positions(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], unit="bohr")
    h2_sto = load_basis(h2, "sto-3g")
    custom_orb = BasisSet(
        name="my-custom-orb",
        role="orbital",
        spherical=True,
        shells=h2_sto.shells,
        n_ao=h2_sto.n_ao,
        max_l=h2_sto.max_l,
    )
    with pytest.raises(ValueError, match="pass aux_basis explicitly"):
        build_ri_integrals(h2, custom_orb)

    # Separator-free basis alias normalization.
    assert load_basis(h2, "  def2_SVP ").name == "def2-svp"
    assert load_basis(h2, "def2 tzvp - ri").name == "def2-tzvp-ri"
    assert load_basis(h2, "6 31 G (d)").name == "6-31g*"
    assert load_basis(h2, "sto 3g").name == "sto-3g"

    # Early validation of lindep and pair_screen_tol.
    for bad_val in (-1e-12, np.nan, np.inf, True, 1.0 + 0.0j):
        with pytest.raises(ValueError, match="pair_screen_tol"):
            compute_eri_3c(h2_sto, h2_sto, pair_screen_tol=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="pair_screen_tol"):
            build_ri_integrals(h2, "sto-3g", pair_screen_tol=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="lindep"):
            build_ri_integrals(h2, "sto-3g", lindep=bad_val)  # type: ignore[arg-type]


@pytest.mark.parametrize("expand", [_expand_basis, _expand_basis_grad])
def test_expansion_skips_only_exactly_zero_contraction_coefficients(expand):
    exponents = np.array([9.0, 3.0, 1.0, 0.2])
    # 5e-324 is the smallest positive double. The s prefactor rounds it to zero.
    coefficients = np.array(
        [[0.5, 0.0, 0.0], [0.4, 1e-300, 0.0], [0.3, -0.0, 5e-324], [0.2, 0.7, 0.0]]
    )
    general = BasisShell(0, np.zeros(3), 0, exponents, coefficients)
    dense = BasisShell(0, np.zeros(3), 1, np.array([0.6, 0.1]), np.array([0.8, 0.3]))
    basis = BasisSet("zeros", "orbital", True, (general, dense), 6, 1)
    subshells = expand(basis)

    used = ([0, 1, 2, 3], [1, 3], [2])
    assert [(sub.ao_start, sub.ao_stop) for sub in subshells] == [(0, 1), (1, 2), (2, 3), (3, 6)]
    for col, rows in enumerate(used):
        np.testing.assert_array_equal(subshells[col].exponents, exponents[rows])
        np.testing.assert_array_equal(
            subshells[col].eff_coeffs, coefficients[rows, col] * common_fac_sp(0)
        )
    # Columns without a zero keep the arrays of the shell. The input is never rewritten.
    assert subshells[0].exponents is general.exponents
    assert subshells[3].exponents is dense.exponents
    np.testing.assert_array_equal(general.coefficients, coefficients)


def _as_primitive_shells(basis):
    """Return one shell per primitive and the matrix that contracts them to ``basis``."""
    shells, columns = [], []
    for shell in basis.shells:
        identity = np.eye(shell.n_functions_per_contraction)
        columns.append(np.kron(shell.coefficients, identity))
        shells += [
            BasisShell(
                shell.atom_index,
                shell.center_bohr,
                shell.angular_momentum,
                np.array([exponent]),
                np.array([1.0]),
            )
            for exponent in shell.exponents
        ]
    contraction = scipy.linalg.block_diag(*columns)
    return (
        BasisSet("primitives", "orbital", True, tuple(shells), len(contraction), basis.max_l),
        contraction,
    )


def test_zero_contraction_coefficients_leave_integrals_and_derivatives_unchanged():
    system = MolecularSystem.from_positions(
        ["N", "H"], [[0.0, 0.0, 0.0], [0.4, -0.7, 1.6]], unit="bohr"
    )
    tables = (
        (0, 0, [20.0, 4.0, 1.1, 0.3], [[0.1, 0, 0], [0.5, -0.2, 0], [0.5, 0.7, 0], [0, 0.4, 1]]),
        (0, 1, [3.0, 0.9, 0.2], [[0.3, 0], [0.8, 0], [0, 1]]),
        (1, 0, [2.5, 0.4], [[0.4, 0], [0.7, 1]]),
        (1, 2, [1.4, 0.8], [[0.6, 0], [0, 1]]),
    )
    shells = tuple(
        BasisShell(atom, system.positions_bohr[atom], ang, np.array(exps), np.array(coeffs))
        for atom, ang, exps, coeffs in tables
    )
    n_ao = sum(shell.n_functions for shell in shells)
    basis = BasisSet("general", "orbital", True, shells, n_ao, 2)
    primitives, contraction = _as_primitive_shells(basis)

    def assert_close(actual, expected):
        scale = max(1.0, float(np.max(np.abs(expected))))
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12 * scale)

    for matrix in (
        compute_overlap,
        compute_kinetic,
        compute_eri_2c,
        lambda b: compute_nuclear_attraction(system, b),
    ):
        assert_close(matrix(basis), contraction.T @ matrix(primitives) @ contraction)
    primitive_eri = compute_eri_3c(primitives, primitives, pair_screen_tol=0.0)
    assert_close(
        compute_eri_3c(basis, basis, pair_screen_tol=0.0),
        np.einsum("Pp,Mm,Nn,PMN->pmn", *[contraction] * 3, primitive_eri, optimize=True),
    )

    rng = np.random.default_rng(11)
    density, weighted = (m + m.T for m in rng.normal(size=(2, n_ao, n_ao)))
    gamma = rng.normal(size=(n_ao, n_ao, n_ao))
    gamma += gamma.transpose(0, 2, 1)

    def expand(matrix):
        return contraction @ matrix @ contraction.T

    assert_close(
        contract_1e_gradients(system, basis, density, weighted),
        contract_1e_gradients(system, primitives, expand(density), expand(weighted)),
    )
    assert_close(
        contract_eri_2c_gradient(basis, density),
        contract_eri_2c_gradient(primitives, expand(density)),
    )
    primitive_gamma = np.einsum("Pp,Mm,Nn,pmn->PMN", *[contraction] * 3, gamma, optimize=True)
    options = {"pair_screen_tol": 0.0, "backend": "cpu"}
    assert_close(
        contract_eri_3c_gradient(basis, basis, gamma, **options),
        contract_eri_3c_gradient(primitives, primitives, primitive_gamma, **options),
    )


@pytest.mark.reference
@pytest.mark.parametrize(
    ("atoms", "basis_name", "aux_name", "spherical", "aux_spherical"),
    [
        (_H2O_ANGSTROM, "sto-3g", "def2-svp-ri", True, True),
        (_H2O_ANGSTROM, "6-31g*", "def2-svp-ri", False, False),
        (_H2O_ANGSTROM, "6-31g*", "def2-svp-ri", True, True),
        (_H2O_ANGSTROM, "def2-svp", "def2-svp-jkfit", True, True),
        (_H2O_ANGSTROM, "def2-svp", "def2-svp-ri", True, True),
        (_H2O_ANGSTROM, "def2-tzvp", "def2-tzvp-ri", True, True),
        (_CO_ANGSTROM, "def2-svp", "def2-svp-jkfit", True, True),
        (_NH3_ANGSTROM, "def2-svp", "def2-svp-ri", True, True),
        (_H2S_ANGSTROM, "def2-svp", "def2-svp-jkfit", True, True),
        (_ZNH2_ANGSTROM, "def2-svp", "def2-svp-jkfit", True, True),
        (_ZNH2_ANGSTROM, "def2-svp", "def2-svp-jkfit", False, False),
        (_ZNH2_ANGSTROM, "def2-svp", "def2-svp-ri", True, True),
        (_SCH_ANGSTROM, "def2-svp", "def2-svp-jkfit", True, True),
    ],
)
def test_pyscf_reference_matrix_parity(atoms, basis_name, aux_name, spherical, aux_spherical):
    df_mod, gto_mod, _, _ = _load_pyscf_modules()
    mol = gto_mod.M(
        atom=atoms,
        basis=basis_name,
        unit="Angstrom",
        cart=not spherical,
        verbose=0,
    )
    auxmol = gto_mod.M(
        atom=atoms,
        basis=aux_name,
        unit="Angstrom",
        cart=not aux_spherical,
        verbose=0,
    )
    coords_bohr = mol.atom_coords(unit="Bohr")
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
    system = MolecularSystem.from_positions(symbols, coords_bohr, unit="bohr")

    orb = load_basis(system, basis_name, spherical=spherical)
    aux = load_basis(system, aux_name, spherical=aux_spherical)

    ovlp = compute_overlap(orb)
    kin = compute_kinetic(orb)
    nuc = compute_nuclear_attraction(system, orb)
    j2c = compute_eri_2c(aux)
    eri3c = compute_eri_3c(orb, aux)

    np.testing.assert_allclose(ovlp, mol.intor("int1e_ovlp"), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(kin, mol.intor("int1e_kin"), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(nuc, mol.intor("int1e_nuc"), rtol=0.0, atol=1e-12)
    # Note: on Zn/Sc tight s-aux shells (J ~ 44), libcint 1-point Rys has ~3e-14 relative error.
    np.testing.assert_allclose(j2c, auxmol.intor("int2c2e"), rtol=1e-12, atol=1e-12)
    e3_ref = df_mod.incore.aux_e2(mol, auxmol, intor="int3c2e", aosym="s1").transpose(2, 0, 1)
    np.testing.assert_allclose(eri3c, e3_ref, rtol=0.0, atol=1e-12)


@pytest.mark.reference
@pytest.mark.parametrize(
    "atoms",
    [_H2O_ANGSTROM, _CO_ANGSTROM, _H2S_ANGSTROM, _C2H4_ANGSTROM],
    ids=["H2O", "CO", "H2S", "C2H4"],
)
def test_pyscf_reference_autonomous_rhf_mp2_parity(atoms):
    _, gto_mod, mp_mod, scf_mod = _load_pyscf_modules()
    mol = gto_mod.M(atom=atoms, basis="def2-svp", unit="Angstrom", verbose=0)
    mf = scf_mod.RHF(mol).density_fit(auxbasis="def2-svp-jkfit")
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 100
    mf.kernel()
    assert mf.converged

    mp_ae = mp_mod.MP2(mf).density_fit(auxbasis="def2-svp-ri")
    mp_ae.kernel()
    mp_fc = mp_mod.MP2(mf).density_fit(auxbasis="def2-svp-ri").set_frozen()
    mp_fc.kernel()

    coords_bohr = mol.atom_coords(unit="Bohr")
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
    system = MolecularSystem.from_positions(symbols, coords_bohr, unit="bohr")

    integrals = build_ri_integrals(
        system,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
    )
    rhf = run_rhf(integrals, config=RHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10))
    assert rhf.converged
    assert abs(rhf.total_energy - float(mf.e_tot)) <= 1e-10

    mp2 = run_rimp2(rhf, integrals)
    assert abs(mp2.opposite_spin_energy - float(mp_ae.e_corr_os)) <= 1e-10
    assert abs(mp2.same_spin_energy - float(mp_ae.e_corr_ss)) <= 1e-10
    assert abs(mp2.correlation_energy - float(mp_ae.e_corr)) <= 1e-10

    mp2_fc = run_rimp2(rhf, integrals, system=system, config=RIMP2Config(frozen_core=True))
    assert mp2_fc.n_frozen == int(mp_fc.frozen)
    assert abs(mp2_fc.opposite_spin_energy - float(mp_fc.e_corr_os)) <= 1e-10
    assert abs(mp2_fc.same_spin_energy - float(mp_fc.e_corr_ss)) <= 1e-10
    assert abs(mp2_fc.correlation_energy - float(mp_fc.e_corr)) <= 1e-10


@pytest.mark.slow
@pytest.mark.reference
def test_pyscf_reference_autonomous_alanine_dipeptide():
    _, gto_mod, mp_mod, scf_mod = _load_pyscf_modules()
    mol = gto_mod.M(atom=_ALA2_ANGSTROM, basis="def2-svp", unit="Angstrom", verbose=0)
    mf = scf_mod.RHF(mol).density_fit(auxbasis="def2-svp-jkfit")
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 100
    mf.kernel()
    assert mf.converged

    mp_ae = mp_mod.MP2(mf).density_fit(auxbasis="def2-svp-ri")
    mp_ae.kernel()
    mp_fc = mp_mod.MP2(mf).density_fit(auxbasis="def2-svp-ri").set_frozen()
    mp_fc.kernel()

    coords_bohr = mol.atom_coords(unit="Bohr")
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
    system = MolecularSystem.from_positions(symbols, coords_bohr, unit="bohr")

    integrals = build_ri_integrals(
        system,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
    )
    rhf = run_rhf(integrals, config=RHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10))
    assert rhf.converged
    assert abs(rhf.total_energy - float(mf.e_tot)) <= 1e-10

    mp2 = run_rimp2(rhf, integrals)
    assert abs(mp2.opposite_spin_energy - float(mp_ae.e_corr_os)) <= 1e-10
    assert abs(mp2.same_spin_energy - float(mp_ae.e_corr_ss)) <= 1e-10
    assert abs(mp2.correlation_energy - float(mp_ae.e_corr)) <= 1e-10

    mp2_fc = run_rimp2(rhf, integrals, system=system, config=RIMP2Config(frozen_core=True))
    assert mp2_fc.n_frozen == int(mp_fc.frozen)
    assert abs(mp2_fc.correlation_energy - float(mp_fc.e_corr)) <= 1e-10


@pytest.mark.gpu
def test_autonomous_end_to_end_gpu_ozaki_and_mlx_fp32(ozaki_gpu):
    c2h4 = _sys_from_angstrom(_C2H4_ANGSTROM)
    integrals = build_ri_integrals(
        c2h4,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
    )
    cfg_cpu = RHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)
    rhf_cpu = run_rhf(integrals, config=cfg_cpu)
    assert rhf_cpu.converged
    mp2_cpu = run_rimp2(rhf_cpu, integrals, system=c2h4, config=RIMP2Config(frozen_core=True))

    saved_cache = ozaki_gpu.set_cache_limit(321_000_000)
    try:
        rhf_oz = run_rhf(
            integrals,
            config=RHFConfig(
                energy_tol=1e-12,
                density_tol=1e-10,
                grad_tol=1e-10,
                backend="ozaki",
                ozaki_target_prefix=18,
                ozaki_min_dim=0,
                ozaki_min_ops=0,
            ),
        )
        assert rhf_oz.converged
        assert all(info.route == "gpu" for info in rhf_oz.gemm_info)
        assert abs(rhf_oz.total_energy - rhf_cpu.total_energy) <= 1e-11

        for prefix in (18, 16):
            mp2_oz = run_rimp2(
                rhf_cpu,
                integrals,
                system=c2h4,
                config=RIMP2Config(
                    frozen_core=True,
                    backend="ozaki",
                    ozaki_target_prefix=prefix,
                    ozaki_min_dim=0,
                    ozaki_min_ops=0,
                ),
            )
            assert all(info.route == "gpu" for info in mp2_oz.gemm_info)
            assert abs(mp2_oz.opposite_spin_energy - mp2_cpu.opposite_spin_energy) <= 1e-12
            assert abs(mp2_oz.same_spin_energy - mp2_cpu.same_spin_energy) <= 1e-12
            assert abs(mp2_oz.correlation_energy - mp2_cpu.correlation_energy) <= 1e-12

        mp2_fp32 = run_rimp2(
            rhf_cpu,
            integrals,
            system=c2h4,
            config=RIMP2Config(frozen_core=True, backend="mlx_fp32"),
        )
        assert all(info.route == "gpu_fp32" for info in mp2_fp32.gemm_info)
        assert abs(mp2_fp32.opposite_spin_energy - mp2_cpu.opposite_spin_energy) <= 1e-5
        assert abs(mp2_fp32.same_spin_energy - mp2_cpu.same_spin_energy) <= 1e-5
        assert abs(mp2_fp32.correlation_energy - mp2_cpu.correlation_energy) <= 1e-5

        assert ozaki_gpu.set_cache_limit(321_000_000) == 321_000_000
    finally:
        ozaki_gpu.set_cache_limit(saved_cache)
