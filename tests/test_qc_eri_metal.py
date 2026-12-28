"""Tests for Metal GPU three-center RI integrals and exact Schwarz screening."""

from __future__ import annotations

import math
import re

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.qc import (
    BasisSet,
    BasisShell,
    MolecularSystem,
    RHFConfig,
    RIIntegrals,
    compute_eri_2c,
    compute_kinetic,
    compute_nuclear_attraction,
    compute_overlap,
    default_aux_basis,
    load_basis,
    run_rhf,
)
from mlx_atomistic.qc._eri_metal import (
    MAX_METAL_L_TOT,
    _boys_hat_f64,
    _build_cart_kernel_sources,
    _build_reduce_kernel_sources,
    _build_sph_kernel_sources,
    _eval_eri3c_bucket_cpu_f64,
    _scaled_coulomb_r_hat_f64,
    _tuv_degrees,
    can_use_metal_eri_3c,
    compute_aux_schwarz_bounds,
    compute_eri_3c_metal,
    compute_eri_3c_metal_with_info,
    compute_schwarz_shell_pair_bounds,
)
from mlx_atomistic.qc._gto_kernels import (
    _TWO_PI_5_2,
    _ao_indices_for_shell_chunk,
    _build_pair_e3d,
    _collect_ao_pair_batch,
    _coulomb_r_tensor,
    _expand_basis,
    _group_aux_by_l,
    _group_shell_pairs_by_l,
    _tuv_list,
    compute_eri_3c_tensor,
)
from mlx_atomistic.qc._spherical import n_cart
from tests.helpers.metal import metal_device

_H2_ANGSTROM = [
    ("H", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 0.74)),
]
_H2O_ANGSTROM = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, -0.757, 0.587)),
    ("H", (0.0, 0.757, 0.587)),
]
_H2CO_ANGSTROM = [
    ("C", (0.0, 0.0, 0.0)),
    ("O", (0.0, 0.0, 1.205)),
    ("H", (0.0, 0.94, -0.58)),
    ("H", (0.0, -0.94, -0.58)),
]
_ZNH2_ANGSTROM = [
    ("Zn", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 1.55)),
    ("H", (0.0, 0.0, -1.55)),
]


def _sys_from_angstrom(
    atoms: list[tuple[str, tuple[float, float, float]]],
) -> MolecularSystem:
    symbols = [sym for sym, _ in atoms]
    coords = [pos for _, pos in atoms]
    return MolecularSystem.from_positions(symbols, coords, unit="angstrom")


def _build_benzene() -> MolecularSystem:
    r_cc = 1.397
    r_ch = 1.084
    atoms: list[tuple[str, tuple[float, float, float]]] = []
    for k in range(6):
        ang = math.radians(60.0 * k)
        atoms.append(("C", (r_cc * math.cos(ang), r_cc * math.sin(ang), 0.0)))
        atoms.append(("H", ((r_cc + r_ch) * math.cos(ang), (r_cc + r_ch) * math.sin(ang), 0.0)))
    return _sys_from_angstrom(atoms)


def _build_phbi_chromophore() -> MolecularSystem:
    """Build a 25-atom neutral closed-shell p-HBI (mVenus CR2 core) model."""

    atoms: list[tuple[str, tuple[float, float, float]]] = []
    cx, cy, r_ring = -3.20, 0.0, 1.40
    for deg in (0.0, 60.0, 120.0, 180.0, 240.0, 300.0):
        rad = math.radians(deg)
        atoms.append(("C", (cx + r_ring * math.cos(rad), cy + r_ring * math.sin(rad), 0.0)))
    for deg in (60.0, 120.0, 240.0, 300.0):
        rad = math.radians(deg)
        atoms.append(
            ("H", (cx + (r_ring + 1.09) * math.cos(rad), cy + (r_ring + 1.09) * math.sin(rad), 0.0))
        )
    ox = cx - r_ring - 1.36
    atoms.append(("O", (ox, 0.0, 0.0)))
    atoms.append(
        ("H", (ox - 0.97 * math.cos(math.radians(70.0)), 0.97 * math.sin(math.radians(70.0)), 0.0))
    )
    atoms.append(("C", (-0.42, 0.45, 0.0)))
    atoms.append(("H", (-0.42, 1.54, 0.0)))

    icx, icy, r_imid = 2.05, -0.10, 1.18
    p_angles = (170.0, 98.0, 26.0, -46.0, -118.0)
    p_elems = ("C", "N", "C", "N", "C")
    verts: list[tuple[float, float, float]] = []
    for elem, deg in zip(p_elems, p_angles, strict=True):
        rad = math.radians(deg)
        pos = (icx + r_imid * math.cos(rad), icy + r_imid * math.sin(rad), 0.0)
        verts.append(pos)
        atoms.append((elem, pos))

    rad_c5 = math.radians(-118.0)
    co_x = icx + (r_imid + 1.23) * math.cos(rad_c5)
    co_y = icy + (r_imid + 1.23) * math.sin(rad_c5)
    atoms.append(("O", (co_x, co_y, 0.0)))

    rad_c2 = math.radians(26.0)
    ux, uy = math.cos(rad_c2), math.sin(rad_c2)
    vx, vy = -uy, ux
    mc2 = (verts[2][0] + 1.50 * ux, verts[2][1] + 1.50 * uy, 0.0)
    atoms.append(("C", mc2))
    for phi in (0.0, 120.0, 240.0):
        p_rad = math.radians(phi)
        dx = 1.09 * (0.333 * ux + 0.943 * math.cos(p_rad) * vx)
        dy = 1.09 * (0.333 * uy + 0.943 * math.cos(p_rad) * vy)
        dz = 1.09 * (0.943 * math.sin(p_rad))
        atoms.append(("H", (mc2[0] + dx, mc2[1] + dy, dz)))

    rad_n1 = math.radians(-46.0)
    atoms.append(
        ("H", (verts[3][0] + 1.01 * math.cos(rad_n1), verts[3][1] + 1.01 * math.sin(rad_n1), 0.0))
    )
    return _sys_from_angstrom(atoms)


def _rhf_energy_from_eri3c(
    system: MolecularSystem,
    orb: BasisSet,
    aux: BasisSet,
    eri_3c: np.ndarray,
    *,
    lindep: float = 1e-12,
) -> float:
    overlap = compute_overlap(orb)
    kinetic = compute_kinetic(orb)
    nuclear = compute_nuclear_attraction(system, orb)
    j2c = compute_eri_2c(aux)
    integrals = RIIntegrals.from_metric(
        overlap,
        kinetic,
        nuclear,
        j2c,
        eri_3c,
        nuclear_repulsion_energy=system.nuclear_repulsion_energy,
        n_electrons=system.n_electrons,
        lindep=lindep,
    )
    res = run_rhf(integrals, config=RHFConfig(energy_tol=1e-11, density_tol=1e-9, grad_tol=1e-9))
    assert res.converged
    return res.total_energy


def _assert_schwarz_holds(orb: BasisSet, aux: BasisSet) -> None:
    q_ab = compute_schwarz_shell_pair_bounds(orb)
    q_p = compute_aux_schwarz_bounds(aux)

    assert q_ab.shape == (orb.n_shells, orb.n_shells)
    assert q_p.shape == (aux.n_shells,)
    assert np.all(np.isfinite(q_ab))
    assert np.all(np.isfinite(q_p))
    assert np.all(q_ab >= 0.0)
    assert np.all(q_p >= 0.0)
    np.testing.assert_allclose(q_ab, q_ab.T, atol=1e-15, rtol=0.0)

    # Verify Q_P matches the exact two-center Coulomb metric diagonal.
    j2c_diag = np.diag(compute_eri_2c(aux))
    offset = 0
    for sh_idx, sh in enumerate(aux.shells):
        expected = math.sqrt(max(0.0, float(np.max(j2c_diag[offset : offset + sh.n_functions]))))
        assert abs(q_p[sh_idx] - expected) <= 1e-13 * max(1.0, expected)
        offset += sh.n_functions

    # Verify |(mu nu | P)| <= Q_ab * Q_P across every function triple.
    eri = compute_eri_3c_tensor(orb, aux, pair_screen_tol=0.0)
    orb_ranges: list[tuple[int, int]] = []
    pos = 0
    for sh in orb.shells:
        orb_ranges.append((pos, pos + sh.n_functions))
        pos += sh.n_functions
    aux_ranges: list[tuple[int, int]] = []
    pos = 0
    for sh in aux.shells:
        aux_ranges.append((pos, pos + sh.n_functions))
        pos += sh.n_functions

    for p_idx, (p0, p1) in enumerate(aux_ranges):
        for a_idx, (a0, a1) in enumerate(orb_ranges):
            for b_idx, (b0, b1) in enumerate(orb_ranges):
                blk_max = float(np.max(np.abs(eri[p0:p1, a0:a1, b0:b1])))
                bound = float(q_ab[a_idx, b_idx] * q_p[p_idx])
                assert blk_max <= bound + 1e-13 * max(1.0, bound)


@pytest.mark.parametrize(
    ("mol_name", "basis_name", "sph_aux"),
    [
        ("h2o", "sto-3g", True),
        ("h2o", "6-31g*", True),
        ("h2o", "6-31g*", False),
        ("h2o", "def2-svp", True),
        ("h2o", "def2-tzvp", True),
        ("h2co", "sto-3g", True),
        ("h2co", "6-31g*", True),
        ("h2co", "def2-svp", True),
        ("h2co", "def2-tzvp", True),
        ("benzene", "sto-3g", True),
        ("benzene", "6-31g*", True),
        ("benzene", "def2-svp", True),
        ("benzene", "def2-tzvp", True),
    ],
)
def test_schwarz_bounds_exact_inequality(mol_name: str, basis_name: str, sph_aux: bool) -> None:
    if mol_name == "h2o":
        mol = _sys_from_angstrom(_H2O_ANGSTROM)
    elif mol_name == "h2co":
        mol = _sys_from_angstrom(_H2CO_ANGSTROM)
    else:
        mol = _build_benzene()

    orb = load_basis(mol, basis_name)
    aux = load_basis(mol, default_aux_basis(basis_name), spherical=sph_aux)
    _assert_schwarz_holds(orb, aux)


def test_schwarz_bounds_general_contractions_and_validation() -> None:
    mol = _sys_from_angstrom(_H2_ANGSTROM)
    exps = np.array([3.42525091, 0.62391373, 0.16885540], dtype=np.float64)
    raw_c = np.array(
        [
            [0.15432897, -0.09996723],
            [0.53532814, 0.39951283],
            [0.44463454, 0.70011547],
        ],
        dtype=np.float64,
    )
    orb_shells = tuple(
        BasisShell.from_raw(
            atom_index=i,
            center_bohr=mol.positions_bohr[i],
            angular_momentum=0,
            exponents=exps,
            raw_coefficients=raw_c,
            spherical=True,
        )
        for i in range(2)
    )
    orb = BasisSet(
        name="custom-gen",
        role="orbital",
        spherical=True,
        shells=orb_shells,
        n_ao=sum(sh.n_functions for sh in orb_shells),
        max_l=0,
    )
    aux_shells = tuple(
        BasisShell.from_raw(
            atom_index=i,
            center_bohr=mol.positions_bohr[i],
            angular_momentum=1,
            exponents=np.array([1.5, 0.4], dtype=np.float64),
            raw_coefficients=np.array([[0.6, 0.2], [0.5, -0.8]], dtype=np.float64),
            spherical=True,
        )
        for i in range(2)
    )
    aux = BasisSet(
        name="custom-aux-gen",
        role="jkfit",
        spherical=True,
        shells=aux_shells,
        n_ao=sum(sh.n_functions for sh in aux_shells),
        max_l=1,
    )
    _assert_schwarz_holds(orb, aux)

    with pytest.raises(ValueError, match="BasisSet"):
        compute_schwarz_shell_pair_bounds("sto-3g")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="BasisSet"):
        compute_aux_schwarz_bounds("def2-svp-jkfit")  # type: ignore[arg-type]


def _basis_with_zero_contractions() -> BasisSet:
    """Return s and p shells on H2 whose second column uses only the last primitive."""
    mol = _sys_from_angstrom(_H2_ANGSTROM)
    shells = tuple(
        BasisShell.from_raw(
            atom_index=atom,
            center_bohr=mol.positions_bohr[atom],
            angular_momentum=ang,
            exponents=np.array([4.0, 1.0, 0.3]),
            raw_coefficients=np.array([[0.2, 0.0], [0.5, 0.0], [0.4, 1.0]]),
        )
        for atom in range(2)
        for ang in range(2)
    )
    return BasisSet("zeros", "orbital", True, shells, 16, 1)


def test_schwarz_bounds_hold_with_zero_contraction_coefficients() -> None:
    basis = _basis_with_zero_contractions()
    _assert_schwarz_holds(basis, basis)


@pytest.mark.gpu
def test_gpu_parity_with_zero_contraction_coefficients(monkeypatch: pytest.MonkeyPatch) -> None:
    basis = _basis_with_zero_contractions()
    ref = compute_eri_3c_tensor(basis, basis)
    with metal_device(monkeypatch):
        got, info = compute_eri_3c_metal_with_info(basis, basis)
    assert info.used_fp32
    assert float(np.max(np.abs(got - ref))) < 2e-5


def test_scaled_hermite_recurrence_matches_reference_and_avoids_overflow() -> None:
    rng = np.random.default_rng(12345)
    rho = np.array([0.02, 0.25, 1.5, 8.0, 25.0, 120.0], dtype=np.float64)
    scales = np.array([0.0, 0.05, 0.3, 1.2, 3.5, 8.0], dtype=np.float64)
    disp = rng.standard_normal((rho.shape[0], 3)) * scales[:, None]

    for l_tot in (0, 1, 2, 4, 6, 8, 10):
        degs = np.array([t + u + v for t, u, v in _tuv_list(l_tot)], dtype=np.int32)
        r_ref = _coulomb_r_tensor(l_tot, rho, disp)
        r_hat, lam = _scaled_coulomb_r_hat_f64(l_tot, rho, disp)
        scale = np.sqrt(2.0 * rho) / lam
        r_rec = r_hat * np.power(scale[None, :], degs[:, None])

        # Verify per-degree norm relative accuracy <= 1e-13 across all cases.
        for col in range(rho.shape[0]):
            diff = np.abs(r_rec[:, col] - r_ref[:, col])
            for deg in range(l_tot + 1):
                mask = degs == deg
                ref_norm = float(np.max(np.abs(r_ref[mask, col])))
                if ref_norm > 0.0:
                    rel = float(np.max(diff[mask]) / ref_norm)
                    assert rel <= 1e-13, f"l_tot={l_tot}, col={col}, deg={deg}, rel={rel:.3e}"

    # Extreme core exponents (alpha = 1e5, l_tot = 10) must stay finite and well-scaled.
    rho_ext = np.array([5.0e4, 5.0e4, 5.0e5], dtype=np.float64)
    disp_ext = np.array(
        [[0.0, 0.0, 0.0], [1.0e-3, -2.0e-3, 1.5e-3], [5.0, -3.0, 2.0]],
        dtype=np.float64,
    )
    r_hat_ext, lam_ext = _scaled_coulomb_r_hat_f64(10, rho_ext, disp_ext)
    assert np.all(np.isfinite(r_hat_ext))
    assert np.all(np.isfinite(lam_ext))
    assert float(np.max(np.abs(r_hat_ext))) < 1.0e9

    # Scaled Boys helper stays continuous at T = 110 and finite at astronomical T.
    t_pair = np.array([109.999999, 110.000001], dtype=np.float64)
    f_pair = _boys_hat_f64(10, t_pair, 2.0 * t_pair)
    rel_jump = float(np.max(np.abs(f_pair[:, 1] - f_pair[:, 0]) / np.abs(f_pair[:, 0])))
    assert rel_jump < 1e-6

    t_huge = np.array([1.0e30], dtype=np.float64)
    f_huge = _boys_hat_f64(12, t_huge, 2.0 * t_huge)
    assert np.all(np.isfinite(f_huge))
    assert np.all(f_huge > 0.0)


def test_cpu_fallback_and_input_validation() -> None:
    mol = _sys_from_angstrom(_H2O_ANGSTROM)
    orb = load_basis(mol, "def2-svp")
    aux = load_basis(mol, default_aux_basis("def2-svp"))

    # Default pytest device is CPU so Metal dispatch stays disabled.
    assert not can_use_metal_eri_3c(orb, aux)

    ref = compute_eri_3c_tensor(orb, aux, pair_screen_tol=1e-15)
    got_fp64 = compute_eri_3c_metal(orb, aux, precision="fp64")
    got_cpu_default = compute_eri_3c_metal(orb, aux, precision="fp32")
    np.testing.assert_array_equal(got_fp64, ref)
    np.testing.assert_array_equal(got_cpu_default, ref)

    with pytest.raises(ValueError, match="BasisSet"):
        can_use_metal_eri_3c("def2-svp", aux)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="BasisSet"):
        can_use_metal_eri_3c(orb, "def2-svp-jkfit")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="BasisSet"):
        compute_eri_3c_metal("def2-svp", aux)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="BasisSet"):
        compute_eri_3c_metal(orb, "def2-svp-jkfit")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="precision"):
        compute_eri_3c_metal(orb, aux, precision="bf16")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pair_screen_tol"):
        compute_eri_3c_metal(orb, aux, pair_screen_tol=-1e-12)
    with pytest.raises(ValueError, match="pair_screen_tol"):
        compute_eri_3c_metal(orb, aux, pair_screen_tol=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pair_screen_tol"):
        compute_eri_3c_metal(orb, aux, pair_screen_tol=float("nan"))
    with pytest.raises(ValueError, match="schwarz_tol"):
        compute_eri_3c_metal(orb, aux, schwarz_tol=-1e-12)
    with pytest.raises(ValueError, match="schwarz_tol"):
        compute_eri_3c_metal(orb, aux, schwarz_tol=1.0 + 0.0j)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="chunk_bytes"):
        compute_eri_3c_metal(orb, aux, chunk_bytes=0)
    with pytest.raises(ValueError, match="chunk_bytes"):
        compute_eri_3c_metal(orb, aux, chunk_bytes=True)  # type: ignore[arg-type]


def test_per_bucket_cpu_f64_fallback_high_l_tot_and_cartesian() -> None:
    znh2 = _sys_from_angstrom(_ZNH2_ANGSTROM)
    orb = load_basis(znh2, "def2-tzvp")
    aux = load_basis(znh2, default_aux_basis("def2-tzvp"))
    assert 2 * orb.max_l + aux.max_l > MAX_METAL_L_TOT

    ref = compute_eri_3c_tensor(orb, aux, pair_screen_tol=1e-15)
    ao_subs = _expand_basis(orb)
    aux_subs = _expand_basis(aux)
    ao_buckets = _group_shell_pairs_by_l(ao_subs)
    aux_groups = _group_aux_by_l(aux_subs, spherical=aux.spherical)

    checked_high_buckets = 0
    for (l_a, l_b), pairs in ao_buckets.items():
        l_ab = l_a + l_b
        degs_ab = _tuv_degrees(l_ab)
        n_fa = (2 * l_a + 1) if orb.spherical else n_cart(l_a)
        n_fb = (2 * l_b + 1) if orb.spherical else n_cart(l_b)
        kept, starts, p, p_pos, pa, pb, k_ab, c_ab = _collect_ao_pair_batch(
            ao_subs, pairs, l_a, l_b, screen_tol=1e-15
        )
        e_3d = _build_pair_e3d(
            l_a, l_b, p, pa, pb, spherical_a=orb.spherical, spherical_b=orb.spherical
        )
        e_3d_eff = (
            e_3d
            * (
                ((k_ab * c_ab) / (p * np.sqrt(p)))[:, None]
                * np.power(2.0 * p[:, None], 0.5 * degs_ab[None, :])
            )[:, None, :]
        )
        for gq in aux_groups:
            lq = gq.ang
            if l_ab + lq <= MAX_METAL_L_TOT:
                continue
            checked_high_buckets += 1
            sign_ket = -1.0 if (lq & 1) else 1.0
            q_scale = (
                _TWO_PI_5_2
                * sign_ket
                * gq.eff_coeffs
                * np.power(2.0 * gq.exponents, -0.5 * lq)
                / (gq.exponents * np.sqrt(gq.exponents))
            )
            blk = _eval_eri3c_bucket_cpu_f64(
                e_3d_eff=e_3d_eff,
                p_c=p,
                p_pos_c=p_pos,
                sp_starts=starts,
                n_sp=len(kept),
                n_fa=n_fa,
                n_fb=n_fb,
                l_ab=l_ab,
                lq=lq,
                n_fq=gq.n_func,
                spherical_aux=True,
                exp_q=gq.exponents,
                cen_q=gq.centers,
                q_starts=gq.prim_starts,
                n_qsh=len(gq.subshells),
                q_scale_eff=q_scale,
                cart_h_eff=None,
                chunk_bytes=64 << 20,
            )
            q_idx = _ao_indices_for_shell_chunk(gq.ao_starts, gq.n_func)
            for s_i, (ia_sh, ib_sh) in enumerate(kept):
                sa, sb = ao_subs[ia_sh], ao_subs[ib_sh]
                np.testing.assert_allclose(
                    blk[s_i],
                    ref[q_idx, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop],
                    atol=1e-13,
                    rtol=1e-13,
                )
    assert checked_high_buckets > 0


def test_metal_shader_sources_static_pointer_and_fp_lint() -> None:
    """Verify every Metal helper templates buffer pointers for MLX 0.33 constant/device safety."""

    # Match any inline function definition taking raw device or constant buffer pointers.
    raw_addr_ptr_re = re.compile(
        r"inline\s+[\w:<>\s]+\s+\w+\s*\([^)]*\b(?:device|constant)\s+(?:const\s+)?\w+\s*\*"
    )

    shader_pairs: list[tuple[str, str, str]] = []
    for l_tot in range(MAX_METAL_L_TOT + 1):
        h_sph, s_sph = _build_sph_kernel_sources(l_tot)
        shader_pairs.append((f"sph_l{l_tot}", h_sph, s_sph))
        h_cart, s_cart = _build_cart_kernel_sources(l_tot)
        shader_pairs.append((f"cart_l{l_tot}", h_cart, s_cart))
    h_red, s_red = _build_reduce_kernel_sources()
    shader_pairs.append(("reduce", h_red, s_red))

    for name, header, source in shader_pairs:
        assert "#pragma METAL fp math_mode(safe)" in header, f"{name} missing math_mode(safe)"
        assert "#pragma METAL fp contract(off)" in header, f"{name} missing contract(off)"
        assert raw_addr_ptr_re.search(header) is None, (
            f"{name} header declares non-templated device/constant pointer helper"
        )
        assert "thread_position_in_grid" in source
        if name != "reduce":
            assert "template <typename FloatPtr>" in header
            assert "template <typename PlanPtr>" in header


def test_phbi_chromophore_schwarz_bounds_and_screening_fraction() -> None:
    mol = _build_phbi_chromophore()
    assert mol.n_atoms == 25
    assert mol.n_electrons == 106

    orb = load_basis(mol, "def2-svp")
    aux = load_basis(mol, default_aux_basis("def2-svp"))
    q_ab = compute_schwarz_shell_pair_bounds(orb)
    q_p = compute_aux_schwarz_bounds(aux)

    assert q_ab.shape == (orb.n_shells, orb.n_shells)
    assert q_p.shape == (aux.n_shells,)
    assert np.all(np.isfinite(q_ab))
    assert np.all(np.isfinite(q_p))
    np.testing.assert_allclose(q_ab, q_ab.T, atol=1e-15, rtol=0.0)

    iu, ju = np.triu_indices(orb.n_shells)
    pair_bounds = q_ab[iu, ju] * float(np.max(q_p))
    skipped_frac = float(np.mean(pair_bounds < 1e-10))
    assert skipped_frac > 0.20


@pytest.mark.gpu
def test_gpu_tiny_constant_buffers_mlx033(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise < 32 B constant buffers on H2 minimal basis to verify MLX 0.33 compilation."""

    mol = _sys_from_angstrom(_H2_ANGSTROM)
    orb_min = load_basis(mol, "sto-3g")
    # Single-primitive s auxiliary shell ensures every aux and metadata buffer is < 32 B.
    aux_tiny = BasisSet(
        name="tiny-s",
        role="jkfit",
        spherical=True,
        shells=(
            BasisShell.from_raw(
                atom_index=0,
                center_bohr=mol.positions_bohr[0],
                angular_momentum=0,
                exponents=np.array([1.25], dtype=np.float64),
                raw_coefficients=np.array([1.0], dtype=np.float64),
                spherical=True,
            ),
        ),
        n_ao=1,
        max_l=0,
    )
    aux_cart_tiny = BasisSet(
        name="tiny-p-cart",
        role="jkfit",
        spherical=False,
        shells=(
            BasisShell.from_raw(
                atom_index=0,
                center_bohr=mol.positions_bohr[0],
                angular_momentum=1,
                exponents=np.array([0.8], dtype=np.float64),
                raw_coefficients=np.array([1.0], dtype=np.float64),
                spherical=False,
            ),
        ),
        n_ao=3,
        max_l=1,
    )
    aux_jkfit = load_basis(mol, default_aux_basis("sto-3g"))

    with metal_device(monkeypatch):
        assert can_use_metal_eri_3c(orb_min, aux_tiny)
        for aux_cur in (aux_tiny, aux_cart_tiny, aux_jkfit):
            ref = compute_eri_3c_tensor(orb_min, aux_cur, pair_screen_tol=1e-15)
            got = compute_eri_3c_metal(orb_min, aux_cur, schwarz_tol=0.0, precision="fp32")
            assert got.shape == ref.shape
            assert np.all(np.isfinite(got))
            assert float(np.max(np.abs(got - got.transpose(0, 2, 1)))) == 0.0
            assert float(np.max(np.abs(got - ref))) < 5e-6


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("mol_name", "basis_name", "sph_aux"),
    [
        ("h2o", "sto-3g", True),
        ("h2o", "6-31g*", True),
        ("h2o", "def2-svp", True),
        ("h2o", "def2-tzvp", True),
        ("h2co", "6-31g*", False),
        ("h2co", "def2-tzvp", True),
        ("benzene", "def2-svp", True),
        ("benzene", "def2-tzvp", True),
    ],
)
def test_gpu_parity_spdf_and_rhf_energy(
    monkeypatch: pytest.MonkeyPatch,
    mol_name: str,
    basis_name: str,
    sph_aux: bool,
) -> None:
    if mol_name == "h2o":
        mol = _sys_from_angstrom(_H2O_ANGSTROM)
    elif mol_name == "h2co":
        mol = _sys_from_angstrom(_H2CO_ANGSTROM)
    else:
        mol = _build_benzene()

    orb = load_basis(mol, basis_name)
    aux = load_basis(mol, default_aux_basis(basis_name), spherical=sph_aux)
    ref = compute_eri_3c_tensor(orb, aux, pair_screen_tol=1e-15)

    with metal_device(monkeypatch):
        assert can_use_metal_eri_3c(orb, aux)
        got = compute_eri_3c_metal(orb, aux, schwarz_tol=1e-12, precision="fp32")

    assert got.shape == ref.shape
    assert np.all(np.isfinite(got))
    assert float(np.max(np.abs(got - got.transpose(0, 2, 1)))) == 0.0
    max_abs = float(np.max(np.abs(got - ref)))
    rms = float(np.sqrt(np.mean((got - ref) ** 2)))
    assert max_abs < 2e-5, f"{mol_name}/{basis_name} max_abs={max_abs:.3e}"
    assert rms < 1e-6, f"{mol_name}/{basis_name} rms={rms:.3e}"

    # Cartesian aux has min_eig(J) ~ 2e-11 (below FP32 noise^2), so match lindep to FP32.
    lindep = 1e-12 if sph_aux else 1e-8
    e_ref = _rhf_energy_from_eri3c(mol, orb, aux, ref, lindep=lindep)
    e_got = _rhf_energy_from_eri3c(mol, orb, aux, got, lindep=lindep)
    e_tol = 1.5e-4 if (mol_name == "benzene" or not sph_aux) else 2e-5
    assert abs(e_got - e_ref) < e_tol, f"{mol_name}/{basis_name} |dE|={abs(e_got - e_ref):.3e}"


@pytest.mark.gpu
def test_gpu_fp64_fallback_chunking_translation_and_high_l_tot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h2o = _sys_from_angstrom(_H2O_ANGSTROM)
    orb = load_basis(h2o, "def2-svp")
    aux = load_basis(h2o, default_aux_basis("def2-svp"))
    ref = compute_eri_3c_tensor(orb, aux, pair_screen_tol=1e-15)

    # Shifted geometry simulating large PDB coordinates in Bohr.
    shift_ang = np.array([80.0, -115.0, 165.0], dtype=np.float64)
    shifted_h2o = MolecularSystem.from_positions(
        [sym for sym, _ in _H2O_ANGSTROM],
        [tuple(np.asarray(pos) + shift_ang) for _, pos in _H2O_ANGSTROM],
        unit="angstrom",
    )
    orb_shift = load_basis(shifted_h2o, "def2-svp")
    aux_shift = load_basis(shifted_h2o, default_aux_basis("def2-svp"))

    znh2 = _sys_from_angstrom(_ZNH2_ANGSTROM)
    orb_zn = load_basis(znh2, "def2-tzvp")
    aux_zn = load_basis(znh2, default_aux_basis("def2-tzvp"))
    ref_zn = compute_eri_3c_tensor(orb_zn, aux_zn, pair_screen_tol=1e-15)

    with metal_device(monkeypatch):
        got_fp64 = compute_eri_3c_metal(orb, aux, precision="fp64")
        np.testing.assert_array_equal(got_fp64, ref)

        got_default = compute_eri_3c_metal(orb, aux, chunk_bytes=64 << 20, precision="fp32")
        got_small_chunk = compute_eri_3c_metal(orb, aux, chunk_bytes=16384, precision="fp32")
        np.testing.assert_allclose(got_small_chunk, got_default, atol=1e-7, rtol=1e-6)

        got_shift = compute_eri_3c_metal(orb_shift, aux_shift, precision="fp32")
        assert float(np.max(np.abs(got_shift - ref))) < 2e-5

        # ZnH2 def2-tzvp exercises Metal for l_tot <= 10 and CPU fallback for l_tot > 10.
        got_zn = compute_eri_3c_metal(orb_zn, aux_zn, precision="fp32")
        assert np.all(np.isfinite(got_zn))
        assert float(np.max(np.abs(got_zn - ref_zn))) < 5e-5


@pytest.mark.gpu
def test_gpu_phbi_chromophore_accuracy_schwarz_and_cache_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mol = _build_phbi_chromophore()
    orb = load_basis(mol, "def2-svp")
    aux = load_basis(mol, default_aux_basis("def2-svp"))
    ref = compute_eri_3c_tensor(orb, aux, pair_screen_tol=1e-15)

    with metal_device(monkeypatch):
        sentinel_cache = 321_000_000
        prev_cache = mx.set_cache_limit(sentinel_cache)
        try:
            got_screened = compute_eri_3c_metal(
                orb,
                aux,
                pair_screen_tol=1e-15,
                schwarz_tol=1e-10,
                precision="fp32",
            )
            after_screened = mx.set_cache_limit(sentinel_cache)
            assert after_screened == sentinel_cache

            got_unscreened = compute_eri_3c_metal(
                orb,
                aux,
                pair_screen_tol=1e-15,
                schwarz_tol=0.0,
                precision="fp32",
            )
            after_unscreened = mx.set_cache_limit(sentinel_cache)
            assert after_unscreened == sentinel_cache
        finally:
            mx.set_cache_limit(prev_cache)

    assert got_screened.shape == ref.shape
    assert np.all(np.isfinite(got_screened))
    assert float(np.max(np.abs(got_screened - got_screened.transpose(0, 2, 1)))) == 0.0
    assert float(np.max(np.abs(got_screened - got_unscreened))) < 1e-6

    max_abs = float(np.max(np.abs(got_screened - ref)))
    rms = float(np.sqrt(np.mean((got_screened - ref) ** 2)))
    assert max_abs < 5e-5, f"p-HBI max_abs={max_abs:.3e}"
    assert rms < 1e-6, f"p-HBI rms={rms:.3e}"

    e_ref = _rhf_energy_from_eri3c(mol, orb, aux, ref)
    e_got = _rhf_energy_from_eri3c(mol, orb, aux, got_screened)
    assert abs(e_got - e_ref) < 3e-4, f"p-HBI |dE_RHF|={abs(e_got - e_ref):.3e}"


def test_integrals_compute_eri_3c_and_build_ri_integrals_dispatch_cpu() -> None:
    """Verify compute_eri_3c and build_ri_integrals validate and dispatch on CPU."""

    from mlx_atomistic.qc.integrals import build_ri_integrals, compute_eri_3c

    mol = _sys_from_angstrom(_H2O_ANGSTROM)
    orb = load_basis(mol, "sto-3g")
    aux = load_basis(mol, default_aux_basis("sto-3g"))
    ref = compute_eri_3c_tensor(orb, aux, pair_screen_tol=1e-15)

    np.testing.assert_array_equal(compute_eri_3c(orb, aux), ref)
    np.testing.assert_array_equal(
        compute_eri_3c(orb, aux, precision="fp32", backend="cpu"),
        ref,
    )
    # On CPU default device, backend="auto" and "metal" cleanly fall back to FP64 CPU.
    np.testing.assert_array_equal(
        compute_eri_3c(orb, aux, precision="fp32", backend="auto"),
        ref,
    )
    np.testing.assert_array_equal(
        compute_eri_3c(orb, aux, precision="fp32", backend="metal"),
        ref,
    )

    ints_f64 = build_ri_integrals(mol, "sto-3g")
    ints_f32_cpu = build_ri_integrals(mol, "sto-3g", eri_precision="fp32", eri_backend="auto")
    np.testing.assert_array_equal(ints_f32_cpu.b_tensor, ints_f64.b_tensor)

    with pytest.raises(ValueError, match="precision"):
        compute_eri_3c(orb, aux, precision="fp16")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="backend"):
        compute_eri_3c(orb, aux, backend="cuda")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="eri_precision"):
        build_ri_integrals(mol, "sto-3g", eri_precision="fp16")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="eri_backend"):
        build_ri_integrals(mol, "sto-3g", eri_backend="cuda")  # type: ignore[arg-type]


@pytest.mark.gpu
def test_gpu_build_ri_integrals_metal_fp32_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify build_ri_integrals(..., eri_precision='fp32') runs end-to-end on Metal."""

    from mlx_atomistic.qc.integrals import build_ri_integrals

    mol = _sys_from_angstrom(_H2CO_ANGSTROM)
    ints_ref = build_ri_integrals(mol, "def2-svp")
    e_ref = run_rhf(ints_ref, config=RHFConfig(energy_tol=1e-11)).total_energy

    with metal_device(monkeypatch):
        ints_gpu = build_ri_integrals(
            mol,
            "def2-svp",
            eri_precision="fp32",
            eri_backend="metal",
            schwarz_tol=1e-12,
        )
    e_gpu = run_rhf(ints_gpu, config=RHFConfig(energy_tol=1e-11)).total_energy
    assert abs(e_gpu - e_ref) < 2e-5
